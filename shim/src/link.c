#define _GNU_SOURCE
#include "link.h"

#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "log.h"
#include "proto.h"
#include "rm.h"

#ifndef DYNAGPU_SHIM_VERSION
#define DYNAGPU_SHIM_VERSION "dev"
#endif

#define DEFAULT_AGENT_SOCK "/run/dynagpu/agent.sock"
#define DEFAULT_LEASE_MS 1000
#define MIN_LEASE_MS 100
#define MAX_LEASE_MS 60000
#define MIN_TS_US 100
#define MAX_TS_US 1000000
#define RETRY_MIN_MS 100
#define RETRY_MAX_MS 2000
#define RETRY_REFUSED_MS 30000  // the agent said "bye": do not hammer it
#define HELLO_TIMEOUT_MS 1000
#define MAX_GPUS 16

#define ERR_NO_SUBDEV 0xfffffff1u  // no subdevice to send pause/resume to

struct trk g_trk;
pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

// What the agent asked for, per GPU. Guarded by g_mu.
struct gpu {
  char uuid[64];
  uint64_t want_ts;  // 0 = leave the app's own timeslice
  int want_pause;
  int reported;  // compute groups last reported to the agent, -1 = never
};
static struct gpu gpus[MAX_GPUS];
static int ngpu;

static int started;  // the thread exists (atomic)
static int evfd = -1;
static int sock = -1;
static int broken;  // a send failed: drop the connection
static long lease_ms = DEFAULT_LEASE_MS;
static double last_rx_ms;
static int lease_expired;

struct result {
  int ok, fail;
  uint32_t status;  // of the last failure
};

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void send_msg(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void send_msg(const char *fmt, ...) {
  if (sock < 0) return;
  char buf[PROTO_MAX_MSG];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  if (n <= 0 || n >= (int)sizeof(buf)) return;
  // Never block the app's process on a slow agent, and never raise SIGPIPE
  // in it.
  if (send(sock, buf, (size_t)n, MSG_DONTWAIT | MSG_NOSIGNAL) != n) broken = 1;
}

// Urgent work. Telling the agent again before half of the last time has gone
// by would only add messages: the agent already holds the GPU for us.
static unsigned urgent_pending;  // ms to send from the link thread (atomic)
static double urgent_sent_ms;    // when the last one went out, and for how long
static unsigned urgent_sent_for;

static void send_urgent(unsigned ms) {
  send_msg("urgent ms=%u", ms);
  urgent_sent_ms = now_ms();
  urgent_sent_for = ms;
}

static int gpu_index(const char *uuid, int create) {
  for (int i = 0; i < ngpu; i++)
    if (!strcmp(gpus[i].uuid, uuid)) return i;
  if (!create || ngpu >= MAX_GPUS) return -1;
  struct gpu *g = &gpus[ngpu];
  memset(g, 0, sizeof(*g));
  snprintf(g->uuid, sizeof(g->uuid), "%s", uuid);
  return ngpu++;
}

static int is_compute(const struct trk_group *g) { return g->engine == TRK_ENGINE_COMPUTE; }

// Find out which GPU a new group is on. gpu = -2 means "cannot be tracked":
// the group is then left alone for good.
static void resolve_gpu(struct trk_group *g) {
  char uuid[64] = "unknown";
  struct trk_subdev *sd = trk_find_subdev(&g_trk, g->client, g->device);
  if (sd) {
    uint32_t st = rm_gpu_uuid(sd, uuid, sizeof(uuid));
    if (st != RM_OK) {
      logmsg("gpu uuid lookup failed group=0x%x status=0x%x", g->handle, st);
      snprintf(uuid, sizeof(uuid), "unknown");
    }
  }
  proto_sanitize(uuid, sizeof(uuid));
  int i = gpu_index(uuid, 1);
  g->gpu = i >= 0 ? i : -2;
  logmsg("group client=0x%x group=0x%x is on gpu=%s", g->client, g->handle, uuid);
}

static void fail(struct result *r, uint32_t st) {
  r->fail++;
  r->status = st;
}

static void apply_timeslice(struct trk_group *g, uint64_t want, struct result *r) {
  if (g->ts_failed) {
    fail(r, RM_ERR_READBACK);
    return;
  }
  if (g->applied_ts == want) {
    r->ok++;
    return;
  }
  if (!g->orig_ts) {  // remember the app's own value, to put back later
    uint64_t cur = 0;
    if (rm_get_timeslice(g, &cur) == RM_OK) g->orig_ts = cur;
  }
  uint32_t st = rm_set_timeslice_checked(g, want);
  if (st == RM_OK) {
    g->applied_ts = want;
    r->ok++;
    return;
  }
  logmsg("set timeslice failed group=0x%x us=%llu status=0x%x", g->handle,
         (unsigned long long)want, st);
  g->ts_failed = 1;
  if (st == RM_ERR_READBACK && g->orig_ts) rm_set_timeslice(g, g->orig_ts);
  fail(r, st);
}

static void apply_pause(struct trk_group *g, int want, struct result *r) {
  if (want) {
    if (g->nchan == 0) return;  // nothing to pause yet
    if (g->paused && g->paused_nchan == g->nchan) {
      r->ok++;
      return;
    }
  } else if (!g->paused) {
    return;
  }
  struct trk_subdev *sd = trk_find_subdev(&g_trk, g->client, g->device);
  if (!sd) {
    if (!want) g->paused = 0;  // the device is gone, and its channels with it
    fail(r, ERR_NO_SUBDEV);
    return;
  }
  uint32_t st = rm_disable_channels(g, sd, want);
  if (st != RM_OK) {
    logmsg("%s failed group=0x%x status=0x%x", want ? "pause" : "resume", g->handle, st);
    fail(r, st);
    return;
  }
  g->paused = want;
  g->paused_nchan = want ? g->nchan : 0;
  r->ok++;
}

// Bring every compute group in line with what the agent asked for. Runs
// after each command and whenever the app creates or frees driver objects.
// only_gpu < 0 means all GPUs.
static void reconcile(int only_gpu, struct result *ts, struct result *pause) {
  for (int i = 0; i < g_trk.ngroup; i++) {
    struct trk_group *g = &g_trk.groups[i];
    if (!is_compute(g)) continue;
    if (g->gpu == -1) resolve_gpu(g);
    if (g->gpu < 0 || (only_gpu >= 0 && g->gpu != only_gpu)) continue;
    struct gpu *want = &gpus[g->gpu];
    if (want->want_ts) apply_timeslice(g, want->want_ts, ts);
    apply_pause(g, want->want_pause, pause);
  }
}

// Tell the agent how many compute groups the app has on each GPU, whenever
// that number changes.
static void report_groups(void) {
  int count[MAX_GPUS] = {0};
  for (int i = 0; i < g_trk.ngroup; i++)
    if (is_compute(&g_trk.groups[i]) && g_trk.groups[i].gpu >= 0) count[g_trk.groups[i].gpu]++;
  for (int i = 0; i < ngpu; i++) {
    if (count[i] == gpus[i].reported) continue;
    if (count[i] == 0 && gpus[i].reported <= 0) continue;  // never had any
    send_msg("groups gpu=%s n=%d", gpus[i].uuid, count[i]);
    gpus[i].reported = count[i];
  }
}

static void restore_timeslice(struct trk_group *g) {
  if (g->applied_ts && g->orig_ts) {
    uint32_t st = rm_set_timeslice(g, g->orig_ts);
    if (st != RM_OK) logmsg("restore timeslice failed group=0x%x status=0x%x", g->handle, st);
  }
  g->applied_ts = 0;
  g->ts_failed = 0;
}

static int anything_applied(void) {
  for (int i = 0; i < ngpu; i++)
    if (gpus[i].want_ts || gpus[i].want_pause) return 1;
  return 0;
}

// Fail open: undo everything the agent asked for. The app goes back to the
// GPU's normal equal turns.
static void release_all(const char *why) {
  if (!anything_applied()) return;
  double t0 = now_ms();
  struct result r = {0};
  for (int i = 0; i < ngpu; i++) gpus[i].want_ts = 0, gpus[i].want_pause = 0;
  for (int i = 0; i < g_trk.ngroup; i++) {
    struct trk_group *g = &g_trk.groups[i];
    if (!is_compute(g) || g->gpu < 0) continue;
    apply_pause(g, 0, &r);
    restore_timeslice(g);
  }
  logmsg("released (%s): resume failures=%d took_ms=%.1f", why, r.fail, now_ms() - t0);
}

static const char *fail_code(uint32_t st) { return st == RM_ERR_READBACK ? "readback" : "driver"; }

static void reply(const char *id, const struct result *r, double t0) {
  if (r->fail)
    send_msg("err id=%s code=%s status=0x%x groups=%d", id, fail_code(r->status), r->status,
             r->ok);
  else
    send_msg("ok id=%s groups=%d us=%.0f", id, r->ok, (now_ms() - t0) * 1e3);
}

static void dump(void) {
  for (int i = 0; i < g_trk.ngroup; i++) {
    struct trk_group *g = &g_trk.groups[i];
    logmsg("dump group client=0x%x device=0x%x group=0x%x engine=%u chans=%d gpu=%d "
           "orig_ts=%llu applied_ts=%llu paused=%d",
           g->client, g->device, g->handle, g->engine, g->nchan, g->gpu,
           (unsigned long long)g->orig_ts, (unsigned long long)g->applied_ts, g->paused);
  }
  for (int k = 0; k < g_trk.nsubdev; k++)
    logmsg("dump subdev client=0x%x device=0x%x subdev=0x%x fd=%d", g_trk.subdevs[k].client,
           g_trk.subdevs[k].device, g_trk.subdevs[k].handle, g_trk.subdevs[k].fd);
  for (int i = 0; i < ngpu; i++)
    logmsg("dump gpu=%s want_ts=%llu want_pause=%d", gpus[i].uuid,
           (unsigned long long)gpus[i].want_ts, gpus[i].want_pause);
}

// One command from the agent. Called with g_mu held.
static void handle(const struct proto_msg *m) {
  double t0 = now_ms();
  const char *id = proto_get(m, "id");
  if (!id) return;  // not a command we can answer
  struct result ts = {0}, pause = {0};

  if (!strcmp(m->verb, "hb")) {
    send_msg("ok id=%s", id);
    return;
  }
  if (!strcmp(m->verb, "dump")) {
    dump();
    int n = 0;
    for (int i = 0; i < g_trk.ngroup; i++) n += is_compute(&g_trk.groups[i]);
    send_msg("ok id=%s groups=%d gpus=%d dropped=%u", id, n, ngpu, g_trk.dropped);
    return;
  }

  int is_ts = !strcmp(m->verb, "ts");
  int is_pause = !strcmp(m->verb, "pause");
  int is_resume = !strcmp(m->verb, "resume");
  if (!is_ts && !is_pause && !is_resume) {
    send_msg("err id=%s code=unknown", id);
    return;
  }

  const char *uuid = proto_get(m, "gpu");
  uint64_t us = 0;
  if (!uuid || strlen(uuid) >= sizeof(gpus[0].uuid) ||
      (is_ts && (proto_get_u64(m, "us", &us) != 0 ||
                 (us != 0 && (us < MIN_TS_US || us > MAX_TS_US))))) {
    send_msg("err id=%s code=bad-request", id);
    return;
  }
  int gi = gpu_index(uuid, 1);
  if (gi < 0) {
    send_msg("err id=%s code=too-many-gpus", id);
    return;
  }

  if (is_ts) {
    gpus[gi].want_ts = us;
    for (int i = 0; i < g_trk.ngroup; i++) {
      struct trk_group *g = &g_trk.groups[i];
      if (!is_compute(g) || g->gpu != gi) continue;
      g->ts_failed = 0;  // a new command is a new try
      if (us == 0) {     // us=0: give the app its own timeslice back
        restore_timeslice(g);
        ts.ok++;
      }
    }
    reconcile(gi, &ts, &pause);
    reply(id, &ts, t0);
  } else {
    gpus[gi].want_pause = is_pause;
    reconcile(gi, &ts, &pause);
    reply(id, &pause, t0);
  }
}

static void drop(const char *why) {
  logmsg("agent connection lost (%s)", why);
  release_all(why);
  if (sock >= 0) close(sock);
  sock = -1;
  broken = 0;
  for (int i = 0; i < ngpu; i++) gpus[i].reported = -1;
}

static void add_tag(char *hello, size_t size, const char *key, const char *env) {
  const char *v = getenv(env);
  if (!v || !*v) return;
  char val[96];
  snprintf(val, sizeof(val), "%s", v);
  proto_sanitize(val, sizeof(val));
  size_t o = strlen(hello);
  snprintf(hello + o, size - o, " %s=%s", key, val);
}

// Connect and register. Returns 0 when the agent has welcomed us, else the
// number of milliseconds to wait before trying again.
static int try_connect(int backoff) {
  const char *path = getenv("DYNAGPU_AGENT_SOCK");
  if (!path || !*path) path = DEFAULT_AGENT_SOCK;
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  if (strlen(path) >= sizeof(addr.sun_path)) return RETRY_REFUSED_MS;
  strcpy(addr.sun_path, path);

  int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (s < 0) return backoff;
  if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
    close(s);
    return backoff;
  }

  char hello[PROTO_MAX_MSG];
  snprintf(hello, sizeof(hello), "hello v=%d pid=%d shim=%s", PROTO_VERSION, (int)getpid(),
           DYNAGPU_SHIM_VERSION);
  add_tag(hello, sizeof(hello), "pod", "DYNAGPU_POD_UID");
  add_tag(hello, sizeof(hello), "container", "DYNAGPU_CONTAINER");
  add_tag(hello, sizeof(hello), "claim", "DYNAGPU_CLAIM");
  size_t len = strlen(hello);
  if (send(s, hello, len, MSG_DONTWAIT | MSG_NOSIGNAL) != (ssize_t)len) {
    close(s);
    return backoff;
  }

  struct pollfd pfd = {.fd = s, .events = POLLIN};
  char buf[PROTO_MAX_MSG];
  struct proto_msg m;
  ssize_t n = -1;
  if (poll(&pfd, 1, HELLO_TIMEOUT_MS) == 1) n = recv(s, buf, sizeof(buf), MSG_DONTWAIT);
  if (n <= 0 || proto_parse(&m, buf, (size_t)n) != 0) {
    close(s);
    return backoff;
  }
  uint64_t v = 0;
  if (strcmp(m.verb, "welcome") != 0 || proto_get_u64(&m, "v", &v) != 0 || v != PROTO_VERSION) {
    const char *reason = proto_get(&m, "reason");
    logmsg("agent refused us: %s %s", m.verb, reason ? reason : "");
    close(s);
    return RETRY_REFUSED_MS;
  }
  uint64_t l = DEFAULT_LEASE_MS;
  if (proto_get_u64(&m, "lease_ms", &l) != 0 || l < MIN_LEASE_MS || l > MAX_LEASE_MS)
    l = DEFAULT_LEASE_MS;

  sock = s;
  lease_ms = (long)l;
  last_rx_ms = now_ms();
  lease_expired = 0;
  logmsg("registered with agent at %s, lease %ld ms", path, lease_ms);
  return 0;
}

static void drain(void) {
  uint64_t x;
  while (read(evfd, &x, sizeof(x)) > 0) {
  }
}

static void *link_thread(void *arg) {
  (void)arg;
  // The app's signal handlers must never run on this thread.
  sigset_t all;
  sigfillset(&all);
  pthread_sigmask(SIG_BLOCK, &all, 0);
  pthread_setname_np(pthread_self(), "dynagpu");

  int backoff = RETRY_MIN_MS;
  for (;;) {
    if (sock < 0) {
      // Not under g_mu: waiting for the agent must never hold up the app's
      // own driver calls.
      int wait_ms = try_connect(backoff);
      if (wait_ms == 0) {
        pthread_mutex_lock(&g_mu);
        struct result ts = {0}, pause = {0};
        reconcile(-1, &ts, &pause);  // looks up the GPUs of the groups seen so far
        report_groups();
        if (broken) drop("send failed");
        pthread_mutex_unlock(&g_mu);
      }
      if (wait_ms != 0) {
        // A plain sleep: with no agent there is nothing to do when the
        // app's objects change, so those wake-ups must not cut the wait short.
        struct timespec ts = {.tv_sec = wait_ms / 1000, .tv_nsec = (wait_ms % 1000) * 1000000L};
        while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
        }
        drain();
        backoff = backoff * 2 > RETRY_MAX_MS ? RETRY_MAX_MS : backoff * 2;
        continue;
      }
      backoff = RETRY_MIN_MS;
      continue;
    }

    // Sleep until the agent speaks, the app's objects change, or the lease
    // runs out.
    int timeout = -1;
    pthread_mutex_lock(&g_mu);
    if (anything_applied() && !lease_expired) {
      double left = (double)lease_ms - (now_ms() - last_rx_ms);
      timeout = left > 0 ? (int)left + 1 : 0;
    }
    pthread_mutex_unlock(&g_mu);

    struct pollfd pfd[2] = {{.fd = sock, .events = POLLIN}, {.fd = evfd, .events = POLLIN}};
    poll(pfd, 2, timeout);

    pthread_mutex_lock(&g_mu);
    if (pfd[0].revents) {
      char buf[PROTO_MAX_MSG];
      ssize_t n = recv(sock, buf, sizeof(buf), MSG_DONTWAIT);
      if (n > 0) {
        last_rx_ms = now_ms();  // every message from the agent renews the lease
        lease_expired = 0;
        struct proto_msg m;
        if (proto_parse(&m, buf, (size_t)n) == 0) handle(&m);
      } else if (n == 0 || (errno != EAGAIN && errno != EINTR)) {
        drop("closed");
      }
    }
    unsigned urgent = __atomic_exchange_n(&urgent_pending, 0, __ATOMIC_SEQ_CST);
    if (sock >= 0 && urgent) send_urgent(urgent);
    if (sock >= 0 && pfd[1].revents) {
      drain();
      struct result ts = {0}, pause = {0};
      reconcile(-1, &ts, &pause);
      report_groups();
    }
    if (sock >= 0 && anything_applied() && !lease_expired &&
        now_ms() - last_rx_ms >= (double)lease_ms) {
      release_all("lease expired");
      lease_expired = 1;
      send_msg("released reason=lease");
    }
    if (sock >= 0 && broken) drop("send failed");
    pthread_mutex_unlock(&g_mu);
  }
  return 0;
}

void link_start(void) {
  if (__atomic_exchange_n(&started, 1, __ATOMIC_SEQ_CST)) return;
  evfd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (evfd < 0) return;  // no link: the app simply runs with normal turns
  pthread_t th;
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
  if (pthread_create(&th, &attr, link_thread, 0) != 0) logmsg("could not start the link thread");
  pthread_attr_destroy(&attr);
}

int link_urgent(unsigned ms) {
  if (ms == 0) ms = 1;
  if (ms > 1000) ms = 1000;
  if (__atomic_load_n(&sock, __ATOMIC_RELAXED) < 0) return -1;
  // The link thread holds g_mu only while it handles a message. If it does
  // right now, leave the sending to it and do not wait.
  if (pthread_mutex_trylock(&g_mu) != 0) {
    __atomic_store_n(&urgent_pending, ms, __ATOMIC_SEQ_CST);
    link_wake();
    return 0;
  }
  int rc = sock >= 0 ? 0 : -1;
  if (rc == 0 && !(ms <= urgent_sent_for && now_ms() - urgent_sent_ms < urgent_sent_for / 2.0)) send_urgent(ms);
  pthread_mutex_unlock(&g_mu);
  return rc;
}

void link_wake(void) {
  if (evfd < 0) return;
  uint64_t one = 1;
  if (write(evfd, &one, sizeof(one)) < 0) {
  }
}

void link_reset_after_fork(void) {
  // Only the forking thread exists in the child. The parent keeps its own
  // socket and driver objects; the child starts from nothing.
  pthread_mutex_init(&g_mu, 0);
  trk_init(&g_trk);
  ngpu = 0;
  if (sock >= 0) close(sock);
  if (evfd >= 0) close(evfd);
  sock = evfd = -1;
  broken = 0;
  __atomic_store_n(&started, 0, __ATOMIC_SEQ_CST);
}
