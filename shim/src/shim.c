// DynaGPU shim: loaded into each GPU app with LD_PRELOAD.
//
// It watches the app's one-time driver calls on /dev/nvidiactl to learn the
// app's GPU queues (channel groups), registers them with the node agent, and
// applies the turn lengths and pauses the agent asks for.
//
// It never touches kernel launches, so there is no cost per launch. And it
// fails open: whatever goes wrong in here, the app runs as if the shim were
// not loaded.
//
// Environment (set by the NRI plugin):
//   DYNAGPU_AGENT_SOCK   the agent's socket (default /run/dynagpu/agent.sock)
//   DYNAGPU_POD_UID, DYNAGPU_CONTAINER, DYNAGPU_CLAIM   tags sent to the agent
//   DYNAGPU_LOG          log file, "%p" becomes the pid (default: no log)
//   DYNAGPU_DISABLE=1    load but do nothing
//
// Built against NVIDIA's open-gpu-kernel-modules headers (MIT).

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "nvtypes.h"
#include "nvos.h"
#include "nvstatus.h"
#include "nv_escape.h"
#include "alloc/alloc_channel.h"
#include "class/cl2080.h"
#include "class/cla06c.h"
#include "ctrl/ctrla06c.h"

#include "link.h"
#include "log.h"
#include "rm.h"
#include "track.h"

#define NV_IOCTL_MAGIC 'F'

static rm_ioctl_fn real_ioctl;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static int disabled;

static int syscall_ioctl(int fd, unsigned long request, ...) {
  va_list ap;
  va_start(ap, request);
  void *arg = va_arg(ap, void *);
  va_end(ap);
  return (int)syscall(SYS_ioctl, fd, request, arg);
}

static void after_fork_child(void) {
  link_reset_after_fork();
  log_reopen();
}

static void init(void) {
  real_ioctl = (rm_ioctl_fn)dlsym(RTLD_NEXT, "ioctl");
  if (!real_ioctl) real_ioctl = syscall_ioctl;
  rm_init(real_ioctl);
  const char *off = getenv("DYNAGPU_DISABLE");
  disabled = off && *off && strcmp(off, "0") != 0;
  log_init();
  pthread_atfork(0, 0, after_fork_child);
  logmsg("shim loaded%s", disabled ? " (disabled)" : "");
}

static void on_alloc(int fd, unsigned size, void *arg) {
  if (size != sizeof(NVOS21_PARAMETERS) && size != sizeof(NVOS64_PARAMETERS)) return;
  // NVOS21 and NVOS64 share their leading fields.
  NVOS21_PARAMETERS *p = (NVOS21_PARAMETERS *)arg;
  NvU32 status =
      size == sizeof(NVOS64_PARAMETERS) ? ((NVOS64_PARAMETERS *)arg)->status : p->status;
  if (status != NV_OK) return;

  if (p->hClass == NV20_SUBDEVICE_0) {
    pthread_mutex_lock(&g_mu);
    trk_add_subdev(&g_trk, fd, p->hRoot, p->hObjectParent, p->hObjectNew);
    pthread_mutex_unlock(&g_mu);
  } else if (p->hClass == KEPLER_CHANNEL_GROUP_A) {
    NvU32 engine = 0xffffffff;
    if (p->pAllocParms)
      engine = ((NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS *)(uintptr_t)p->pAllocParms)->engineType;
    pthread_mutex_lock(&g_mu);
    int ok = trk_add_group(&g_trk, fd, p->hRoot, p->hObjectParent, p->hObjectNew, engine);
    pthread_mutex_unlock(&g_mu);
    logmsg("group alloc client=0x%x device=0x%x group=0x%x engine=%u%s", p->hRoot,
           p->hObjectParent, p->hObjectNew, engine, ok ? "" : " (not tracked: table full)");
    if (ok && engine == TRK_ENGINE_COMPUTE) {
      link_start();  // only processes that really use a GPU talk to the agent
      link_wake();
    }
  } else if ((p->hClass & 0xff) == 0x6f) {
    // A GPFIFO channel (classes xx6f). It matters if it is in a group we know.
    pthread_mutex_lock(&g_mu);
    int ok = trk_add_channel(&g_trk, p->hRoot, p->hObjectParent, p->hObjectNew);
    pthread_mutex_unlock(&g_mu);
    if (ok) link_wake();
  }
}

// Called with g_mu held, straight after the driver freed the object.
static void on_free(unsigned size, void *arg) {
  if (size != sizeof(NVOS00_PARAMETERS)) return;
  NVOS00_PARAMETERS *p = (NVOS00_PARAMETERS *)arg;
  if (p->status != NV_OK) return;
  // Apps create and free contexts (cudaDeviceReset, HAMi-core at start-up).
  // Forget freed objects, or a later pause would name channels that are gone
  // and the driver would refuse the whole call.
  if (trk_free(&g_trk, p->hRoot, p->hObjectOld)) link_wake();
}

static void on_control(unsigned size, void *arg) {
  if (size != sizeof(NVOS54_PARAMETERS)) return;
  NVOS54_PARAMETERS *c = (NVOS54_PARAMETERS *)arg;
  if (c->cmd != NVA06C_CTRL_CMD_SET_TIMESLICE || c->status != NV_OK || !c->params) return;
  // CUDA sets its own timeslice (2048 µs) right after creating a group, which
  // would silently undo ours. Remember its value and have ours put back.
  NvU64 us = ((NVA06C_CTRL_TIMESLICE_PARAMS *)(uintptr_t)c->params)->timesliceUs;
  pthread_mutex_lock(&g_mu);
  struct trk_group *g = trk_find_group(&g_trk, c->hClient, c->hObject);
  int ours = g && g->engine == TRK_ENGINE_COMPUTE;
  if (ours) {
    g->orig_ts = us;
    g->applied_ts = 0;
  }
  pthread_mutex_unlock(&g_mu);
  if (ours) link_wake();
}

// dynagpu_urgent is the one thing an app can say to DynaGPU: "I have work
// that should not wait, for about hold_ms milliseconds". If the app has a
// priority, the agent keeps lower apps off its GPUs for that long. Call it
// when a request arrives; calling it for every request of a burst is fine
// and cheap. It returns 0 when the agent was told, -1 when there is none.
// An app finds it with dlsym(RTLD_DEFAULT, "dynagpu_urgent"), so it needs
// no header and still runs where DynaGPU is not installed.
__attribute__((visibility("default"))) int dynagpu_urgent(unsigned hold_ms) { return link_urgent(hold_ms); }

__attribute__((visibility("default"))) int ioctl(int fd, unsigned long request, ...) {
  va_list ap;
  va_start(ap, request);
  void *arg = va_arg(ap, void *);
  va_end(ap);
  pthread_once(&once, init);

  // Everything that is not an NVIDIA driver call goes straight through.
  if (_IOC_TYPE(request) != NV_IOCTL_MAGIC || arg == NULL || disabled)
    return real_ioctl(fd, request, arg);

  if (_IOC_NR(request) == NV_ESC_RM_FREE) {
    // Free and forget as one step. Otherwise the link thread could pause or
    // set a timeslice on an object in the moment between the driver freeing
    // it and the shim forgetting it.
    pthread_mutex_lock(&g_mu);
    int ret = real_ioctl(fd, request, arg);
    int saved = errno;
    if (ret == 0) on_free(_IOC_SIZE(request), arg);
    pthread_mutex_unlock(&g_mu);
    errno = saved;
    return ret;
  }

  int ret = real_ioctl(fd, request, arg);
  if (ret != 0) return ret;

  int saved = errno;
  switch (_IOC_NR(request)) {
    case NV_ESC_RM_ALLOC:
      on_alloc(fd, _IOC_SIZE(request), arg);
      break;
    case NV_ESC_RM_CONTROL:
      on_control(_IOC_SIZE(request), arg);
      break;
  }
  errno = saved;
  return ret;
}
