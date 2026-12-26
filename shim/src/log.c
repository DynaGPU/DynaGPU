#define _GNU_SOURCE
#include "log.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static int log_fd = -1;

void log_init(void) {
  const char *p = getenv("DYNAGPU_LOG");
  if (!p || !*p) return;
  char path[512];
  size_t o = 0;
  for (; *p && o + 16 < sizeof(path); p++) {
    if (p[0] == '%' && p[1] == 'p') {
      o += (size_t)snprintf(path + o, sizeof(path) - o, "%d", (int)getpid());
      p++;
    } else {
      path[o++] = *p;
    }
  }
  path[o] = 0;
  log_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
}

void log_reopen(void) {
  if (log_fd >= 0) close(log_fd);
  log_fd = -1;
  log_init();
}

int log_on(void) { return log_fd >= 0; }

void logmsg(const char *fmt, ...) {
  if (log_fd < 0) return;
  char line[512];
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  int o = snprintf(line, sizeof(line), "[dynagpu %d %ld.%06ld] ", (int)getpid(), (long)ts.tv_sec,
                   ts.tv_nsec / 1000);
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(line + o, sizeof(line) - (size_t)o - 1, fmt, ap);
  va_end(ap);
  if (n < 0) return;
  o += n;
  if (o > (int)sizeof(line) - 2) o = (int)sizeof(line) - 2;
  line[o++] = '\n';
  // One write per line, so lines from several threads do not mix.
  if (write(log_fd, line, (size_t)o) < 0) {
  }
}
