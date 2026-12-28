// Logging. Off unless DYNAGPU_LOG names a file ("%p" becomes the pid):
// a shim must not write into an app's own output.
#ifndef DYNAGPU_LOG_H
#define DYNAGPU_LOG_H

void log_init(void);
void log_reopen(void);  // after fork: the child gets its own file
int log_on(void);
void logmsg(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

#endif
