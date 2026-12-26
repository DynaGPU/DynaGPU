// A tiny test helper: CHECK(condition) records a failure and carries on.
#ifndef DYNAGPU_CHECK_H
#define DYNAGPU_CHECK_H

#include <stdio.h>

static int check_failures;

#define CHECK(cond)                                                \
  do {                                                             \
    if (!(cond)) {                                                 \
      fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond); \
      check_failures++;                                            \
    }                                                              \
  } while (0)

#define CHECK_DONE(name)                                           \
  do {                                                             \
    if (check_failures) {                                          \
      fprintf(stderr, "%s: %d failure(s)\n", name, check_failures); \
      return 1;                                                    \
    }                                                              \
    printf("%s: ok\n", name);                                      \
    return 0;                                                      \
  } while (0)

#endif
