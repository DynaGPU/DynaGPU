#include <string.h>

#include "check.h"
#include "proto.h"

static int parse(struct proto_msg *m, const char *s) { return proto_parse(m, s, strlen(s)); }

static void test_parse(void) {
  struct proto_msg m;
  CHECK(parse(&m, "ts id=7 gpu=GPU-b1028956-cfa2 us=7000") == 0);
  CHECK(!strcmp(m.verb, "ts") && m.n == 3);
  CHECK(!strcmp(proto_get(&m, "gpu"), "GPU-b1028956-cfa2"));
  CHECK(proto_get(&m, "nope") == 0);
  uint64_t v = 0;
  CHECK(proto_get_u64(&m, "us", &v) == 0 && v == 7000);
  CHECK(proto_get_u64(&m, "gpu", &v) == -1);
  CHECK(proto_get_u64(&m, "nope", &v) == -1);

  CHECK(parse(&m, "hb") == 0 && m.n == 0 && !strcmp(m.verb, "hb"));
  CHECK(parse(&m, "welcome  v=1   lease_ms=1000") == 0 && m.n == 2);  // extra spaces
}

static void test_reject(void) {
  struct proto_msg m;
  CHECK(parse(&m, "") == -1);
  CHECK(parse(&m, " ") == -1);
  CHECK(parse(&m, "ts id") == -1);            // a field without '='
  CHECK(parse(&m, "ts id=") == -1);           // empty value
  CHECK(parse(&m, "ts =5") == -1);            // empty key
  CHECK(parse(&m, "ts id=1 id=2") == -1);     // the same key twice
  CHECK(parse(&m, "ts id=1\n") == -1);        // control characters
  CHECK(parse(&m, "t\"s id=1") == -1);
  CHECK(proto_parse(&m, "hb\0x", 4) == -1);   // a NUL inside the packet

  char big[PROTO_MAX_MSG + 8];
  memset(big, 'a', sizeof(big));
  CHECK(proto_parse(&m, big, PROTO_MAX_MSG) == -1);
  CHECK(proto_parse(&m, big, PROTO_MAX_MSG - 1) == 0);

  char many[256] = "v";
  for (int i = 0; i < PROTO_MAX_FIELDS + 1; i++) {
    char f[16];
    snprintf(f, sizeof(f), " k%d=1", i);
    strcat(many, f);
  }
  CHECK(parse(&m, many) == -1);  // too many fields
}

static void test_numbers(void) {
  struct proto_msg m;
  uint64_t v = 0;
  CHECK(parse(&m, "x a=0 b=18446744073709551615 c=18446744073709551616 d=-1 e=1e3 f=+5") == 0);
  CHECK(proto_get_u64(&m, "a", &v) == 0 && v == 0);
  CHECK(proto_get_u64(&m, "b", &v) == 0 && v == UINT64_MAX);
  CHECK(proto_get_u64(&m, "c", &v) == -1);  // overflow
  CHECK(proto_get_u64(&m, "d", &v) == -1);
  CHECK(proto_get_u64(&m, "e", &v) == -1);
  CHECK(proto_get_u64(&m, "f", &v) == -1);
}

static void test_sanitize(void) {
  char a[32] = "my pod=1\n";
  proto_sanitize(a, sizeof(a));
  CHECK(!strcmp(a, "my_pod_1_") && proto_valid_token(a));
  char b[8] = "";
  proto_sanitize(b, sizeof(b));
  CHECK(!strcmp(b, "-"));
  CHECK(!proto_valid_token("") && !proto_valid_token(0) && !proto_valid_token("a b"));
  CHECK(proto_valid_token("GPU-1a2b:c/d.e_f+g@h"));
}

int main(void) {
  test_parse();
  test_reject();
  test_numbers();
  test_sanitize();
  CHECK_DONE("test_proto");
}
