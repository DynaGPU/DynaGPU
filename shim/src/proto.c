#include "proto.h"

#include <string.h>

static int token_char(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
         c == '.' || c == '_' || c == ':' || c == '/' || c == '-' || c == '+' || c == '@';
}

int proto_valid_token(const char *s) {
  if (!s || !*s) return 0;
  for (; *s; s++)
    if (!token_char(*s)) return 0;
  return 1;
}

void proto_sanitize(char *s, size_t size) {
  if (size < 2) return;
  if (!*s) {
    s[0] = '-';
    s[1] = 0;
    return;
  }
  for (; *s; s++)
    if (!token_char(*s)) *s = '_';
}

int proto_parse(struct proto_msg *m, const char *data, size_t len) {
  memset(m, 0, sizeof(*m));
  if (len == 0 || len >= sizeof(m->buf)) return -1;
  memcpy(m->buf, data, len);
  m->buf[len] = 0;
  if (strlen(m->buf) != len) return -1;  // a NUL inside the packet

  char *save = 0;
  char *tok = strtok_r(m->buf, " ", &save);
  if (!tok || !proto_valid_token(tok)) return -1;
  m->verb = tok;

  while ((tok = strtok_r(0, " ", &save))) {
    char *eq = strchr(tok, '=');
    if (!eq || m->n >= PROTO_MAX_FIELDS) return -1;
    *eq = 0;
    if (!proto_valid_token(tok) || !proto_valid_token(eq + 1)) return -1;
    if (proto_get(m, tok)) return -1;  // the same key twice
    m->key[m->n] = tok;
    m->val[m->n] = eq + 1;
    m->n++;
  }
  return 0;
}

const char *proto_get(const struct proto_msg *m, const char *key) {
  for (int i = 0; i < m->n; i++)
    if (!strcmp(m->key[i], key)) return m->val[i];
  return 0;
}

int proto_get_u64(const struct proto_msg *m, const char *key, uint64_t *out) {
  const char *v = proto_get(m, key);
  if (!v || !*v) return -1;
  uint64_t x = 0;
  for (; *v; v++) {
    if (*v < '0' || *v > '9') return -1;
    uint64_t d = (uint64_t)(*v - '0');
    if (x > (UINT64_MAX - d) / 10) return -1;  // would overflow
    x = x * 10 + d;
  }
  *out = x;
  return 0;
}
