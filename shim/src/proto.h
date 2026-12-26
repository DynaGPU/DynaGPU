// The text protocol between the shim and the node agent.
// See docs/design/shim-protocol.md. Pure parsing: no I/O.
#ifndef DYNAGPU_PROTO_H
#define DYNAGPU_PROTO_H

#include <stddef.h>
#include <stdint.h>

#define PROTO_VERSION 1
#define PROTO_MAX_MSG 512
#define PROTO_MAX_FIELDS 12

// One message: "verb key=value key=value ...".
struct proto_msg {
  char buf[PROTO_MAX_MSG];
  const char *verb;
  int n;
  const char *key[PROTO_MAX_FIELDS];
  const char *val[PROTO_MAX_FIELDS];
};

// Parse one packet. Returns 0, or -1 if it is not a well-formed message.
int proto_parse(struct proto_msg *m, const char *data, size_t len);

// The value of a field, or NULL if the message does not have it.
const char *proto_get(const struct proto_msg *m, const char *key);

// A field as an unsigned decimal number. Returns 0, or -1 if the field is
// missing or is not a plain number.
int proto_get_u64(const struct proto_msg *m, const char *key, uint64_t *out);

// Whether s can be sent as a verb, key or value: not empty, and only
// letters, digits and . _ : / - + @
int proto_valid_token(const char *s);

// Make s safe to send as a value: other characters become '_', and an empty
// string becomes "-".
void proto_sanitize(char *s, size_t size);

#endif
