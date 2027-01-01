// Package shimproto is the text protocol between the node agent and the shim
// inside each GPU app. See docs/design/shim-protocol.md.
//
// One message is one packet on a Unix SOCK_SEQPACKET socket:
//
//	verb key=value key=value ...
package shimproto

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// Version is the protocol version this package speaks.
const Version = 1

// MaxMessage is the largest message either side accepts, in bytes.
const MaxMessage = 511

// MaxFields is the largest number of key=value fields in one message.
const MaxFields = 12

// Verbs sent by the shim.
const (
	VerbHello    = "hello"
	VerbGroups   = "groups"
	VerbReleased = "released"
	// VerbUrgent: the app has work that should not wait, for about "ms"
	// milliseconds. Sent when the app calls dynagpu_urgent.
	VerbUrgent = "urgent"
	VerbOK     = "ok"
	VerbErr    = "err"
)

// Verbs sent by the agent.
const (
	VerbWelcome   = "welcome"
	VerbBye       = "bye"
	VerbTimeslice = "ts"
	VerbPause     = "pause"
	VerbResume    = "resume"
	VerbHeartbeat = "hb"
	VerbDump      = "dump"
)

// ErrMalformed is returned by Parse for anything that is not a message.
var ErrMalformed = errors.New("shimproto: malformed message")

// Field is one key=value pair.
type Field struct {
	Key, Value string
}

// Message is one protocol message. Fields keep the order they were sent in.
type Message struct {
	Verb   string
	Fields []Field
}

// New builds a message from a verb and alternating keys and values.
// It panics on an odd number of arguments: that is a programming error.
func New(verb string, kv ...string) Message {
	if len(kv)%2 != 0 {
		panic("shimproto.New: odd number of key/value arguments")
	}
	m := Message{Verb: verb}
	for i := 0; i < len(kv); i += 2 {
		m.Fields = append(m.Fields, Field{kv[i], kv[i+1]})
	}
	return m
}

// Get returns the value of a field and whether the message has it.
func (m Message) Get(key string) (string, bool) {
	for _, f := range m.Fields {
		if f.Key == key {
			return f.Value, true
		}
	}
	return "", false
}

// Uint returns a field as an unsigned decimal number.
func (m Message) Uint(key string) (uint64, error) {
	v, ok := m.Get(key)
	if !ok {
		return 0, fmt.Errorf("shimproto: %s: no field %q", m.Verb, key)
	}
	for _, c := range v {
		if c < '0' || c > '9' { // no sign, no exponent: the same rule as the shim
			return 0, fmt.Errorf("shimproto: %s: field %s=%q is not a number", m.Verb, key, v)
		}
	}
	n, err := strconv.ParseUint(v, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("shimproto: %s: field %s=%q is not a number", m.Verb, key, v)
	}
	return n, nil
}

// Encode returns the message as it goes on the wire, or an error if it is
// not valid to send.
func (m Message) Encode() ([]byte, error) {
	if !ValidToken(m.Verb) {
		return nil, fmt.Errorf("shimproto: bad verb %q", m.Verb)
	}
	if len(m.Fields) > MaxFields {
		return nil, fmt.Errorf("shimproto: %s: more than %d fields", m.Verb, MaxFields)
	}
	var b strings.Builder
	b.WriteString(m.Verb)
	seen := make(map[string]bool, len(m.Fields))
	for _, f := range m.Fields {
		if !ValidToken(f.Key) || !ValidToken(f.Value) {
			return nil, fmt.Errorf("shimproto: %s: bad field %q=%q", m.Verb, f.Key, f.Value)
		}
		if seen[f.Key] {
			return nil, fmt.Errorf("shimproto: %s: field %q twice", m.Verb, f.Key)
		}
		seen[f.Key] = true
		b.WriteByte(' ')
		b.WriteString(f.Key)
		b.WriteByte('=')
		b.WriteString(f.Value)
	}
	if b.Len() > MaxMessage {
		return nil, fmt.Errorf("shimproto: %s: message longer than %d bytes", m.Verb, MaxMessage)
	}
	return []byte(b.String()), nil
}

// String returns the wire form, for logs. An invalid message is shown as is.
func (m Message) String() string {
	parts := []string{m.Verb}
	for _, f := range m.Fields {
		parts = append(parts, f.Key+"="+f.Value)
	}
	return strings.Join(parts, " ")
}

// Parse reads one packet.
func Parse(b []byte) (Message, error) {
	if len(b) == 0 || len(b) > MaxMessage {
		return Message{}, ErrMalformed
	}
	// Only spaces separate fields: no tabs, newlines or other bytes, the same
	// rule as the shim.
	for _, c := range b {
		if c != ' ' && c != '=' && !tokenChar(c) {
			return Message{}, ErrMalformed
		}
	}
	parts := strings.Fields(string(b))
	if len(parts) == 0 || !ValidToken(parts[0]) || len(parts)-1 > MaxFields {
		return Message{}, ErrMalformed
	}
	m := Message{Verb: parts[0]}
	for _, p := range parts[1:] {
		k, v, ok := strings.Cut(p, "=")
		if !ok || !ValidToken(k) || !ValidToken(v) {
			return Message{}, ErrMalformed
		}
		if _, dup := m.Get(k); dup {
			return Message{}, ErrMalformed
		}
		m.Fields = append(m.Fields, Field{k, v})
	}
	return m, nil
}

func tokenChar(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
		c == '.' || c == '_' || c == ':' || c == '/' || c == '-' || c == '+' || c == '@'
}

// ValidToken reports whether s can be a verb, key or value: not empty, and
// only letters, digits and . _ : / - + @
func ValidToken(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if !tokenChar(s[i]) {
			return false
		}
	}
	return true
}

// Sanitize makes s safe to send as a value: other characters become '_',
// and an empty string becomes "-".
func Sanitize(s string) string {
	if s == "" {
		return "-"
	}
	b := []byte(s)
	for i, c := range b {
		if !tokenChar(c) {
			b[i] = '_'
		}
	}
	return string(b)
}
