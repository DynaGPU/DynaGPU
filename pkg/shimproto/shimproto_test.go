package shimproto

import (
	"errors"
	"strings"
	"testing"
)

func TestParse(t *testing.T) {
	m, err := Parse([]byte("ts id=7 gpu=GPU-b1028956-cfa2 us=7000"))
	if err != nil {
		t.Fatal(err)
	}
	if m.Verb != VerbTimeslice || len(m.Fields) != 3 {
		t.Fatalf("got %+v", m)
	}
	if v, ok := m.Get("gpu"); !ok || v != "GPU-b1028956-cfa2" {
		t.Errorf("gpu = %q, %v", v, ok)
	}
	if _, ok := m.Get("nope"); ok {
		t.Error("Get(nope) found a field")
	}
	if n, err := m.Uint("us"); err != nil || n != 7000 {
		t.Errorf("Uint(us) = %d, %v", n, err)
	}
	if _, err := m.Uint("gpu"); err == nil {
		t.Error("Uint(gpu) should fail")
	}
	if _, err := m.Uint("nope"); err == nil {
		t.Error("Uint(nope) should fail")
	}

	if m, err := Parse([]byte("hb")); err != nil || m.Verb != "hb" || len(m.Fields) != 0 {
		t.Errorf("Parse(hb) = %+v, %v", m, err)
	}
	if m, err := Parse([]byte("welcome  v=1   lease_ms=1000")); err != nil || len(m.Fields) != 2 {
		t.Errorf("extra spaces: %+v, %v", m, err)
	}
}

// The same inputs the C parser rejects in shim/test/test_proto.c.
func TestParseRejects(t *testing.T) {
	bad := map[string]string{
		"empty":            "",
		"only a space":     " ",
		"field without =":  "ts id",
		"empty value":      "ts id=",
		"empty key":        "ts =5",
		"key twice":        "ts id=1 id=2",
		"newline":          "ts id=1\n",
		"tab":              "ts\tid=1",
		"quote in verb":    "t\"s id=1",
		"NUL inside":       "hb\x00x",
		"too long":         strings.Repeat("a", MaxMessage+1),
		"too many fields":  "v" + manyFields(MaxFields+1),
		"non-ASCII":        "ts id=é",
		"two = in a field": "ts id=1=2",
	}
	for name, in := range bad {
		if m, err := Parse([]byte(in)); !errors.Is(err, ErrMalformed) {
			t.Errorf("%s: Parse(%q) = %+v, %v; want ErrMalformed", name, in, m, err)
		}
	}
	if _, err := Parse([]byte(strings.Repeat("a", MaxMessage))); err != nil {
		t.Errorf("a message of MaxMessage bytes must parse: %v", err)
	}
}

func manyFields(n int) string {
	var b strings.Builder
	for i := 0; i < n; i++ {
		b.WriteString(" k")
		b.WriteByte(byte('a' + i))
		b.WriteString("=1")
	}
	return b.String()
}

func TestUint(t *testing.T) {
	m := New("x", "a", "0", "b", "18446744073709551615", "c", "18446744073709551616",
		"d", "-1", "e", "1e3", "f", "+5")
	if n, err := m.Uint("a"); err != nil || n != 0 {
		t.Errorf("a = %d, %v", n, err)
	}
	if n, err := m.Uint("b"); err != nil || n != 1<<64-1 {
		t.Errorf("b = %d, %v", n, err)
	}
	for _, k := range []string{"c", "d", "e", "f"} {
		if n, err := m.Uint(k); err == nil {
			t.Errorf("Uint(%s) = %d, want an error", k, n)
		}
	}
}

func TestEncodeRoundTrip(t *testing.T) {
	in := New(VerbPause, "id", "3", "gpu", "GPU-1a2b:c/d.e_f+g@h")
	b, err := in.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != "pause id=3 gpu=GPU-1a2b:c/d.e_f+g@h" || in.String() != string(b) {
		t.Errorf("Encode() = %q", b)
	}
	out, err := Parse(b)
	if err != nil || out.String() != in.String() {
		t.Errorf("round trip: %+v, %v", out, err)
	}
}

func TestEncodeRejects(t *testing.T) {
	bad := []Message{
		New(""),
		New("has space"),
		New("ts", "id", ""),
		New("ts", "", "1"),
		New("ts", "id", "a b"),
		New("ts", "id", "1", "id", "2"),
		New("ts", "id", strings.Repeat("a", MaxMessage)),
		{Verb: "x", Fields: make([]Field, MaxFields+1)},
	}
	for _, m := range bad {
		if b, err := m.Encode(); err == nil {
			t.Errorf("Encode(%q) = %q, want an error", m.String(), b)
		}
	}
}

func TestNewPanicsOnOddArgs(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("New with an odd number of arguments did not panic")
		}
	}()
	New("ts", "id") //nolint:staticcheck // the odd argument count is what is being tested
}

func TestSanitize(t *testing.T) {
	if got := Sanitize("my pod=1\n"); got != "my_pod_1_" || !ValidToken(got) {
		t.Errorf("Sanitize = %q", got)
	}
	if got := Sanitize(""); got != "-" {
		t.Errorf("Sanitize(\"\") = %q", got)
	}
	if ValidToken("") || ValidToken("a b") || !ValidToken("GPU-1a2b:c/d.e_f+g@h") {
		t.Error("ValidToken is wrong")
	}
}
