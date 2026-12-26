package version

import "testing"

func TestString(t *testing.T) {
	old := Version
	defer func() { Version = old }()

	Version = "v0.1.0"
	if got, want := String("dynagpu-agent"), "dynagpu-agent v0.1.0"; got != want {
		t.Fatalf("String() = %q, want %q", got, want)
	}
}
