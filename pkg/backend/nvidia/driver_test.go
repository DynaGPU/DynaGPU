package nvidia

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"testing"

	"github.com/DynaGPU/DynaGPU/pkg/core"
)

func TestCheckDriver(t *testing.T) {
	tests := []struct {
		version string
		want    DriverSupport
		bad     bool
	}{
		{"610.57.04", DriverVerified, false},
		{"535.309.01", DriverVerified, false},
		{"570.211.01", DriverVerified, false},
		{"580.196.07\n", DriverVerified, false},
		{"610.99.99", DriverVerified, false}, // a later release of a verified branch
		{"550.163.01", DriverCompatible, false},
		{"565.77", DriverCompatible, false}, // some branches have two-part versions
		{"620.70.06", DriverCompatible, false},
		{"525.147.05", DriverUnsupported, false}, // the allocation call is laid out differently
		{"470.256.02", DriverUnsupported, false},
		{"625.10.01", DriverUnsupported, false}, // newer than anything checked
		{"", DriverUnsupported, true},
		{"610", DriverUnsupported, true},
		{"six.ten", DriverUnsupported, true},
		{"610.57.04-beta", DriverUnsupported, true},
		{"610..04", DriverUnsupported, true},
		{"1.2.3.4", DriverUnsupported, true},
	}
	for _, tc := range tests {
		got, err := CheckDriver(tc.version)
		if got != tc.want || (err != nil) != tc.bad {
			t.Errorf("CheckDriver(%q) = %s, %v; want %s, error=%v", tc.version, got, err, tc.want, tc.bad)
		}
	}
	if DriverVerified.String() != "verified" || DriverCompatible.String() != "compatible" ||
		DriverUnsupported.String() != "unsupported" {
		t.Error("DriverSupport.String is wrong")
	}
}

func probe(t *testing.T, version string, allow bool) (core.Capabilities, error) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "version")
	if version != "(no file)" {
		if err := os.WriteFile(path, []byte(version+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	b, err := New(Config{DriverVersionPath: path, AllowUntestedDriver: allow,
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil))})
	if err != nil {
		t.Fatal(err)
	}
	return b.Probe(context.Background())
}

func TestProbe(t *testing.T) {
	for _, v := range []string{"610.57.04", "550.163.01"} {
		caps, err := probe(t, v, false)
		if err != nil {
			t.Fatalf("driver %s: %v", v, err)
		}
		if caps.Level() != core.LevelFull {
			t.Errorf("driver %s: level %s, want full", v, caps.Level())
		}
		if caps.PerQueueUsage {
			t.Errorf("driver %s: claims per-queue usage, which is not built", v)
		}
	}
	// Outside the checked range, a missing driver, or a version that cannot
	// be read: enforce nothing.
	for _, v := range []string{"525.147.05", "625.10.01", "garbage", "(no file)"} {
		if caps, err := probe(t, v, false); !errors.Is(err, core.ErrUnsupported) {
			t.Errorf("driver %s: caps %+v, err %v; want ErrUnsupported", v, caps, err)
		}
	}
	// The operator can override the range, but not a version nobody can read.
	if _, err := probe(t, "625.10.01", true); err != nil {
		t.Errorf("AllowUntestedDriver: %v", err)
	}
	if _, err := probe(t, "garbage", true); !errors.Is(err, core.ErrUnsupported) {
		t.Errorf("AllowUntestedDriver with an unreadable version: %v", err)
	}
}

func TestNewRejectsBadTimings(t *testing.T) {
	for name, cfg := range map[string]Config{
		"lease too short":       {Lease: 50e6},
		"lease too long":        {Lease: 120e9},
		"heartbeat above lease": {Lease: 1e9, Heartbeat: 2e9},
		"heartbeat over half":   {Lease: 1e9, Heartbeat: 600e6},
		"negative heartbeat":    {Lease: 1e9, Heartbeat: -1},
	} {
		if _, err := New(cfg); err == nil {
			t.Errorf("%s: New accepted %+v", name, cfg)
		}
	}
	if _, err := New(Config{}); err != nil {
		t.Errorf("defaults: %v", err)
	}
}
