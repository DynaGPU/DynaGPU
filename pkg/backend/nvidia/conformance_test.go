package nvidia

import (
	"io"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"syscall"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/internal/shimtest"
	"github.com/DynaGPU/DynaGPU/pkg/conformance"
)

// shimApp is the fake app with the real shim, on the fake driver.
type shimApp struct{ a *shimtest.App }

func (s shimApp) Stop(*testing.T) { s.a.Quit() }

func (s shimApp) State() (time.Duration, bool, bool) {
	d := s.a.Driver()
	n, _ := d.PausedChannels(0)
	return time.Duration(d.TS[shimtest.ComputeGroup(0)]) * time.Microsecond, n == 8, true
}

// commandApp is any program that uses a GPU, started from a shell command.
// What the GPU holds for it cannot be seen from here.
type commandApp struct{ cmd *exec.Cmd }

func (c commandApp) Stop(*testing.T) {
	_ = syscall.Kill(-c.cmd.Process.Pid, syscall.SIGTERM)
	done := make(chan struct{})
	go func() { _ = c.cmd.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		_ = syscall.Kill(-c.cmd.Process.Pid, syscall.SIGKILL)
		<-done
	}
}

func (commandApp) State() (time.Duration, bool, bool) { return 0, false, false }

// The NVIDIA backend against the promises of core.Backend.
//
// By default the apps are the fake app on the fake driver, with the real
// shim in between. On a machine with NVIDIA GPUs, set:
//
//	DYNAGPU_CONFORMANCE_APP   a shell command that keeps one GPU busy until
//	                          it is killed. It runs with CUDA_VISIBLE_DEVICES
//	                          set to the GPU's number and with the shim loaded.
//	DYNAGPU_CONFORMANCE_SHIM  the shim library, for LD_PRELOAD
//	DYNAGPU_CONFORMANCE_GPUS  how many GPUs to use, default 1
//
// See docs/conformance.md.
func TestConformance(t *testing.T) {
	command := os.Getenv("DYNAGPU_CONFORMANCE_APP")
	target := conformance.Target{GPUs: 2}
	cfg := Config{Logger: slog.New(slog.NewTextHandler(io.Discard, nil))}
	if command != "" {
		target.GPUs = 1
		if n, err := strconv.Atoi(os.Getenv("DYNAGPU_CONFORMANCE_GPUS")); err == nil && n > 0 {
			target.GPUs = n
		}
		// Tests may point at a driver version file; a real node has its own.
		cfg.DriverVersionPath = os.Getenv("DYNAGPU_CONFORMANCE_DRIVER_VERSION")
	} else {
		if os.Getenv("DYNAGPU_E2E_DIR") == "" {
			t.Skip("DYNAGPU_E2E_DIR is not set; run: make shim-test")
		}
		cfg.DriverVersionPath = filepath.Join(t.TempDir(), "version")
		if err := os.WriteFile(cfg.DriverVersionPath, []byte("610.57.04\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	target.New = func(t *testing.T) conformance.Instance {
		c := cfg
		c.SocketPath = shimtest.SockPath(t)
		b, err := New(c)
		if err != nil {
			t.Fatal(err)
		}
		start := func(t *testing.T, gpu int) conformance.App {
			a := shimtest.Start(t, c.SocketPath)
			a.Do("ctx " + strconv.Itoa(gpu))
			return shimApp{a}
		}
		if command != "" {
			start = func(t *testing.T, gpu int) conformance.App {
				cmd := exec.Command("sh", "-c", command)
				cmd.Env = append(os.Environ(),
					"CUDA_VISIBLE_DEVICES="+strconv.Itoa(gpu),
					"LD_PRELOAD="+os.Getenv("DYNAGPU_CONFORMANCE_SHIM"),
					"DYNAGPU_AGENT_SOCK="+c.SocketPath)
				cmd.Stderr = os.Stderr
				cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
				if err := cmd.Start(); err != nil {
					t.Fatal(err)
				}
				app := commandApp{cmd}
				t.Cleanup(func() { _ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) })
				return app
			}
		}
		return conformance.Instance{Backend: b, StartApp: start}
	}
	conformance.Run(t, target)
}
