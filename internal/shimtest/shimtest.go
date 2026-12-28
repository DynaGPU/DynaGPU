// Package shimtest runs the real shim library in tests, with no GPU.
//
// A fake app (shim/test/fakeapp.c) makes the driver calls a CUDA app makes,
// and a fake driver (shim/test/fakedrv.c) answers them and records what the
// shim changed. The test plays, or starts, the agent.
//
// The binaries come from "make -C shim test-e2e", which sets
// DYNAGPU_E2E_DIR. Without it, tests that call Start are skipped.
package shimtest

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

const (
	// Wait is how long anything may take before a test fails.
	Wait = 5 * time.Second

	// AppTS is the timeslice the fake app sets, as CUDA does, in µs.
	AppTS = 2048
	// DriverTS is the fake driver's own default timeslice, in µs.
	DriverTS = 1000
)

// App is a running fake app with the shim and the fake driver loaded.
type App struct {
	t     testing.TB
	cmd   *exec.Cmd
	in    io.WriteCloser
	out   *bufio.Scanner
	state string // the fake driver's state file
	log   string // the shim's log file
}

// Start runs the fake app. sock is the agent socket the shim connects to;
// env adds to the app's environment ("KEY=value").
func Start(t testing.TB, sock string, env ...string) *App {
	t.Helper()
	dir := os.Getenv("DYNAGPU_E2E_DIR")
	if dir == "" {
		t.Skip("DYNAGPU_E2E_DIR is not set; run: make shim-test")
	}
	tmp := t.TempDir()
	a := &App{t: t, state: filepath.Join(tmp, "driver-state"), log: filepath.Join(tmp, "shim.log")}
	a.cmd = exec.Command(filepath.Join(dir, "fakeapp"))
	a.cmd.Env = append(os.Environ(),
		"LD_PRELOAD="+filepath.Join(dir, "libdynagpu.so")+" "+filepath.Join(dir, "libfakedrv.so"),
		"DYNAGPU_AGENT_SOCK="+sock,
		"DYNAGPU_LOG="+a.log,
		"FAKEDRV_STATE="+a.state,
	)
	a.cmd.Env = append(a.cmd.Env, env...)
	a.cmd.Stderr = os.Stderr
	// Its own process group, so that a forked child can be killed with it.
	a.cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	var err error
	if a.in, err = a.cmd.StdinPipe(); err != nil {
		t.Fatal(err)
	}
	out, err := a.cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	a.out = bufio.NewScanner(out)
	if err := a.cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = a.in.Close()
		_ = syscall.Kill(-a.cmd.Process.Pid, syscall.SIGKILL)
		_ = a.cmd.Wait()
		if t.Failed() {
			if b, err := os.ReadFile(a.log); err == nil {
				t.Logf("shim log:\n%s", b)
			}
		}
	})
	return a
}

// SockPath returns a path for an agent socket. Unix socket paths are short
// (108 bytes), and t.TempDir() can be too long for them.
func SockPath(t testing.TB) string {
	t.Helper()
	dir, err := os.MkdirTemp("", "dg")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return filepath.Join(dir, "agent.sock")
}

// Pid is the app's process ID.
func (a *App) Pid() int { return a.cmd.Process.Pid }

// Do sends one command to the fake app and checks that it worked. The
// commands are listed in shim/test/fakeapp.c: "ctx 0", "free 1", ...
func (a *App) Do(cmd string) {
	a.t.Helper()
	if _, err := fmt.Fprintln(a.in, cmd); err != nil {
		a.t.Fatalf("app %q: %v", cmd, err)
	}
	if !a.out.Scan() {
		a.t.Fatalf("app %q: no answer (did the app die?)", cmd)
	}
	if !strings.HasPrefix(a.out.Text(), "ok ") {
		a.t.Fatalf("app %q: %s", cmd, a.out.Text())
	}
}

// Quit ends the app and checks that it exits cleanly and promptly.
func (a *App) Quit() {
	a.t.Helper()
	if _, err := fmt.Fprintln(a.in, "quit"); err != nil {
		a.t.Fatalf("app quit: %v", err)
	}
	done := make(chan error, 1)
	go func() { done <- a.cmd.Wait() }()
	select {
	case err := <-done:
		if err != nil {
			a.t.Fatalf("app exit: %v", err)
		}
	case <-time.After(Wait):
		a.t.Fatal("app did not exit")
	}
}

// DriverState is what the fake driver holds.
type DriverState struct {
	TS       map[string]uint64 // channel group "client/handle" -> timeslice in µs
	Disabled map[string]bool   // channel "client/handle" -> disabled
	Errors   int               // driver calls the fake driver refused
}

// Driver reads the fake driver's current state.
func (a *App) Driver() DriverState {
	s := DriverState{TS: map[string]uint64{}, Disabled: map[string]bool{}}
	b, _ := os.ReadFile(a.state)
	for _, line := range strings.Split(string(b), "\n") {
		f := strings.Fields(line)
		switch {
		case len(f) == 4 && f[0] == "tsg":
			s.TS[f[1]], _ = strconv.ParseUint(strings.TrimPrefix(f[3], "ts="), 10, 64)
		case len(f) == 4 && f[0] == "chan":
			s.Disabled[f[1]] = f[3] == "disabled=1"
		case len(f) == 2 && f[0] == "errors":
			s.Errors, _ = strconv.Atoi(f[1])
		}
	}
	return s
}

// Handles of context n in the fake app, as keys of DriverState.

// ComputeGroup is context n's compute channel group.
func ComputeGroup(n int) string { return fmt.Sprintf("c1d%05x/1030", n) }

// CopyGroup is one of context n's copy-engine channel groups.
func CopyGroup(n int) string { return fmt.Sprintf("c1d%05x/1010", n) }

func copyChannel(n int) string { return fmt.Sprintf("c1d%05x/1200", n) }
func channel(n, c int) string  { return fmt.Sprintf("c1d%05x/%x", n, 0x1100+c) }

// PausedChannels counts the disabled compute channels of context n (it has
// 8), and reports whether its copy-engine channel was wrongly disabled too.
func (s DriverState) PausedChannels(n int) (compute int, copyEngine bool) {
	for c := 0; c < 8; c++ {
		if s.Disabled[channel(n, c)] {
			compute++
		}
	}
	return compute, s.Disabled[copyChannel(n)]
}

// Eventually waits until cond holds for the driver state.
func (a *App) Eventually(what string, cond func(DriverState) bool) {
	a.t.Helper()
	deadline := time.Now().Add(Wait)
	for {
		s := a.Driver()
		if cond(s) {
			return
		}
		if time.Now().After(deadline) {
			a.t.Fatalf("driver never reached: %s\nlast state: %+v", what, s)
		}
		time.Sleep(5 * time.Millisecond)
	}
}
