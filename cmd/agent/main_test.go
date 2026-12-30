package main

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/DynaGPU/DynaGPU/internal/shimtest"
)

const wait = shimtest.Wait

// syncBuffer collects the agent's log for a test to read.
type syncBuffer struct {
	mu sync.Mutex
	b  strings.Builder
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// testAgent is the agent's run function, running in a test.
type testAgent struct {
	t      *testing.T
	dir    string
	sock   string
	config string
	log    *syncBuffer
	reload chan struct{}
	status chan struct{}
	kube   kubernetes.Interface // for shareSource "kubernetes"
	http   chan string          // where metrics and status are served, once they are
	cancel context.CancelFunc
	done   chan error
}

func newAgent(t *testing.T, driver, shares string) *testAgent {
	t.Helper()
	dir := t.TempDir()
	a := &testAgent{t: t, dir: dir, sock: shimtest.SockPath(t), config: filepath.Join(dir, "agent.json"),
		log: &syncBuffer{}}
	if err := os.WriteFile(filepath.Join(dir, "driver-version"), []byte(driver+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	a.writeConfig(shares)
	return a
}

func (a *testAgent) writeConfig(shares string) {
	a.t.Helper()
	cfg := fmt.Sprintf(`{"socket": %q, "driverVersionPath": %q, %s}`,
		a.sock, filepath.Join(a.dir, "driver-version"), shares)
	if err := os.WriteFile(a.config, []byte(cfg), 0o644); err != nil {
		a.t.Fatal(err)
	}
}

func (a *testAgent) start() {
	a.t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	a.cancel, a.done = cancel, make(chan error, 1)
	a.reload, a.status = make(chan struct{}, 1), make(chan struct{}, 1)
	a.http = make(chan string, 1)
	opts := options{configPath: a.config, reload: a.reload, status: a.status,
		kube: a.kube, procRoot: filepath.Join(a.dir, "proc"),
		onListen: func(addr net.Addr) { a.http <- addr.String() }, claimEvery: 5 * time.Millisecond,
		log: slog.New(slog.NewTextHandler(io.MultiWriter(a.log), &slog.HandlerOptions{Level: slog.LevelDebug}))}
	go func() { a.done <- run(ctx, opts) }()
	a.t.Cleanup(func() { _ = a.stop() })
}

// stop ends the agent and returns what run returned.
func (a *testAgent) stop() error {
	a.t.Helper()
	if a.cancel == nil {
		return nil
	}
	a.cancel()
	a.cancel = nil
	select {
	case err := <-a.done:
		return err
	case <-time.After(wait):
		a.t.Fatal("the agent did not stop")
		return nil
	}
}

func (a *testAgent) logged(what string) {
	a.t.Helper()
	for deadline := time.Now().Add(wait); !strings.Contains(a.log.String(), what); time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			a.t.Fatalf("the agent never logged %q; log:\n%s", what, a.log.String())
		}
	}
}

const shares7030 = `"shares": [{"claim": "chatbot-gpu", "share": 70}, {"claim": "report-gpu", "share": 30}]`

// turn is a condition for App.Eventually: the app's compute queue has this
// turn length, in µs.
func turn(_ *shimtest.App, want uint64) func(shimtest.DriverState) bool {
	return func(s shimtest.DriverState) bool { return s.TS[shimtest.ComputeGroup(0)] == want }
}

// The README's example, end to end: two apps with a 70/30 split, the real
// agent and the real shim, on a fake driver.
func TestAgentEnforcesShares(t *testing.T) {
	a := newAgent(t, "610.57.04", shares7030)
	a.start()
	chatbot := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=chatbot-gpu")
	report := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=report-gpu")
	other := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=something-else")

	chatbot.Do("ctx 0")
	chatbot.Eventually("alone on the GPU: the whole 10 ms cycle", turn(chatbot, 10000))
	report.Do("ctx 0")
	other.Do("ctx 0")
	chatbot.Eventually("70% share: 11,667 µs", turn(chatbot, 11667))
	report.Eventually("30% share: 5,000 µs", turn(report, 5000))

	// An app with no rule is seen, and left alone.
	a.logged("claim=something-else")
	if got := other.Driver().TS[shimtest.ComputeGroup(0)]; got != shimtest.AppTS {
		t.Errorf("the app without a share has turn %d, want its own %d", got, shimtest.AppTS)
	}

	// The report job ends: the chatbot is alone again.
	report.Quit()
	chatbot.Eventually("alone again: 10 ms", turn(chatbot, 10000))

	a.status <- struct{}{}
	a.logged("status queue")
	for _, app := range []*shimtest.App{chatbot, other} {
		if e := app.Driver().Errors; e != 0 {
			t.Errorf("the driver refused %d calls", e)
		}
	}
}

// The agent dies and comes back: apps fail open in between, and get their
// shares again without being restarted.
func TestAgentRestart(t *testing.T) {
	a := newAgent(t, "610.57.04", shares7030)
	a.start()
	chatbot := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=chatbot-gpu")
	report := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=report-gpu")
	chatbot.Do("ctx 0")
	report.Do("ctx 0")
	chatbot.Eventually("70% share", turn(chatbot, 11667))
	report.Eventually("30% share", turn(report, 5000))

	began := time.Now()
	if err := a.stop(); err != nil {
		t.Fatalf("agent: %v", err)
	}
	chatbot.Eventually("its own turn length back", turn(chatbot, shimtest.AppTS))
	report.Eventually("its own turn length back", turn(report, shimtest.AppTS))
	if d := time.Since(began); d > time.Second {
		t.Errorf("took %v to fail open, want under 1 s", d)
	}

	a.start()
	chatbot.Eventually("70% share again", turn(chatbot, 11667))
	report.Eventually("30% share again", turn(report, 5000))
}

func TestAgentReload(t *testing.T) {
	a := newAgent(t, "610.57.04", shares7030)
	a.start()
	chatbot := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=chatbot-gpu")
	report := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=report-gpu")
	chatbot.Do("ctx 0")
	report.Do("ctx 0")
	chatbot.Eventually("70% share", turn(chatbot, 11667))

	a.writeConfig(`"shares": [{"claim": "chatbot-gpu", "share": 90}, {"claim": "report-gpu", "share": 10}]`)
	a.reload <- struct{}{}
	chatbot.Eventually("90% share: 45 ms", turn(chatbot, 45000))
	report.Eventually("10% share: 5 ms", turn(report, 5000))

	// A broken file is refused, and the running shares stay.
	a.writeConfig(`"shares": [{"claim": "chatbot-gpu", "share": 900}]`)
	a.reload <- struct{}{}
	a.logged("configuration not reloaded")
	time.Sleep(50 * time.Millisecond)
	if got := chatbot.Driver().TS[shimtest.ComputeGroup(0)]; got != 45000 {
		t.Errorf("after a bad reload the turn is %d, want 45000 kept", got)
	}
}

// A driver outside the checked range: the agent stays up, says so, and
// serves no socket, so no app is touched.
func TestAgentUnsupportedDriver(t *testing.T) {
	a := newAgent(t, "525.147.05", shares7030)
	a.start()
	a.logged("NOT ENFORCING")
	if c, err := net.Dial("unixpacket", a.sock); err == nil {
		_ = c.Close()
		t.Error("the agent serves its socket on an unsupported driver")
	}
	select {
	case err := <-a.done:
		t.Fatalf("the agent exited (%v); it should stay up", err)
	case <-time.After(100 * time.Millisecond):
	}
	if err := a.stop(); err != nil {
		t.Errorf("agent: %v", err)
	}
}

func TestAgentBadConfig(t *testing.T) {
	a := newAgent(t, "610.57.04", `"shares": [{"share": 50}]`)
	opts := options{configPath: a.config, log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	if err := run(context.Background(), opts); err == nil {
		t.Error("a bad configuration was accepted")
	}
	opts.configPath = filepath.Join(a.dir, "missing.json")
	if err := run(context.Background(), opts); err == nil {
		t.Error("a missing configuration was accepted")
	}
}

// A second agent on the same socket must not take the apps away from the
// first.
func TestAgentAlreadyRunning(t *testing.T) {
	a := newAgent(t, "610.57.04", shares7030)
	a.start()
	a.logged("serving shims")
	opts := options{configPath: a.config, log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	ctx, cancel := context.WithTimeout(context.Background(), wait)
	defer cancel()
	if err := run(ctx, opts); err == nil || !strings.Contains(err.Error(), "already serving") {
		t.Errorf("second agent: %v, want an 'already serving' error", err)
	}
}

func timeAfter() <-chan time.Time { return time.After(wait) }
