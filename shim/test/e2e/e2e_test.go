// Package e2e tests the real shim library end to end, with no GPU.
//
// A fake app (shim/test/fakeapp.c) makes the driver calls a CUDA app makes,
// a fake driver (shim/test/fakedrv.c) answers them and records what the shim
// changed, and the test plays the node agent.
//
// Run with "make -C shim test-e2e". The tests are skipped unless
// DYNAGPU_E2E_DIR points at the built binaries.
package e2e

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/shimproto"
)

const (
	wait = 5 * time.Second // how long anything may take before a test fails

	appTS    = 2048 // the timeslice the fake app sets, as CUDA does
	driverTS = 1000 // the fake driver's own default
)

// ---- the fake app ----

type app struct {
	t     *testing.T
	cmd   *exec.Cmd
	in    io.WriteCloser
	out   *bufio.Scanner
	state string // the fake driver's state file
	log   string // the shim's log file
}

func buildDir(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("DYNAGPU_E2E_DIR")
	if dir == "" {
		t.Skip("DYNAGPU_E2E_DIR is not set; run: make -C shim test-e2e")
	}
	return dir
}

// startApp runs the fake app with the shim and the fake driver loaded.
func startApp(t *testing.T, sock string, env ...string) *app {
	t.Helper()
	dir := buildDir(t)
	tmp := t.TempDir()
	a := &app{t: t, state: filepath.Join(tmp, "driver-state"), log: filepath.Join(tmp, "shim.log")}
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

// do sends one command to the fake app and checks that it worked.
func (a *app) do(cmd string) {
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

// quit ends the app and checks that it exits cleanly and promptly.
func (a *app) quit() {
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
	case <-time.After(wait):
		a.t.Fatal("app did not exit")
	}
}

// ---- the fake driver's state ----

type driverState struct {
	ts       map[string]uint64 // channel group "client/handle" -> timeslice in µs
	disabled map[string]bool   // channel "client/handle" -> disabled
	errors   int               // driver calls the fake driver refused
}

func (a *app) driver() driverState {
	s := driverState{ts: map[string]uint64{}, disabled: map[string]bool{}}
	b, _ := os.ReadFile(a.state)
	for _, line := range strings.Split(string(b), "\n") {
		f := strings.Fields(line)
		switch {
		case len(f) == 4 && f[0] == "tsg":
			s.ts[f[1]], _ = strconv.ParseUint(strings.TrimPrefix(f[3], "ts="), 10, 64)
		case len(f) == 4 && f[0] == "chan":
			s.disabled[f[1]] = f[3] == "disabled=1"
		case len(f) == 2 && f[0] == "errors":
			s.errors, _ = strconv.Atoi(f[1])
		}
	}
	return s
}

// Handles of context n in the fake app.
func computeGroup(n int) string { return fmt.Sprintf("c1d%05x/1030", n) }
func copyGroup(n int) string    { return fmt.Sprintf("c1d%05x/1010", n) }
func copyChannel(n int) string  { return fmt.Sprintf("c1d%05x/1200", n) }
func channel(n, c int) string   { return fmt.Sprintf("c1d%05x/%x", n, 0x1100+c) }

// pausedChannels counts the disabled compute channels of context n, and
// reports whether its copy-engine channel was (wrongly) disabled too.
func (s driverState) pausedChannels(n int) (compute int, copyEngine bool) {
	for c := 0; c < 8; c++ {
		if s.disabled[channel(n, c)] {
			compute++
		}
	}
	return compute, s.disabled[copyChannel(n)]
}

// eventually waits until cond holds for the driver state.
func (a *app) eventually(what string, cond func(driverState) bool) {
	a.t.Helper()
	deadline := time.Now().Add(wait)
	for {
		s := a.driver()
		if cond(s) {
			return
		}
		if time.Now().After(deadline) {
			a.t.Fatalf("driver never reached: %s\nlast state: %+v", what, s)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// ---- the test's side: the agent ----

type agent struct {
	t    *testing.T
	path string
	l    *net.UnixListener
}

func sockPath(t *testing.T) string {
	t.Helper()
	// Unix socket paths are short (108 bytes), and t.TempDir() can be long.
	dir, err := os.MkdirTemp("", "dg")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return filepath.Join(dir, "agent.sock")
}

func listen(t *testing.T, path string) *agent {
	t.Helper()
	l, err := net.ListenUnix("unixpacket", &net.UnixAddr{Name: path, Net: "unixpacket"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = l.Close() })
	return &agent{t: t, path: path, l: l}
}

// conn is one registered shim.
type conn struct {
	t       *testing.T
	c       *net.UnixConn
	hello   shimproto.Message
	replies chan shimproto.Message // ok / err
	events  chan shimproto.Message // groups / released
	closed  chan struct{}
	nextID  int
}

// accept waits for a shim to connect and say hello. It does not answer yet.
func (a *agent) accept() *conn {
	a.t.Helper()
	_ = a.l.SetDeadline(time.Now().Add(wait))
	c, err := a.l.AcceptUnix()
	if err != nil {
		a.t.Fatalf("no shim connected: %v", err)
	}
	a.t.Cleanup(func() { _ = c.Close() })
	k := &conn{t: a.t, c: c,
		replies: make(chan shimproto.Message, 64), events: make(chan shimproto.Message, 64),
		closed: make(chan struct{})}
	buf := make([]byte, 1024)
	_ = c.SetReadDeadline(time.Now().Add(wait))
	n, err := c.Read(buf)
	if err != nil {
		a.t.Fatalf("no hello: %v", err)
	}
	_ = c.SetReadDeadline(time.Time{})
	if k.hello, err = shimproto.Parse(buf[:n]); err != nil || k.hello.Verb != shimproto.VerbHello {
		a.t.Fatalf("bad hello %q: %v", buf[:n], err)
	}
	return k
}

// welcome accepts the shim with the given lease and starts reading from it.
func (k *conn) welcome(leaseMS int) *conn {
	k.t.Helper()
	k.send(shimproto.New(shimproto.VerbWelcome, "v", "1", "lease_ms", strconv.Itoa(leaseMS)))
	go func() {
		defer close(k.closed)
		buf := make([]byte, 1024)
		for {
			n, err := k.c.Read(buf)
			if err != nil {
				return
			}
			m, err := shimproto.Parse(buf[:n])
			if err != nil {
				k.t.Errorf("shim sent a malformed message %q", buf[:n])
				continue
			}
			if m.Verb == shimproto.VerbOK || m.Verb == shimproto.VerbErr {
				k.replies <- m
			} else {
				k.events <- m
			}
		}
	}()
	return k
}

// connect is accept + welcome with a lease long enough not to matter.
func (a *agent) connect() *conn {
	a.t.Helper()
	return a.accept().welcome(30000)
}

func (k *conn) send(m shimproto.Message) {
	k.t.Helper()
	b, err := m.Encode()
	if err != nil {
		k.t.Fatal(err)
	}
	if _, err := k.c.Write(b); err != nil {
		k.t.Fatalf("send %q: %v", b, err)
	}
}

// cmd sends a command and returns the shim's reply to it.
func (k *conn) cmd(verb string, kv ...string) shimproto.Message {
	k.t.Helper()
	k.nextID++
	id := strconv.Itoa(k.nextID)
	k.send(shimproto.New(verb, append([]string{"id", id}, kv...)...))
	select {
	case m := <-k.replies:
		if got, _ := m.Get("id"); got != id {
			k.t.Fatalf("%s: reply for id %s, want %s: %s", verb, got, id, m)
		}
		return m
	case <-time.After(wait):
		k.t.Fatalf("%s: no reply", verb)
	}
	return shimproto.Message{}
}

// ok sends a command that must succeed and returns the reply.
func (k *conn) ok(verb string, kv ...string) shimproto.Message {
	k.t.Helper()
	m := k.cmd(verb, kv...)
	if m.Verb != shimproto.VerbOK {
		k.t.Fatalf("%s %v: %s", verb, kv, m)
	}
	return m
}

// event returns the next event from the shim, which must have this verb.
func (k *conn) event(verb string) shimproto.Message {
	k.t.Helper()
	select {
	case m := <-k.events:
		if m.Verb != verb {
			k.t.Fatalf("event %q, want %q", m, verb)
		}
		return m
	case <-time.After(wait):
		k.t.Fatalf("no %q event", verb)
	}
	return shimproto.Message{}
}

// groups expects a "groups" event for this GPU with this count.
func (k *conn) groups(gpu string, n int) {
	k.t.Helper()
	m := k.event(shimproto.VerbGroups)
	if g, _ := m.Get("gpu"); g != gpu {
		k.t.Fatalf("groups for gpu %q, want %q: %s", g, gpu, m)
	}
	if got, err := m.Uint("n"); err != nil || int(got) != n {
		k.t.Fatalf("groups n=%d (%v), want %d: %s", got, err, n, m)
	}
}

func field(t *testing.T, m shimproto.Message, key, want string) {
	t.Helper()
	if got, _ := m.Get(key); got != want {
		t.Errorf("%s: %s=%q, want %q", m, key, got, want)
	}
}

const gpu0, gpu1 = "GPU-fake-0", "GPU-fake-1"

// oneApp starts an app with one context on GPU 0, registered with an agent.
func oneApp(t *testing.T, env ...string) (*app, *conn) {
	t.Helper()
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path, env...)
	a.do("ctx 0")
	k := ag.connect()
	k.groups(gpu0, 1)
	return a, k
}

// ---- the tests ----

func TestRegister(t *testing.T) {
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path, "DYNAGPU_POD_UID=1234-abcd", "DYNAGPU_CONTAINER=my server",
		"DYNAGPU_CLAIM=chatbot-gpu")
	a.do("ctx 0")
	k := ag.accept()
	field(t, k.hello, "v", "1")
	field(t, k.hello, "pid", strconv.Itoa(a.cmd.Process.Pid))
	field(t, k.hello, "pod", "1234-abcd")
	field(t, k.hello, "container", "my_server") // made safe to send
	field(t, k.hello, "claim", "chatbot-gpu")
	if v, ok := k.hello.Get("shim"); !ok || v == "" {
		t.Errorf("hello has no shim version: %s", k.hello)
	}
	k.welcome(30000)
	k.groups(gpu0, 1)
	field(t, k.ok("hb"), "id", "1")
	// Nothing is changed until the agent asks.
	if s := a.driver(); s.ts[computeGroup(0)] != appTS || s.errors != 0 {
		t.Errorf("driver state after registering: %+v", s)
	}
}

func TestTimeslice(t *testing.T) {
	a, k := oneApp(t)
	field(t, k.ok("ts", "gpu", gpu0, "us", "7000"), "groups", "1")
	s := a.driver()
	if s.ts[computeGroup(0)] != 7000 {
		t.Errorf("compute group timeslice = %d, want 7000", s.ts[computeGroup(0)])
	}
	if s.ts[copyGroup(0)] != driverTS {
		t.Errorf("copy-engine group was touched: %d", s.ts[copyGroup(0)])
	}
	k.ok("ts", "gpu", gpu0, "us", "3000")
	if got := a.driver().ts[computeGroup(0)]; got != 3000 {
		t.Errorf("timeslice = %d, want 3000", got)
	}
	// us=0 gives the app its own value back.
	k.ok("ts", "gpu", gpu0, "us", "0")
	if got := a.driver().ts[computeGroup(0)]; got != appTS {
		t.Errorf("timeslice = %d, want the app's own %d", got, appTS)
	}
	if e := a.driver().errors; e != 0 {
		t.Errorf("the driver refused %d calls", e)
	}
}

// An app that never sets a timeslice gets the driver's own value back.
func TestRestoreDriverDefault(t *testing.T) {
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path)
	a.do("ctx-nots 0")
	k := ag.connect()
	k.groups(gpu0, 1)
	k.ok("ts", "gpu", gpu0, "us", "7000")
	k.ok("ts", "gpu", gpu0, "us", "0")
	if got := a.driver().ts[computeGroup(0)]; got != driverTS {
		t.Errorf("timeslice = %d, want the driver's own %d", got, driverTS)
	}
}

func TestPauseResume(t *testing.T) {
	a, k := oneApp(t)
	field(t, k.ok("pause", "gpu", gpu0), "groups", "1")
	if n, copyToo := a.driver().pausedChannels(0); n != 8 || copyToo {
		t.Errorf("after pause: %d of 8 compute channels disabled, copy engine disabled=%v", n, copyToo)
	}
	k.ok("pause", "gpu", gpu0) // pausing twice is fine
	field(t, k.ok("resume", "gpu", gpu0), "groups", "1")
	if n, _ := a.driver().pausedChannels(0); n != 0 {
		t.Errorf("after resume: %d channels still disabled", n)
	}
	field(t, k.ok("resume", "gpu", gpu0), "groups", "0") // nothing was paused
	if e := a.driver().errors; e != 0 {
		t.Errorf("the driver refused %d calls", e)
	}
}

// A context the app creates later gets the current settings by itself, even
// though CUDA sets its own timeslice on it first.
func TestNewContextGetsSettings(t *testing.T) {
	a, k := oneApp(t)
	k.ok("ts", "gpu", gpu0, "us", "7000")
	k.ok("pause", "gpu", gpu0)
	a.do("ctx 0")
	k.groups(gpu0, 2)
	a.eventually("the new context has the 7000 µs timeslice and is paused", func(s driverState) bool {
		n, _ := s.pausedChannels(1)
		return s.ts[computeGroup(1)] == 7000 && n == 8
	})
	k.ok("resume", "gpu", gpu0)
	s := a.driver()
	for ctx := 0; ctx < 2; ctx++ {
		if n, _ := s.pausedChannels(ctx); n != 0 {
			t.Errorf("context %d: %d channels still disabled", ctx, n)
		}
	}
}

// The bug the HAMi-core comparison found in the spike: after contexts are
// freed, pause named channels that no longer existed and the driver refused
// the whole call (1,981 of 2,000 pauses failed).
func TestFreedContexts(t *testing.T) {
	a, k := oneApp(t)
	a.do("ctx 0")
	a.do("ctx 0")
	k.groups(gpu0, 2)
	k.groups(gpu0, 3)
	a.do("free 0") // as cudaDeviceReset does
	a.do("free 1")
	k.groups(gpu0, 2)
	k.groups(gpu0, 1)
	for i := 0; i < 20; i++ {
		field(t, k.ok("pause", "gpu", gpu0), "groups", "1")
		if n, _ := a.driver().pausedChannels(2); n != 8 {
			t.Fatalf("pause %d: %d of 8 channels disabled", i, n)
		}
		k.ok("resume", "gpu", gpu0)
	}
	if e := a.driver().errors; e != 0 {
		t.Errorf("the driver refused %d calls", e)
	}
}

func TestFreedGroupAndChannel(t *testing.T) {
	a, k := oneApp(t)
	a.do("ctx 0")
	k.groups(gpu0, 2)
	k.ok("pause", "gpu", gpu0)
	a.do("freechan 0") // a channel goes away while paused
	a.do("freegroup 1")
	k.groups(gpu0, 1)
	k.ok("resume", "gpu", gpu0)
	k.ok("pause", "gpu", gpu0)
	s := a.driver()
	if n, _ := s.pausedChannels(0); n != 7 {
		t.Errorf("%d of the 7 remaining channels disabled", n)
	}
	if s.errors != 0 {
		t.Errorf("the driver refused %d calls", s.errors)
	}
	// All groups freed: the agent is told, and commands still get an answer.
	a.do("freegroup 0")
	k.groups(gpu0, 0)
	field(t, k.ok("ts", "gpu", gpu0, "us", "5000"), "groups", "0")
}

func TestTwoGPUs(t *testing.T) {
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path)
	a.do("ctx 0")
	k := ag.connect()
	k.groups(gpu0, 1)
	a.do("ctx 1")
	k.groups(gpu1, 1)
	k.ok("ts", "gpu", gpu1, "us", "9000")
	k.ok("pause", "gpu", gpu1)
	s := a.driver()
	if s.ts[computeGroup(0)] != appTS || s.ts[computeGroup(1)] != 9000 {
		t.Errorf("timeslices: gpu0=%d gpu1=%d", s.ts[computeGroup(0)], s.ts[computeGroup(1)])
	}
	n0, _ := s.pausedChannels(0)
	n1, _ := s.pausedChannels(1)
	if n0 != 0 || n1 != 8 {
		t.Errorf("paused channels: gpu0=%d gpu1=%d, want 0 and 8", n0, n1)
	}
}

func restored(s driverState) bool {
	n, _ := s.pausedChannels(0)
	return s.ts[computeGroup(0)] == appTS && n == 0
}

// Fail open: the agent crashes while the app is paused.
func TestAgentDies(t *testing.T) {
	path := sockPath(t)
	ag := listen(t, path)
	a := startApp(t, path)
	a.do("ctx 0")
	k := ag.connect()
	k.groups(gpu0, 1)
	k.ok("ts", "gpu", gpu0, "us", "7000")
	k.ok("pause", "gpu", gpu0)

	start := time.Now()
	_ = k.c.Close()
	_ = ag.l.Close()
	a.eventually("resumed, with the app's own timeslice back", restored)
	if d := time.Since(start); d > time.Second {
		t.Errorf("took %v to fail open, want under 1 s", d)
	}

	// A new agent starts: the shim registers again and takes new settings.
	ag2 := listen(t, path)
	k2 := ag2.connect()
	k2.groups(gpu0, 1)
	k2.ok("ts", "gpu", gpu0, "us", "5000")
	if got := a.driver().ts[computeGroup(0)]; got != 5000 {
		t.Errorf("timeslice after the agent came back = %d, want 5000", got)
	}
	a.quit()
}

// Fail open: the agent is still connected but has stopped talking.
func TestLeaseExpires(t *testing.T) {
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path)
	a.do("ctx 0")
	k := ag.accept().welcome(300)
	k.groups(gpu0, 1)
	k.ok("ts", "gpu", gpu0, "us", "7000")
	k.ok("pause", "gpu", gpu0)
	start := time.Now()

	field(t, k.event(shimproto.VerbReleased), "reason", "lease")
	if d := time.Since(start); d < 250*time.Millisecond || d > 900*time.Millisecond {
		t.Errorf("released after %v, want about 300 ms", d)
	}
	if s := a.driver(); !restored(s) {
		t.Errorf("not restored after the lease ran out: %+v", s)
	}

	// The agent wakes up again and re-applies.
	k.ok("hb")
	k.ok("pause", "gpu", gpu0)
	if n, _ := a.driver().pausedChannels(0); n != 8 {
		t.Errorf("%d of 8 channels disabled after the agent came back", n)
	}
}

func TestHeartbeatKeepsLease(t *testing.T) {
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path)
	a.do("ctx 0")
	k := ag.accept().welcome(300)
	k.groups(gpu0, 1)
	k.ok("pause", "gpu", gpu0)
	for i := 0; i < 10; i++ { // 1 s, more than three leases
		time.Sleep(100 * time.Millisecond)
		k.ok("hb")
		if n, _ := a.driver().pausedChannels(0); n != 8 {
			t.Fatalf("after %d heartbeats: %d of 8 channels disabled", i+1, n)
		}
	}
	select {
	case m := <-k.events:
		t.Errorf("unexpected event while heartbeats were sent: %s", m)
	default:
	}
}

// With nothing applied there is nothing to undo, so a quiet agent is fine.
func TestNoLeaseWhenIdle(t *testing.T) {
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path)
	a.do("ctx 0")
	k := ag.accept().welcome(200)
	k.groups(gpu0, 1)
	time.Sleep(600 * time.Millisecond)
	select {
	case m := <-k.events:
		t.Errorf("unexpected event: %s", m)
	default:
	}
	k.ok("hb")
}

// A driver that does not keep the value we set: the shim must say so and
// leave the app's own timeslice in place.
func TestBadReadback(t *testing.T) {
	a, k := oneApp(t, "FAKEDRV_BAD_READBACK=1")
	m := k.cmd("ts", "gpu", gpu0, "us", "7000")
	if m.Verb != shimproto.VerbErr {
		t.Fatalf("reply %s, want an error", m)
	}
	field(t, m, "code", "readback")
	field(t, m, "groups", "0")
	if got := a.driver().ts[computeGroup(0)]; got != appTS {
		t.Errorf("timeslice = %d, want the app's own %d left in place", got, appTS)
	}
}

func TestBadRequests(t *testing.T) {
	a, k := oneApp(t)
	for name, kv := range map[string][]string{
		"ts without gpu":    {"ts", "us", "7000"},
		"ts without us":     {"ts", "gpu", gpu0},
		"ts too short":      {"ts", "gpu", gpu0, "us", "5"},
		"ts too long":       {"ts", "gpu", gpu0, "us", "2000000"},
		"ts not a number":   {"ts", "gpu", gpu0, "us", "fast"},
		"pause without gpu": {"pause"},
	} {
		m := k.cmd(kv[0], kv[1:]...)
		if code, _ := m.Get("code"); m.Verb != shimproto.VerbErr || code != "bad-request" {
			t.Errorf("%s: reply %s, want err code=bad-request", name, m)
		}
	}
	if m := k.cmd("explode"); m.Verb != shimproto.VerbErr {
		t.Errorf("unknown verb: reply %s", m)
	}
	// Garbage is ignored, and the connection survives it.
	if _, err := k.c.Write([]byte("\x00\xff not a message")); err != nil {
		t.Fatal(err)
	}
	k.ok("hb")
	k.ok("dump")
	if s := a.driver(); s.ts[computeGroup(0)] != appTS || s.errors != 0 {
		t.Errorf("bad requests changed the driver state: %+v", s)
	}
}

// No agent at all: the app must run and exit as if the shim were not there.
func TestNoAgent(t *testing.T) {
	a := startApp(t, sockPath(t))
	a.do("ctx 0")
	a.do("free 0")
	a.do("ctx 0")
	a.quit()
	if s := a.driver(); s.errors != 0 {
		t.Errorf("the driver refused %d calls", s.errors)
	}
}

func TestExitWhilePaused(t *testing.T) {
	a, k := oneApp(t)
	k.ok("pause", "gpu", gpu0)
	a.quit()
	select {
	case <-k.closed:
	case <-time.After(wait):
		t.Error("the agent was not told the app is gone")
	}
}

// An agent that refuses the shim (for example a version it does not speak).
func TestRefused(t *testing.T) {
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path)
	a.do("ctx 0")
	k := ag.accept()
	k.send(shimproto.New(shimproto.VerbBye, "reason", "version"))
	_ = k.c.Close()
	// The shim backs off for a long time instead of reconnecting in a loop.
	_ = ag.l.SetDeadline(time.Now().Add(700 * time.Millisecond))
	if c, err := ag.l.AcceptUnix(); err == nil {
		_ = c.Close()
		t.Error("the shim reconnected straight after being refused")
	}
	a.do("ctx 0")
	a.quit()
}

func TestDisabled(t *testing.T) {
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path, "DYNAGPU_DISABLE=1")
	a.do("ctx 0")
	_ = ag.l.SetDeadline(time.Now().Add(500 * time.Millisecond))
	if c, err := ag.l.AcceptUnix(); err == nil {
		_ = c.Close()
		t.Error("a disabled shim connected to the agent")
	}
	a.quit()
}

// A forked child is its own app: it registers by itself, and the parent's
// link and settings are not disturbed.
func TestFork(t *testing.T) {
	ag := listen(t, sockPath(t))
	a := startApp(t, ag.path)
	a.do("ctx 0")
	k := ag.connect()
	k.groups(gpu0, 1)
	k.ok("ts", "gpu", gpu0, "us", "7000")

	a.do("fork 0")
	child := ag.accept()
	if pid, _ := child.hello.Get("pid"); pid == strconv.Itoa(a.cmd.Process.Pid) {
		t.Errorf("the child registered with the parent's pid %s", pid)
	}
	child.welcome(30000)
	child.groups(gpu0, 1) // only its own context, not the parent's
	child.ok("pause", "gpu", gpu0)

	k.ok("hb")
	s := a.driver()
	if n, _ := s.pausedChannels(0); n != 0 || s.ts[computeGroup(0)] != 7000 {
		t.Errorf("the parent was disturbed: %d channels paused, timeslice %d", n, s.ts[computeGroup(0)])
	}
}

// Pause and resume many times while the app keeps creating and freeing
// contexts. The driver must never be handed an object that is gone.
func TestChurn(t *testing.T) {
	a, k := oneApp(t)
	k.ok("ts", "gpu", gpu0, "us", "7000")

	const rounds = 150
	done := make(chan struct{})
	go func() { // drain "groups" events; their order is not the point here
		for {
			select {
			case <-k.events:
			case <-done:
				return
			}
		}
	}()
	appDone := make(chan struct{})
	go func() {
		defer close(appDone)
		for i := 1; i <= rounds; i++ {
			a.do("ctx 0")
			a.do(fmt.Sprintf("free %d", i))
		}
	}()
	pauses := 0
	for running := true; running; pauses++ {
		select {
		case <-appDone:
			running = false
		default:
		}
		k.ok("pause", "gpu", gpu0)
		k.ok("resume", "gpu", gpu0)
	}
	close(done)

	k.ok("pause", "gpu", gpu0)
	s := a.driver()
	if n, _ := s.pausedChannels(0); n != 8 {
		t.Errorf("after the churn: %d of 8 channels disabled", n)
	}
	if s.errors != 0 {
		t.Errorf("the driver refused %d calls in %d pause cycles", s.errors, pauses)
	}
	if len(s.ts) != 3 || s.ts[computeGroup(0)] != 7000 {
		t.Errorf("after the churn: %d channel groups left, timeslice %d", len(s.ts), s.ts[computeGroup(0)])
	}
	t.Logf("%d pause cycles during %d context create/free rounds", pauses, rounds)
}
