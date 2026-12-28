package nvidia

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net"
	"os"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/internal/shimtest"
	"github.com/DynaGPU/DynaGPU/pkg/core"
	"github.com/DynaGPU/DynaGPU/pkg/shimproto"
)

const wait = shimtest.Wait

// running is a backend in a test, with the events it has reported.
type running struct {
	t      *testing.T
	b      *Backend
	path   string
	events chan core.Event
	cancel context.CancelFunc
	done   chan error
}

func start(t *testing.T, cfg Config) *running {
	t.Helper()
	if cfg.SocketPath == "" {
		cfg.SocketPath = shimtest.SockPath(t)
	}
	if cfg.Logger == nil {
		cfg.Logger = slog.New(slog.NewTextHandler(io.Discard, nil))
	}
	b, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	r := &running{t: t, b: b, path: cfg.SocketPath, events: make(chan core.Event, 64),
		cancel: cancel, done: make(chan error, 1)}
	go func() { r.done <- b.Run(ctx, func(e core.Event) { r.events <- e }) }()
	t.Cleanup(r.stop)
	// Wait until the backend answers on its socket. (The file alone proves
	// nothing: a dead agent can leave one behind.)
	for deadline := time.Now().Add(wait); ; time.Sleep(time.Millisecond) {
		if c, err := net.Dial("unixpacket", cfg.SocketPath); err == nil {
			_ = c.Close()
			return r
		}
		select {
		case err := <-r.done:
			t.Fatalf("Run returned early: %v", err)
		default:
		}
		if time.Now().After(deadline) {
			t.Fatal("the backend never served its socket")
		}
	}
}

func (r *running) stop() {
	r.cancel()
	select {
	case err := <-r.done:
		r.done <- err
		if err != nil {
			r.t.Errorf("Run: %v", err)
		}
	case <-time.After(wait):
		r.t.Error("Run did not return after cancel")
	}
}

func (r *running) event() core.Event {
	r.t.Helper()
	select {
	case e := <-r.events:
		return e
	case <-time.After(wait):
		r.t.Fatal("no event from the backend")
		return nil
	}
}

func (r *running) added() core.QueueAdded {
	r.t.Helper()
	e, ok := r.event().(core.QueueAdded)
	if !ok {
		r.t.Fatalf("event %#v, want QueueAdded", e)
	}
	return e
}

func (r *running) noEvent(d time.Duration) {
	r.t.Helper()
	select {
	case e := <-r.events:
		r.t.Fatalf("unexpected event %#v", e)
	case <-time.After(d):
	}
}

// ---- a scripted shim, for testing the backend without the C library ----

type fakeShim struct {
	t    *testing.T
	c    *net.UnixConn
	mu   sync.Mutex
	seen []shimproto.Message // commands received, heartbeats left out
	// answer decides the reply to a command; nil means "ok". Returning a
	// zero Message means "do not answer".
	answer func(shimproto.Message) shimproto.Message
	hbs    int
	closed chan struct{}
}

func dial(t *testing.T, path string) *net.UnixConn {
	t.Helper()
	c, err := net.DialUnix("unixpacket", nil, &net.UnixAddr{Name: path, Net: "unixpacket"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c
}

func write(t *testing.T, c *net.UnixConn, m shimproto.Message) {
	t.Helper()
	b, err := m.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Write(b); err != nil {
		t.Fatalf("write %s: %v", m, err)
	}
}

func read(t *testing.T, c *net.UnixConn) (shimproto.Message, error) {
	t.Helper()
	buf := make([]byte, 1024)
	_ = c.SetReadDeadline(time.Now().Add(wait))
	n, err := c.Read(buf)
	if err != nil {
		return shimproto.Message{}, err
	}
	m, err := shimproto.Parse(buf[:n])
	if err != nil {
		t.Fatalf("the backend sent a malformed message %q", buf[:n])
	}
	return m, nil
}

// connectShim registers a scripted shim and starts answering commands.
func connectShim(t *testing.T, path string, tags ...string) (*fakeShim, shimproto.Message) {
	t.Helper()
	c := dial(t, path)
	write(t, c, shimproto.New(shimproto.VerbHello,
		append([]string{"v", "1", "pid", "1", "shim", "test"}, tags...)...))
	welcome, err := read(t, c)
	if err != nil || welcome.Verb != shimproto.VerbWelcome {
		t.Fatalf("no welcome: %s, %v", welcome, err)
	}
	s := &fakeShim{t: t, c: c, closed: make(chan struct{})}
	go func() {
		defer close(s.closed)
		buf := make([]byte, 1024)
		_ = c.SetReadDeadline(time.Time{})
		for {
			n, err := c.Read(buf)
			if err != nil {
				return
			}
			m, err := shimproto.Parse(buf[:n])
			if err != nil {
				t.Errorf("the backend sent a malformed message %q", buf[:n])
				continue
			}
			id, _ := m.Get("id")
			s.mu.Lock()
			if m.Verb == shimproto.VerbHeartbeat {
				s.hbs++
			} else {
				s.seen = append(s.seen, m)
			}
			answer := s.answer
			s.mu.Unlock()
			reply := shimproto.New(shimproto.VerbOK, "id", id, "groups", "1")
			if answer != nil && m.Verb != shimproto.VerbHeartbeat {
				reply = answer(m)
			}
			if reply.Verb != "" {
				if b, err := reply.Encode(); err == nil {
					_, _ = c.Write(b)
				}
			}
		}
	}()
	return s, welcome
}

func (s *fakeShim) setAnswer(f func(shimproto.Message) shimproto.Message) {
	s.mu.Lock()
	s.answer = f
	s.mu.Unlock()
}

func (s *fakeShim) commands() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]string, len(s.seen))
	for i, m := range s.seen {
		// Without the id, which is the backend's own business.
		kept := shimproto.Message{Verb: m.Verb}
		for _, f := range m.Fields {
			if f.Key != "id" {
				kept.Fields = append(kept.Fields, f)
			}
		}
		out[i] = kept.String()
	}
	return out
}

func (s *fakeShim) heartbeats() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.hbs
}

func (s *fakeShim) groups(gpu string, n int) {
	write(s.t, s.c, shimproto.New(shimproto.VerbGroups, "gpu", gpu, "n", strconv.Itoa(n)))
}

const gpuA, gpuB = "GPU-aaaa", "GPU-bbbb"

// ---- tests with the scripted shim ----

func TestRegisterAndCommands(t *testing.T) {
	r := start(t, Config{Lease: 2 * time.Second})
	s, welcome := connectShim(t, r.path, "pod", "pod-1", "container", "server", "claim", "chatbot-gpu")
	if v, _ := welcome.Get("lease_ms"); v != "2000" {
		t.Errorf("welcome %s, want lease_ms=2000", welcome)
	}

	r.noEvent(50 * time.Millisecond) // a process with no GPU queue is not a queue
	s.groups(gpuA, 1)
	add := r.added()
	q := add.Queue
	if q.GPU != gpuA || q.Process == 0 {
		t.Errorf("queue %+v", q)
	}
	want := core.ProcessInfo{PID: os.Getpid(), Pod: "pod-1", Container: "server", Claim: "chatbot-gpu"}
	if add.Process != want {
		// The PID is the kernel's (this test process), not the "1" in the hello.
		t.Errorf("process info %+v, want %+v", add.Process, want)
	}

	ctx := context.Background()
	if err := r.b.SetTimeslice(ctx, q, 11667*time.Microsecond); err != nil {
		t.Fatal(err)
	}
	if err := r.b.Pause(ctx, q); err != nil {
		t.Fatal(err)
	}
	if err := r.b.Resume(ctx, q); err != nil {
		t.Fatal(err)
	}
	if err := r.b.ClearTimeslice(ctx, q); err != nil {
		t.Fatal(err)
	}
	got := s.commands()
	wantCmds := []string{"ts gpu=GPU-aaaa us=11667", "pause gpu=GPU-aaaa", "resume gpu=GPU-aaaa", "ts gpu=GPU-aaaa us=0"}
	if len(got) != len(wantCmds) {
		t.Fatalf("commands %q, want %q", got, wantCmds)
	}
	for i := range wantCmds {
		if got[i] != wantCmds[i] {
			t.Errorf("command %d: %q, want %q", i, got[i], wantCmds[i])
		}
	}

	// More queues on the same GPU are the shim's business, not an event.
	s.groups(gpuA, 2)
	r.noEvent(50 * time.Millisecond)
	// A second GPU is a second queue of the same process.
	s.groups(gpuB, 1)
	if add2 := r.added(); add2.Queue != (core.QueueID{Process: q.Process, GPU: gpuB}) {
		t.Errorf("second queue %+v", add2.Queue)
	}
	s.groups(gpuA, 0)
	if e := r.event(); e != (core.QueueRemoved{Queue: q}) {
		t.Errorf("event %#v, want QueueRemoved for %s", e, q)
	}
	if err := r.b.Pause(ctx, q); !errors.Is(err, core.ErrUnknownQueue) {
		t.Errorf("Pause on a removed queue: %v", err)
	}
}

func TestCommandErrors(t *testing.T) {
	r := start(t, Config{})
	s, _ := connectShim(t, r.path)
	s.groups(gpuA, 1)
	q := r.added().Queue
	ctx := context.Background()

	s.setAnswer(func(m shimproto.Message) shimproto.Message {
		id, _ := m.Get("id")
		if m.Verb == shimproto.VerbTimeslice {
			return shimproto.New(shimproto.VerbErr, "id", id, "code", "readback", "status", "0xfffffff0", "groups", "0")
		}
		return shimproto.New(shimproto.VerbErr, "id", id, "code", "driver", "status", "0x21", "groups", "0")
	})
	err := r.b.SetTimeslice(ctx, q, 7*time.Millisecond)
	if !errors.Is(err, core.ErrNotEnforced) {
		t.Errorf("a turn length the driver did not keep: %v, want ErrNotEnforced", err)
	}
	err = r.b.Pause(ctx, q)
	var ce *CommandError
	if !errors.As(err, &ce) || ce.Code != "driver" || ce.Status != "0x21" || ce.Verb != "pause" {
		t.Errorf("a refused pause: %v", err)
	}
	if errors.Is(err, core.ErrNotEnforced) || errors.Is(err, core.ErrUnknownQueue) {
		t.Errorf("a driver error is neither of those: %v", err)
	}

	// Checked here, before anything is sent.
	for _, d := range []time.Duration{0, 50 * time.Microsecond, 2 * time.Second} {
		if err := r.b.SetTimeslice(ctx, q, d); !errors.Is(err, core.ErrUnsupported) {
			t.Errorf("SetTimeslice(%v): %v, want ErrUnsupported", d, err)
		}
	}
	if _, err := r.b.Usage(ctx, q); !errors.Is(err, core.ErrUnsupported) {
		t.Errorf("Usage: %v", err)
	}
	for _, bad := range []core.QueueID{{Process: 999, GPU: gpuA}, {Process: q.Process, GPU: "GPU-none"}} {
		if err := r.b.Pause(ctx, bad); !errors.Is(err, core.ErrUnknownQueue) {
			t.Errorf("Pause(%s): %v, want ErrUnknownQueue", bad, err)
		}
	}
	if n := len(s.commands()); n != 2 {
		t.Errorf("the shim saw %d commands, want only the 2 valid ones: %q", n, s.commands())
	}
}

func TestShimDisconnects(t *testing.T) {
	r := start(t, Config{})
	s, _ := connectShim(t, r.path)
	s.groups(gpuA, 1)
	s.groups(gpuB, 2)
	qa, qb := r.added().Queue, r.added().Queue
	_ = s.c.Close()
	got := map[core.Event]bool{r.event(): true, r.event(): true}
	if !got[core.QueueRemoved{Queue: qa}] || !got[core.QueueRemoved{Queue: qb}] {
		t.Errorf("events after a disconnect: %v", got)
	}
	if err := r.b.Pause(context.Background(), qa); !errors.Is(err, core.ErrUnknownQueue) {
		t.Errorf("Pause after a disconnect: %v", err)
	}
}

func TestLeaseRanOut(t *testing.T) {
	r := start(t, Config{})
	s, _ := connectShim(t, r.path)
	s.groups(gpuA, 1)
	q := r.added().Queue
	write(t, s.c, shimproto.New(shimproto.VerbReleased, "reason", "lease"))
	if e := r.event(); e != (core.QueueReset{Queue: q}) {
		t.Errorf("event %#v, want QueueReset", e)
	}
	// The queue is still there, and takes settings again.
	if err := r.b.Pause(context.Background(), q); err != nil {
		t.Error(err)
	}
}

func TestHeartbeats(t *testing.T) {
	r := start(t, Config{Lease: 200 * time.Millisecond, Heartbeat: 20 * time.Millisecond})
	s, _ := connectShim(t, r.path)
	time.Sleep(300 * time.Millisecond)
	if n := s.heartbeats(); n < 5 {
		t.Errorf("%d heartbeats in 300 ms at one per 20 ms", n)
	}
}

// A shim that stops answering is dropped: what it did is not known, and
// dropping it makes it undo everything.
func TestSilentShimIsDropped(t *testing.T) {
	r := start(t, Config{CommandTimeout: 100 * time.Millisecond, Lease: time.Minute, Heartbeat: 30 * time.Second})
	s, _ := connectShim(t, r.path)
	s.groups(gpuA, 1)
	q := r.added().Queue
	s.setAnswer(func(shimproto.Message) shimproto.Message { return shimproto.Message{} })

	if err := r.b.Pause(context.Background(), q); err == nil {
		t.Fatal("Pause with no answer returned nil")
	}
	select {
	case <-s.closed:
	case <-time.After(wait):
		t.Fatal("the silent shim was not disconnected")
	}
	if e := r.event(); e != (core.QueueRemoved{Queue: q}) {
		t.Errorf("event %#v, want QueueRemoved", e)
	}
}

// A late answer to a command that was given up on must not be taken as the
// answer to the next one.
func TestLateReplyIsSkipped(t *testing.T) {
	r := start(t, Config{Lease: time.Minute, Heartbeat: 30 * time.Second})
	s, _ := connectShim(t, r.path)
	s.groups(gpuA, 1)
	q := r.added().Queue

	release := make(chan struct{})
	s.setAnswer(func(m shimproto.Message) shimproto.Message {
		id, _ := m.Get("id")
		if m.Verb == shimproto.VerbPause {
			<-release // answer the pause late, as an error
			return shimproto.New(shimproto.VerbErr, "id", id, "code", "driver")
		}
		return shimproto.New(shimproto.VerbOK, "id", id, "groups", "1")
	})
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if err := r.b.Pause(ctx, q); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Pause: %v, want the context's deadline", err)
	}
	close(release)
	if err := r.b.Resume(context.Background(), q); err != nil {
		t.Errorf("Resume took the late pause error as its own answer: %v", err)
	}
}

func TestRefusesOtherVersions(t *testing.T) {
	r := start(t, Config{})
	for _, hello := range []shimproto.Message{
		shimproto.New(shimproto.VerbHello, "v", "2", "pid", "1"),
		shimproto.New(shimproto.VerbHello, "pid", "1"),
	} {
		c := dial(t, r.path)
		write(t, c, hello)
		m, err := read(t, c)
		if err != nil || m.Verb != shimproto.VerbBye {
			t.Errorf("hello %q: got %s, %v; want bye", hello, m, err)
		}
		if _, err := read(t, c); err == nil {
			t.Errorf("hello %q: the connection stayed open", hello)
		}
	}
	// Not a hello at all: dropped without a word.
	c := dial(t, r.path)
	write(t, c, shimproto.New(shimproto.VerbPause, "id", "1"))
	if m, err := read(t, c); err == nil {
		t.Errorf("a non-hello got an answer: %s", m)
	}
	r.noEvent(20 * time.Millisecond)
}

func TestStopDropsShims(t *testing.T) {
	r := start(t, Config{})
	s, _ := connectShim(t, r.path)
	s.groups(gpuA, 1)
	q := r.added().Queue
	silent := dial(t, r.path) // connected, never says hello
	r.stop()
	select {
	case <-s.closed:
	case <-time.After(wait):
		t.Error("stopping the backend did not disconnect the shim")
	}
	if _, err := read(t, silent); err == nil {
		t.Error("stopping the backend left a half-open connection")
	}
	if e := r.event(); e != (core.QueueRemoved{Queue: q}) {
		t.Errorf("event %#v, want QueueRemoved", e)
	}
}

func TestSocketTakeover(t *testing.T) {
	path := shimtest.SockPath(t)
	r := start(t, Config{SocketPath: path})

	// A second agent on the same socket must refuse to start.
	b2, err := New(Config{SocketPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if err := b2.Run(context.Background(), func(core.Event) {}); err == nil {
		t.Fatal("a second backend took over a live socket")
	}
	if _, w := connectShim(t, path); w.Verb != shimproto.VerbWelcome {
		t.Error("the first backend stopped serving")
	}
	r.stop()

	// A socket file left behind by a dead agent is replaced.
	l, err := net.ListenUnix("unixpacket", &net.UnixAddr{Name: path, Net: "unixpacket"})
	if err != nil {
		t.Fatal(err)
	}
	l.SetUnlinkOnClose(false)
	_ = l.Close()
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("the stale socket is not there: %v", err)
	}
	r2 := start(t, Config{SocketPath: path})
	if _, w := connectShim(t, r2.path); w.Verb != shimproto.VerbWelcome {
		t.Error("the backend did not take over the stale socket")
	}
	if fi, err := os.Stat(path); err != nil || fi.Mode().Perm() != 0o666 {
		t.Errorf("socket mode %v, %v; apps of any user must be able to connect", fi.Mode().Perm(), err)
	}

	// Something that is not a socket is left alone.
	file := path + ".txt"
	if err := os.WriteFile(file, []byte("keep"), 0o644); err != nil {
		t.Fatal(err)
	}
	b3, _ := New(Config{SocketPath: file})
	if err := b3.Run(context.Background(), func(core.Event) {}); err == nil {
		t.Error("the backend replaced a regular file")
	}
	if b, _ := os.ReadFile(file); string(b) != "keep" {
		t.Error("the regular file was changed")
	}
}

// ---- tests with the real shim library (skipped unless it is built) ----

func TestRealShim(t *testing.T) {
	r := start(t, Config{})
	a := shimtest.Start(t, r.path, "DYNAGPU_POD_UID=pod-7")
	a.Do("ctx 0")

	add := r.added()
	q := add.Queue
	if q.GPU != "GPU-fake-0" || add.Process.PID != a.Pid() || add.Process.Pod != "pod-7" {
		t.Errorf("queue %+v, process %+v", q, add.Process)
	}

	ctx := context.Background()
	if err := r.b.SetTimeslice(ctx, q, 11667*time.Microsecond); err != nil {
		t.Fatal(err)
	}
	if err := r.b.Pause(ctx, q); err != nil {
		t.Fatal(err)
	}
	s := a.Driver()
	if n, _ := s.PausedChannels(0); s.TS[shimtest.ComputeGroup(0)] != 11667 || n != 8 {
		t.Errorf("driver: timeslice %d, %d of 8 channels paused", s.TS[shimtest.ComputeGroup(0)], n)
	}
	if err := r.b.Resume(ctx, q); err != nil {
		t.Fatal(err)
	}
	if err := r.b.ClearTimeslice(ctx, q); err != nil {
		t.Fatal(err)
	}
	s = a.Driver()
	if n, _ := s.PausedChannels(0); s.TS[shimtest.ComputeGroup(0)] != shimtest.AppTS || n != 0 {
		t.Errorf("driver after clearing: timeslice %d, %d channels paused", s.TS[shimtest.ComputeGroup(0)], n)
	}

	a.Do("free 0")
	if e := r.event(); e != (core.QueueRemoved{Queue: q}) {
		t.Errorf("event %#v, want QueueRemoved", e)
	}
	if s := a.Driver(); s.Errors != 0 {
		t.Errorf("the driver refused %d calls", s.Errors)
	}
}

// Heartbeats keep a short lease alive for many times its length.
func TestRealShimLeaseIsKeptAlive(t *testing.T) {
	r := start(t, Config{Lease: 200 * time.Millisecond, Heartbeat: 40 * time.Millisecond})
	a := shimtest.Start(t, r.path)
	a.Do("ctx 0")
	q := r.added().Queue
	if err := r.b.Pause(context.Background(), q); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 20; i++ { // 1 s: five leases
		time.Sleep(50 * time.Millisecond)
		if n, _ := a.Driver().PausedChannels(0); n != 8 {
			t.Fatalf("after %d ms: %d of 8 channels paused", (i+1)*50, n)
		}
	}
	r.noEvent(0)
}

// Fail open: the agent stops, and the app goes back to normal by itself.
func TestRealShimBackendStops(t *testing.T) {
	r := start(t, Config{})
	a := shimtest.Start(t, r.path)
	a.Do("ctx 0")
	q := r.added().Queue
	ctx := context.Background()
	if err := r.b.SetTimeslice(ctx, q, 7*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	if err := r.b.Pause(ctx, q); err != nil {
		t.Fatal(err)
	}
	began := time.Now()
	r.stop()
	a.Eventually("resumed, with the app's own timeslice back", func(s shimtest.DriverState) bool {
		n, _ := s.PausedChannels(0)
		return n == 0 && s.TS[shimtest.ComputeGroup(0)] == shimtest.AppTS
	})
	if d := time.Since(began); d > time.Second {
		t.Errorf("took %v to fail open, want under 1 s", d)
	}
	a.Quit()
}
