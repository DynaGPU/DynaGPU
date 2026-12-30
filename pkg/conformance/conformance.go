// Package conformance checks that a backend keeps the promises of
// core.Backend. Every backend runs the same tests, so the core can rely on
// them whatever the vendor.
//
// A backend's own test package calls Run with a way to make the backend
// and to start apps on it:
//
//	func TestConformance(t *testing.T) {
//		conformance.Run(t, conformance.Target{GPUs: 2, New: newInstance})
//	}
//
// The same tests run against a fake driver in CI and against real GPUs by
// hand: see docs/conformance.md.
package conformance

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// Wait is how long anything may take before a test fails.
const Wait = 10 * time.Second

// Settle is how long an app may take to be back to normal after the
// backend stopped. It is well under any safety lease: a backend that
// leaves this to the lease fails.
const Settle = 500 * time.Millisecond

// Target is the backend under test.
type Target struct {
	// GPUs is how many GPUs apps can be started on, at least 1. Tests that
	// need two are skipped with one.
	GPUs int
	// New makes a fresh backend. It is called once for every test, and
	// must clean up after itself with t.Cleanup.
	New func(t *testing.T) Instance
}

// Instance is one backend and a way to put apps on it.
type Instance struct {
	Backend core.Backend
	// StartApp starts a new app process that uses GPU number gpu, counted
	// from 0, for compute. It is called while the backend runs.
	StartApp func(t *testing.T, gpu int) App
}

// App is a running app.
type App interface {
	// Stop ends the app as an app ends by itself.
	Stop(t *testing.T)
	// State reports what the GPU itself holds for the app's compute queue:
	// its turn length, and whether it is paused. seen is false when the
	// target has no way to look, as on a real GPU; the tests then only
	// check what the backend answers.
	State() (timeslice time.Duration, paused bool, seen bool)
}

// Run runs every test against the target.
func Run(t *testing.T, target Target) {
	if target.GPUs < 1 || target.New == nil {
		t.Fatal("conformance: Target needs GPUs >= 1 and New")
	}
	// Does the backend work here at all? One that says "not supported"
	// keeps its promise by saying so; there is nothing more to check.
	caps, err := target.New(t).Backend.Probe(context.Background())
	if err != nil {
		if !errors.Is(err, core.ErrUnsupported) {
			t.Fatalf("Probe failed with an error that does not wrap core.ErrUnsupported: %v", err)
		}
		t.Skipf("the backend does not support this node, and says so: %v", err)
	}
	for _, tc := range []struct {
		name string
		gpus int
		run  func(*testing.T, *session)
	}{
		{"Probe", 1, testProbe},
		{"QueuesComeAndGo", 1, testLifecycle},
		{"GPUsHaveDifferentNames", 2, testGPUNames},
		{"Timeslice", 1, testTimeslice},
		{"TimesliceOutOfRange", 1, testTimesliceRange},
		{"PauseAndResume", 1, testPause},
		{"OneAppDoesNotChangeAnother", 1, testIndependent},
		{"UnknownQueue", 1, testUnknown},
		{"Usage", 1, testUsage},
		{"CancelledCall", 1, testCancelled},
		{"ManyCallsAtOnce", 1, testConcurrent},
		{"StopPutsEverythingBack", 1, testStop},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.gpus > target.GPUs {
				t.Skipf("needs %d GPUs, the target has %d", tc.gpus, target.GPUs)
			}
			tc.run(t, start(t, target, caps))
		})
	}
}

// session is one running backend.
type session struct {
	t      *testing.T
	in     Instance
	b      core.Backend
	caps   core.Capabilities
	events chan core.Event
	cancel context.CancelFunc
	done   chan error
}

func start(t *testing.T, target Target, caps core.Capabilities) *session {
	t.Helper()
	in := target.New(t)
	s := &session{t: t, in: in, b: in.Backend, caps: caps, events: make(chan core.Event, 256), done: make(chan error, 1)}
	ctx, cancel := context.WithCancel(context.Background())
	s.cancel = cancel
	go func() {
		s.done <- s.b.Run(ctx, func(ev core.Event) {
			select {
			case s.events <- ev:
			default: // a test that does not read its events must not block the backend
			}
		})
	}()
	t.Cleanup(func() { _ = s.stop() })
	return s
}

// stop ends Run and returns what it returned. It may be called twice.
func (s *session) stop() error {
	s.t.Helper()
	if s.cancel == nil {
		return nil
	}
	s.cancel()
	s.cancel = nil
	select {
	case err := <-s.done:
		return err
	case <-time.After(Wait):
		s.t.Fatal("Run did not return after its context was cancelled")
		return nil
	}
}

// app starts an app and waits for the backend to report its queue.
func (s *session) app(gpu int) (App, core.QueueAdded) {
	s.t.Helper()
	// The backend may still be starting: an app can only attach once it
	// serves. StartApp is expected to wait or retry by itself.
	a := s.in.StartApp(s.t, gpu)
	for {
		select {
		case ev := <-s.events:
			if added, ok := ev.(core.QueueAdded); ok {
				return a, added
			}
		case <-time.After(Wait):
			s.t.Fatal("no QueueAdded after an app started using the GPU")
		}
	}
}

func (s *session) removed(q core.QueueID) {
	s.t.Helper()
	for {
		select {
		case ev := <-s.events:
			if r, ok := ev.(core.QueueRemoved); ok && r.Queue == q {
				return
			}
		case <-time.After(Wait):
			s.t.Fatalf("no QueueRemoved for %s after its app ended", q)
		}
	}
}

// turn is a turn length the backend takes, different for different n.
func (s *session) turn(n int) time.Duration {
	lo, hi := s.caps.MinTimeslice, s.caps.MaxTimeslice
	d := lo + time.Duration(n+1)*(hi-lo)/16
	return d.Truncate(time.Microsecond)
}

func (s *session) needTimeslice() {
	s.t.Helper()
	if !s.caps.WeightedTimeslice {
		s.t.Skip("the backend does not set turn lengths")
	}
}

var ctx = context.Background()

// expect checks what the GPU holds for an app, where the target can look.
func expect(t *testing.T, when string, a App, timeslice time.Duration, paused bool) {
	t.Helper()
	ts, p, seen := a.State()
	if !seen {
		return
	}
	if ts != timeslice || p != paused {
		t.Errorf("%s: the GPU holds turn %v, paused %v; want turn %v, paused %v", when, ts, p, timeslice, paused)
	}
}

func testProbe(t *testing.T, s *session) {
	again, err := s.b.Probe(ctx)
	if err != nil || again != s.caps {
		t.Errorf("Probe gave a different answer the second time: %+v, %v; first %+v", again, err, s.caps)
	}
	if s.b.Name() == "" {
		t.Error("Name is empty")
	}
	c := s.caps
	if c.WeightedTimeslice && (c.MinTimeslice <= 0 || c.MaxTimeslice < c.MinTimeslice) {
		t.Errorf("a backend that sets turn lengths must say which it takes: %v to %v", c.MinTimeslice, c.MaxTimeslice)
	}
	if c.MidKernelPreempt && !c.PauseResume {
		t.Error("MidKernelPreempt without PauseResume makes no sense")
	}
}

func testLifecycle(t *testing.T, s *session) {
	a1, q1 := s.app(0)
	a2, q2 := s.app(0)
	if q1.Queue.GPU == "" {
		t.Error("QueueAdded names no GPU")
	}
	if q1.Queue.Process == q2.Queue.Process {
		t.Errorf("two app processes got the same ProcessID %d", q1.Queue.Process)
	}
	if q1.Queue.GPU != q2.Queue.GPU {
		t.Errorf("two apps on the same GPU were reported on %q and %q", q1.Queue.GPU, q2.Queue.GPU)
	}
	// Nothing is enforced on a new queue until the core asks.
	if _, paused, seen := a1.State(); seen && paused {
		t.Error("a new queue is paused before anything was asked")
	}
	a1.Stop(t)
	s.removed(q1.Queue)
	// The other app is still there, and can still be set.
	if s.caps.WeightedTimeslice {
		if err := s.b.SetTimeslice(ctx, q2.Queue, s.turn(1)); err != nil {
			t.Errorf("after another app ended, SetTimeslice on the one that is left: %v", err)
		}
		if err := s.b.SetTimeslice(ctx, q1.Queue, s.turn(1)); !errors.Is(err, core.ErrUnknownQueue) {
			t.Errorf("SetTimeslice on a queue that is gone: %v, want core.ErrUnknownQueue", err)
		}
	}
	a2.Stop(t)
	s.removed(q2.Queue)
	// A process that comes later is a new process.
	_, q3 := s.app(0)
	if q3.Queue.Process == q1.Queue.Process || q3.Queue.Process == q2.Queue.Process {
		t.Errorf("ProcessID %d was used again; it must be unique for the life of the backend", q3.Queue.Process)
	}
}

func testGPUNames(t *testing.T, s *session) {
	_, q0 := s.app(0)
	_, q1 := s.app(1)
	if q0.Queue.GPU == q1.Queue.GPU {
		t.Errorf("apps on two GPUs were both reported on %q", q0.Queue.GPU)
	}
}

func testTimeslice(t *testing.T, s *session) {
	s.needTimeslice()
	a, q := s.app(0)
	own, _, _ := a.State()
	for n := 0; n < 3; n++ {
		d := s.turn(n)
		if err := s.b.SetTimeslice(ctx, q.Queue, d); err != nil {
			t.Fatalf("SetTimeslice(%v): %v", d, err)
		}
		// "They return once the setting is in force": no waiting here.
		expect(t, fmt.Sprintf("right after SetTimeslice(%v)", d), a, d, false)
	}
	for _, d := range []time.Duration{s.caps.MinTimeslice, s.caps.MaxTimeslice} {
		if err := s.b.SetTimeslice(ctx, q.Queue, d); err != nil {
			t.Errorf("SetTimeslice(%v), a limit the backend said it takes: %v", d, err)
		}
		expect(t, fmt.Sprintf("right after SetTimeslice(%v)", d), a, d, false)
	}
	if err := s.b.ClearTimeslice(ctx, q.Queue); err != nil {
		t.Fatalf("ClearTimeslice: %v", err)
	}
	expect(t, "right after ClearTimeslice", a, own, false)
	if err := s.b.ClearTimeslice(ctx, q.Queue); err != nil {
		t.Errorf("ClearTimeslice a second time: %v", err)
	}
}

func testTimesliceRange(t *testing.T, s *session) {
	s.needTimeslice()
	a, q := s.app(0)
	if err := s.b.SetTimeslice(ctx, q.Queue, s.turn(2)); err != nil {
		t.Fatal(err)
	}
	bad := []time.Duration{s.caps.MaxTimeslice + time.Millisecond, 2 * s.caps.MaxTimeslice}
	if s.caps.MinTimeslice > time.Microsecond {
		bad = append(bad, s.caps.MinTimeslice-time.Microsecond)
	}
	for _, d := range bad {
		if err := s.b.SetTimeslice(ctx, q.Queue, d); err == nil {
			t.Errorf("SetTimeslice(%v) was accepted; the backend takes %v to %v", d, s.caps.MinTimeslice, s.caps.MaxTimeslice)
		}
		expect(t, fmt.Sprintf("after a refused SetTimeslice(%v)", d), a, s.turn(2), false)
	}
}

func testPause(t *testing.T, s *session) {
	a, q := s.app(0)
	if !s.caps.PauseResume {
		// It never fakes it.
		if err := s.b.Pause(ctx, q.Queue); !errors.Is(err, core.ErrUnsupported) {
			t.Errorf("Pause on a backend without PauseResume: %v, want core.ErrUnsupported", err)
		}
		if _, paused, seen := a.State(); seen && paused {
			t.Error("the queue is paused though the backend says it cannot pause")
		}
		return
	}
	turn, _, _ := a.State()
	if s.caps.WeightedTimeslice {
		turn = s.turn(1)
		if err := s.b.SetTimeslice(ctx, q.Queue, turn); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < 3; i++ {
		if err := s.b.Pause(ctx, q.Queue); err != nil {
			t.Fatalf("Pause: %v", err)
		}
		expect(t, "right after Pause", a, turn, true)
		// Pausing what is paused, and resuming what runs, is not an error:
		// the core may repeat itself after a lost answer.
		if err := s.b.Pause(ctx, q.Queue); err != nil {
			t.Errorf("Pause of a paused queue: %v", err)
		}
		expect(t, "after a second Pause", a, turn, true)
		if err := s.b.Resume(ctx, q.Queue); err != nil {
			t.Fatalf("Resume: %v", err)
		}
		expect(t, "right after Resume", a, turn, false)
		if err := s.b.Resume(ctx, q.Queue); err != nil {
			t.Errorf("Resume of a running queue: %v", err)
		}
	}
	// A turn length set while paused holds after the resume.
	if s.caps.WeightedTimeslice {
		if err := s.b.Pause(ctx, q.Queue); err != nil {
			t.Fatal(err)
		}
		if err := s.b.SetTimeslice(ctx, q.Queue, s.turn(3)); err != nil {
			t.Fatalf("SetTimeslice on a paused queue: %v", err)
		}
		expect(t, "after SetTimeslice on a paused queue", a, s.turn(3), true)
		if err := s.b.Resume(ctx, q.Queue); err != nil {
			t.Fatal(err)
		}
		expect(t, "after resuming it", a, s.turn(3), false)
	}
}

func testIndependent(t *testing.T, s *session) {
	a1, q1 := s.app(0)
	a2, q2 := s.app(0)
	own, _, _ := a2.State()
	if s.caps.WeightedTimeslice {
		if err := s.b.SetTimeslice(ctx, q1.Queue, s.turn(4)); err != nil {
			t.Fatal(err)
		}
	}
	if s.caps.PauseResume {
		if err := s.b.Pause(ctx, q1.Queue); err != nil {
			t.Fatal(err)
		}
	}
	expect(t, "after settings on another app", a2, own, false)
	// And the first app going away does not touch the second either.
	if s.caps.WeightedTimeslice {
		if err := s.b.SetTimeslice(ctx, q2.Queue, s.turn(5)); err != nil {
			t.Fatal(err)
		}
		own = s.turn(5)
	}
	a1.Stop(t)
	s.removed(q1.Queue)
	expect(t, "after another app ended", a2, own, false)
}

func testUnknown(t *testing.T, s *session) {
	_, q := s.app(0)
	for name, other := range map[string]core.QueueID{
		"a process that never was":       {Process: q.Queue.Process + 1000000, GPU: q.Queue.GPU},
		"a GPU the process does not use": {Process: q.Queue.Process, GPU: q.Queue.GPU + "-no-such-gpu"},
	} {
		calls := map[string]error{"ClearTimeslice": s.b.ClearTimeslice(ctx, other)}
		if s.caps.WeightedTimeslice {
			calls["SetTimeslice"] = s.b.SetTimeslice(ctx, other, s.turn(0))
		}
		if s.caps.PauseResume {
			calls["Pause"], calls["Resume"] = s.b.Pause(ctx, other), s.b.Resume(ctx, other)
		}
		if s.caps.PerQueueUsage {
			_, calls["Usage"] = s.b.Usage(ctx, other)
		}
		for call, err := range calls {
			if !errors.Is(err, core.ErrUnknownQueue) {
				t.Errorf("%s for %s: %v, want core.ErrUnknownQueue", call, name, err)
			}
		}
	}
}

func testUsage(t *testing.T, s *session) {
	_, q := s.app(0)
	first, err := s.b.Usage(ctx, q.Queue)
	if !s.caps.PerQueueUsage {
		if !errors.Is(err, core.ErrUnsupported) {
			t.Errorf("Usage on a backend without PerQueueUsage: %v, want core.ErrUnsupported", err)
		}
		return
	}
	if err != nil || first < 0 {
		t.Fatalf("Usage: %v, %v", first, err)
	}
	if second, err := s.b.Usage(ctx, q.Queue); err != nil || second < first {
		t.Errorf("Usage went from %v to %v (%v): GPU time had cannot shrink", first, second, err)
	}
}

func testCancelled(t *testing.T, s *session) {
	s.needTimeslice()
	a, q := s.app(0)
	if err := s.b.SetTimeslice(ctx, q.Queue, s.turn(1)); err != nil {
		t.Fatal(err)
	}
	gone, cancel := context.WithCancel(ctx)
	cancel()
	began := time.Now()
	if err := s.b.SetTimeslice(gone, q.Queue, s.turn(2)); err == nil {
		// Allowed only if it really took effect.
		expect(t, "after a SetTimeslice with a cancelled context that reported success", a, s.turn(2), false)
	}
	if d := time.Since(began); d > time.Second {
		t.Errorf("a call with a cancelled context took %v", d)
	}
	// The queue is still usable.
	if err := s.b.SetTimeslice(ctx, q.Queue, s.turn(3)); err != nil {
		t.Errorf("SetTimeslice after a cancelled call: %v", err)
	}
	expect(t, "after it", a, s.turn(3), false)
}

func testConcurrent(t *testing.T, s *session) {
	s.needTimeslice()
	apps := make([]App, 3)
	queues := make([]core.QueueID, 3)
	for i := range apps {
		var q core.QueueAdded
		apps[i], q = s.app(0)
		queues[i] = q.Queue
	}
	var wg sync.WaitGroup
	errs := make(chan error, 256)
	for i, q := range queues {
		for g := 0; g < 4; g++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for n := 0; n < 10; n++ {
					if err := s.b.SetTimeslice(ctx, q, s.turn((i+g+n)%8)); err != nil {
						errs <- fmt.Errorf("set timeslice on %s: %w", q, err)
					}
					if s.caps.PauseResume && g == 0 {
						if err := s.b.Pause(ctx, q); err != nil {
							errs <- fmt.Errorf("pause on %s: %w", q, err)
						}
						if err := s.b.Resume(ctx, q); err != nil {
							errs <- fmt.Errorf("resume on %s: %w", q, err)
						}
					}
				}
			}()
		}
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	// Whatever order they ran in, the last word on each queue holds.
	for i, q := range queues {
		if err := s.b.SetTimeslice(ctx, q, s.turn(9+i)); err != nil {
			t.Fatal(err)
		}
		expect(t, "after many calls at once", apps[i], s.turn(9+i), false)
	}
}

func testStop(t *testing.T, s *session) {
	a, q := s.app(0)
	own, _, _ := a.State()
	if s.caps.WeightedTimeslice {
		if err := s.b.SetTimeslice(ctx, q.Queue, s.turn(6)); err != nil {
			t.Fatal(err)
		}
	}
	if s.caps.PauseResume {
		if err := s.b.Pause(ctx, q.Queue); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.stop(); err != nil {
		t.Errorf("Run returned %v after its context was cancelled, want nil", err)
	}
	// Run has let go of every queue. The app's side may need a moment to
	// see that, but not as long as a safety lease.
	var ts time.Duration
	var paused bool
	for deadline := time.Now().Add(Settle); ; time.Sleep(time.Millisecond) {
		var seen bool
		if ts, paused, seen = a.State(); !seen || (ts == own && !paused) {
			return
		}
		if time.Now().After(deadline) {
			break
		}
	}
	t.Errorf("%v after Run returned the GPU still holds turn %v, paused %v; want the app's own turn %v, running",
		Settle, ts, paused, own)
}
