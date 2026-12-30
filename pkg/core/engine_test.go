package core_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/backend/fake"
	"github.com/DynaGPU/DynaGPU/pkg/core"
)

const wait = 5 * time.Second

func us(n int) time.Duration { return time.Duration(n) * time.Microsecond }

func queue(proc int, gpu string) core.QueueID {
	return core.QueueID{Process: core.ProcessID(proc), GPU: gpu}
}

// byClaim gives each process the share its claim name maps to.
func byClaim(shares map[string]int) core.ShareFunc {
	return func(_ core.QueueID, p core.ProcessInfo) (int, bool) {
		s, ok := shares[p.Claim]
		return s, ok
	}
}

type harness struct {
	t    *testing.T
	b    *fake.Backend
	e    *core.Engine
	stop func() error
}

func startEngine(t *testing.T, shares core.ShareFunc) *harness {
	t.Helper()
	return startEngineWith(t, fake.New(), core.EngineConfig{Shares: shares})
}

func startEngineWith(t *testing.T, b *fake.Backend, cfg core.EngineConfig) *harness {
	t.Helper()
	cfg.RetryMin, cfg.RetryMax = 20*time.Millisecond, 80*time.Millisecond
	if cfg.Logger == nil {
		cfg.Logger = slog.New(slog.NewTextHandler(io.Discard, nil))
	}
	e, err := core.NewEngine(b, cfg)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- e.Run(ctx) }()
	h := &harness{t: t, b: b, e: e}
	stopped := false
	h.stop = func() error {
		if stopped {
			return nil
		}
		stopped = true
		cancel()
		select {
		case err := <-done:
			return err
		case <-time.After(wait):
			t.Fatal("Run did not return after cancel")
			return nil
		}
	}
	t.Cleanup(func() {
		if err := h.stop(); err != nil {
			t.Errorf("Run: %v", err)
		}
	})
	h.eventually("the backend is running", b.Running)
	return h
}

func (h *harness) eventually(what string, cond func() bool) {
	h.t.Helper()
	for deadline := time.Now().Add(wait); !cond(); time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			h.t.Fatalf("never happened: %s\ncalls: %v\nstatus: %+v", what, h.b.Calls(), h.e.Snapshot())
		}
	}
}

func (h *harness) add(proc int, gpu, claim string) core.QueueID {
	q := queue(proc, gpu)
	h.b.Emit(core.QueueAdded{Queue: q, Process: core.ProcessInfo{PID: 1000 + proc, Claim: claim}})
	return q
}

// turns waits until the backend holds exactly these turn lengths.
func (h *harness) turns(want map[core.QueueID]time.Duration) {
	h.t.Helper()
	h.eventually(fmt.Sprintf("turns %v", want), func() bool {
		for q, d := range want {
			if s, ok := h.b.State(q); !ok || s.Timeslice != d {
				return false
			}
		}
		return true
	})
}

// calls returns the control calls made so far as strings like "ts proc-1@GPU-0 7ms".
func (h *harness) calls() []string {
	var out []string
	for _, c := range h.b.Calls() {
		out = append(out, c.String())
	}
	return out
}

func TestEngineAppliesShares(t *testing.T) {
	h := startEngine(t, byClaim(map[string]int{"chatbot": 70, "report": 30}))

	// One app alone gets the whole cycle.
	chat := h.add(1, "GPU-0", "chatbot")
	h.turns(map[core.QueueID]time.Duration{chat: us(10000)})

	// The second app arrives: both are replanned.
	report := h.add(2, "GPU-0", "report")
	h.turns(map[core.QueueID]time.Duration{chat: us(11667), report: us(5000)})

	st := h.e.Snapshot()
	if len(st) != 1 || st[0].GPU != "GPU-0" || st[0].TotalShare != 100 || st[0].Overcommitted ||
		st[0].Cycle != us(16667) || len(st[0].Queues) != 2 {
		t.Fatalf("status %+v", st)
	}
	if q := st[0].Queues[0]; q.Queue != chat || !q.Managed || q.Share != 70 || q.Want != us(11667) ||
		q.Applied != us(11667) || q.Err != nil || q.Process.PID != 1001 {
		t.Errorf("chatbot status %+v", q)
	}

	// The chatbot leaves: the report job is alone and gets the whole cycle.
	h.b.Emit(core.QueueRemoved{Queue: chat})
	h.turns(map[core.QueueID]time.Duration{report: us(10000)})

	want := []string{
		"ts proc-1@GPU-0 10ms",
		"ts proc-1@GPU-0 11.667ms", "ts proc-2@GPU-0 5ms", // in either order
		"ts proc-2@GPU-0 10ms",
	}
	got := h.calls()
	if len(got) == len(want) && got[1] == want[2] && got[2] == want[1] {
		got[1], got[2] = got[2], got[1]
	}
	if strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Errorf("calls %q, want %q", got, want)
	}
}

// A change only touches the queues whose turn really changes.
func TestEngineOnlySendsChanges(t *testing.T) {
	h := startEngine(t, byClaim(map[string]int{"a": 50, "b": 25, "c": 25}))
	a := h.add(1, "GPU-0", "a")
	b := h.add(2, "GPU-0", "b")
	h.turns(map[core.QueueID]time.Duration{a: us(10000), b: us(5000)})
	before := len(h.calls())

	c := h.add(3, "GPU-0", "c") // 50/25/25: a and b keep 10 ms and 5 ms
	h.turns(map[core.QueueID]time.Duration{a: us(10000), b: us(5000), c: us(5000)})
	if extra := h.calls()[before:]; len(extra) != 1 || extra[0] != "ts proc-3@GPU-0 5ms" {
		t.Errorf("calls after the third app: %q, want only its own", extra)
	}
}

func TestEngineGPUsAreIndependent(t *testing.T) {
	h := startEngine(t, byClaim(map[string]int{"big": 90, "small": 10}))
	a0 := h.add(1, "GPU-0", "big")
	b0 := h.add(2, "GPU-0", "small")
	a1 := h.add(1, "GPU-1", "big") // the same process on a second GPU, alone there
	h.turns(map[core.QueueID]time.Duration{a0: us(45000), b0: us(5000), a1: us(10000)})
	if st := h.e.Snapshot(); len(st) != 2 || st[0].GPU != "GPU-0" || st[1].GPU != "GPU-1" ||
		len(st[1].Queues) != 1 {
		t.Errorf("status %+v", st)
	}
}

// Apps with no share are left alone, and do not count in the plan.
func TestEngineUnmanagedQueues(t *testing.T) {
	h := startEngine(t, byClaim(map[string]int{"chatbot": 70, "zero": 0}))
	chat := h.add(1, "GPU-0", "chatbot")
	other := h.add(2, "GPU-0", "something-else")
	zero := h.add(3, "GPU-0", "zero") // a rule with share 0 is "do not manage" too
	h.turns(map[core.QueueID]time.Duration{chat: us(10000)})
	time.Sleep(50 * time.Millisecond)
	for _, c := range h.calls() {
		if !strings.Contains(c, "proc-1@") {
			t.Errorf("an unmanaged queue was touched: %s", c)
		}
	}
	for _, q := range []core.QueueID{other, zero} {
		if s, _ := h.b.State(q); s.Timeslice != 0 {
			t.Errorf("%s has timeslice %v", q, s.Timeslice)
		}
	}
	st := h.e.Snapshot()[0]
	if st.TotalShare != 70 || len(st.Queues) != 3 || st.Queues[1].Managed || st.Queues[2].Managed {
		t.Errorf("status %+v", st)
	}
}

// New share rules replan everything; an app that loses its rule gets its
// own turn length back.
func TestEngineSetShares(t *testing.T) {
	h := startEngine(t, byClaim(map[string]int{"chatbot": 70, "report": 30}))
	chat := h.add(1, "GPU-0", "chatbot")
	report := h.add(2, "GPU-0", "report")
	h.turns(map[core.QueueID]time.Duration{chat: us(11667), report: us(5000)})

	h.e.SetShares(byClaim(map[string]int{"chatbot": 50, "report": 50}))
	h.turns(map[core.QueueID]time.Duration{chat: us(5000), report: us(5000)})

	h.e.SetShares(byClaim(map[string]int{"chatbot": 50}))
	h.turns(map[core.QueueID]time.Duration{chat: us(10000), report: 0})
	got := h.calls()
	if !strings.Contains(strings.Join(got[len(got)-2:], "\n"), "clear-ts proc-2@GPU-0") {
		t.Errorf("the app that lost its rule was not cleared: %q", got)
	}
}

// A backend that dropped its settings (a lease ran out) gets them again.
// A ShareFunc whose answers change by themselves (a claim was allocated,
// say) takes effect on Replan.
func TestEngineReplan(t *testing.T) {
	var mu sync.Mutex
	share := 0
	h := startEngine(t, func(core.QueueID, core.ProcessInfo) (int, bool) {
		mu.Lock()
		defer mu.Unlock()
		return share, share > 0
	})
	a, b := h.add(1, "GPU-0", ""), h.add(2, "GPU-0", "")
	time.Sleep(30 * time.Millisecond)
	if n := len(h.calls()); n != 0 {
		t.Fatalf("%d calls before any share is known", n)
	}
	mu.Lock()
	share = 50
	mu.Unlock()
	h.e.Replan()
	h.turns(map[core.QueueID]time.Duration{a: us(5000), b: us(5000)})
}

func TestEngineReappliesAfterReset(t *testing.T) {
	h := startEngine(t, byClaim(map[string]int{"chatbot": 70, "report": 30}))
	chat := h.add(1, "GPU-0", "chatbot")
	report := h.add(2, "GPU-0", "report")
	h.turns(map[core.QueueID]time.Duration{chat: us(11667), report: us(5000)})

	before := h.calls()
	h.b.Emit(core.QueueReset{Queue: chat}) // the fake forgets the setting, as a shim does
	h.eventually("the setting is sent again", func() bool { return len(h.calls()) > len(before) })
	h.turns(map[core.QueueID]time.Duration{chat: us(11667), report: us(5000)})
	time.Sleep(50 * time.Millisecond)
	if extra := h.calls()[len(before):]; len(extra) != 1 || extra[0] != "ts proc-1@GPU-0 11.667ms" {
		t.Errorf("calls after the reset: %q, want only the reset queue's", extra)
	}
}

func TestEngineRetriesFailures(t *testing.T) {
	h := startEngine(t, byClaim(map[string]int{"chatbot": 70}))
	boom := errors.New("driver said no")
	h.b.FailNext("ts", boom)
	h.b.FailNext("ts", fmt.Errorf("again: %w", core.ErrNotEnforced))
	began := time.Now()
	chat := h.add(1, "GPU-0", "chatbot")

	h.eventually("the failure shows in the status", func() bool {
		st := h.e.Snapshot()
		return len(st) == 1 && st[0].Queues[0].Err != nil
	})
	q := h.e.Snapshot()[0].Queues[0]
	if q.Want != us(10000) || q.Applied != 0 {
		t.Errorf("status while failing: %+v", q)
	}

	h.turns(map[core.QueueID]time.Duration{chat: us(10000)}) // third try works
	if d := time.Since(began); d < 55*time.Millisecond {
		t.Errorf("three tries took %v; want the 20 ms and 40 ms back-offs in between", d)
	}
	if n := len(h.calls()); n != 3 {
		t.Errorf("%d calls, want 3: %q", n, h.calls())
	}
	h.eventually("the error is cleared", func() bool { return h.e.Snapshot()[0].Queues[0].Err == nil })
}

// A queue that goes away while its setting keeps failing stops the retries.
func TestEngineStopsRetryingRemovedQueue(t *testing.T) {
	h := startEngine(t, byClaim(map[string]int{"chatbot": 70}))
	for i := 0; i < 50; i++ {
		h.b.FailNext("ts", core.ErrUnknownQueue)
	}
	chat := h.add(1, "GPU-0", "chatbot")
	h.eventually("a first try", func() bool { return len(h.calls()) >= 1 })
	h.b.Emit(core.QueueRemoved{Queue: chat})
	h.eventually("the queue is gone from the status", func() bool { return len(h.e.Snapshot()) == 0 })
	n := len(h.calls())
	time.Sleep(200 * time.Millisecond)
	if after := len(h.calls()); after != n {
		t.Errorf("%d more tries after the queue was removed", after-n)
	}
}

func TestEngineStopPutsEverythingBack(t *testing.T) {
	h := startEngine(t, byClaim(map[string]int{"chatbot": 70}))
	chat := h.add(1, "GPU-0", "chatbot")
	h.turns(map[core.QueueID]time.Duration{chat: us(10000)})
	if err := h.stop(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if h.b.Running() {
		t.Error("the backend is still running after the engine stopped")
	}
	if s, _ := h.b.State(chat); s.Timeslice != 0 {
		t.Errorf("after stop the queue still has %v", s.Timeslice)
	}
}

func TestEngineRefusesToGuess(t *testing.T) {
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))
	run := func(b *fake.Backend) error {
		e, err := core.NewEngine(b, core.EngineConfig{Logger: quiet})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), wait)
		defer cancel()
		return e.Run(ctx)
	}

	// An unknown driver version.
	b := fake.New()
	b.ProbeErr = fmt.Errorf("driver 999: %w", core.ErrUnsupported)
	if err := run(b); !errors.Is(err, core.ErrUnsupported) {
		t.Errorf("unsupported driver: %v", err)
	}
	// A backend that can only pause: shares need turn lengths.
	b = fake.New()
	b.Caps = core.Capabilities{PauseResume: true}
	if err := run(b); !errors.Is(err, core.ErrUnsupported) {
		t.Errorf("no weighted timeslice: %v", err)
	}
	// A backend whose shortest turn is longer than the whole cycle.
	b = fake.New()
	b.Caps.MinTimeslice = 50 * time.Millisecond
	if err := run(b); err == nil {
		t.Error("an impossible planner config was accepted")
	}
	if b.Running() || len(b.Calls()) != 0 {
		t.Error("the backend was used although nothing can be enforced")
	}
}

// The planner is fitted to what the backend takes.
func TestEngineUsesBackendLimits(t *testing.T) {
	b := fake.New()
	b.Caps.MinTimeslice = 8 * time.Millisecond // longer than the planner's 5 ms
	e, err := core.NewEngine(b, core.EngineConfig{
		Shares: byClaim(map[string]int{"a": 50, "b": 50}),
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- e.Run(ctx) }()
	h := &harness{t: t, b: b, e: e}
	h.eventually("the backend is running", b.Running)
	qa, qb := h.add(1, "GPU-0", "a"), h.add(2, "GPU-0", "b")
	h.turns(map[core.QueueID]time.Duration{qa: 8 * time.Millisecond, qb: 8 * time.Millisecond})
	cancel()
	if err := <-done; err != nil {
		t.Errorf("Run: %v", err)
	}
}

func TestNewEngineRejectsBadConfig(t *testing.T) {
	for name, cfg := range map[string]core.EngineConfig{
		"retry max below min": {RetryMin: time.Second, RetryMax: time.Millisecond},
		"negative retry":      {RetryMin: -1},
		"bad planner":         {Planner: core.PlannerConfig{Cycle: time.Millisecond, MinTurn: time.Second, MaxTurn: time.Second}},
	} {
		if _, err := core.NewEngine(fake.New(), cfg); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
