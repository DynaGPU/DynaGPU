package core_test

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"sync"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/backend/fake"
	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// recorder is an Observer that keeps what it was told.
type recorder struct {
	mu     sync.Mutex
	events []string
	calls  []string // "op ok" or "op error"
}

func (r *recorder) QueueEvent(ev core.Event) {
	r.mu.Lock()
	defer r.mu.Unlock()
	switch ev.(type) {
	case core.QueueAdded:
		r.events = append(r.events, "added")
	case core.QueueRemoved:
		r.events = append(r.events, "removed")
	case core.QueueReset:
		r.events = append(r.events, "reset")
	}
}

func (r *recorder) ControlCall(op string, _ core.QueueID, took time.Duration, err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	result := "ok"
	if err != nil {
		result = "error"
	}
	if took < 0 {
		result = "negative duration"
	}
	r.calls = append(r.calls, op+" "+result)
}

func (r *recorder) seen() (events, calls []string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.events...), append([]string(nil), r.calls...)
}

func TestEngineTellsItsObserver(t *testing.T) {
	b := fake.New()
	rec := &recorder{}
	e, err := core.NewEngine(b, core.EngineConfig{
		Shares:   byClaim(map[string]int{"a": 70}),
		RetryMin: 10 * time.Millisecond, RetryMax: 20 * time.Millisecond,
		Observer: rec, Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, enforcing := e.Level(); enforcing {
		t.Error("enforcing before Run")
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- e.Run(ctx) }()
	eventually(t, "the backend is running", b.Running)
	if level, enforcing := e.Level(); !enforcing || level != core.LevelFull {
		t.Errorf("Level() = %v, %v; want full, true", level, enforcing)
	}

	q := queue(1, "gpu0")
	b.FailNext("ts", errors.New("driver said no"))
	b.Emit(core.QueueAdded{Queue: q, Process: core.ProcessInfo{Claim: "a"}})
	eventually(t, "the turn is set on the second try", func() bool {
		s, _ := b.State(q)
		return s.Timeslice == 10*time.Millisecond
	})
	b.Emit(core.QueueReset{Queue: q})
	b.Emit(core.QueueRemoved{Queue: q})
	eventually(t, "every event was seen", func() bool {
		events, _ := rec.seen()
		return len(events) == 3
	})

	cancel()
	if err := <-done; err != nil {
		t.Fatalf("Run: %v", err)
	}
	if _, enforcing := e.Level(); enforcing {
		t.Error("still enforcing after Run returned")
	}

	events, calls := rec.seen()
	if want := []string{"added", "reset", "removed"}; !equal(events, want) {
		t.Errorf("events %v, want %v", events, want)
	}
	// The failed try, then the one that worked. The reset may or may not
	// have been applied again before the queue went away.
	if len(calls) < 2 || calls[0] != core.OpSetTimeslice+" error" || calls[1] != core.OpSetTimeslice+" ok" {
		t.Errorf("control calls %v, want a failed set-timeslice and then one that worked", calls)
	}
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for deadline := time.Now().Add(wait); !cond(); time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("never happened: %s", what)
		}
	}
}

func equal(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
