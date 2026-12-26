package fake

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/core"
)

func TestFake(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	b := New()
	q := core.QueueID{Process: 1, GPU: "GPU-0"}

	var events []core.Event
	ran := make(chan struct{})
	go func() {
		defer close(ran)
		_ = b.Run(ctx, func(e core.Event) { events = append(events, e) })
	}()
	// Wait for Run to take the sink.
	for i := 0; ; i++ {
		b.mu.Lock()
		ready := b.sink != nil
		b.mu.Unlock()
		if ready {
			break
		}
		if i > 1000 {
			t.Fatal("Run never started")
		}
		time.Sleep(time.Millisecond)
	}

	if err := b.Pause(ctx, q); !errors.Is(err, core.ErrUnknownQueue) {
		t.Errorf("Pause on an unknown queue: %v", err)
	}
	b.Emit(core.QueueAdded{Queue: q})
	if err := b.SetTimeslice(ctx, q, 7*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	if err := b.Pause(ctx, q); err != nil {
		t.Fatal(err)
	}
	if s, ok := b.State(q); !ok || s.Timeslice != 7*time.Millisecond || !s.Paused {
		t.Errorf("state %+v %v", s, ok)
	}

	boom := errors.New("boom")
	b.FailNext("resume", boom)
	if err := b.Resume(ctx, q); !errors.Is(err, boom) {
		t.Errorf("Resume = %v, want the queued failure", err)
	}
	if s, _ := b.State(q); !s.Paused {
		t.Error("a failed resume must not change the state")
	}
	if err := b.Resume(ctx, q); err != nil {
		t.Errorf("the failure must be used up: %v", err)
	}
	if err := b.SetTimeslice(ctx, q, 2*time.Second); !errors.Is(err, core.ErrUnsupported) {
		t.Errorf("a timeslice past the maximum: %v", err)
	}

	b.SetUsage(q, 3*time.Second)
	if d, err := b.Usage(ctx, q); err != nil || d != 3*time.Second {
		t.Errorf("Usage = %v, %v", d, err)
	}

	b.Emit(core.QueueReset{Queue: q})
	if s, _ := b.State(q); s != (QueueState{}) {
		t.Errorf("after a reset: %+v", s)
	}
	if err := b.ClearTimeslice(ctx, q); err != nil {
		t.Error(err)
	}
	b.Emit(core.QueueRemoved{Queue: q})
	if _, ok := b.State(q); ok {
		t.Error("the queue is still there after QueueRemoved")
	}

	cancel()
	<-ran
	if len(events) != 3 {
		t.Errorf("the sink saw %d events, want 3", len(events))
	}
	got := b.Calls()
	want := []string{"pause", "ts", "pause", "resume", "resume", "usage", "clear-ts"}
	if len(got) != len(want) {
		t.Fatalf("calls %v, want ops %v", got, want)
	}
	for i := range want {
		if got[i].Op != want[i] {
			t.Errorf("call %d is %s, want %s", i, got[i], want[i])
		}
	}
	if err := b.Pause(ctx, q); !errors.Is(err, context.Canceled) {
		t.Errorf("a call after cancel: %v", err)
	}
}

func TestFakeWithoutCapabilities(t *testing.T) {
	b := New()
	b.Caps = core.Capabilities{}
	b.ProbeErr = core.ErrUnsupported
	ctx := context.Background()
	q := core.QueueID{Process: 1, GPU: "GPU-0"}
	b.Emit(core.QueueAdded{Queue: q}) // no Run yet: only the fake's own state changes
	if _, err := b.Probe(ctx); !errors.Is(err, core.ErrUnsupported) {
		t.Errorf("Probe: %v", err)
	}
	for name, err := range map[string]error{
		"ts":     b.SetTimeslice(ctx, q, time.Millisecond),
		"pause":  b.Pause(ctx, q),
		"resume": b.Resume(ctx, q),
	} {
		if !errors.Is(err, core.ErrUnsupported) {
			t.Errorf("%s without the capability: %v", name, err)
		}
	}
	if _, err := b.Usage(ctx, q); !errors.Is(err, core.ErrUnsupported) {
		t.Errorf("Usage without the capability: %v", err)
	}
}
