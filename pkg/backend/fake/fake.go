// Package fake is a backend with no GPU behind it, for testing the core.
//
// Tests add and remove queues with Emit, read back what the core set with
// State and Calls, and make calls fail with FailNext.
package fake

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// QueueState is what has been set on one queue.
type QueueState struct {
	Timeslice time.Duration // 0 = the app's own
	Paused    bool
}

// Call is one control call the core made.
type Call struct {
	Op        string // "ts", "clear-ts", "pause", "resume", "usage"
	Queue     core.QueueID
	Timeslice time.Duration
}

func (c Call) String() string {
	if c.Op == "ts" {
		return fmt.Sprintf("%s %s %v", c.Op, c.Queue, c.Timeslice)
	}
	return fmt.Sprintf("%s %s", c.Op, c.Queue)
}

// Backend implements core.Backend in memory.
type Backend struct {
	// Caps and ProbeErr are what Probe returns. Set them before use.
	Caps     core.Capabilities
	ProbeErr error

	mu     sync.Mutex
	queues map[core.QueueID]*QueueState
	usage  map[core.QueueID]time.Duration
	calls  []Call
	fail   map[string][]error
	sink   func(core.Event)
}

var _ core.Backend = (*Backend)(nil)

// New returns a backend with every capability a full backend has.
func New() *Backend {
	return &Backend{
		Caps: core.Capabilities{
			WeightedTimeslice: true, PauseResume: true, MidKernelPreempt: true, PerQueueUsage: true,
			MinTimeslice: 100 * time.Microsecond, MaxTimeslice: time.Second,
		},
		queues: map[core.QueueID]*QueueState{},
		usage:  map[core.QueueID]time.Duration{},
		fail:   map[string][]error{},
	}
}

// Name implements core.Backend.
func (b *Backend) Name() string { return "fake" }

// Probe implements core.Backend.
func (b *Backend) Probe(context.Context) (core.Capabilities, error) {
	return b.Caps, b.ProbeErr
}

// Run implements core.Backend. When it returns, every queue is reset, as a
// real backend's would be.
func (b *Backend) Run(ctx context.Context, sink func(core.Event)) error {
	b.mu.Lock()
	b.sink = sink
	b.mu.Unlock()
	<-ctx.Done()
	b.mu.Lock()
	b.sink = nil
	for _, s := range b.queues {
		*s = QueueState{}
	}
	b.mu.Unlock()
	return nil
}

// Running reports whether Run is active and events reach the core.
func (b *Backend) Running() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.sink != nil
}

// Emit plays an event from the GPU side: it updates the fake's own queues
// and passes the event to the core, if Run is active.
func (b *Backend) Emit(ev core.Event) {
	b.mu.Lock()
	switch e := ev.(type) {
	case core.QueueAdded:
		b.queues[e.Queue] = &QueueState{}
	case core.QueueRemoved:
		delete(b.queues, e.Queue)
	case core.QueueReset:
		if s := b.queues[e.Queue]; s != nil {
			*s = QueueState{}
		}
	}
	sink := b.sink
	b.mu.Unlock()
	if sink != nil {
		sink(ev)
	}
}

// FailNext makes the next call of this op ("ts", "clear-ts", "pause",
// "resume", "usage") fail with err. Several errors queue up.
func (b *Backend) FailNext(op string, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.fail[op] = append(b.fail[op], err)
}

// SetUsage sets what Usage reports for a queue.
func (b *Backend) SetUsage(q core.QueueID, d time.Duration) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.usage[q] = d
}

// State returns what is set on a queue, and whether the queue exists.
func (b *Backend) State(q core.QueueID) (QueueState, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	s, ok := b.queues[q]
	if !ok {
		return QueueState{}, false
	}
	return *s, true
}

// Calls returns every control call made so far, in order.
func (b *Backend) Calls() []Call {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]Call(nil), b.calls...)
}

// do records a call and applies it, unless a failure was queued for it.
func (b *Backend) do(ctx context.Context, c Call, apply func(*QueueState)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.calls = append(b.calls, c)
	if errs := b.fail[c.Op]; len(errs) > 0 {
		b.fail[c.Op] = errs[1:]
		return errs[0]
	}
	s, ok := b.queues[c.Queue]
	if !ok {
		return fmt.Errorf("%s: %w", c.Queue, core.ErrUnknownQueue)
	}
	if apply != nil {
		apply(s)
	}
	return nil
}

// SetTimeslice implements core.Backend.
func (b *Backend) SetTimeslice(ctx context.Context, q core.QueueID, d time.Duration) error {
	if !b.Caps.WeightedTimeslice {
		return core.ErrUnsupported
	}
	if d < b.Caps.MinTimeslice || d > b.Caps.MaxTimeslice {
		return fmt.Errorf("timeslice %v outside %v..%v: %w", d, b.Caps.MinTimeslice, b.Caps.MaxTimeslice, core.ErrUnsupported)
	}
	return b.do(ctx, Call{Op: "ts", Queue: q, Timeslice: d}, func(s *QueueState) { s.Timeslice = d })
}

// ClearTimeslice implements core.Backend.
func (b *Backend) ClearTimeslice(ctx context.Context, q core.QueueID) error {
	return b.do(ctx, Call{Op: "clear-ts", Queue: q}, func(s *QueueState) { s.Timeslice = 0 })
}

// Pause implements core.Backend.
func (b *Backend) Pause(ctx context.Context, q core.QueueID) error {
	if !b.Caps.PauseResume {
		return core.ErrUnsupported
	}
	return b.do(ctx, Call{Op: "pause", Queue: q}, func(s *QueueState) { s.Paused = true })
}

// Resume implements core.Backend.
func (b *Backend) Resume(ctx context.Context, q core.QueueID) error {
	if !b.Caps.PauseResume {
		return core.ErrUnsupported
	}
	return b.do(ctx, Call{Op: "resume", Queue: q}, func(s *QueueState) { s.Paused = false })
}

// Usage implements core.Backend.
func (b *Backend) Usage(ctx context.Context, q core.QueueID) (time.Duration, error) {
	if !b.Caps.PerQueueUsage {
		return 0, core.ErrUnsupported
	}
	if err := b.do(ctx, Call{Op: "usage", Queue: q}, nil); err != nil {
		return 0, err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.usage[q], nil
}
