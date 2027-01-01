// Package core is DynaGPU's vendor-neutral core: the backend interface, the
// turn planner, limits, priority and the safety lease.
//
// It must never import a vendor backend; a test enforces that. See
// docs/design/vendor-backends.md.
package core

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// ProcessID names one app process attached to a backend. It is chosen by the
// backend, is unique for the life of the agent, and is not the OS PID.
type ProcessID uint64

// QueueID names what DynaGPU schedules: one app process's compute work on
// one GPU. An app with several contexts on a GPU is still one queue.
type QueueID struct {
	Process ProcessID
	GPU     string // the vendor's stable GPU name, for NVIDIA the UUID
}

func (q QueueID) String() string { return fmt.Sprintf("proc-%d@%s", q.Process, q.GPU) }

// ProcessInfo is what a backend knows about an attached process.
type ProcessInfo struct {
	PID int // PID on the node, 0 if not known

	// Tags the app reported about itself. They are a hint to be checked
	// against what the container runtime recorded, not a fact.
	Pod, Container, Claim string
}

// Event is something a backend tells the core about a queue.
type Event interface{ isEvent() }

// QueueAdded says an app started using a GPU. Nothing is enforced on a new queue
// until the core asks.
type QueueAdded struct {
	Queue   QueueID
	Process ProcessInfo
}

// QueueRemoved says the app stopped using the GPU, or is gone.
type QueueRemoved struct{ Queue QueueID }

// QueueReset says the backend dropped every setting on the queue (for example a
// safety lease ran out). The queue is running with the GPU's default turns,
// and the core must apply its settings again.
type QueueReset struct{ Queue QueueID }

// Urgent says a process has work that should not wait: the app itself said
// so. For is how long the app expects the work to take. The core acts on it
// only for an app with a higher priority than its neighbours.
type Urgent struct {
	Process ProcessID
	For     time.Duration
}

func (Urgent) isEvent()       {}
func (QueueAdded) isEvent()   {}
func (QueueRemoved) isEvent() {}
func (QueueReset) isEvent()   {}

// Capabilities says what one backend can do on this node. A backend that
// cannot do something leaves it false; it never fakes it.
type Capabilities struct {
	WeightedTimeslice bool // per-queue turn length
	PauseResume       bool // take a queue out of rotation and put it back
	MidKernelPreempt  bool // pause a running kernel, not just between kernels
	PerQueueUsage     bool // exact GPU time per queue
	PriorityOnly      bool // only coarse priority levels
	SpatialPartition  bool // split by compute units instead of time

	// The turn lengths the backend accepts, when WeightedTimeslice is set.
	MinTimeslice, MaxTimeslice time.Duration
}

// Level is how well a share can be enforced, best last.
type Level int

// Enforcement levels, as in docs/design/vendor-backends.md.
const (
	LevelNone         Level = iota // vendor default, no guarantee
	LevelPartition                 // a fixed slice of compute units
	LevelPriorityOnly              // high/low ordering, no percentages
	LevelDutyCycle                 // pause and resume on a timer
	LevelFull                      // the GPU's own scheduler sets turn lengths
)

func (l Level) String() string {
	switch l {
	case LevelFull:
		return "full"
	case LevelDutyCycle:
		return "duty-cycle"
	case LevelPriorityOnly:
		return "priority-only"
	case LevelPartition:
		return "partition"
	default:
		return "none"
	}
}

// Level returns the best enforcement level these capabilities allow.
func (c Capabilities) Level() Level {
	switch {
	case c.WeightedTimeslice && c.PauseResume && c.MidKernelPreempt:
		return LevelFull
	case c.PauseResume:
		return LevelDutyCycle
	case c.PriorityOnly:
		return LevelPriorityOnly
	case c.SpatialPartition:
		return LevelPartition
	default:
		return LevelNone
	}
}

// Errors a backend returns. Backends may wrap them with detail.
var (
	// ErrUnknownQueue: the queue is not there (any more).
	ErrUnknownQueue = errors.New("unknown queue")
	// ErrUnsupported: this backend, GPU or driver cannot do that.
	ErrUnsupported = errors.New("not supported")
	// ErrNotEnforced: the backend tried and the GPU did not keep the setting.
	// The queue was left as the app had it.
	ErrNotEnforced = errors.New("setting not enforced")
)

// Backend is implemented once per GPU vendor.
//
// The control methods are safe to call from several goroutines. They return
// once the setting is in force or has failed.
type Backend interface {
	Name() string

	// Probe says what this node's GPUs and driver can do. An unknown driver
	// version is an error wrapping ErrUnsupported: DynaGPU then enforces
	// nothing rather than guess.
	Probe(ctx context.Context) (Capabilities, error)

	// Run serves until ctx is done, reporting queues through sink. Before
	// Run returns it lets go of every queue, so that each goes back to the
	// turns it had and runs if it was paused. That happens at once in a
	// backend that holds the settings itself. Where the app's side holds
	// them, as with NVIDIA, it happens a moment after Run returns, when
	// the app sees that the backend is gone, and at the latest when its
	// safety lease runs out.
	//
	// sink is called from the backend's own goroutines, in order for any one
	// process. It must return quickly and must not call the backend itself:
	// hand the event to another goroutine.
	Run(ctx context.Context, sink func(Event)) error

	// SetTimeslice sets the queue's turn length.
	SetTimeslice(ctx context.Context, q QueueID, d time.Duration) error
	// ClearTimeslice gives the queue back the turn length the app had.
	ClearTimeslice(ctx context.Context, q QueueID) error

	Pause(ctx context.Context, q QueueID) error
	Resume(ctx context.Context, q QueueID) error

	// Usage is the GPU time the queue has had so far.
	Usage(ctx context.Context, q QueueID) (time.Duration, error)
}
