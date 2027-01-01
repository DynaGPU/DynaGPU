// Package status is the agent's view of itself, in a form that can be sent
// to people: the /status endpoint, the metrics and dgctl are all made from
// one Report.
package status

import (
	"sync"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// Report is everything the agent is doing on its node.
type Report struct {
	Version string `json:"version"`
	Node    string `json:"node,omitempty"`
	Backend string `json:"backend"`
	// Enforcing is false while the agent leaves every app alone: before it
	// has started, and on a node whose driver it does not support.
	Enforcing bool `json:"enforcing"`
	// Level is how well shares are enforced: "full", "duty-cycle",
	// "priority-only", "partition" or "none".
	Level string `json:"level"`
	// Reason says why not, when not Enforcing.
	Reason string `json:"reason,omitempty"`
	GPUs   []GPU  `json:"gpus"`
}

// GPU is the plan for one GPU.
type GPU struct {
	GPU string `json:"gpu"`
	// CycleMicros is how long one round of turns takes when every managed
	// app is busy, in µs.
	CycleMicros   int64 `json:"cycleMicros"`
	TotalShare    int   `json:"totalShare"`
	Overcommitted bool  `json:"overcommitted,omitempty"`
	Clamped       bool  `json:"clamped,omitempty"`
	// Aligned is true when the GPU carries an app that uses several GPUs
	// and is switched on all of them together. RoundMicros is then how
	// long one round of slots takes, in µs; 0 when no slots are needed.
	// SlotWeight is what the slots stand for, added up: over 100, no app
	// on the GPU gets its full share.
	Aligned     bool    `json:"aligned,omitempty"`
	RoundMicros int64   `json:"roundMicros,omitempty"`
	SlotWeight  int     `json:"slotWeight,omitempty"`
	Queues      []Queue `json:"queues"`
}

// Queue is one app process on one GPU.
type Queue struct {
	Process uint64 `json:"process"` // the agent's own number for the process
	PID     int    `json:"pid"`     // on the node
	Identity
	Managed bool `json:"managed"`
	Share   int  `json:"share,omitempty"`
	// WantMicros is the turn length the plan gives the app and
	// AppliedMicros the one in force, in µs. 0 is the app's own.
	WantMicros    int64 `json:"wantMicros,omitempty"`
	AppliedMicros int64 `json:"appliedMicros,omitempty"`
	// Error is why the last try to apply the turn failed, if it did.
	Error string `json:"error,omitempty"`
	// MultiGPU is true when the app has a share on several GPUs.
	// SlotMicros is how long in each round the queue is let on the GPU, in
	// µs, on a GPU with slots.
	MultiGPU   bool  `json:"multiGPU,omitempty"`
	SlotMicros int64 `json:"slotMicros,omitempty"`
	// Limit is the most GPU time the app may have, out of 100, however
	// idle the GPU is; 0 is no limit. OwnSlot is true when the app runs
	// only in a slot of its own, with the other managed apps kept off:
	// how a limit is enforced, and how a multi-GPU app is switched on its
	// GPUs together.
	Limit   int  `json:"limit,omitempty"`
	OwnSlot bool `json:"ownSlot,omitempty"`
	// Priority is 1 for a high-priority app. Urgent is true while the
	// other apps on its GPUs are held off for it.
	Priority int  `json:"priority,omitempty"`
	Urgent   bool `json:"urgent,omitempty"`
}

// Identity says whose process a queue belongs to.
type Identity struct {
	Namespace string `json:"namespace,omitempty"`
	Pod       string `json:"pod,omitempty"`
	Container string `json:"container,omitempty"`
	Claim     string `json:"claim,omitempty"`
	// Reason says why the app is not managed, when that is known.
	Reason string `json:"reason,omitempty"`
}

// Enforced reports whether the queue has the turn length its share calls
// for and, if it has a limit, the slot that holds it to the limit.
func (q Queue) Enforced() bool {
	return q.Managed && q.WantMicros > 0 && q.WantMicros == q.AppliedMicros && (q.Limit == 0 || q.OwnSlot)
}

// Limited reports whether the GPU has an app that is held to a limit.
func (g GPU) Limited() bool {
	for _, q := range g.Queues {
		if q.Limit > 0 && q.OwnSlot {
			return true
		}
	}
	return false
}

// SwitchedTogether reports whether the GPU has an app that is switched on
// several GPUs together.
func (g GPU) SwitchedTogether() bool {
	for _, q := range g.Queues {
		if q.MultiGPU && q.OwnSlot {
			return true
		}
	}
	return false
}

// Guaranteed is the part of the GPU's time the queue gets when every
// managed app on the GPU is busy, 0 to 1. It is 0 for an app that is not
// managed.
func (g GPU) Guaranteed(q Queue) float64 {
	if !q.Managed || g.CycleMicros <= 0 {
		return 0
	}
	if g.RoundMicros <= 0 || q.SlotMicros <= 0 {
		return float64(q.WantMicros) / float64(g.CycleMicros)
	}
	// A GPU with slots: the app has the part of the round its slot is.
	part := float64(q.SlotMicros) / float64(g.RoundMicros)
	if q.OwnSlot {
		return part
	}
	// The apps that use only this GPU share their slot by turn length.
	var turns int64
	for _, o := range g.Queues {
		if o.Managed && !o.OwnSlot {
			turns += o.WantMicros
		}
	}
	if turns <= 0 {
		return 0
	}
	return part * float64(q.WantMicros) / float64(turns)
}

// Engine is what a Source needs from core.Engine.
type Engine interface {
	Snapshot() []core.GPUStatus
	Level() (core.Level, bool)
}

// Source makes Reports. Set the exported fields before use.
type Source struct {
	Version, Node, Backend string
	Engine                 Engine
	// Identify says whose process a queue is. Default: what the app said
	// about itself.
	Identify func(core.QueueID, core.ProcessInfo) Identity

	mu     sync.Mutex
	reason string
}

// SetNotEnforcing records why the agent enforces nothing on this node.
func (s *Source) SetNotEnforcing(reason string) {
	s.mu.Lock()
	s.reason = reason
	s.mu.Unlock()
}

// Report returns the current state.
func (s *Source) Report() Report {
	level, enforcing := s.Engine.Level()
	r := Report{Version: s.Version, Node: s.Node, Backend: s.Backend,
		Enforcing: enforcing, Level: level.String(), GPUs: []GPU{}}
	if !enforcing {
		s.mu.Lock()
		r.Reason = s.reason
		s.mu.Unlock()
		if r.Reason == "" {
			r.Reason = "the agent is starting or stopping"
		}
	}
	for _, g := range s.Engine.Snapshot() {
		out := GPU{GPU: g.GPU, CycleMicros: g.Cycle.Microseconds(), TotalShare: g.TotalShare,
			Overcommitted: g.Overcommitted, Clamped: g.Clamped,
			Aligned: g.Aligned, RoundMicros: g.Round.Microseconds(), SlotWeight: g.SlotWeight, Queues: []Queue{}}
		for _, q := range g.Queues {
			o := Queue{Process: uint64(q.Queue.Process), PID: q.Process.PID, Managed: q.Managed}
			if s.Identify != nil {
				o.Identity = s.Identify(q.Queue, q.Process)
			} else {
				o.Identity = Identity{Pod: q.Process.Pod, Container: q.Process.Container, Claim: q.Process.Claim}
			}
			if q.Managed {
				o.Share = q.Share
				o.Reason = ""
			}
			o.WantMicros, o.AppliedMicros = micros(q.Want), micros(q.Applied)
			o.MultiGPU, o.SlotMicros = q.MultiGPU, micros(q.Slot)
			o.Limit, o.OwnSlot = q.Limit, q.OwnSlot
			o.Priority, o.Urgent = q.Priority, q.Urgent
			if q.Err != nil {
				o.Error = q.Err.Error()
			}
			out.Queues = append(out.Queues, o)
		}
		r.GPUs = append(r.GPUs, out)
	}
	return r
}

func micros(d time.Duration) int64 { return d.Microseconds() }
