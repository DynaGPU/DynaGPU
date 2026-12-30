package fake_test

import (
	"sync/atomic"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/backend/fake"
	"github.com/DynaGPU/DynaGPU/pkg/conformance"
	"github.com/DynaGPU/DynaGPU/pkg/core"
)

type fakeApp struct {
	b *fake.Backend
	q core.QueueID
}

func (a fakeApp) Stop(*testing.T) { a.b.Emit(core.QueueRemoved{Queue: a.q}) }

func (a fakeApp) State() (time.Duration, bool, bool) {
	s, _ := a.b.State(a.q)
	return s.Timeslice, s.Paused, true
}

// The fake backend must keep the same promises as a real one, or tests of
// the core that pass on it prove nothing.
func TestConformance(t *testing.T) {
	var procs atomic.Uint64
	target := conformance.Target{GPUs: 2, New: func(*testing.T) conformance.Instance {
		b := fake.New()
		return conformance.Instance{Backend: b, StartApp: func(t *testing.T, gpu int) conformance.App {
			for deadline := time.Now().Add(conformance.Wait); !b.Running(); time.Sleep(time.Millisecond) {
				if time.Now().After(deadline) {
					t.Fatal("the fake backend never ran")
				}
			}
			q := core.QueueID{Process: core.ProcessID(procs.Add(1)), GPU: []string{"GPU-0", "GPU-1"}[gpu]}
			b.Emit(core.QueueAdded{Queue: q, Process: core.ProcessInfo{PID: int(q.Process)}})
			return fakeApp{b, q}
		}}
	}}
	conformance.Run(t, target)

	// A backend with less to offer keeps its promises too.
	t.Run("WithoutPauseOrUsage", func(t *testing.T) {
		less := target
		less.New = func(t *testing.T) conformance.Instance {
			in := target.New(t)
			in.Backend.(*fake.Backend).Caps.PauseResume = false
			in.Backend.(*fake.Backend).Caps.MidKernelPreempt = false
			in.Backend.(*fake.Backend).Caps.PerQueueUsage = false
			return in
		}
		conformance.Run(t, less)
	})
}
