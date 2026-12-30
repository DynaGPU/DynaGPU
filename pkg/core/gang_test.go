package core_test

import (
	"errors"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/backend/fake"
	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// byClaimGroup makes every process with the same claim one app.
func byClaimGroup(_ core.QueueID, p core.ProcessInfo) string { return p.Claim }

var e11 = map[string]int{"train": 70, "a": 30, "b": 30}

func startGang(t *testing.T, b *fake.Backend, align bool, log *slog.Logger) *harness {
	t.Helper()
	return startEngineWith(t, b, core.EngineConfig{
		Shares: byClaim(e11), Groups: byClaimGroup, Logger: log,
		Gang: core.GangConfig{Align: align, Window: 40 * time.Millisecond, MinSlot: 4 * time.Millisecond},
	})
}

func (h *harness) paused(q core.QueueID) bool {
	s, _ := h.b.State(q)
	return s.Paused
}

// watch samples who is paused for a while. It returns, of the samples, the
// part in which every queue of on was running, and the part in which the
// queues of on disagreed.
func (h *harness) watch(d time.Duration, on ...core.QueueID) (running, split float64) {
	var n, run, apart float64
	for end := time.Now().Add(d); time.Now().Before(end); time.Sleep(200 * time.Microsecond) {
		off := 0
		for _, q := range on {
			if h.paused(q) {
				off++
			}
		}
		n++
		switch off {
		case 0:
			run++
		case len(on):
		default:
			apart++
		}
	}
	return run / n, apart / n
}

// The spike's E11: a job with a rank on each of two GPUs, 70%, and a 30%
// app on each GPU. The job must have both GPUs at the same moments.
func TestGangSwitchesTogether(t *testing.T) {
	h := startGang(t, fake.New(), true, nil)
	r0, r1 := h.add(1, "GPU-0", "train"), h.add(2, "GPU-1", "train")
	a, b := h.add(3, "GPU-0", "a"), h.add(4, "GPU-1", "b")
	h.eventually("slots are running", func() bool { return h.paused(a) || h.paused(r0) })

	running, split := h.watch(400*time.Millisecond, r0, r1)
	if running < 0.55 || running > 0.85 {
		t.Errorf("the job had both GPUs %.0f%% of the time, want about 70%%", 100*running)
	}
	if split > 0.1 {
		t.Errorf("the job's ranks were on and off apart %.0f%% of the time", 100*split)
	}
	// The other apps run when the job does not, and only then.
	if other, _ := h.watch(200*time.Millisecond, a, b); other < 0.15 || other > 0.45 {
		t.Errorf("the 30%% apps both ran %.0f%% of the time, want about 30%%", 100*other)
	}
	var together float64
	for i := 0; i < 500; i++ {
		if !h.paused(r0) && !h.paused(a) {
			together++
		}
		time.Sleep(200 * time.Microsecond)
	}
	if together/500 > 0.1 {
		t.Errorf("the job and the other app on GPU-0 both ran %.0f%% of the time", together/5)
	}

	// What people are told.
	for _, g := range h.e.Snapshot() {
		if !g.Aligned || g.Round != 40*time.Millisecond || g.SlotWeight != 100 {
			t.Errorf("GPU status: %+v", g)
		}
		for _, q := range g.Queues {
			job := q.Process.Claim == "train"
			want := 12 * time.Millisecond // the rest of the round
			if job {
				want = 28 * time.Millisecond
			}
			if q.MultiGPU != job || q.Slot != want || q.Group != q.Process.Claim {
				t.Errorf("queue status: %+v", q)
			}
		}
	}

	// One rank leaves: there is no multi-GPU app any more, and nobody may
	// stay paused.
	h.b.Emit(core.QueueRemoved{Queue: r1})
	h.eventually("everyone runs again", func() bool { return !h.paused(r0) && !h.paused(a) && !h.paused(b) })
	if running, _ := h.watch(100*time.Millisecond, r0, a, b); running != 1 {
		t.Errorf("after the job shrank to one GPU, someone was paused %.0f%% of the time", 100*(1-running))
	}
	if g := h.e.Snapshot()[0]; g.Aligned || g.Queues[0].MultiGPU {
		t.Errorf("status still says multi-GPU: %+v", g)
	}
}

// The job comes back, and then the engine stops in the middle of a slot.
func TestGangStopLeavesNobodyPaused(t *testing.T) {
	h := startGang(t, fake.New(), true, nil)
	qs := []core.QueueID{h.add(1, "GPU-0", "train"), h.add(2, "GPU-1", "train"), h.add(3, "GPU-0", "a")}
	h.eventually("someone is paused", func() bool { return h.paused(qs[0]) || h.paused(qs[2]) })
	if err := h.stop(); err != nil {
		t.Fatal(err)
	}
	for _, q := range qs {
		if h.paused(q) {
			t.Errorf("%s is still paused after the engine stopped", q)
		}
	}
}

// A resume that fails must be tried again: an app must not stay paused.
func TestGangResumeIsRetried(t *testing.T) {
	b := fake.New()
	for i := 0; i < 3; i++ {
		b.FailNext("resume", errors.New("driver busy"))
	}
	h := startGang(t, b, true, nil)
	r0, r1, a := h.add(1, "GPU-0", "train"), h.add(2, "GPU-1", "train"), h.add(3, "GPU-0", "a")
	for _, q := range []core.QueueID{r0, r1, a} {
		h.eventually(q.String()+" is paused and then runs again", func() bool { return h.paused(q) })
		h.eventually(q.String()+" runs again", func() bool { return !h.paused(q) })
	}
	failed := 0
	for _, c := range b.Calls() {
		if c.Op == "resume" {
			failed++
		}
	}
	if failed < 4 {
		t.Errorf("only %d resume calls: the failed ones were not tried again", failed)
	}
}

// An app whose lease ran out is running by itself; the slots must go on.
func TestGangAfterQueueReset(t *testing.T) {
	h := startGang(t, fake.New(), true, nil)
	r0, r1, a := h.add(1, "GPU-0", "train"), h.add(2, "GPU-1", "train"), h.add(3, "GPU-0", "a")
	_ = r1
	h.eventually("the other app is paused", func() bool { return h.paused(a) })
	h.b.Emit(core.QueueReset{Queue: a})
	h.eventually("it is paused again in a later slot", func() bool { return h.paused(a) })
	h.eventually("and the job too", func() bool { return h.paused(r0) })
}

// Without Align the engine only says so: nobody is paused.
func TestGangWarnOnly(t *testing.T) {
	var log strings.Builder
	h := startGang(t, fake.New(), false, slog.New(slog.NewTextHandler(&syncWriter{w: &log}, nil)))
	r0, r1 := h.add(1, "GPU-0", "train"), h.add(2, "GPU-1", "train")
	h.add(3, "GPU-0", "a")
	h.turns(map[core.QueueID]time.Duration{r0: us(11667), r1: us(10000)})
	time.Sleep(60 * time.Millisecond)
	for _, c := range h.b.Calls() {
		if c.Op == "pause" || c.Op == "resume" {
			t.Fatalf("the engine made a %s call without Align", c.Op)
		}
	}
	h.eventually("status says multi-GPU", func() bool {
		g := h.e.Snapshot()[0]
		return !g.Aligned && g.Queues[0].MultiGPU && g.Queues[0].Slot == 0
	})
	if err := h.stop(); err != nil {
		t.Fatal(err)
	}
	if n := strings.Count(log.String(), "app uses several GPUs"); n != 1 {
		t.Errorf("want one warning about the app, got %d:\n%s", n, log.String())
	}
}

// A backend that cannot pause: Align falls back to warning.
func TestGangNeedsPause(t *testing.T) {
	b := fake.New()
	b.Caps.PauseResume = false
	h := startGang(t, b, true, nil)
	r0 := h.add(1, "GPU-0", "train")
	h.add(2, "GPU-1", "train")
	h.add(3, "GPU-0", "a")
	h.turns(map[core.QueueID]time.Duration{r0: us(11667)})
	time.Sleep(60 * time.Millisecond)
	if g := h.e.Snapshot()[0]; g.Aligned || !g.Queues[0].MultiGPU {
		t.Errorf("status: %+v", g)
	}
}

func TestGangConfigChecked(t *testing.T) {
	_, err := core.NewEngine(fake.New(), core.EngineConfig{Gang: core.GangConfig{Window: time.Millisecond, MinSlot: time.Second}})
	if err == nil {
		t.Error("a window shorter than its shortest slot was accepted")
	}
}

// syncWriter lets a test read a log other goroutines write.
type syncWriter struct {
	mu sync.Mutex
	w  *strings.Builder
}

func (s *syncWriter) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.w.Write(p)
}
