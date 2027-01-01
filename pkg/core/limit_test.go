package core_test

import (
	"bytes"
	"log/slog"
	"strings"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/backend/fake"
	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// limitsByClaim gives the app with each claim its limit.
func limitsByClaim(m map[string]int) core.LimitFunc {
	return func(_ core.QueueID, p core.ProcessInfo) int { return m[p.Claim] }
}

func startLimited(t *testing.T, b *fake.Backend, shares, limits map[string]int, log *slog.Logger) *harness {
	t.Helper()
	return startEngineWith(t, b, core.EngineConfig{
		Shares: byClaim(shares), Groups: byClaimGroup, Limits: limitsByClaim(limits), Logger: log,
		Gang: core.GangConfig{Window: 40 * time.Millisecond, MinSlot: 4 * time.Millisecond},
	})
}

// An app alone on a GPU, held to 40%: it is off the GPU for the rest of
// every round, though nobody else wants the GPU.
func TestLimitAlone(t *testing.T) {
	h := startLimited(t, fake.New(), map[string]int{"batch": 40}, map[string]int{"batch": 40}, nil)
	q := h.add(1, "GPU-0", "batch")
	h.eventually("the app is paused", func() bool { return h.paused(q) })
	if running, _ := h.watch(400*time.Millisecond, q); running < 0.28 || running > 0.52 {
		t.Errorf("the app ran %.0f%% of the time, want about 40%%", 100*running)
	}
	g := h.e.Snapshot()[0]
	if !g.Aligned || g.Round != 40*time.Millisecond || g.SlotWeight != 100 {
		t.Errorf("GPU status: %+v", g)
	}
	if s := g.Queues[0]; s.Limit != 40 || !s.OwnSlot || s.Slot != 16*time.Millisecond || s.MultiGPU {
		t.Errorf("queue status: %+v", s)
	}

	// The limit is taken away: the app must run all the time.
	h.e.SetLimits(nil)
	h.eventually("the app runs", func() bool { return !h.paused(q) })
	if running, _ := h.watch(100*time.Millisecond, q); running != 1 {
		t.Errorf("without a limit the app was paused %.0f%% of the time", 100*(1-running))
	}
	if g := h.e.Snapshot()[0]; g.Aligned || g.Queues[0].Limit != 0 || g.Queues[0].OwnSlot {
		t.Errorf("status still shows the limit: %+v", g)
	}
}

// A capped app next to a busy one: each runs only while the other is off,
// so the capped app's slot is all it can have, and all of it is its own.
func TestLimitWithNeighbour(t *testing.T) {
	h := startLimited(t, fake.New(), map[string]int{"batch": 30, "chat": 70}, map[string]int{"batch": 30}, nil)
	batch, chat := h.add(1, "GPU-0", "batch"), h.add(2, "GPU-0", "chat")
	h.eventually("slots are running", func() bool { return h.paused(batch) })
	h.eventually("slots are running", func() bool { return h.paused(chat) })

	var n, both, batchRan float64
	for end := time.Now().Add(400 * time.Millisecond); time.Now().Before(end); time.Sleep(200 * time.Microsecond) {
		n++
		b, c := !h.paused(batch), !h.paused(chat)
		if b && c {
			both++
		}
		if b {
			batchRan++
		}
	}
	if both/n > 0.1 {
		t.Errorf("both apps were on the GPU %.0f%% of the time", 100*both/n)
	}
	if got := batchRan / n; got < 0.18 || got > 0.42 {
		t.Errorf("the capped app ran %.0f%% of the time, want about 30%%", 100*got)
	}
	for _, s := range h.e.Snapshot()[0].Queues {
		capped := s.Process.Claim == "batch"
		want := 28 * time.Millisecond
		if capped {
			want = 12 * time.Millisecond
		}
		if s.OwnSlot != capped || s.Slot != want {
			t.Errorf("queue status: %+v", s)
		}
	}

	// The capped app leaves: the other one must never be paused again.
	h.b.Emit(core.QueueRemoved{Queue: batch})
	h.eventually("the other app runs", func() bool { return !h.paused(chat) })
	if running, _ := h.watch(100*time.Millisecond, chat); running != 1 {
		t.Errorf("with the capped app gone, the other was paused %.0f%% of the time", 100*(1-running))
	}
}

// The engine stops while the capped app is off the GPU.
func TestLimitStopLeavesNobodyPaused(t *testing.T) {
	h := startLimited(t, fake.New(), map[string]int{"batch": 10}, map[string]int{"batch": 10}, nil)
	q := h.add(1, "GPU-0", "batch")
	h.eventually("the app is paused", func() bool { return h.paused(q) })
	_ = h.stop()
	if h.paused(q) {
		t.Error("the app is still paused after the engine stopped")
	}
}

// A backend that cannot pause cannot hold an app to a limit, and must say so.
func TestLimitNeedsPause(t *testing.T) {
	var log bytes.Buffer
	b := fake.New()
	b.Caps.PauseResume = false
	h := startLimited(t, b, map[string]int{"batch": 40}, map[string]int{"batch": 40}, slog.New(slog.NewTextHandler(&log, nil)))
	q := h.add(1, "GPU-0", "batch")
	h.turns(map[core.QueueID]time.Duration{q: us(10000)})
	time.Sleep(60 * time.Millisecond)
	if s := h.e.Snapshot()[0].Queues[0]; s.Limit != 40 || s.OwnSlot || s.Slot != 0 {
		t.Errorf("queue status: %+v", s)
	}
	if n := strings.Count(log.String(), "the limit is NOT enforced"); n != 1 {
		t.Errorf("want one warning, got %d:\n%s", n, log.String())
	}
}
