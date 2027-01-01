package core_test

import (
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/backend/fake"
	"github.com/DynaGPU/DynaGPU/pkg/core"
)

func startPriority(t *testing.T, shares, limits, prio map[string]int, turn time.Duration) *harness {
	t.Helper()
	return startEngineWith(t, fake.New(), core.EngineConfig{
		Shares: byClaim(shares), Groups: byClaimGroup, Limits: limitsByClaim(limits),
		Priorities:   func(_ core.QueueID, p core.ProcessInfo) int { return prio[p.Claim] },
		PriorityTurn: turn,
		Gang:         core.GangConfig{Window: 40 * time.Millisecond, MinSlot: 4 * time.Millisecond},
	})
}

// An app with priority says it has work: the other apps on its GPU are off
// it until the work is done, and then they run again. Apps on other GPUs
// are left alone.
func TestUrgentPausesTheOthers(t *testing.T) {
	h := startPriority(t, map[string]int{"chat": 50, "batch": 30, "far": 50}, nil, map[string]int{"chat": 1}, 0)
	chat, batch, far := h.add(1, "GPU-0", "chat"), h.add(2, "GPU-0", "batch"), h.add(3, "GPU-1", "far")
	h.turns(map[core.QueueID]time.Duration{chat: us(8333), batch: us(5000)})
	if h.paused(batch) {
		t.Fatal("paused before anything was urgent")
	}

	h.b.Emit(core.Urgent{Process: chat.Process, For: 80 * time.Millisecond})
	began := time.Now()
	h.eventually("the other app is paused", func() bool { return h.paused(batch) })
	if h.paused(chat) || h.paused(far) {
		t.Error("the urgent app, or an app on another GPU, was paused")
	}
	for _, q := range h.e.Snapshot()[0].Queues {
		if q.Urgent != (q.Queue == chat) || q.Priority != map[bool]int{true: 1}[q.Queue == chat] {
			t.Errorf("queue status: %+v", q)
		}
	}
	h.eventually("the other app runs again", func() bool { return !h.paused(batch) })
	if held := time.Since(began); held < 60*time.Millisecond || held > 300*time.Millisecond {
		t.Errorf("the other app was held off for %v, want about 80ms", held)
	}

	// More work before the first is done: one long hold, not two.
	h.b.Emit(core.Urgent{Process: chat.Process, For: 60 * time.Millisecond})
	h.eventually("paused", func() bool { return h.paused(batch) })
	time.Sleep(40 * time.Millisecond)
	h.b.Emit(core.Urgent{Process: chat.Process, For: 60 * time.Millisecond})
	if running, _ := h.watch(40*time.Millisecond, batch); running > 0.1 {
		t.Errorf("the other app ran %.0f%% of the time between two urgent calls", 100*running)
	}
	h.eventually("runs again", func() bool { return !h.paused(batch) })
}

// An app without priority cannot hold the GPU, and neither can a long
// request hold it for longer than the engine allows.
func TestUrgentIsForPriorityOnly(t *testing.T) {
	h := startEngineWith(t, fake.New(), core.EngineConfig{
		Shares: byClaim(map[string]int{"chat": 50, "batch": 50}), Groups: byClaimGroup,
		Priorities: func(_ core.QueueID, p core.ProcessInfo) int { return map[string]int{"chat": 1}[p.Claim] },
		MaxUrgent:  50 * time.Millisecond,
	})
	chat, batch := h.add(1, "GPU-0", "chat"), h.add(2, "GPU-0", "batch")
	h.turns(map[core.QueueID]time.Duration{chat: us(5000), batch: us(5000)})

	h.b.Emit(core.Urgent{Process: batch.Process, For: 100 * time.Millisecond})
	if running, _ := h.watch(60*time.Millisecond, chat, batch); running != 1 {
		t.Errorf("an app without priority had someone paused %.0f%% of the time", 100*(1-running))
	}

	h.b.Emit(core.Urgent{Process: chat.Process, For: time.Hour})
	began := time.Now()
	h.eventually("paused", func() bool { return h.paused(batch) })
	h.eventually("runs again", func() bool { return !h.paused(batch) })
	if held := time.Since(began); held > 300*time.Millisecond {
		t.Errorf("held for %v by one call, want at most about 50ms", held)
	}
}

// Urgent work goes over the slots of a limit: the capped app is off in the
// urgent app's hold, and the urgent app is on even in the capped app's slot.
func TestUrgentGoesOverSlots(t *testing.T) {
	h := startPriority(t, map[string]int{"chat": 70, "batch": 30}, map[string]int{"batch": 30}, map[string]int{"chat": 1}, 0)
	chat, batch := h.add(1, "GPU-0", "chat"), h.add(2, "GPU-0", "batch")
	h.eventually("slots are running", func() bool { return h.paused(chat) })

	h.b.Emit(core.Urgent{Process: chat.Process, For: 150 * time.Millisecond})
	h.eventually("the capped app is off and the urgent one on", func() bool { return h.paused(batch) && !h.paused(chat) })
	var n, bad int
	for end := time.Now().Add(100 * time.Millisecond); time.Now().Before(end); time.Sleep(200 * time.Microsecond) {
		n++
		if h.paused(chat) || !h.paused(batch) {
			bad++
		}
	}
	if bad*10 > n {
		t.Errorf("in the hold, the slots had their way in %d of %d looks", bad, n)
	}
	// Afterwards the slots are back.
	h.eventually("the urgent app is paused in the other's slot again", func() bool { return h.paused(chat) })
}

// A GPU with a priority app takes shorter turns, so that app never waits
// long; other GPUs keep the normal shortest turn.
func TestPriorityTurn(t *testing.T) {
	h := startPriority(t, map[string]int{"chat": 90, "batch": 10, "far": 90, "far2": 10}, nil, map[string]int{"chat": 1}, 2*time.Millisecond)
	chat, batch := h.add(1, "GPU-0", "chat"), h.add(2, "GPU-0", "batch")
	far, far2 := h.add(3, "GPU-1", "far"), h.add(4, "GPU-1", "far2")
	h.turns(map[core.QueueID]time.Duration{chat: us(18000), batch: us(2000), far: us(45000), far2: us(5000)})
}
