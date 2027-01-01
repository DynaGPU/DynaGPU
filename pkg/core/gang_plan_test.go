package core

import (
	"fmt"
	"strings"
	"testing"
	"time"
)

func gq(proc int, gpu, group string, share int) gangQueue {
	return gangQueue{q: QueueID{Process: ProcessID(proc), GPU: gpu}, group: group, share: share}
}

// describe writes a plan as text: one line per slot.
func describe(p *gangPlan) string {
	if p == nil {
		return "none"
	}
	var b strings.Builder
	for _, s := range p.sets {
		fmt.Fprintf(&b, "set %s round=%v weight=%d\n", s.key(), s.round, s.weight)
		for _, sl := range s.slots {
			who := sl.gang
			if who == "" {
				who = "(others)"
			}
			var off []string
			for _, q := range sl.paused {
				off = append(off, fmt.Sprintf("%d@%s", q.Process, q.GPU))
			}
			fmt.Fprintf(&b, "  %s %v off: %s\n", who, sl.length, strings.Join(off, " "))
		}
	}
	return strings.TrimSpace(b.String())
}

func TestPlanGangs(t *testing.T) {
	cfg := GangConfig{Align: true, Window: 100 * time.Millisecond, MinSlot: 10 * time.Millisecond}
	for _, tc := range []struct {
		name   string
		queues []gangQueue
		want   string
	}{
		{"nothing", nil, "none"},
		{"apps on one GPU each are not our business",
			[]gangQueue{gq(1, "g0", "a", 70), gq(2, "g0", "b", 30), gq(3, "g1", "", 50)}, "none"},
		{"two processes of an app on the same GPU are not a gang",
			[]gangQueue{gq(1, "g0", "a", 70), gq(2, "g0", "a", 70)}, "none"},
		{"a gang with its GPUs to itself needs no slots",
			[]gangQueue{gq(1, "g0", "train", 70), gq(2, "g1", "train", 70)},
			"set g0,g1 round=0s weight=70"},
		{"the spike's E11: a 70% job on two GPUs, a 30% app on each",
			[]gangQueue{gq(1, "g0", "train", 70), gq(2, "g1", "train", 70), gq(3, "g0", "a", 30), gq(4, "g1", "b", 30)},
			`set g0,g1 round=100ms weight=100
  train 70ms off: 3@g0 4@g1
  (others) 30ms off: 1@g0 2@g1`},
		{"only one of the gang's GPUs is shared",
			[]gangQueue{gq(1, "g0", "train", 50), gq(2, "g1", "train", 50), gq(3, "g1", "b", 50)},
			`set g0,g1 round=100ms weight=100
  train 50ms off: 3@g1
  (others) 50ms off: 1@g0 2@g1`},
		{"two gangs on the same GPUs take turns",
			[]gangQueue{gq(1, "g0", "x", 60), gq(2, "g1", "x", 60), gq(3, "g0", "y", 40), gq(4, "g1", "y", 40)},
			`set g0,g1 round=100ms weight=100
  x 60ms off: 3@g0 4@g1
  y 40ms off: 1@g0 2@g1`},
		{"gangs that share one GPU tie three together; a single-GPU app runs when its GPU's gang is off",
			[]gangQueue{gq(1, "g0", "x", 50), gq(2, "g1", "x", 50), gq(3, "g1", "y", 50), gq(4, "g2", "y", 50), gq(5, "g2", "c", 50)},
			`set g0,g1,g2 round=99.999999ms weight=150
  x 33.333333ms off: 3@g1 4@g2
  y 33.333333ms off: 1@g0 2@g1 5@g2
  (others) 33.333333ms off: 1@g0 2@g1 3@g1 4@g2`},
		{"gangs on separate GPUs are separate sets, and other GPUs are left out",
			[]gangQueue{gq(1, "g0", "x", 50), gq(2, "g1", "x", 50), gq(3, "g0", "a", 50),
				gq(4, "g2", "y", 80), gq(5, "g3", "y", 80), gq(6, "g3", "b", 20), gq(7, "g4", "c", 100)},
			`set g0,g1 round=100ms weight=100
  x 50ms off: 3@g0
  (others) 50ms off: 1@g0 2@g1
set g2,g3 round=100ms weight=100
  y 80ms off: 6@g3
  (others) 20ms off: 4@g2 5@g3`},
		{"a small share gets the shortest slot, and the round grows",
			[]gangQueue{gq(1, "g0", "x", 95), gq(2, "g1", "x", 95), gq(3, "g0", "a", 5)},
			`set g0,g1 round=105ms weight=100
  x 95ms off: 3@g0
  (others) 10ms off: 1@g0 2@g1`},
		{"several processes of a gang on one GPU switch with it",
			[]gangQueue{gq(1, "g0", "x", 70), gq(2, "g0", "x", 70), gq(3, "g1", "x", 70), gq(4, "g1", "a", 30)},
			`set g0,g1 round=100ms weight=100
  x 70ms off: 4@g1
  (others) 30ms off: 1@g0 2@g0 3@g1`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := planGangs(tc.queues, cfg)
			if got := describe(p); got != tc.want {
				t.Errorf("got:\n%s\nwant:\n%s", got, tc.want)
			}
			// No slot may pause the app that owns it, and no app may be
			// paused in every slot.
			if p == nil {
				return
			}
			for _, s := range p.sets {
				times := map[QueueID]int{}
				for _, sl := range s.slots {
					for _, q := range sl.paused {
						times[q]++
						for _, in := range tc.queues {
							if in.q == q && in.group == sl.gang && sl.gang != "" {
								t.Errorf("slot of %s pauses its own queue %s", sl.gang, q)
							}
						}
					}
				}
				for q, n := range times {
					if n == len(s.slots) {
						t.Errorf("queue %s is paused in every slot", q)
					}
				}
			}
		})
	}
}

func TestGangPlanSame(t *testing.T) {
	cfg := GangConfig{Align: true, Window: 100 * time.Millisecond, MinSlot: 10 * time.Millisecond}
	qs := []gangQueue{gq(1, "g0", "x", 70), gq(2, "g1", "x", 70), gq(3, "g0", "a", 30)}
	a, b := planGangs(qs, cfg), planGangs(qs, cfg)
	if !a.same(b) || a.same(nil) || !(*gangPlan)(nil).same(nil) {
		t.Error("same plans must compare equal, and a plan must differ from none")
	}
	qs[2].share = 40
	if a.same(planGangs(qs, cfg)) {
		t.Error("a changed share must change the plan")
	}
}

func lq(proc int, gpu, group string, share, limit int) gangQueue {
	q := gq(proc, gpu, group, share)
	q.limit = limit
	return q
}

func TestPlanLimits(t *testing.T) {
	cfg := GangConfig{Window: 100 * time.Millisecond, MinSlot: 10 * time.Millisecond}
	for _, tc := range []struct {
		name   string
		queues []gangQueue
		want   string
	}{
		{"alone: the GPU idles for the rest of the round",
			[]gangQueue{lq(1, "g0", "c", 40, 40)},
			`set g0 round=100ms weight=100
  c 40ms off: 
  (others) 60ms off: 1@g0`},
		{"a busy neighbour is kept off in the capped app's slot",
			[]gangQueue{lq(1, "g0", "c", 30, 30), gq(2, "g0", "n", 70)},
			`set g0 round=100ms weight=100
  c 30ms off: 2@g0
  (others) 70ms off: 1@g0`},
		{"a limit above the share takes what nobody was promised, and no more",
			[]gangQueue{lq(1, "g0", "c", 30, 50), gq(2, "g0", "n", 40)},
			`set g0 round=100ms weight=100
  c 50ms off: 2@g0
  (others) 50ms off: 1@g0`},
		{"a limit above the share, with everything promised, is the share",
			[]gangQueue{lq(1, "g0", "c", 30, 50), gq(2, "g0", "n", 70)},
			`set g0 round=100ms weight=100
  c 30ms off: 2@g0
  (others) 70ms off: 1@g0`},
		{"a limit below the share wins",
			[]gangQueue{lq(1, "g0", "c", 60, 20)},
			`set g0 round=100ms weight=100
  c 20ms off: 
  (others) 80ms off: 1@g0`},
		{"a small limit makes the round longer, not the slot",
			[]gangQueue{lq(1, "g0", "c", 5, 5)},
			`set g0 round=200ms weight=100
  c 10ms off: 
  (others) 190ms off: 1@g0`},
		{"two capped apps each have a slot",
			[]gangQueue{lq(1, "g0", "a", 20, 20), lq(2, "g0", "b", 30, 30)},
			`set g0 round=100ms weight=100
  a 20ms off: 2@g0
  b 30ms off: 1@g0
  (others) 50ms off: 1@g0 2@g0`},
		{"a process by itself can have a limit",
			[]gangQueue{lq(7, "g0", "", 40, 40)},
			`set g0 round=100ms weight=100
  process/7 40ms off: 
  (others) 60ms off: 7@g0`},
		{"without align, an app on two GPUs gets no slots, and a capped app on one of them does",
			[]gangQueue{gq(1, "g0", "train", 50), gq(2, "g1", "train", 50), lq(3, "g1", "c", 50, 50)},
			`set g1 round=100ms weight=100
  c 50ms off: 2@g1
  (others) 50ms off: 3@g1`},
		{"a capped app on two GPUs is switched on both together",
			[]gangQueue{lq(1, "g0", "c", 40, 40), lq(2, "g1", "c", 40, 40), gq(3, "g1", "n", 60)},
			`set g0,g1 round=100ms weight=100
  c 40ms off: 3@g1
  (others) 60ms off: 1@g0 2@g1`},
		{"shares over 100: every slot shrinks, so the limit still holds",
			[]gangQueue{lq(1, "g0", "c", 50, 50), gq(2, "g0", "n", 75)},
			`set g0 round=100ms weight=125
  c 40ms off: 2@g0
  (others) 60ms off: 1@g0`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := describe(planGangs(tc.queues, cfg)); got != tc.want {
				t.Errorf("got:\n%s\nwant:\n%s", got, tc.want)
			}
		})
	}
}
