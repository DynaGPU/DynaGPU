package core

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

func q(n int) QueueID { return QueueID{Process: ProcessID(n), GPU: "GPU-0"} }

func reqs(shares ...int) []ShareRequest {
	out := make([]ShareRequest, len(shares))
	for i, s := range shares {
		out[i] = ShareRequest{Queue: q(i), Share: s}
	}
	return out
}

func us(n int) time.Duration { return time.Duration(n) * time.Microsecond }

func TestPlan(t *testing.T) {
	tests := []struct {
		name          string
		shares        []int
		want          []time.Duration
		overcommitted bool
		clamped       bool
	}{
		// The README's example: 70/30 with the 5 ms minimum.
		{name: "70/30", shares: []int{70, 30}, want: []time.Duration{us(11667), us(5000)}},
		{name: "95/5", shares: []int{95, 5}, want: []time.Duration{us(95000), us(5000)}},
		{name: "90/10", shares: []int{90, 10}, want: []time.Duration{us(45000), us(5000)}},
		{name: "50/50", shares: []int{50, 50}, want: []time.Duration{us(5000), us(5000)}},
		{name: "60/40", shares: []int{60, 40}, want: []time.Duration{us(7500), us(5000)}},
		{name: "ten apps at 10", shares: []int{10, 10, 10, 10, 10, 10, 10, 10, 10, 10},
			want: []time.Duration{us(5000), us(5000), us(5000), us(5000), us(5000), us(5000), us(5000), us(5000), us(5000), us(5000)}},
		// One app alone gets the whole cycle, whatever its share.
		{name: "one app", shares: []int{30}, want: []time.Duration{us(10000)}},
		// Shares that do not fill the GPU are still split in proportion.
		{name: "20/20 of 100", shares: []int{20, 20}, want: []time.Duration{us(5000), us(5000)}},
		{name: "50/25/25", shares: []int{50, 25, 25}, want: []time.Duration{us(10000), us(5000), us(5000)}},
		{name: "over 100", shares: []int{80, 60}, want: []time.Duration{us(6667), us(5000)}, overcommitted: true},
		{name: "99/1", shares: []int{99, 1}, want: []time.Duration{us(495000), us(5000)}},
		// Past 200 to 1 the long turn hits the backend's limit.
		{name: "clamped", shares: []int{5000, 1}, want: []time.Duration{time.Second, us(5000)},
			overcommitted: true, clamped: true},
		{name: "nothing", shares: nil, want: nil},
	}
	cfg := DefaultPlannerConfig()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p, err := cfg.Plan(reqs(tc.shares...))
			if err != nil {
				t.Fatal(err)
			}
			if len(p.Turns) != len(tc.want) {
				t.Fatalf("%d turns, want %d", len(p.Turns), len(tc.want))
			}
			var cycle time.Duration
			for i, want := range tc.want {
				if got := p.Turns[q(i)]; got != want {
					t.Errorf("queue %d (share %d): turn %v, want %v", i, tc.shares[i], got, want)
				}
				cycle += want
			}
			if p.Cycle != cycle {
				t.Errorf("Cycle = %v, want the sum of the turns %v", p.Cycle, cycle)
			}
			if p.Overcommitted != tc.overcommitted || p.Clamped != tc.clamped {
				t.Errorf("Overcommitted=%v Clamped=%v, want %v %v", p.Overcommitted, p.Clamped, tc.overcommitted, tc.clamped)
			}
		})
	}
}

func TestPlanRejects(t *testing.T) {
	cfg := DefaultPlannerConfig()
	bad := map[string][]ShareRequest{
		"zero share":     reqs(70, 0),
		"negative share": reqs(70, -30),
		"huge share":     reqs(70, maxShare+1),
		"huge total":     reqs(maxShare, maxShare),
		"same queue twice": {
			{Queue: q(1), Share: 50}, {Queue: q(1), Share: 50},
		},
	}
	for name, r := range bad {
		if p, err := cfg.Plan(r); err == nil {
			t.Errorf("%s: got plan %+v, want an error", name, p)
		}
	}
	for name, c := range map[string]PlannerConfig{
		"zero":            {},
		"min above cycle": {Cycle: time.Millisecond, MinTurn: 5 * time.Millisecond, MaxTurn: time.Second},
		"max below cycle": {Cycle: 10 * time.Millisecond, MinTurn: 5 * time.Millisecond, MaxTurn: time.Millisecond},
		"sub-microsecond": {Cycle: 10 * time.Millisecond, MinTurn: time.Nanosecond, MaxTurn: time.Second},
	} {
		if _, err := c.Plan(reqs(50, 50)); err == nil {
			t.Errorf("config %s: want an error", name)
		}
	}
}

// For any sensible set of shares: no turn is below the minimum or above the
// maximum, the smallest share gets the smallest turn, and each app's part of
// the cycle is its part of the shares.
func TestPlanProperties(t *testing.T) {
	cfg := DefaultPlannerConfig()
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 5000; i++ {
		n := 1 + rng.Intn(16)
		shares := make([]int, n)
		total := 0
		for j := range shares {
			shares[j] = 1 + rng.Intn(100)
			total += shares[j]
		}
		p, err := cfg.Plan(reqs(shares...))
		if err != nil {
			t.Fatalf("shares %v: %v", shares, err)
		}
		if p.Clamped {
			t.Fatalf("shares %v: clamped, but none are 200 to 1 apart", shares)
		}
		if p.TotalShare != total || p.Overcommitted != (total > 100) {
			t.Fatalf("shares %v: TotalShare=%d Overcommitted=%v", shares, p.TotalShare, p.Overcommitted)
		}
		for j, s := range shares {
			turn := p.Turns[q(j)]
			if turn < cfg.MinTurn || turn > cfg.MaxTurn {
				t.Fatalf("shares %v: queue %d has turn %v", shares, j, turn)
			}
			if turn%time.Microsecond != 0 {
				t.Fatalf("shares %v: turn %v is not whole microseconds", shares, turn)
			}
			got := float64(turn) / float64(p.Cycle)
			want := float64(s) / float64(total)
			// Rounding to 1 µs in turns of 5 ms or more: under 0.02 points.
			if math.Abs(got-want) > 0.0002 {
				t.Fatalf("shares %v: queue %d gets %.4f%% of the cycle, want %.4f%%", shares, j, got*100, want*100)
			}
		}
	}
}

func TestLevel(t *testing.T) {
	tests := []struct {
		caps Capabilities
		want Level
	}{
		{Capabilities{WeightedTimeslice: true, PauseResume: true, MidKernelPreempt: true}, LevelFull},
		// Without mid-kernel preemption a long kernel overruns its turn.
		{Capabilities{WeightedTimeslice: true, PauseResume: true}, LevelDutyCycle},
		{Capabilities{PauseResume: true, PriorityOnly: true}, LevelDutyCycle},
		{Capabilities{WeightedTimeslice: true}, LevelNone},
		{Capabilities{PriorityOnly: true, SpatialPartition: true}, LevelPriorityOnly},
		{Capabilities{SpatialPartition: true}, LevelPartition},
		{Capabilities{}, LevelNone},
	}
	for _, tc := range tests {
		if got := tc.caps.Level(); got != tc.want {
			t.Errorf("%+v: level %s, want %s", tc.caps, got, tc.want)
		}
	}
	if LevelFull.String() != "full" || LevelNone.String() != "none" || Level(99).String() != "none" {
		t.Error("Level.String is wrong")
	}
}
