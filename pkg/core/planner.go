package core

import (
	"errors"
	"fmt"
	"time"
)

// PlannerConfig holds the turn rules for one GPU.
type PlannerConfig struct {
	// Cycle is how long one round of turns takes when no turn would be
	// shorter than MinTurn.
	Cycle time.Duration
	// MinTurn is the shortest turn given. Shorter turns waste GPU time on
	// switching: 1 ms turns cost 10–13% of throughput, 5 ms turns about 4%
	// (spike/results/week2.md, E7). If a share would need a shorter turn,
	// every turn gets longer instead.
	MinTurn time.Duration
	// MaxTurn is the longest turn the backend accepts.
	MaxTurn time.Duration
}

// DefaultPlannerConfig is the tested setting: a 10 ms cycle, 5 ms minimum.
func DefaultPlannerConfig() PlannerConfig {
	return PlannerConfig{Cycle: 10 * time.Millisecond, MinTurn: 5 * time.Millisecond, MaxTurn: time.Second}
}

// ShareRequest is one queue's share of a GPU's time: a weight, normally the
// percentage from the app's claim.
type ShareRequest struct {
	Queue QueueID
	Share int
}

// Plan is the turn length of every queue on one GPU.
type Plan struct {
	Turns map[QueueID]time.Duration
	// Cycle is the sum of all turns: how long until a queue's next turn when
	// every app is busy.
	Cycle time.Duration
	// TotalShare is the sum of the shares asked for.
	TotalShare int
	// Overcommitted: the shares add up to more than 100. Turns are still in
	// proportion, so every app gets less than it asked for.
	Overcommitted bool
	// Clamped: a turn hit MaxTurn, so the turns are not in proportion to the
	// shares. This needs shares further apart than about 200 to 1.
	Clamped bool
}

// Plan works out turn lengths from shares:
//
//	turn = Cycle × share ÷ total of all shares
//
// and, if that makes the smallest turn shorter than MinTurn, stretches every
// turn by the same factor so that the smallest is exactly MinTurn. Turns are
// whole microseconds, the unit GPU drivers take.
func (c PlannerConfig) Plan(reqs []ShareRequest) (Plan, error) {
	if c.MinTurn < time.Microsecond || c.Cycle < c.MinTurn || c.MaxTurn < c.Cycle {
		return Plan{}, fmt.Errorf("planner config %+v: need 1µs <= MinTurn <= Cycle <= MaxTurn", c)
	}
	p := Plan{Turns: make(map[QueueID]time.Duration, len(reqs))}
	if len(reqs) == 0 {
		return p, nil
	}

	total, smallest := int64(0), int64(0)
	for _, r := range reqs {
		if r.Share <= 0 {
			return Plan{}, fmt.Errorf("queue %s: share %d, must be more than 0", r.Queue, r.Share)
		}
		if r.Share > maxShare {
			return Plan{}, fmt.Errorf("queue %s: share %d is too large", r.Queue, r.Share)
		}
		if _, dup := p.Turns[r.Queue]; dup {
			return Plan{}, fmt.Errorf("queue %s: listed twice", r.Queue)
		}
		p.Turns[r.Queue] = 0
		total += int64(r.Share)
		if smallest == 0 || int64(r.Share) < smallest {
			smallest = int64(r.Share)
		}
	}
	if total > maxShare {
		return Plan{}, errors.New("shares add up to too much")
	}
	p.TotalShare = int(total)
	p.Overcommitted = total > 100

	// A turn is share × num ÷ den microseconds. Use the plain cycle unless
	// that leaves the smallest share with less than MinTurn.
	num, den := c.Cycle.Microseconds(), total
	if minUS := c.MinTurn.Microseconds(); smallest*num < minUS*den {
		num, den = minUS, smallest
	}
	maxUS := c.MaxTurn.Microseconds()
	for _, r := range reqs {
		us := (int64(r.Share)*num + den/2) / den // rounded to the nearest µs
		if us > maxUS {
			us = maxUS
			p.Clamped = true
		}
		turn := time.Duration(us) * time.Microsecond
		p.Turns[r.Queue] = turn
		p.Cycle += turn
	}
	return p, nil
}

// maxShare keeps the arithmetic far from overflow. Shares are percentages;
// nothing sensible comes near it.
const maxShare = 1_000_000
