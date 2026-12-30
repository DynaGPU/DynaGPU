package core

import (
	"context"
	"errors"
	"log/slog"
	"sort"
	"strings"
	"sync"
	"time"
)

// An app that uses several GPUs at once, such as a training job with one
// process per GPU, only makes progress while it is on all of them. Each
// GPU's own scheduler takes turns on its own clock, so with shares alone
// such an app runs far below its share: 34.8% for a 70% share on two GPUs
// (spike week 3, E11). The engine fixes that by switching the app in and
// out on all its GPUs together, with pauses, in windows it times itself.
//
// Words: a group is the queues of one app. A gang is a group with managed
// queues on more than one GPU. A set is the GPUs that gangs tie together.

// GroupFunc says which app a queue belongs to. Queues with the same answer
// are scheduled as one app. An empty answer means the process by itself.
//
// Like ShareFunc, it must answer from memory.
type GroupFunc func(QueueID, ProcessInfo) string

// GangConfig says what to do about apps that use several GPUs.
type GangConfig struct {
	// Align switches such an app on all its GPUs together. Without it the
	// engine only warns, and each GPU takes turns on its own.
	Align bool
	// Window is how long one round of slots takes. Default 100 ms.
	Window time.Duration
	// MinSlot is the shortest slot. A round with a smaller share in it
	// takes longer than Window. Default 10 ms.
	MinSlot time.Duration
}

// Defaults for GangConfig.
const (
	DefaultGangWindow  = 100 * time.Millisecond
	DefaultGangMinSlot = 10 * time.Millisecond
)

// Control calls of the gang scheduler, as an Observer is told about them.
const (
	OpPause  = "pause"
	OpResume = "resume"
)

// gangQueue is one managed queue, as the gang planner sees it.
type gangQueue struct {
	q     QueueID
	group string
	share int
}

// gangSlot is one part of a set's round: who is kept off the GPUs in it.
type gangSlot struct {
	gang   string // the gang that has the slot; "" is the slot for everyone else
	length time.Duration
	paused []QueueID // sorted
}

// gangSet is the schedule of GPUs that gangs tie together.
type gangSet struct {
	gpus   []string // sorted
	gangs  []string // sorted
	slots  []gangSlot
	round  time.Duration // the sum of the slots
	weight int           // what the slots stand for, added up; over 100 means nobody gets its full share
}

func (s *gangSet) key() string { return strings.Join(s.gpus, ",") }

// gangPlan is every set on the node.
type gangPlan struct {
	sets  []gangSet
	gangs map[string]time.Duration // gang -> its slot; 0 when it needs none
	gpus  map[string]*gangSet
	// open is, for each GPU with slots, how long in a round its apps that
	// use one GPU are not kept off it.
	open map[string]time.Duration
}

func (p *gangPlan) same(o *gangPlan) bool {
	if p == nil || o == nil {
		return p == o
	}
	if len(p.sets) != len(o.sets) {
		return false
	}
	for i := range p.sets {
		if !sameSlots(p.sets[i], o.sets[i]) {
			return false
		}
	}
	return true
}

func sameSlots(a, b gangSet) bool {
	if a.key() != b.key() || len(a.slots) != len(b.slots) {
		return false
	}
	for i := range a.slots {
		x, y := a.slots[i], b.slots[i]
		if x.gang != y.gang || x.length != y.length || len(x.paused) != len(y.paused) {
			return false
		}
		for j := range x.paused {
			if x.paused[j] != y.paused[j] {
				return false
			}
		}
	}
	return true
}

// planGangs works out the slots.
//
// In each set the gangs take turns: a gang's slot is its share of the
// round, and in it every other managed app is kept off the gang's GPUs.
// One more slot, as long as the busiest GPU's other apps need, has every
// gang off: there the apps that use one GPU run, sharing it by their turn
// lengths as they do on any GPU. They also run on a GPU whenever the gang
// that has the slot does not use it.
//
// A gang with no other managed app on its GPUs needs no slots at all.
func planGangs(queues []gangQueue, cfg GangConfig) *gangPlan {
	gpusOf := map[string]map[string]bool{}
	for _, q := range queues {
		if q.group == "" {
			continue
		}
		if gpusOf[q.group] == nil {
			gpusOf[q.group] = map[string]bool{}
		}
		gpusOf[q.group][q.q.GPU] = true
	}
	// Join the GPUs each gang uses.
	parent := map[string]string{}
	var find func(string) string
	find = func(g string) string {
		if p, ok := parent[g]; ok && p != g {
			parent[g] = find(p)
			return parent[g]
		}
		parent[g] = g
		return g
	}
	isGang := map[string]bool{}
	for group, gpus := range gpusOf {
		if len(gpus) < 2 {
			continue
		}
		isGang[group] = true
		first := ""
		for gpu := range gpus {
			if first == "" {
				first = find(gpu)
			} else {
				parent[find(gpu)] = first
			}
		}
	}
	if len(isGang) == 0 {
		return nil
	}

	type building struct {
		gpus   map[string]bool
		weight map[string]int // gang -> its share
		rest   map[string]int // GPU -> the shares of its other apps, added up
	}
	sets := map[string]*building{}
	for _, q := range queues {
		if _, tied := parent[q.q.GPU]; !tied {
			continue
		}
		root := find(q.q.GPU)
		b := sets[root]
		if b == nil {
			b = &building{gpus: map[string]bool{}, weight: map[string]int{}, rest: map[string]int{}}
			sets[root] = b
		}
		b.gpus[q.q.GPU] = true
		if isGang[q.group] {
			b.weight[q.group] = max(b.weight[q.group], q.share)
		} else {
			b.rest[q.q.GPU] += q.share
		}
	}

	plan := &gangPlan{gangs: map[string]time.Duration{}, gpus: map[string]*gangSet{}, open: map[string]time.Duration{}}
	for root, b := range sets {
		set := gangSet{gpus: sortedKeys(b.gpus), gangs: sortedKeys(b.weight)}
		rest := 0
		for _, w := range b.rest {
			rest = max(rest, w)
		}
		set.weight = rest
		for _, w := range b.weight {
			set.weight += w
		}
		for _, g := range set.gangs {
			plan.gangs[g] = 0
		}
		if len(set.gangs) > 1 || rest > 0 {
			slot := func(gang string, weight int) {
				s := gangSlot{gang: gang, length: max(cfg.Window*time.Duration(weight)/time.Duration(set.weight), cfg.MinSlot)}
				for _, q := range queues {
					if _, tied := parent[q.q.GPU]; !tied || find(q.q.GPU) != root || q.group == gang && gang != "" {
						continue
					}
					// Off: every other gang, and in a gang's slot the
					// other apps on that gang's GPUs.
					if isGang[q.group] || gang != "" && gpusOf[gang][q.q.GPU] {
						s.paused = append(s.paused, q.q)
					}
				}
				sort.Slice(s.paused, func(i, j int) bool { return s.paused[i].String() < s.paused[j].String() })
				set.slots = append(set.slots, s)
				set.round += s.length
				if gang != "" {
					plan.gangs[gang] = s.length
				}
			}
			for _, g := range set.gangs {
				slot(g, b.weight[g])
			}
			if rest > 0 {
				slot("", rest)
			}
		}
		plan.sets = append(plan.sets, set)
	}
	sort.Slice(plan.sets, func(i, j int) bool { return plan.sets[i].key() < plan.sets[j].key() })
	for i := range plan.sets {
		set := &plan.sets[i]
		for _, gpu := range set.gpus {
			plan.gpus[gpu] = set
			if len(set.slots) == 0 {
				continue
			}
			plan.open[gpu] = set.round
			for _, sl := range set.slots {
				if sl.gang != "" && gpusOf[sl.gang][gpu] {
					plan.open[gpu] -= sl.length
				}
			}
		}
	}
	return plan
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// gangRunner keeps the slots: at every slot's start it pauses and resumes
// what differs. One goroutine runs it; the engine hands it plans.
//
// What it must never do is leave an app paused for good. So: an app is
// resumed as soon as no slot wants it paused, a resume that fails is tried
// again until it works or the app is gone, and when the runner stops the
// backend puts every queue back (see Backend.Run).
type gangRunner struct {
	backend  Backend
	observer Observer
	log      *slog.Logger
	retry    time.Duration // how soon a failed resume is tried again

	mu      sync.Mutex
	plan    *gangPlan
	live    map[QueueID]bool // every queue there is; nil until the first plan
	resets  []QueueID        // queues whose settings the backend dropped
	changed chan struct{}
}

func newGangRunner(b Backend, o Observer, log *slog.Logger) *gangRunner {
	return &gangRunner{backend: b, observer: o, log: log, retry: 10 * time.Millisecond, changed: make(chan struct{}, 1)}
}

// set hands the runner a new plan, nil for none, and the queues that exist.
func (r *gangRunner) set(p *gangPlan, live map[QueueID]bool) {
	r.mu.Lock()
	r.plan, r.live = p, live
	r.mu.Unlock()
	r.poke()
}

// reset tells the runner that a queue is running again by the backend's
// own doing: its lease ran out.
func (r *gangRunner) reset(q QueueID) {
	r.mu.Lock()
	r.resets = append(r.resets, q)
	r.mu.Unlock()
	r.poke()
}

func (r *gangRunner) poke() {
	select {
	case r.changed <- struct{}{}:
	default:
	}
}

type gangResult struct {
	q     QueueID
	pause bool
	took  time.Duration
	err   error
}

// run keeps the slots until ctx is done.
func (r *gangRunner) run(ctx context.Context) {
	type running struct {
		set  gangSet
		slot int
		ends time.Time
	}
	var (
		sets    = map[string]*running{}
		paused  = map[QueueID]bool{} // what the backend holds paused, as far as we know
		busy    = map[QueueID]bool{} // a call for the queue has not come back
		results = make(chan gangResult, 16)
		timer   = time.NewTimer(time.Hour)
		again   time.Time // when to retry a failed resume
	)
	defer timer.Stop()
	for {
		// Take in the newest plan.
		r.mu.Lock()
		plan, live, resets := r.plan, r.live, r.resets
		r.resets = nil
		r.mu.Unlock()
		for _, q := range resets {
			delete(paused, q)
		}
		if live != nil {
			for q := range paused {
				if !live[q] {
					delete(paused, q) // gone, and so is its pause
				}
			}
		}
		now := time.Now()
		keep := map[string]bool{}
		if plan != nil {
			for _, s := range plan.sets {
				if len(s.slots) == 0 {
					continue
				}
				keep[s.key()] = true
				if old := sets[s.key()]; old == nil || !sameSlots(old.set, s) {
					sets[s.key()] = &running{set: s, ends: now.Add(s.slots[0].length)}
				}
			}
		}
		for k := range sets {
			if !keep[k] {
				delete(sets, k)
			}
		}

		// Move on every set whose slot is over. A set that fell behind, by
		// a slow call or a busy machine, starts its next slot now: catching
		// up would give that slot's apps less than their time.
		for _, s := range sets {
			if !now.Before(s.ends) {
				s.slot = (s.slot + 1) % len(s.set.slots)
				s.ends = now.Add(s.set.slots[s.slot].length)
			}
		}

		// Make the backend match.
		want := map[QueueID]bool{}
		for _, s := range sets {
			for _, q := range s.set.slots[s.slot].paused {
				want[q] = true
			}
		}
		call := func(q QueueID, pause bool) {
			if busy[q] {
				return // one call at a time for a queue; look again when it is back
			}
			busy[q] = true
			go func() {
				began := time.Now()
				var err error
				if pause {
					err = r.backend.Pause(ctx, q)
				} else {
					err = r.backend.Resume(ctx, q)
				}
				results <- gangResult{q, pause, time.Since(began), err}
			}()
		}
		for q := range want {
			if !paused[q] {
				call(q, true)
			}
		}
		if !now.Before(again) {
			for q := range paused {
				if !want[q] {
					call(q, false)
				}
			}
		}

		// Sleep until the next slot ends, a retry is due, or something changes.
		var next time.Time
		if again.After(now) {
			next = again
		}
		for _, s := range sets {
			if next.IsZero() || s.ends.Before(next) {
				next = s.ends
			}
		}
		if !timer.Stop() {
			select {
			case <-timer.C:
			default:
			}
		}
		if !next.IsZero() {
			timer.Reset(time.Until(next))
		}
		select {
		case <-ctx.Done():
			// The engine stops the backend next, which resumes everything.
			// Do not leave calls writing to nobody.
			for len(busy) > 0 {
				delete(busy, (<-results).q)
			}
			return
		case <-r.changed:
		case <-timer.C:
		case res := <-results:
			delete(busy, res.q)
			if ctx.Err() != nil {
				continue
			}
			op := OpResume
			if res.pause {
				op = OpPause
			}
			r.observer.ControlCall(op, res.q, res.took, res.err)
			switch {
			case res.err == nil:
				if res.pause {
					paused[res.q] = true
				} else {
					delete(paused, res.q)
				}
			case errors.Is(res.err, ErrUnknownQueue):
				delete(paused, res.q) // the app is gone
			case res.pause:
				// Not paused: the app runs when it should not, for one slot.
				r.log.Warn("could not pause an app for a multi-GPU app's slot", "queue", res.q.String(), "err", res.err)
			default:
				// Still paused, and it must not stay so.
				again = time.Now().Add(r.retry)
				r.log.Error("could not resume an app, trying again", "queue", res.q.String(), "err", res.err, "retry_in", r.retry)
			}
		}
	}
}
