package core

import (
	"context"
	"errors"
	"fmt"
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
	limit int // the most GPU time the app may have, out of 100; 0 is no limit
}

// LimitFunc says the most GPU time a queue's app may have, out of 100,
// however idle the GPU is. 0 means no limit. Like ShareFunc, it must answer
// from memory.
type LimitFunc func(QueueID, ProcessInfo) int

// slotGroup is the name an app goes by in the slots. An app with a limit
// that is a process by itself still needs one.
func slotGroup(q QueueID, group string) string {
	if group == "" {
		return fmt.Sprintf("process/%d", q.Process)
	}
	return group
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

// slotOf is the slot of an app that has one of its own.
func (p *gangPlan) slotOf(group string) (time.Duration, bool) {
	if p == nil {
		return 0, false
	}
	d, ok := p.gangs[group]
	return d, ok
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
//
// An app with a limit is given slots in the same way, on one GPU or on
// several: it runs only in its own slot, with the other managed apps kept
// off, so the slot is all the GPU time it can have. Its slot is its share,
// plus what no other app on its GPUs was promised, up to its limit. What is
// then left of the round goes to the slot of the apps without a limit; with
// none of those, the GPU idles there. A round on GPUs with a limit always
// stands for 100, so a slot is the same part of wall-clock time as of the
// round.
//
// Without cfg.Align only apps with a limit get slots.
func planGangs(queues []gangQueue, cfg GangConfig) *gangPlan {
	gpusOf := map[string]map[string]bool{}
	limitOf := map[string]int{}
	for i := range queues {
		q := &queues[i]
		if q.limit > 0 {
			q.group = slotGroup(q.q, q.group)
			if l, ok := limitOf[q.group]; !ok || q.limit < l {
				limitOf[q.group] = q.limit
			}
		}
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
		if limitOf[group] == 0 && (len(gpus) < 2 || !cfg.Align) {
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
			w := max(b.weight[q.group], q.share)
			if l := limitOf[q.group]; l > 0 && w > l {
				w = l
			}
			b.weight[q.group] = w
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
		limited := false
		for _, g := range set.gangs {
			plan.gangs[g] = 0
			limited = limited || limitOf[g] > 0
		}
		window, minSlot := cfg.Window, cfg.MinSlot
		if limited {
			// Hand out what nobody was promised: first to the apps
			// that may use more than their share, the rest to the
			// slot of the apps without a limit.
			spare := 100 - set.weight
			for _, g := range set.gangs {
				if l := limitOf[g]; spare > 0 && l > b.weight[g] {
					add := min(spare, l-b.weight[g])
					b.weight[g] += add
					spare -= add
				}
			}
			if spare > 0 {
				rest += spare
			}
			if set.weight < 100 {
				set.weight = 100
			}
			// A slot cut off at the shortest length would be longer
			// than the limit allows. Make the whole round longer.
			smallest := rest
			for _, w := range b.weight {
				if smallest == 0 || w > 0 && w < smallest {
					smallest = w
				}
			}
			if s := window * time.Duration(smallest) / time.Duration(set.weight); smallest > 0 && s < minSlot {
				window = minSlot * time.Duration(set.weight) / time.Duration(smallest)
			}
			minSlot = 0
		}
		if len(set.gangs) > 1 || rest > 0 || limited {
			slot := func(gang string, weight int) {
				s := gangSlot{gang: gang, length: max(window*time.Duration(weight)/time.Duration(set.weight), minSlot)}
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
	holds   []gangHold
	changed chan struct{}
}

// gangHold is an urgent app's claim on its GPUs for a short time: the
// queues to keep off, and the queues to let run whatever the slots say.
type gangHold struct {
	pause, run []QueueID
	until      time.Time
}

// hold keeps pause off the GPU and run on it until the given time, over
// whatever the slots say. A later hold for the same queues extends it.
func (r *gangRunner) hold(pause, run []QueueID, until time.Time) {
	r.mu.Lock()
	r.holds = append(r.holds, gangHold{pause, run, until})
	r.mu.Unlock()
	r.poke()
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
		now := time.Now()
		var holds []gangHold
		for _, h := range r.holds {
			if h.until.After(now) {
				holds = append(holds, h)
			}
		}
		r.holds = holds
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
		// An urgent app goes over the slots: its neighbours are off, and
		// it is on, until its hold ends.
		var holdEnds time.Time
		for _, h := range holds {
			for _, q := range h.pause {
				if live == nil || live[q] {
					want[q] = true
				}
			}
			if holdEnds.IsZero() || h.until.Before(holdEnds) {
				holdEnds = h.until
			}
		}
		for _, h := range holds {
			for _, q := range h.run {
				delete(want, q)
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
		if !holdEnds.IsZero() && (next.IsZero() || holdEnds.Before(next)) {
			next = holdEnds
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
