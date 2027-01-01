package core

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sort"
	"sync"
	"time"
)

// ShareFunc says what share of a GPU's time a queue was given. managed is
// false for a queue DynaGPU should leave alone.
//
// It is called while the engine holds its lock, so it must answer from
// memory: no network calls. When its answers change, call Engine.Replan.
type ShareFunc func(QueueID, ProcessInfo) (share int, managed bool)

// EngineConfig configures an Engine. Zero fields take their defaults.
type EngineConfig struct {
	Planner PlannerConfig // default DefaultPlannerConfig()
	Shares  ShareFunc     // default: no process is managed

	// A setting that fails is tried again after RetryMin, doubling up to
	// RetryMax. Defaults 1 s and 30 s.
	RetryMin, RetryMax time.Duration

	// Groups says which app a queue belongs to, and Gang what to do about
	// an app that uses several GPUs. Default: every process is its own app,
	// and such apps are only warned about. See gang.go.
	Groups GroupFunc
	Gang   GangConfig
	// Limits says the most GPU time an app may have. An app with a limit
	// runs only in a slot of its own; see planGangs. Default: no limits.
	Limits LimitFunc
	// Priorities says how urgent an app's work is: 0 for most, more for an
	// app whose requests should not wait. When such an app says it has
	// work (an Urgent event), the apps below it on its GPUs are paused
	// until the work is done. Default: every app is 0.
	Priorities func(QueueID, ProcessInfo) int
	// PriorityTurn is the shortest turn on a GPU that has an app with a
	// priority: shorter than Planner.MinTurn, so that app never waits
	// long for the others' turns, at the cost of more switching.
	// Default: Planner.MinTurn, which changes nothing.
	PriorityTurn time.Duration
	// MaxUrgent is the longest one Urgent event holds a GPU. Default 1 s.
	MaxUrgent time.Duration

	// Observer is told what the engine does, for metrics. Default: nobody.
	Observer Observer

	Logger *slog.Logger // default slog.Default()
}

// Control calls, as an Observer is told about them.
const (
	OpSetTimeslice   = "set-timeslice"
	OpClearTimeslice = "clear-timeslice"
)

// Observer is told what the engine does, so that it can be counted. Its
// methods are called from the engine's own goroutine. They must return
// quickly and must not call the engine.
type Observer interface {
	// QueueEvent is called for every event taken in from the backend.
	QueueEvent(ev Event)
	// ControlCall is called after every setting sent to the backend: which
	// one (OpSetTimeslice, ...), how long the backend took, and whether it
	// failed. OpPause and OpResume come from another goroutine than the
	// rest, so it must be safe to call from several.
	ControlCall(op string, q QueueID, took time.Duration, err error)
}

type noObserver struct{}

func (noObserver) QueueEvent(Event)                                  {}
func (noObserver) ControlCall(string, QueueID, time.Duration, error) {}

// QueueStatus is the state of one queue, for people and metrics.
type QueueStatus struct {
	Queue   QueueID
	Process ProcessInfo
	Managed bool
	Share   int
	// Want is the turn length the plan gives the queue; Applied is the one
	// in force. They differ while a change is on its way or is failing.
	// Zero means the app's own turn length.
	Want, Applied time.Duration
	// Err is why the last try to apply Want failed, if it did.
	Err error

	// Group is the app the queue belongs to, "" for the process by itself.
	Group string
	// MultiGPU is true when the app has managed queues on several GPUs.
	MultiGPU bool
	// Limit is the most GPU time the app may have, out of 100; 0 is no
	// limit. OwnSlot is true when the app runs only in a slot of its own,
	// with the other managed apps kept off: that is how a limit is
	// enforced, and how a multi-GPU app is switched on its GPUs together.
	Limit   int
	OwnSlot bool
	// Priority is how urgent the app's work is; 0 for most apps. Urgent is
	// true while the apps below it are held off its GPUs for it.
	Priority int
	Urgent   bool
	// Slot is how long in each round the queue is let on the GPU, on a GPU
	// with slots (GPUStatus.Round is not zero). For a multi-GPU app that is
	// its own slot, which it has on all its GPUs at once. For an app on
	// one GPU it is the rest of the round, which it shares with the other
	// such apps by turn length. Zero when there are no slots.
	Slot time.Duration
}

// GPUStatus is the plan for one GPU.
type GPUStatus struct {
	GPU           string
	Cycle         time.Duration
	TotalShare    int
	Overcommitted bool
	Clamped       bool
	// Aligned is true when the GPU carries a multi-GPU app that is switched
	// on all its GPUs together. Round is then how long one round of slots
	// takes, zero when no slots are needed, and SlotWeight what the slots
	// stand for, added up: over 100, no app gets its full share.
	Aligned    bool
	Round      time.Duration
	SlotWeight int
	Queues     []QueueStatus // sorted by process
}

// Engine keeps every GPU's queues at the turn lengths their shares call
// for. It replans a GPU whenever an app starts or stops using it, the shares
// change, or a backend drops its settings.
type Engine struct {
	backend Backend
	cfg     EngineConfig
	log     *slog.Logger

	mu     sync.Mutex // guards everything below
	shares ShareFunc
	queues map[QueueID]*queueState
	plans  map[string]Plan // per GPU
	inbox  []Event
	reload bool
	// The level the backend enforces at, once Run has probed it.
	level     Level
	enforcing bool
	// Apps on several GPUs: the current slots, who runs them (nil when
	// they are only warned about), and which were warned about.
	gangs  *gangPlan
	multi  map[string][]string // app -> its GPUs, for apps on several
	runner *gangRunner
	warned map[string]bool

	wake chan struct{} // the inbox or the shares changed
}

type queueState struct {
	info     ProcessInfo
	group    string
	managed  bool
	share    int
	limit    int
	priority int
	urgent   time.Time // until when its last Urgent event holds its GPUs
	want     time.Duration
	applied  time.Duration
	failures int
	nextTry  time.Time
	err      error
}

// NewEngine returns an engine for one backend.
func NewEngine(b Backend, cfg EngineConfig) (*Engine, error) {
	if cfg.Planner == (PlannerConfig{}) {
		cfg.Planner = DefaultPlannerConfig()
	}
	if cfg.Shares == nil {
		cfg.Shares = func(QueueID, ProcessInfo) (int, bool) { return 0, false }
	}
	if cfg.RetryMin == 0 {
		cfg.RetryMin = time.Second
	}
	if cfg.RetryMax == 0 {
		cfg.RetryMax = 30 * time.Second
	}
	if cfg.RetryMin < 0 || cfg.RetryMax < cfg.RetryMin {
		return nil, fmt.Errorf("retry times %v to %v: need 0 < RetryMin <= RetryMax", cfg.RetryMin, cfg.RetryMax)
	}
	if cfg.Logger == nil {
		cfg.Logger = slog.Default()
	}
	if cfg.Observer == nil {
		cfg.Observer = noObserver{}
	}
	if cfg.Priorities == nil {
		cfg.Priorities = func(QueueID, ProcessInfo) int { return 0 }
	}
	if cfg.MaxUrgent <= 0 {
		cfg.MaxUrgent = time.Second
	}
	if cfg.Limits == nil {
		cfg.Limits = func(QueueID, ProcessInfo) int { return 0 }
	}
	if cfg.Groups == nil {
		cfg.Groups = func(QueueID, ProcessInfo) string { return "" }
	}
	if cfg.Gang.Window == 0 {
		cfg.Gang.Window = DefaultGangWindow
	}
	if cfg.Gang.MinSlot == 0 {
		cfg.Gang.MinSlot = DefaultGangMinSlot
	}
	if cfg.Gang.MinSlot < 0 || cfg.Gang.Window < cfg.Gang.MinSlot {
		return nil, fmt.Errorf("multi-GPU window %v with slots of at least %v: need 0 < MinSlot <= Window",
			cfg.Gang.Window, cfg.Gang.MinSlot)
	}
	if _, err := cfg.Planner.Plan(nil); err != nil {
		return nil, err
	}
	return &Engine{
		backend: b, cfg: cfg, log: cfg.Logger, shares: cfg.Shares,
		queues: map[QueueID]*queueState{}, plans: map[string]Plan{}, warned: map[string]bool{},
		wake: make(chan struct{}, 1),
	}, nil
}

// SetLimits replaces the limits. Every GPU is replanned.
func (e *Engine) SetLimits(f LimitFunc) {
	if f == nil {
		f = func(QueueID, ProcessInfo) int { return 0 }
	}
	e.mu.Lock()
	e.cfg.Limits = f
	e.reload = true
	e.mu.Unlock()
	e.poke()
}

// SetPriorities replaces the priorities. Every GPU is replanned.
func (e *Engine) SetPriorities(f func(QueueID, ProcessInfo) int) {
	if f == nil {
		f = func(QueueID, ProcessInfo) int { return 0 }
	}
	e.mu.Lock()
	e.cfg.Priorities = f
	e.reload = true
	e.mu.Unlock()
	e.poke()
}

// SetShares replaces the share rules. Every GPU is replanned.
func (e *Engine) SetShares(f ShareFunc) {
	e.mu.Lock()
	e.shares = f
	e.reload = true
	e.mu.Unlock()
	e.poke()
}

// Replan works every GPU's turns out again. Call it when the answers of the
// ShareFunc have changed.
func (e *Engine) Replan() {
	e.mu.Lock()
	e.reload = true
	e.mu.Unlock()
	e.poke()
}

// Level returns the level shares are enforced at. enforcing is false
// before Run has found out what the backend can do, after Run has
// returned, and when the backend cannot enforce shares on this node.
func (e *Engine) Level() (level Level, enforcing bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.level, e.enforcing
}

func (e *Engine) poke() {
	select {
	case e.wake <- struct{}{}:
	default:
	}
}

// Run enforces shares until ctx is done. When it returns, the backend has
// let go of every queue: see Backend.Run for how soon each is back on the
// turns it had.
//
// It returns an error wrapping ErrUnsupported, without enforcing anything,
// if the backend cannot set turn lengths on this node: an unknown driver
// version, for example.
func (e *Engine) Run(ctx context.Context) error {
	caps, err := e.backend.Probe(ctx)
	if err != nil {
		return fmt.Errorf("%s backend: %w", e.backend.Name(), err)
	}
	if !caps.WeightedTimeslice {
		return fmt.Errorf("%s backend cannot set turn lengths here (level %s): %w",
			e.backend.Name(), caps.Level(), ErrUnsupported)
	}
	// Plan within what the backend takes.
	plan := e.cfg.Planner
	if caps.MaxTimeslice > 0 && caps.MaxTimeslice < plan.MaxTurn {
		plan.MaxTurn = caps.MaxTimeslice
	}
	if caps.MinTimeslice > plan.MinTurn {
		plan.MinTurn = caps.MinTimeslice
	}
	if _, err := plan.Plan(nil); err != nil {
		return fmt.Errorf("%s backend takes turns of %v to %v: %w", e.backend.Name(),
			caps.MinTimeslice, caps.MaxTimeslice, err)
	}
	e.log.Info("enforcing shares", "backend", e.backend.Name(), "level", caps.Level().String(),
		"cycle", plan.Cycle, "min_turn", plan.MinTurn)
	e.mu.Lock()
	e.level, e.enforcing = caps.Level(), true
	e.mu.Unlock()
	defer func() {
		e.mu.Lock()
		e.level, e.enforcing = LevelNone, false
		e.mu.Unlock()
	}()

	bctx, stopBackend := context.WithCancel(ctx)
	defer stopBackend()
	{
		if caps.PauseResume {
			runner := newGangRunner(e.backend, e.cfg.Observer, e.log)
			e.mu.Lock()
			e.runner = runner
			e.mu.Unlock()
			// It stops before the backend does: the backend then resumes
			// whatever is paused.
			gctx, stopRunner := context.WithCancel(ctx)
			ran := make(chan struct{})
			go func() { runner.run(gctx); close(ran) }()
			defer func() {
				stopRunner()
				<-ran
				e.mu.Lock()
				e.runner, e.gangs = nil, nil
				e.mu.Unlock()
			}()
		} else {
			e.log.Warn("this backend cannot pause apps: limits are not enforced, "+
				"and apps on several GPUs are not switched on them together", "backend", e.backend.Name())
		}
	}
	backendDone := make(chan error, 1)
	go func() {
		backendDone <- e.backend.Run(bctx, func(ev Event) {
			e.mu.Lock()
			e.inbox = append(e.inbox, ev)
			e.mu.Unlock()
			e.poke()
		})
	}()

	retry := time.NewTimer(time.Hour)
	defer retry.Stop()
	for {
		select {
		case <-ctx.Done():
			stopBackend()
			// The backend puts every queue back before it returns.
			if err := <-backendDone; err != nil {
				e.log.Warn("backend reported an error while stopping", "err", err)
			}
			return nil
		case err := <-backendDone:
			if ctx.Err() != nil {
				return nil // we are stopping, and the backend noticed first
			}
			if err == nil {
				err = errors.New("stopped by itself")
			}
			return fmt.Errorf("%s backend: %w", e.backend.Name(), err)
		case <-e.wake:
		case <-retry.C:
		}
		next := e.step(ctx, plan)
		if !retry.Stop() {
			select {
			case <-retry.C:
			default:
			}
		}
		if !next.IsZero() {
			retry.Reset(time.Until(next))
		}
	}
}

// step takes in what happened, replans the GPUs it touched, and applies
// what differs. It returns when the next retry is due, or zero for never.
func (e *Engine) step(ctx context.Context, plan PlannerConfig) time.Time {
	e.mu.Lock()
	dirty := map[string]bool{}
	for _, ev := range e.inbox {
		e.cfg.Observer.QueueEvent(ev)
		switch ev := ev.(type) {
		case QueueAdded:
			e.queues[ev.Queue] = &queueState{info: ev.Process, group: e.cfg.Groups(ev.Queue, ev.Process)}
			dirty[ev.Queue.GPU] = true
			e.log.Info("queue added", "queue", ev.Queue.String(), "pid", ev.Process.PID,
				"pod", ev.Process.Pod, "container", ev.Process.Container, "claim", ev.Process.Claim)
		case QueueRemoved:
			if _, ok := e.queues[ev.Queue]; ok {
				delete(e.queues, ev.Queue)
				dirty[ev.Queue.GPU] = true
				e.log.Info("queue removed", "queue", ev.Queue.String())
			}
		case Urgent:
			e.urgent(ev)
		case QueueReset:
			if s := e.queues[ev.Queue]; s != nil {
				// Whatever was applied is gone: apply it again now.
				s.applied, s.failures, s.nextTry, s.err = 0, 0, time.Time{}, nil
				if e.runner != nil {
					e.runner.reset(ev.Queue)
				}
				e.log.Warn("queue lost its settings, applying them again", "queue", ev.Queue.String())
			}
		}
	}
	e.inbox = nil
	if e.reload {
		e.reload = false
		for q, s := range e.queues {
			dirty[q.GPU] = true
			s.group = e.cfg.Groups(q, s.info)
		}
		for gpu := range e.plans {
			dirty[gpu] = true
		}
	}
	for gpu := range dirty {
		e.replan(gpu, plan)
	}
	if len(dirty) > 0 {
		e.replanGangs()
	}

	// What has to change now.
	type job struct {
		q    QueueID
		want time.Duration
	}
	var jobs []job
	now := time.Now()
	for q, s := range e.queues {
		if s.want != s.applied && !now.Before(s.nextTry) {
			jobs = append(jobs, job{q, s.want})
		}
	}
	e.mu.Unlock()

	// One slow app must not hold up the others: a driver call can take
	// 200 ms now and then, and a hung app takes the whole command timeout.
	errs := make([]error, len(jobs))
	took := make([]time.Duration, len(jobs))
	var wg sync.WaitGroup
	for i, j := range jobs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			began := time.Now()
			if j.want == 0 {
				errs[i] = e.backend.ClearTimeslice(ctx, j.q)
			} else {
				errs[i] = e.backend.SetTimeslice(ctx, j.q, j.want)
			}
			took[i] = time.Since(began)
		}()
	}
	wg.Wait()
	for i, j := range jobs {
		if ctx.Err() != nil {
			break // shutting down: these calls were cut short, not refused
		}
		op := OpSetTimeslice
		if j.want == 0 {
			op = OpClearTimeslice
		}
		e.cfg.Observer.ControlCall(op, j.q, took[i], errs[i])
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	now = time.Now()
	for i, j := range jobs {
		s := e.queues[j.q]
		if s == nil {
			continue // removed while we were applying
		}
		err := errs[i]
		switch {
		case err == nil:
			s.applied, s.failures, s.nextTry, s.err = j.want, 0, time.Time{}, nil
			e.log.Info("turn length set", "queue", j.q.String(), "turn", j.want, "share", s.share)
		case ctx.Err() != nil:
			// Shutting down.
		default:
			s.failures++
			backoff := e.cfg.RetryMin << min(s.failures-1, 16)
			if backoff > e.cfg.RetryMax || backoff <= 0 {
				backoff = e.cfg.RetryMax
			}
			s.nextTry, s.err = now.Add(backoff), err
			level := slog.LevelError
			if errors.Is(err, ErrUnknownQueue) {
				// Most likely the app is going away and its QueueRemoved is
				// on the way, which ends the retries.
				level = slog.LevelInfo
			}
			e.log.Log(ctx, level, "could not set turn length", "queue", j.q.String(), "turn", j.want,
				"err", err, "failures", s.failures, "retry_in", backoff)
		}
	}
	var next time.Time
	for _, s := range e.queues {
		if s.want != s.applied && (next.IsZero() || s.nextTry.Before(next)) {
			next = s.nextTry
		}
	}
	return next
}

// replan works out the turns for one GPU. Called with e.mu held.
func (e *Engine) replan(gpu string, cfg PlannerConfig) {
	var reqs []ShareRequest
	for q, s := range e.queues {
		if q.GPU != gpu {
			continue
		}
		s.share, s.managed = e.shares(q, s.info)
		if s.managed && s.share <= 0 {
			s.managed = false
		}
		s.priority = 0
		if s.managed {
			reqs = append(reqs, ShareRequest{Queue: q, Share: s.share})
			if s.priority = e.cfg.Priorities(q, s.info); s.priority > 0 &&
				e.cfg.PriorityTurn > 0 && e.cfg.PriorityTurn < cfg.MinTurn {
				cfg.MinTurn = e.cfg.PriorityTurn
			}
		}
	}
	p, err := cfg.Plan(reqs)
	if err != nil {
		// Leave the GPU as it is rather than apply half a plan.
		e.log.Error("cannot plan GPU, leaving it as it is", "gpu", gpu, "err", err)
		return
	}
	found := false
	for q, s := range e.queues {
		if q.GPU != gpu {
			continue
		}
		found = true
		want := p.Turns[q] // zero for an unmanaged queue: its own turn length
		if want != s.want {
			s.want = want
			s.failures, s.nextTry, s.err = 0, time.Time{}, nil // a new target is a new try
		}
	}
	if !found {
		delete(e.plans, gpu)
		return
	}
	old, had := e.plans[gpu]
	e.plans[gpu] = p
	if !had || old.Cycle != p.Cycle || old.TotalShare != p.TotalShare || len(old.Turns) != len(p.Turns) {
		e.log.Info("plan", "gpu", gpu, "queues", len(p.Turns), "cycle", p.Cycle, "total_share", p.TotalShare)
	}
	if p.Overcommitted {
		e.log.Warn("shares add up to more than 100: every app gets less than it asked for",
			"gpu", gpu, "total_share", p.TotalShare)
	}
	if p.Clamped {
		e.log.Warn("shares are too far apart to keep in proportion", "gpu", gpu)
	}
}

// urgent acts on an app saying it has work that should not wait: every
// managed app of lower priority on its GPUs is kept off them until the work
// is expected to be done. An app with no priority is ignored. Called with
// e.mu held.
func (e *Engine) urgent(ev Urgent) {
	prio, group := 0, ""
	gpus := map[string]bool{}
	for q, s := range e.queues {
		if q.Process == ev.Process && s.managed && s.priority > 0 {
			prio, group = s.priority, s.group
			gpus[q.GPU] = true
		}
	}
	if prio == 0 || e.runner == nil {
		return
	}
	until := time.Now().Add(min(max(ev.For, time.Millisecond), e.cfg.MaxUrgent))
	var pause, run []QueueID
	for q, s := range e.queues {
		if !gpus[q.GPU] || !s.managed {
			continue
		}
		switch {
		case q.Process == ev.Process || group != "" && s.group == group:
			s.urgent = until
			if s.limit == 0 { // a limit holds even for urgent work
				run = append(run, q)
			}
		case s.priority < prio:
			pause = append(pause, q)
		}
	}
	e.runner.hold(pause, run, until)
}

// replanGangs works out again which apps need slots (those on several GPUs
// and those with a limit) and what the slots are. Called with e.mu held.
func (e *Engine) replanGangs() {
	var in []gangQueue
	live := map[QueueID]bool{}
	gpusOf := map[string]map[string]bool{}
	for q, s := range e.queues {
		live[q] = true
		s.limit = 0
		if !s.managed {
			continue
		}
		s.limit = min(max(e.cfg.Limits(q, s.info), 0), 100)
		in = append(in, gangQueue{q: q, group: s.group, share: s.share, limit: s.limit})
		if s.group != "" {
			if gpusOf[s.group] == nil {
				gpusOf[s.group] = map[string]bool{}
			}
			gpusOf[s.group][q.GPU] = true
		}
	}
	e.multi = map[string][]string{}
	for g, gpus := range gpusOf {
		if len(gpus) > 1 {
			e.multi[g] = sortedKeys(gpus)
		}
	}
	sort.Slice(in, func(i, j int) bool { return in[i].q.String() < in[j].q.String() })
	p := planGangs(in, e.cfg.Gang)
	changed := !p.same(e.gangs)
	e.gangs = p
	if e.runner != nil {
		e.runner.set(p, live)
	}

	// What is not being done, said once per app.
	seen := map[string]bool{}
	warn := func(key, msg string, args ...any) {
		seen[key] = true
		if !e.warned[key] {
			e.warned[key] = true
			e.log.Warn(msg, args...)
		}
	}
	for g, gpus := range e.multi {
		if _, slotted := p.slotOf(g); !slotted || e.runner == nil {
			warn(g, "app uses several GPUs, and each GPU takes turns on its own: "+
				"work that needs all of them at once can run far below its share", "app", g, "gpus", gpus)
		}
	}
	if e.runner == nil {
		for _, q := range in {
			if q.limit > 0 {
				warn("limit/"+q.group, "app has a limit, and this backend cannot pause apps: the limit is NOT enforced",
					"app", q.group, "limit", q.limit)
			}
		}
	}
	for g := range e.warned {
		if !seen[g] {
			delete(e.warned, g)
		}
	}
	if p == nil || !changed || e.runner == nil {
		return
	}
	for _, set := range p.sets {
		msg := "apps with a limit run only in slots of their own"
		for _, g := range set.gangs {
			if _, multi := e.multi[g]; multi {
				msg = "multi-GPU apps are switched on their GPUs together"
			}
		}
		e.log.Info(msg, "gpus", set.gpus, "apps", set.gangs, "slots", len(set.slots), "round", set.round)
		if set.weight > 100 {
			e.log.Warn("the slots of these GPUs stand for more than 100: every app on them gets less than its share",
				"gpus", set.gpus, "total", set.weight)
		}
	}
}

// Snapshot returns the current plan and state of every GPU, sorted by GPU.
func (e *Engine) Snapshot() []GPUStatus {
	e.mu.Lock()
	defer e.mu.Unlock()
	byGPU := map[string]*GPUStatus{}
	for q, s := range e.queues {
		g := byGPU[q.GPU]
		if g == nil {
			p := e.plans[q.GPU]
			g = &GPUStatus{GPU: q.GPU, Cycle: p.Cycle, TotalShare: p.TotalShare,
				Overcommitted: p.Overcommitted, Clamped: p.Clamped}
			if e.gangs != nil && e.runner != nil {
				if set := e.gangs.gpus[q.GPU]; set != nil {
					g.Aligned, g.Round, g.SlotWeight = true, set.round, set.weight
				}
			}
			byGPU[q.GPU] = g
		}
		st := QueueStatus{Queue: q, Process: s.info, Managed: s.managed,
			Share: s.share, Want: s.want, Applied: s.applied, Err: s.err, Group: s.group}
		if s.managed {
			_, st.MultiGPU = e.multi[s.group]
			st.Limit = s.limit
			st.Priority = s.priority
			st.Urgent = s.urgent.After(time.Now())
			key := s.group
			if s.limit > 0 {
				key = slotGroup(q, s.group)
			}
			slot, own := e.gangs.slotOf(key)
			st.OwnSlot = own && e.runner != nil
			if !own && e.gangs != nil {
				slot = e.gangs.open[q.GPU]
			}
			if e.runner != nil {
				st.Slot = slot
			}
		}
		g.Queues = append(g.Queues, st)
	}
	out := make([]GPUStatus, 0, len(byGPU))
	for _, g := range byGPU {
		sort.Slice(g.Queues, func(i, j int) bool { return g.Queues[i].Queue.Process < g.Queues[j].Queue.Process })
		out = append(out, *g)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].GPU < out[j].GPU })
	return out
}
