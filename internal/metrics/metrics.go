// Package metrics publishes what the agent is doing as Prometheus metrics.
//
// The gauges are worked out from a status.Report at every scrape, so they
// cannot disagree with /status or dgctl. The counters are fed by the engine
// through core.Observer.
//
// GPU time used, throttled time, preemptions and wait time are not here
// yet: they need the per-app accounting of Stage 6 (docs/plan.md).
package metrics

import (
	"strconv"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"

	"github.com/DynaGPU/DynaGPU/internal/status"
	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// Metrics holds the agent's metrics. It is a core.Observer.
type Metrics struct {
	report func() status.Report

	calls    *prometheus.CounterVec
	callTime *prometheus.HistogramVec
	events   *prometheus.CounterVec
}

var _ core.Observer = (*Metrics)(nil)

var queueLabels = []string{"gpu", "namespace", "pod", "container", "claim", "pid"}

var (
	infoDesc = prometheus.NewDesc("dynagpu_agent_info",
		"The running agent. Always 1.", []string{"version", "backend", "node"}, nil)
	enforcingDesc = prometheus.NewDesc("dynagpu_enforcing",
		"1 if the agent enforces shares on this node, 0 if it leaves every app alone.", nil, nil)
	levelDesc = prometheus.NewDesc("dynagpu_enforcement_level",
		"How well shares are enforced: 4 full, 3 duty-cycle, 2 priority-only, 1 partition, 0 none.",
		[]string{"level"}, nil)

	gpuCycleDesc = prometheus.NewDesc("dynagpu_gpu_cycle_seconds",
		"How long one round of turns takes when every managed app on the GPU is busy.", []string{"gpu"}, nil)
	gpuShareDesc = prometheus.NewDesc("dynagpu_gpu_requested_share",
		"Sum of the shares of the managed apps on the GPU. Over 100 means the GPU is overcommitted.",
		[]string{"gpu"}, nil)
	gpuOvercommittedDesc = prometheus.NewDesc("dynagpu_gpu_overcommitted",
		"1 if the shares on the GPU add up to more than 100, so every app gets less than it asked for.",
		[]string{"gpu"}, nil)
	gpuQueuesDesc = prometheus.NewDesc("dynagpu_gpu_queues",
		"App processes using the GPU, by whether DynaGPU manages them.", []string{"gpu", "managed"}, nil)

	queueManagedDesc = prometheus.NewDesc("dynagpu_queue_managed",
		"1 if the app has a share that DynaGPU enforces, 0 if it is left alone.", queueLabels, nil)
	queueShareDesc = prometheus.NewDesc("dynagpu_queue_share",
		"The share of the GPU's time the app was given, 1 to 100.", queueLabels, nil)
	queueGuaranteedDesc = prometheus.NewDesc("dynagpu_queue_guaranteed_ratio",
		"The part of the GPU's time the app gets when every managed app on the GPU is busy, 0 to 1.",
		queueLabels, nil)
	queuePriorityDesc = prometheus.NewDesc("dynagpu_queue_priority",
		"1 if the app has high priority: when it says it has work, the other apps on its GPUs are paused for it. 0 otherwise.", queueLabels, nil)
	queueLimitDesc = prometheus.NewDesc("dynagpu_queue_limit",
		"The most GPU time the app may have, however idle the GPU is, 1 to 100. 0 if it has no limit.", queueLabels, nil)
	queueMultiGPUDesc = prometheus.NewDesc("dynagpu_queue_multi_gpu",
		"1 if the app has a share on several GPUs.", queueLabels, nil)
	queueSlotDesc = prometheus.NewDesc("dynagpu_queue_slot_seconds",
		"How long in each round the app is let on the GPU, on a GPU with slots: one with an app that has a limit, or one that is switched on several GPUs together. 0 where there are no slots.",
		queueLabels, nil)
	gpuRoundDesc = prometheus.NewDesc("dynagpu_gpu_round_seconds",
		"How long one round of slots takes on a GPU with slots. 0 where there are none.",
		[]string{"gpu"}, nil)
	queueTurnDesc = prometheus.NewDesc("dynagpu_queue_turn_seconds",
		"The turn length the plan gives the app.", queueLabels, nil)
	queueAppliedDesc = prometheus.NewDesc("dynagpu_queue_applied_turn_seconds",
		"The turn length in force. 0 means the app's own.", queueLabels, nil)
	queueEnforcedDesc = prometheus.NewDesc("dynagpu_queue_enforced",
		"1 if the turn length in force is the one the plan gives the app.", queueLabels, nil)
)

// New returns the metrics for an agent whose state report returns.
func New(report func() status.Report) *Metrics {
	return &Metrics{
		report: report,
		calls: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "dynagpu_control_calls_total",
			Help: "Settings the agent sent to apps, by kind and by whether they worked.",
		}, []string{"op", "result"}),
		callTime: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name: "dynagpu_control_call_duration_seconds",
			Help: "How long an app took to apply a setting, as the agent saw it.",
			// A driver call is normally under a millisecond and now and
			// then takes 12 to 190 ms (spike/results/week2.md, E8).
			Buckets: []float64{0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5},
		}, []string{"op"}),
		events: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "dynagpu_queue_events_total",
			Help: "Apps starting to use a GPU (added), stopping (removed), and losing their settings because the safety lease ran out (reset).",
		}, []string{"event"}),
	}
}

// Registry returns a registry holding these metrics and the usual ones
// about the agent's own process.
func (m *Metrics) Registry() *prometheus.Registry {
	reg := prometheus.NewRegistry()
	reg.MustRegister(m, collectors.NewGoCollector(),
		collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}))
	return reg
}

// QueueEvent implements core.Observer.
func (m *Metrics) QueueEvent(ev core.Event) {
	switch ev.(type) {
	case core.QueueAdded:
		m.events.WithLabelValues("added").Inc()
	case core.QueueRemoved:
		m.events.WithLabelValues("removed").Inc()
	case core.QueueReset:
		m.events.WithLabelValues("reset").Inc()
	case core.Urgent:
		m.events.WithLabelValues("urgent").Inc()
	}
}

// ControlCall implements core.Observer.
func (m *Metrics) ControlCall(op string, _ core.QueueID, took time.Duration, err error) {
	result := "ok"
	if err != nil {
		result = "error"
	}
	m.calls.WithLabelValues(op, result).Inc()
	m.callTime.WithLabelValues(op).Observe(took.Seconds())
}

// Describe implements prometheus.Collector.
func (m *Metrics) Describe(ch chan<- *prometheus.Desc) {
	for _, d := range []*prometheus.Desc{infoDesc, enforcingDesc, levelDesc,
		gpuCycleDesc, gpuShareDesc, gpuOvercommittedDesc, gpuQueuesDesc,
		queueManagedDesc, queueShareDesc, queueGuaranteedDesc, queuePriorityDesc, queueLimitDesc, queueMultiGPUDesc, queueSlotDesc, gpuRoundDesc, queueTurnDesc, queueAppliedDesc, queueEnforcedDesc} {
		ch <- d
	}
	m.calls.Describe(ch)
	m.callTime.Describe(ch)
	m.events.Describe(ch)
}

// Collect implements prometheus.Collector.
func (m *Metrics) Collect(ch chan<- prometheus.Metric) {
	gauge := func(d *prometheus.Desc, v float64, labels ...string) {
		ch <- prometheus.MustNewConstMetric(d, prometheus.GaugeValue, v, labels...)
	}
	r := m.report()
	gauge(infoDesc, 1, r.Version, r.Backend, r.Node)
	gauge(enforcingDesc, flag(r.Enforcing))
	gauge(levelDesc, levelValue(r.Level), r.Level)

	for _, g := range r.GPUs {
		gauge(gpuCycleDesc, seconds(g.CycleMicros), g.GPU)
		gauge(gpuShareDesc, float64(g.TotalShare), g.GPU)
		gauge(gpuOvercommittedDesc, flag(g.Overcommitted), g.GPU)
		gauge(gpuRoundDesc, seconds(g.RoundMicros), g.GPU)
		managed := 0
		for _, q := range g.Queues {
			if q.Managed {
				managed++
			}
		}
		gauge(gpuQueuesDesc, float64(managed), g.GPU, "true")
		gauge(gpuQueuesDesc, float64(len(g.Queues)-managed), g.GPU, "false")

		for _, q := range g.Queues {
			// The PID keeps two processes of one container apart.
			l := []string{g.GPU, q.Namespace, q.Pod, q.Container, q.Claim, strconv.Itoa(q.PID)}
			if q.PID == 0 {
				// Not known: fall back on the agent's own number, which is
				// always different for different processes.
				l[5] = "agent-" + strconv.FormatUint(q.Process, 10)
			}
			gauge(queueManagedDesc, flag(q.Managed), l...)
			gauge(queueAppliedDesc, seconds(q.AppliedMicros), l...)
			if !q.Managed {
				continue
			}
			gauge(queueShareDesc, float64(q.Share), l...)
			gauge(queueGuaranteedDesc, g.Guaranteed(q), l...)
			gauge(queueTurnDesc, seconds(q.WantMicros), l...)
			gauge(queueLimitDesc, float64(q.Limit), l...)
			gauge(queuePriorityDesc, float64(q.Priority), l...)
			gauge(queueMultiGPUDesc, flag(q.MultiGPU), l...)
			gauge(queueSlotDesc, seconds(q.SlotMicros), l...)
			gauge(queueEnforcedDesc, flag(q.Enforced()), l...)
		}
	}
	m.calls.Collect(ch)
	m.callTime.Collect(ch)
	m.events.Collect(ch)
}

func flag(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

func seconds(micros int64) float64 { return float64(micros) / 1e6 }

// levelValue is the number published for a level name, best highest.
func levelValue(name string) float64 {
	for l := core.LevelNone; l <= core.LevelFull; l++ {
		if l.String() == name {
			return float64(l)
		}
	}
	return 0
}
