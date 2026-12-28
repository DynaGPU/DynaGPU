package metrics

import (
	"errors"
	"os"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/DynaGPU/DynaGPU/internal/status"
	"github.com/DynaGPU/DynaGPU/pkg/core"
)

func report() status.Report {
	return status.Report{Version: "v1", Node: "node-a", Backend: "nvidia", Enforcing: true, Level: "full",
		GPUs: []status.GPU{{GPU: "GPU-0", CycleMicros: 16667, TotalShare: 100, Queues: []status.Queue{
			{Process: 1, PID: 11, Identity: status.Identity{Namespace: "default", Pod: "chatbot", Container: "server", Claim: "chat"},
				Managed: true, Share: 70, WantMicros: 11667, AppliedMicros: 11667},
			{Process: 2, PID: 12, Identity: status.Identity{Namespace: "default", Pod: "report", Container: "job", Claim: "rep"},
				Managed: true, Share: 30, WantMicros: 5000},
			// Two processes of one container that DynaGPU leaves alone,
			// one of them with no known PID.
			{Process: 3, PID: 13, Identity: status.Identity{Namespace: "default", Pod: "other", Container: "c"}},
			{Process: 4, Identity: status.Identity{Namespace: "default", Pod: "other", Container: "c"}},
		}}}}
}

func TestGauges(t *testing.T) {
	m := New(report)
	want := `
# HELP dynagpu_enforcing 1 if the agent enforces shares on this node, 0 if it leaves every app alone.
# TYPE dynagpu_enforcing gauge
dynagpu_enforcing 1
# HELP dynagpu_enforcement_level How well shares are enforced: 4 full, 3 duty-cycle, 2 priority-only, 1 partition, 0 none.
# TYPE dynagpu_enforcement_level gauge
dynagpu_enforcement_level{level="full"} 4
# HELP dynagpu_gpu_cycle_seconds How long one round of turns takes when every managed app on the GPU is busy.
# TYPE dynagpu_gpu_cycle_seconds gauge
dynagpu_gpu_cycle_seconds{gpu="GPU-0"} 0.016667
# HELP dynagpu_gpu_requested_share Sum of the shares of the managed apps on the GPU. Over 100 means the GPU is overcommitted.
# TYPE dynagpu_gpu_requested_share gauge
dynagpu_gpu_requested_share{gpu="GPU-0"} 100
# HELP dynagpu_gpu_queues App processes using the GPU, by whether DynaGPU manages them.
# TYPE dynagpu_gpu_queues gauge
dynagpu_gpu_queues{gpu="GPU-0",managed="false"} 2
dynagpu_gpu_queues{gpu="GPU-0",managed="true"} 2
# HELP dynagpu_queue_share The share of the GPU's time the app was given, 1 to 100.
# TYPE dynagpu_queue_share gauge
dynagpu_queue_share{claim="chat",container="server",gpu="GPU-0",namespace="default",pid="11",pod="chatbot"} 70
dynagpu_queue_share{claim="rep",container="job",gpu="GPU-0",namespace="default",pid="12",pod="report"} 30
# HELP dynagpu_queue_enforced 1 if the turn length in force is the one the plan gives the app.
# TYPE dynagpu_queue_enforced gauge
dynagpu_queue_enforced{claim="chat",container="server",gpu="GPU-0",namespace="default",pid="11",pod="chatbot"} 1
dynagpu_queue_enforced{claim="rep",container="job",gpu="GPU-0",namespace="default",pid="12",pod="report"} 0
# HELP dynagpu_queue_managed 1 if the app has a share that DynaGPU enforces, 0 if it is left alone.
# TYPE dynagpu_queue_managed gauge
dynagpu_queue_managed{claim="chat",container="server",gpu="GPU-0",namespace="default",pid="11",pod="chatbot"} 1
dynagpu_queue_managed{claim="rep",container="job",gpu="GPU-0",namespace="default",pid="12",pod="report"} 1
dynagpu_queue_managed{claim="",container="c",gpu="GPU-0",namespace="default",pid="13",pod="other"} 0
dynagpu_queue_managed{claim="",container="c",gpu="GPU-0",namespace="default",pid="agent-4",pod="other"} 0
# HELP dynagpu_queue_turn_seconds The turn length the plan gives the app.
# TYPE dynagpu_queue_turn_seconds gauge
dynagpu_queue_turn_seconds{claim="chat",container="server",gpu="GPU-0",namespace="default",pid="11",pod="chatbot"} 0.011667
dynagpu_queue_turn_seconds{claim="rep",container="job",gpu="GPU-0",namespace="default",pid="12",pod="report"} 0.005
# HELP dynagpu_queue_applied_turn_seconds The turn length in force. 0 means the app's own.
# TYPE dynagpu_queue_applied_turn_seconds gauge
dynagpu_queue_applied_turn_seconds{claim="chat",container="server",gpu="GPU-0",namespace="default",pid="11",pod="chatbot"} 0.011667
dynagpu_queue_applied_turn_seconds{claim="rep",container="job",gpu="GPU-0",namespace="default",pid="12",pod="report"} 0
dynagpu_queue_applied_turn_seconds{claim="",container="c",gpu="GPU-0",namespace="default",pid="13",pod="other"} 0
dynagpu_queue_applied_turn_seconds{claim="",container="c",gpu="GPU-0",namespace="default",pid="agent-4",pod="other"} 0
`
	names := []string{"dynagpu_enforcing", "dynagpu_enforcement_level", "dynagpu_gpu_cycle_seconds",
		"dynagpu_gpu_requested_share", "dynagpu_gpu_queues", "dynagpu_queue_share", "dynagpu_queue_enforced",
		"dynagpu_queue_managed", "dynagpu_queue_turn_seconds", "dynagpu_queue_applied_turn_seconds"}
	if err := testutil.CollectAndCompare(m, strings.NewReader(want), names...); err != nil {
		t.Error(err)
	}
}

// A node that does not enforce still answers, and says so.
func TestNotEnforcing(t *testing.T) {
	m := New(func() status.Report {
		return status.Report{Version: "v1", Backend: "nvidia", Level: "none", Reason: "driver too old", GPUs: []status.GPU{}}
	})
	want := `
# HELP dynagpu_enforcing 1 if the agent enforces shares on this node, 0 if it leaves every app alone.
# TYPE dynagpu_enforcing gauge
dynagpu_enforcing 0
# HELP dynagpu_enforcement_level How well shares are enforced: 4 full, 3 duty-cycle, 2 priority-only, 1 partition, 0 none.
# TYPE dynagpu_enforcement_level gauge
dynagpu_enforcement_level{level="none"} 0
# HELP dynagpu_agent_info The running agent. Always 1.
# TYPE dynagpu_agent_info gauge
dynagpu_agent_info{backend="nvidia",node="",version="v1"} 1
`
	if err := testutil.CollectAndCompare(m, strings.NewReader(want),
		"dynagpu_enforcing", "dynagpu_enforcement_level", "dynagpu_agent_info"); err != nil {
		t.Error(err)
	}
}

func TestCounters(t *testing.T) {
	m := New(report)
	q := core.QueueID{Process: 1, GPU: "GPU-0"}
	m.QueueEvent(core.QueueAdded{Queue: q})
	m.QueueEvent(core.QueueAdded{Queue: q})
	m.QueueEvent(core.QueueReset{Queue: q})
	m.QueueEvent(core.QueueRemoved{Queue: q})
	m.ControlCall(core.OpSetTimeslice, q, 400*time.Microsecond, nil)
	m.ControlCall(core.OpSetTimeslice, q, 190*time.Millisecond, errors.New("no"))
	m.ControlCall(core.OpClearTimeslice, q, time.Millisecond, nil)

	want := `
# HELP dynagpu_control_calls_total Settings the agent sent to apps, by kind and by whether they worked.
# TYPE dynagpu_control_calls_total counter
dynagpu_control_calls_total{op="clear-timeslice",result="ok"} 1
dynagpu_control_calls_total{op="set-timeslice",result="error"} 1
dynagpu_control_calls_total{op="set-timeslice",result="ok"} 1
# HELP dynagpu_queue_events_total Apps starting to use a GPU (added), stopping (removed), and losing their settings because the safety lease ran out (reset).
# TYPE dynagpu_queue_events_total counter
dynagpu_queue_events_total{event="added"} 2
dynagpu_queue_events_total{event="removed"} 1
dynagpu_queue_events_total{event="reset"} 1
`
	if err := testutil.CollectAndCompare(m, strings.NewReader(want),
		"dynagpu_control_calls_total", "dynagpu_queue_events_total"); err != nil {
		t.Error(err)
	}
	// The slow call lands in the tail, where it can be seen.
	if n := testutil.CollectAndCount(m, "dynagpu_control_call_duration_seconds"); n != 2 {
		t.Errorf("%d duration histograms, want one per kind of call: 2", n)
	}
}

// Metric names and help texts follow Prometheus's rules, and the whole set
// can be registered and gathered without a clash.
func TestLintAndGather(t *testing.T) {
	m := New(report)
	m.ControlCall(core.OpSetTimeslice, core.QueueID{}, time.Millisecond, nil)
	m.QueueEvent(core.QueueAdded{})
	problems, err := testutil.CollectAndLint(m)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range problems {
		t.Errorf("%s: %s", p.Metric, p.Text)
	}
	families, err := m.Registry().Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}
	seen := map[string]bool{}
	for _, f := range families {
		seen[f.GetName()] = true
	}
	for _, name := range []string{"dynagpu_agent_info", "dynagpu_queue_guaranteed_ratio", "go_goroutines"} {
		if !seen[name] {
			t.Errorf("%s is not published", name)
		}
	}
	var _ prometheus.Collector = m
}

// The dashboard must only ask for metrics that exist.
func TestDashboardUsesPublishedMetrics(t *testing.T) {
	b, err := os.ReadFile("../../deploy/grafana/dynagpu.json")
	if err != nil {
		t.Fatal(err)
	}
	m := New(report)
	m.ControlCall(core.OpSetTimeslice, core.QueueID{}, time.Millisecond, nil)
	m.QueueEvent(core.QueueAdded{})
	families, err := m.Registry().Gather()
	if err != nil {
		t.Fatal(err)
	}
	published := map[string]bool{}
	for _, f := range families {
		published[f.GetName()] = true
	}
	used := regexp.MustCompile(`dynagpu_[a-z_]+`).FindAllString(string(b), -1)
	if len(used) == 0 {
		t.Fatal("the dashboard uses no DynaGPU metric")
	}
	for _, name := range used {
		if !published[name] && !published[strings.TrimSuffix(name, "_bucket")] {
			t.Errorf("the dashboard uses %s, which the agent does not publish", name)
		}
	}
}
