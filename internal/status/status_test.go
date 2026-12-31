package status

import (
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/core"
)

type fakeEngine struct {
	gpus      []core.GPUStatus
	level     core.Level
	enforcing bool
}

func (f fakeEngine) Snapshot() []core.GPUStatus { return f.gpus }
func (f fakeEngine) Level() (core.Level, bool)  { return f.level, f.enforcing }
func us(n int) time.Duration                    { return time.Duration(n) * time.Microsecond }
func q(proc uint64, gpu string) core.QueueID {
	return core.QueueID{Process: core.ProcessID(proc), GPU: gpu}
}
func info(pid int, claim string) core.ProcessInfo { return core.ProcessInfo{PID: pid, Claim: claim} }

func TestReport(t *testing.T) {
	src := &Source{Version: "v1", Node: "node-a", Backend: "fake", Engine: fakeEngine{
		level: core.LevelFull, enforcing: true,
		gpus: []core.GPUStatus{{GPU: "GPU-0", Cycle: us(16667), TotalShare: 100, Queues: []core.QueueStatus{
			{Queue: q(1, "GPU-0"), Process: info(11, "chat"), Managed: true, Share: 70, Want: us(11667), Applied: us(11667)},
			{Queue: q(2, "GPU-0"), Process: info(12, "report"), Managed: true, Share: 30, Want: us(5000),
				Err: errors.New("driver said no")},
			{Queue: q(3, "GPU-0"), Process: info(13, "")},
		}}},
	}}
	src.Identify = func(_ core.QueueID, p core.ProcessInfo) Identity {
		return Identity{Namespace: "default", Pod: "pod-" + p.Claim, Claim: p.Claim, Reason: "no share"}
	}
	r := src.Report()
	if !r.Enforcing || r.Level != "full" || r.Reason != "" || r.Node != "node-a" || len(r.GPUs) != 1 {
		t.Fatalf("report: %+v", r)
	}
	g := r.GPUs[0]
	chat, report, other := g.Queues[0], g.Queues[1], g.Queues[2]
	if !chat.Enforced() || chat.Pod != "pod-chat" || chat.Namespace != "default" || chat.Reason != "" {
		t.Errorf("chat: %+v", chat)
	}
	if got := g.Guaranteed(chat); got < 0.699 || got > 0.701 {
		t.Errorf("chat is guaranteed %v of the GPU, want 0.70", got)
	}
	if report.Enforced() || report.Error != "driver said no" || report.WantMicros != 5000 || report.AppliedMicros != 0 {
		t.Errorf("report: %+v", report)
	}
	if other.Managed || other.Enforced() || other.Reason != "no share" || g.Guaranteed(other) != 0 || other.PID != 13 {
		t.Errorf("unmanaged app: %+v", other)
	}

	// What dgctl reads back is what was sent.
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	var back Report
	if err := json.Unmarshal(b, &back); err != nil {
		t.Fatal(err)
	}
	if back.GPUs[0].Queues[0] != chat || back.GPUs[0].CycleMicros != 16667 {
		t.Errorf("after JSON: %+v", back)
	}
}

func TestReportNotEnforcing(t *testing.T) {
	src := &Source{Backend: "fake", Engine: fakeEngine{}}
	r := src.Report()
	if r.Enforcing || r.Level != "none" || r.Reason == "" {
		t.Errorf("before the engine runs: %+v", r)
	}
	if r.GPUs == nil {
		t.Error(`no GPUs must be "gpus": [] in JSON, not null`)
	}
	src.SetNotEnforcing("driver 525 is outside the checked range")
	if r := src.Report(); r.Reason != "driver 525 is outside the checked range" {
		t.Errorf("reason %q", r.Reason)
	}
}

// Without an Identify function, the app's own tags are all there is.
func TestReportDefaultIdentity(t *testing.T) {
	src := &Source{Engine: fakeEngine{enforcing: true, gpus: []core.GPUStatus{{GPU: "GPU-0", Queues: []core.QueueStatus{
		{Queue: q(1, "GPU-0"), Process: core.ProcessInfo{Pod: "uid-1", Container: "app", Claim: "c"}},
	}}}}}
	got := src.Report().GPUs[0].Queues[0].Identity
	if want := (Identity{Pod: "uid-1", Container: "app", Claim: "c"}); got != want {
		t.Errorf("identity %+v, want %+v", got, want)
	}
}

// On a GPU with slots, what an app is promised goes by its slot.
func TestGuaranteedWithSlots(t *testing.T) {
	g := GPU{CycleMicros: 20000, RoundMicros: 100000, Aligned: true, Queues: []Queue{
		{Managed: true, MultiGPU: true, OwnSlot: true, WantMicros: 10000, SlotMicros: 60000},
		{Managed: true, WantMicros: 5000, SlotMicros: 40000},
		{Managed: true, WantMicros: 15000, SlotMicros: 40000},
		{},
	}}
	for i, want := range []float64{0.6, 0.1, 0.3, 0} {
		if got := g.Guaranteed(g.Queues[i]); got < want-1e-9 || got > want+1e-9 {
			t.Errorf("queue %d: %.3f, want %.3f", i, got, want)
		}
	}
	// No slots needed: by turn length, as on any GPU.
	g.RoundMicros = 0
	if got := g.Guaranteed(g.Queues[0]); got != 0.5 {
		t.Errorf("without slots: %.3f, want 0.5", got)
	}
}
