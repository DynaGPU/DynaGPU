package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/DynaGPU/DynaGPU/internal/status"
)

func example() status.Report {
	return status.Report{Version: "v0.1.0", Node: "gpu-node-1", Backend: "nvidia", Enforcing: true, Level: "full",
		GPUs: []status.GPU{{GPU: "GPU-b1028956", CycleMicros: 16667, TotalShare: 100, Queues: []status.Queue{
			{Process: 1, PID: 4242, Identity: status.Identity{Namespace: "default", Pod: "support-chatbot", Container: "server", Claim: "chatbot-gpu"},
				Managed: true, Share: 70, WantMicros: 11667, AppliedMicros: 11667},
			{Process: 2, PID: 4250, Identity: status.Identity{Namespace: "default", Pod: "weekly-report", Container: "report", Claim: "report-gpu"},
				Managed: true, Share: 30, WantMicros: 5000, AppliedMicros: 5000},
			{Process: 3, PID: 4301, Identity: status.Identity{Namespace: "default", Pod: "no-gpu", Container: "app",
				Reason: "the container uses no resource claim"}},
		}}}}
}

// serve answers /status with what report returns.
func serve(t *testing.T, report func() status.Report) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/status" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode(report())
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func dgctl(args ...string) (code int, out, errOut string) {
	var o, e bytes.Buffer
	code = run(context.Background(), args, &o, &e)
	return code, o.String(), e.String()
}

func TestStatusTable(t *testing.T) {
	code, out, errOut := dgctl("status", "-addr", serve(t, example))
	if code != 0 || errOut != "" {
		t.Fatalf("exit %d, stderr %q", code, errOut)
	}
	want := `Agent v0.1.0 on gpu-node-1, nvidia backend
Enforcing shares at level "full"

GPU GPU-b1028956
  cycle 16.667ms, shares add up to 100
  POD                      CONTAINER  CLAIM        PID   SHARE  WHEN BUSY  TURN      IN FORCE  STATE
  default/support-chatbot  server     chatbot-gpu  4242  70     70.0%      11.667ms  11.667ms  ok
  default/weekly-report    report     report-gpu   4250  30     30.0%      5ms       5ms       ok
  default/no-gpu           app        -            4301  -      -          -         own       left alone: the container uses no resource claim
`
	if out != want {
		t.Errorf("got:\n%s\nwant:\n%s", out, want)
	}
}

func TestStatusProblems(t *testing.T) {
	failing := example()
	failing.GPUs[0].TotalShare, failing.GPUs[0].Overcommitted = 140, true
	failing.GPUs[0].Queues[1].AppliedMicros = 0
	failing.GPUs[0].Queues[1].Error = "shim refused ts: readback"
	code, out, _ := dgctl("status", "-addr", serve(t, func() status.Report { return failing }))
	if code != 1 {
		t.Errorf("exit %d with an app that is not enforced, want 1", code)
	}
	for _, want := range []string{"OVER 100", "FAILING: shim refused ts: readback"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}

	off := status.Report{Version: "v0.1.0", Backend: "nvidia", Level: "none",
		Reason: "NVIDIA driver 525.147.05 is outside the checked range", GPUs: []status.GPU{}}
	code, out, _ = dgctl("status", "-addr", serve(t, func() status.Report { return off }))
	if code != 1 {
		t.Errorf("exit %d on a node that does not enforce, want 1", code)
	}
	for _, want := range []string{"NOT ENFORCING", "outside the checked range", "on this machine"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
}

func TestStatusJSON(t *testing.T) {
	code, out, _ := dgctl("status", "-o", "json", "-addr", serve(t, example))
	if code != 0 {
		t.Fatalf("exit %d", code)
	}
	var r status.Report
	if err := json.Unmarshal([]byte(out), &r); err != nil {
		t.Fatalf("not JSON: %v\n%s", err, out)
	}
	if r.GPUs[0].Queues[0].Share != 70 {
		t.Errorf("report: %+v", r)
	}
}

func TestStatusNoAgent(t *testing.T) {
	url := serve(t, example)
	code, _, errOut := dgctl("status", "-addr", strings.TrimPrefix(url, "http://")+"0") // a port nobody serves
	if code != 2 || !strings.Contains(errOut, "cannot reach the agent") || !strings.Contains(errOut, "metricsAddr") {
		t.Errorf("exit %d, stderr %q", code, errOut)
	}
	// Something that is not the agent.
	other := httptest.NewServer(http.NotFoundHandler())
	defer other.Close()
	if code, _, errOut := dgctl("status", "-addr", other.URL); code != 2 || !strings.Contains(errOut, "404") {
		t.Errorf("exit %d, stderr %q", code, errOut)
	}
}

func TestStatusWatch(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	calls := 0
	addr := serve(t, func() status.Report {
		calls++
		if calls == 3 {
			cancel() // as Ctrl-C would
		}
		return example()
	})
	var out, errOut bytes.Buffer
	if code := run(ctx, []string{"status", "-watch", "1ms", "-addr", addr}, &out, &errOut); code != 0 {
		t.Errorf("exit %d, stderr %q", code, errOut.String())
	}
	if n := strings.Count(out.String(), "Enforcing shares"); n < 2 {
		t.Errorf("shown %d times, want it repeated:\n%s", n, out.String())
	}
}

func TestUsage(t *testing.T) {
	for _, args := range [][]string{nil, {"bogus"}, {"status", "-o", "yaml"}, {"status", "extra"}, {"status", "-nope"}} {
		if code, _, errOut := dgctl(args...); code != 2 || !strings.Contains(errOut, "Usage:") {
			t.Errorf("dgctl %v: exit %d, stderr %q", args, code, errOut)
		}
	}
	if code, out, _ := dgctl("version"); code != 0 || !strings.HasPrefix(out, "dgctl ") {
		t.Errorf("version: exit %d, %q", code, out)
	}
	if code, out, _ := dgctl("help"); code != 0 || !strings.Contains(out, "Usage:") {
		t.Errorf("help: exit %d, %q", code, out)
	}
}

// A job on two GPUs, as dgctl shows it when it is switched on both
// together, and when it is not.
func TestStatusMultiGPU(t *testing.T) {
	job := status.Identity{Pod: "train", Claim: "train-gpu"}
	r := status.Report{Version: "v0.1.0", Backend: "nvidia", Enforcing: true, Level: "full", GPUs: []status.GPU{
		{GPU: "GPU-0", CycleMicros: 16667, TotalShare: 100, Aligned: true, RoundMicros: 100000, SlotWeight: 100, Queues: []status.Queue{
			{PID: 1, Identity: job, Managed: true, Share: 70, WantMicros: 11667, AppliedMicros: 11667, MultiGPU: true, OwnSlot: true, SlotMicros: 70000},
			{PID: 3, Identity: status.Identity{Pod: "other"}, Managed: true, Share: 30, WantMicros: 5000, AppliedMicros: 5000, SlotMicros: 30000}}},
		{GPU: "GPU-1", CycleMicros: 10000, TotalShare: 70, Aligned: true, RoundMicros: 100000, SlotWeight: 100, Queues: []status.Queue{
			{PID: 2, Identity: job, Managed: true, Share: 70, WantMicros: 10000, AppliedMicros: 10000, MultiGPU: true, OwnSlot: true, SlotMicros: 70000}}},
	}}
	code, out, _ := dgctl("status", "-addr", serve(t, func() status.Report { return r }))
	for _, want := range []string{
		"apps that use several GPUs are switched on them together, in rounds of 100ms",
		"train  -          train-gpu  1    70     70.0%      11.667ms  11.667ms  ok, 70ms on all its GPUs at once",
		"other  -          -          3    30     30.0%      5ms       5ms       ok",
		"train  -          train-gpu  2    70     70.0%      10ms  10ms      ok, 70ms on all its GPUs at once",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
	if code != 0 {
		t.Errorf("exit %d", code)
	}

	// Not switched together: the turn is in force, but that is not the
	// whole story.
	for i := range r.GPUs {
		r.GPUs[i].Aligned, r.GPUs[i].RoundMicros = false, 0
		for j := range r.GPUs[i].Queues {
			r.GPUs[i].Queues[j].SlotMicros, r.GPUs[i].Queues[j].OwnSlot = 0, false
		}
	}
	_, out, _ = dgctl("status", "-addr", serve(t, func() status.Report { return r }))
	if !strings.Contains(out, "turn ok, but its GPUs switch apart: see multiGPU") || strings.Contains(out, "switched on them together") {
		t.Errorf("not aligned:\n%s", out)
	}

	// The slots stand for more than 100.
	r.GPUs[0].Aligned, r.GPUs[0].RoundMicros, r.GPUs[0].SlotWeight = true, 100000, 150
	_, out, _ = dgctl("status", "-addr", serve(t, func() status.Report { return r }))
	if !strings.Contains(out, "the slots stand for 150: OVER 100") {
		t.Errorf("overcommitted slots:\n%s", out)
	}
}

func TestStatusLimit(t *testing.T) {
	r := status.Report{Version: "v0.1.0", Backend: "nvidia", Enforcing: true, Level: "full", GPUs: []status.GPU{
		{GPU: "GPU-0", CycleMicros: 10000, TotalShare: 100, Aligned: true, RoundMicros: 100000, SlotWeight: 100, Queues: []status.Queue{
			{PID: 1, Identity: status.Identity{Pod: "batch"}, Managed: true, Share: 30, Limit: 30, OwnSlot: true, WantMicros: 10000, AppliedMicros: 10000, SlotMicros: 30000},
			{PID: 2, Identity: status.Identity{Pod: "chat"}, Managed: true, Share: 70, WantMicros: 10000, AppliedMicros: 10000, SlotMicros: 70000}}},
	}}
	code, out, _ := dgctl("status", "-addr", serve(t, func() status.Report { return r }))
	for _, want := range []string{
		"apps with a limit run only in slots of their own, in rounds of 100ms",
		"30.0%      10ms  10ms      ok, held to 30ms in every 100ms (limit 30%)",
		"70.0%      10ms  10ms      ok",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
	if code != 0 {
		t.Errorf("exit %d", code)
	}

	// A node that cannot pause: the limit is not in force, and dgctl says so.
	r.GPUs[0].Aligned, r.GPUs[0].RoundMicros = false, 0
	r.GPUs[0].Queues[0].OwnSlot, r.GPUs[0].Queues[0].SlotMicros, r.GPUs[0].Queues[1].SlotMicros = false, 0, 0
	code, out, _ = dgctl("status", "-addr", serve(t, func() status.Report { return r }))
	if !strings.Contains(out, "LIMIT of 30% NOT ENFORCED") || code == 0 {
		t.Errorf("exit %d:\n%s", code, out)
	}
}

func TestStatusPriority(t *testing.T) {
	r := status.Report{Version: "v0.1.0", Backend: "nvidia", Enforcing: true, Level: "full", GPUs: []status.GPU{
		{GPU: "GPU-0", CycleMicros: 10000, TotalShare: 100, Queues: []status.Queue{
			{PID: 1, Identity: status.Identity{Pod: "chat"}, Managed: true, Share: 70, Priority: 1, WantMicros: 7000, AppliedMicros: 7000},
			{PID: 2, Identity: status.Identity{Pod: "batch"}, Managed: true, Share: 30, WantMicros: 3000, AppliedMicros: 3000}}},
	}}
	code, out, _ := dgctl("status", "-addr", serve(t, func() status.Report { return r }))
	if !strings.Contains(out, "7ms   7ms       ok, high priority\n") || code != 0 {
		t.Errorf("exit %d:\n%s", code, out)
	}
	r.GPUs[0].Queues[0].Urgent = true
	_, out, _ = dgctl("status", "-addr", serve(t, func() status.Report { return r }))
	if !strings.Contains(out, "ok, high priority: the others are paused for it now") {
		t.Errorf("during a hold:\n%s", out)
	}
}
