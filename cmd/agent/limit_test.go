package main

import (
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/internal/shimtest"
)

// An app held to 30% next to an app with 70%, with the real agent and the
// real shim: each is taken off the GPU while the other has it, the status
// says so, and when the limit is removed nobody is paused any more.
func TestAgentHoldsAppToLimit(t *testing.T) {
	a := newAgent(t, "610.57.04", withMetrics+`"multiGPUWindow": "40ms", `+
		`"shares": [{"claim": "batch-gpu", "share": 30, "limit": 30}, {"claim": "chat-gpu", "share": 70}]`)
	a.start()
	addr := a.served()
	batch := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=batch-gpu")
	chat := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=chat-gpu")
	batch.Do("ctx 0")
	chat.Do("ctx 0")
	a.logged("apps with a limit run only in slots of their own")
	for _, app := range []*shimtest.App{batch, chat} {
		app.Eventually("paused in the other's slot", pausedIs(true))
		app.Eventually("running again", pausedIs(false))
	}
	// The capped app is off the GPU most of the time.
	var n, off int
	for end := time.Now().Add(400 * time.Millisecond); time.Now().Before(end); time.Sleep(time.Millisecond) {
		n++
		if pausedIs(true)(batch.Driver()) {
			off++
		}
	}
	if part := float64(off) / float64(n); part < 0.5 || part > 0.9 {
		t.Errorf("the capped app was off the GPU %.0f%% of the time, want about 70%%", 100*part)
	}

	r := getStatus(t, addr)
	if len(r.GPUs) != 1 || r.GPUs[0].RoundMicros != 40000 || !r.GPUs[0].Limited() {
		t.Fatalf("status: %+v", r.GPUs)
	}
	for _, q := range r.GPUs[0].Queues {
		capped := q.Claim == "batch-gpu"
		if q.OwnSlot != capped || (capped && (q.Limit != 30 || q.SlotMicros != 12000)) || (!capped && q.SlotMicros != 28000) || !q.Enforced() {
			t.Errorf("queue: %+v", q)
		}
	}
	wantMetric(t, get(t, addr, "/metrics"), "30", "dynagpu_queue_limit", `claim="batch-gpu"`)

	// The agent stops while the slots run: both apps run, with their own turns.
	if err := a.stop(); err != nil {
		t.Fatal(err)
	}
	for _, app := range []*shimtest.App{batch, chat} {
		app.Eventually("running, with its own turn", func(s shimtest.DriverState) bool {
			return pausedIs(false)(s) && s.TS[shimtest.ComputeGroup(0)] == shimtest.AppTS
		})
		if e := app.Driver().Errors; e != 0 {
			t.Errorf("the driver refused %d calls", e)
		}
	}
}
