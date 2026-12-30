package main

import (
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/internal/shimtest"
)

func pausedIs(want bool) func(shimtest.DriverState) bool {
	return func(s shimtest.DriverState) bool {
		n, copyToo := s.PausedChannels(0)
		return !copyToo && (n == 8) == want && (n == 0) != want
	}
}

const trainShares = `"shares": [{"claim": "train-gpu", "share": 70}, {"claim": "other-gpu", "share": 30}]`

// A job with a process on each of two GPUs, and another app on one of
// them, with the real agent and the real shim: the job's processes are
// paused and resumed, and nobody is left paused.
func TestAgentSwitchesMultiGPUAppTogether(t *testing.T) {
	a := newAgent(t, "610.57.04", withMetrics+`"multiGPU": "align", "multiGPUWindow": "40ms", `+trainShares)
	a.start()
	addr := a.served()
	rank0 := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=train-gpu")
	rank1 := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=train-gpu")
	other := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=other-gpu")
	rank0.Do("ctx 0")
	rank1.Do("ctx 1")
	other.Do("ctx 0")
	a.logged("multi-GPU apps are switched on their GPUs together")

	// Each of them is taken off its GPU at some point, and put back.
	for _, app := range []*shimtest.App{other, rank0, rank1} {
		app.Eventually("paused in someone else's slot", pausedIs(true))
		app.Eventually("running again", pausedIs(false))
	}
	// The job's two processes are off in the same slot.
	both := 0
	for end := time.Now().Add(300 * time.Millisecond); time.Now().Before(end); time.Sleep(time.Millisecond) {
		if pausedIs(true)(rank0.Driver()) && pausedIs(true)(rank1.Driver()) {
			both++
		}
	}
	if both == 0 {
		t.Error("the job's two processes were never off their GPUs together")
	}

	r := getStatus(t, addr)
	if len(r.GPUs) != 2 || !r.GPUs[0].Aligned || r.GPUs[0].RoundMicros != 40000 || !r.GPUs[1].Aligned {
		t.Errorf("status: %+v", r.GPUs)
	}
	for _, q := range r.GPUs[0].Queues {
		job := q.Claim == "train-gpu"
		if q.MultiGPU != job || (job && q.SlotMicros != 28000) || (!job && q.SlotMicros != 12000) {
			t.Errorf("queue: %+v", q)
		}
		if got := r.GPUs[0].Guaranteed(q); (job && (got < 0.69 || got > 0.71)) || (!job && (got < 0.29 || got > 0.31)) {
			t.Errorf("%s is told %.3f of the GPU", q.Claim, got)
		}
	}
	wantMetric(t, get(t, addr, "/metrics"), "0.04", "dynagpu_gpu_round_seconds", `gpu="GPU-fake-0"`)

	// One process of the job ends: no multi-GPU app is left, and nobody
	// may be paused again.
	rank1.Quit()
	other.Eventually("running", pausedIs(false))
	rank0.Eventually("running", pausedIs(false))
	time.Sleep(60 * time.Millisecond) // any call on its way
	for end := time.Now().Add(150 * time.Millisecond); time.Now().Before(end); time.Sleep(time.Millisecond) {
		if !pausedIs(false)(other.Driver()) || !pausedIs(false)(rank0.Driver()) {
			t.Fatal("an app was paused with no multi-GPU app on the node")
		}
	}

	for _, app := range []*shimtest.App{rank0, other} {
		if e := app.Driver().Errors; e != 0 {
			t.Errorf("the driver refused %d calls", e)
		}
	}
}

// The agent stops in the middle of the slots: every app runs.
func TestAgentStopsWhileAppsArePaused(t *testing.T) {
	a := newAgent(t, "610.57.04", `"multiGPU": "align", "multiGPUWindow": "40ms", `+trainShares)
	a.start()
	rank0 := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=train-gpu")
	rank1 := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=train-gpu")
	other := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=other-gpu")
	rank0.Do("ctx 0")
	rank1.Do("ctx 1")
	other.Do("ctx 0")
	other.Eventually("paused in the job's slot", pausedIs(true))
	if err := a.stop(); err != nil {
		t.Fatal(err)
	}
	for _, app := range []*shimtest.App{rank0, rank1, other} {
		app.Eventually("running, with its own turn", func(s shimtest.DriverState) bool {
			return pausedIs(false)(s) && s.TS[shimtest.ComputeGroup(0)] == shimtest.AppTS
		})
	}
}

// By default the agent only warns.
func TestAgentWarnsAboutMultiGPUApp(t *testing.T) {
	a := newAgent(t, "610.57.04", trainShares)
	a.start()
	rank0 := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=train-gpu")
	rank1 := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=train-gpu")
	other := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=other-gpu")
	rank0.Do("ctx 0")
	rank1.Do("ctx 1")
	other.Do("ctx 0")
	a.logged("app uses several GPUs")
	rank0.Eventually("70% by turn length", turn(rank0, 11667))
	for end := time.Now().Add(100 * time.Millisecond); time.Now().Before(end); time.Sleep(time.Millisecond) {
		if !pausedIs(false)(other.Driver()) || !pausedIs(false)(rank0.Driver()) {
			t.Fatal("an app was paused though multiGPU is not \"align\"")
		}
	}
}
