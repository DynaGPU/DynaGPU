package main

import (
	"strings"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/internal/shimtest"
)

// A high-priority app next to a batch app, with the real agent and the real
// shim. The app calls dynagpu_urgent, as an app with a request to serve
// would: the batch app is off the GPU until the time asked for is over.
func TestAgentPausesOthersForUrgentWork(t *testing.T) {
	a := newAgent(t, "610.57.04", withMetrics+
		`"shares": [{"claim": "chat-gpu", "share": 70, "priority": "high"}, {"claim": "batch-gpu", "share": 30}]`)
	a.start()
	addr := a.served()
	chat := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=chat-gpu")
	batch := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=batch-gpu")
	chat.Do("ctx 0")
	batch.Do("ctx 0")
	// A GPU with a high-priority app takes shorter turns: 7 and 3 ms here,
	// where 11.667 and 5 ms would be the rule.
	turnIs := func(us uint64) func(shimtest.DriverState) bool {
		return func(s shimtest.DriverState) bool { return s.TS[shimtest.ComputeGroup(0)] == us }
	}
	chat.Eventually("a 7 ms turn", turnIs(7000))
	batch.Eventually("a 3 ms turn", turnIs(3000))
	if !pausedIs(false)(batch.Driver()) {
		t.Fatal("the batch app is paused with nothing urgent")
	}

	// The batch app has no priority: its call changes nothing.
	batch.Do("urgent 200")
	time.Sleep(30 * time.Millisecond)
	if !pausedIs(false)(chat.Driver()) {
		t.Fatal("an app without priority had the other one paused")
	}

	began := time.Now()
	chat.Do("urgent 150")
	batch.Eventually("paused for the urgent work", pausedIs(true))
	if took := time.Since(began); took > 100*time.Millisecond {
		t.Errorf("the pause took %v", took)
	}
	if !pausedIs(false)(chat.Driver()) {
		t.Error("the urgent app itself is paused")
	}
	r := getStatus(t, addr)
	for _, q := range r.GPUs[0].Queues {
		high := q.Claim == "chat-gpu"
		if (q.Priority == 1) != high || q.Urgent != high {
			t.Errorf("queue: %+v", q)
		}
	}
	batch.Eventually("running again", pausedIs(false))
	if held := time.Since(began); held < 120*time.Millisecond || held > 600*time.Millisecond {
		t.Errorf("the batch app was held off for %v, want about 150ms", held)
	}

	// Many calls in a burst are one message every half hold, not one each.
	for i := 0; i < 200; i++ {
		chat.Do("urgent 100")
	}
	body := get(t, addr, "/metrics")
	wantMetric(t, body, "1", "dynagpu_queue_priority", `claim="chat-gpu"`)
	for _, line := range strings.Split(body, "\n") {
		if strings.HasPrefix(line, `dynagpu_queue_events_total{event="urgent"}`) {
			if n := strings.TrimSpace(strings.TrimPrefix(line, `dynagpu_queue_events_total{event="urgent"}`)); len(n) > 2 {
				t.Errorf("%s urgent messages for 202 calls: the helper should leave out most", n)
			}
		}
	}

	// The agent stops while the batch app is held off: it runs again.
	batch.Eventually("paused", pausedIs(true))
	if err := a.stop(); err != nil {
		t.Fatal(err)
	}
	batch.Eventually("running, with its own turn", func(s shimtest.DriverState) bool {
		return pausedIs(false)(s) && s.TS[shimtest.ComputeGroup(0)] == shimtest.AppTS
	})
	for _, app := range []*shimtest.App{chat, batch} {
		if e := app.Driver().Errors; e != 0 {
			t.Errorf("the driver refused %d calls", e)
		}
	}
}
