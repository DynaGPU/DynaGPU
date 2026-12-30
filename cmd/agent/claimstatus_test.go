package main

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"strings"
	"testing"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/DynaGPU/DynaGPU/internal/kube"
	"github.com/DynaGPU/DynaGPU/internal/shimtest"
	"github.com/DynaGPU/DynaGPU/internal/status"
)

var (
	chatbotClaim = kube.ClaimRef{Namespace: "default", Name: "chatbot-gpu"}
	reportClaim  = kube.ClaimRef{Namespace: "default", Name: "report-gpu"}
	idleClaim    = kube.ClaimRef{Namespace: "default", Name: "idle-gpu"}
)

func queue(claim string, share int, want, applied int64, err string) status.Queue {
	return status.Queue{Identity: status.Identity{Namespace: "default", Claim: claim}, Managed: true,
		Share: share, WantMicros: want, AppliedMicros: applied, Error: err}
}

func TestVerdicts(t *testing.T) {
	claims := []kube.ClaimRef{chatbotClaim, reportClaim, idleClaim}
	r := status.Report{Node: "n1", Enforcing: true, Level: "full", GPUs: []status.GPU{{GPU: "GPU-0", CycleMicros: 16667,
		Queues: []status.Queue{
			queue("chatbot-gpu", 70, 11667, 11667, ""),
			queue("chatbot-gpu", 70, 11667, 11667, ""), // a second process of the same pod
			queue("report-gpu", 30, 5000, 2000, "the driver said no"),
			queue("someone-elses", 50, 5000, 5000, ""),                           // not a claim of this node: never written
			{Identity: status.Identity{Namespace: "default", Claim: "idle-gpu"}}, // not managed
		}}}}
	got := verdicts(r, claims)
	if len(got) != 3 {
		t.Fatalf("want the node's 3 claims, got %+v", got)
	}
	if v := got[chatbotClaim]; v.Status != metav1.ConditionTrue || v.Reason != reasonEnforced ||
		v.Message != "level full; share 70: a turn of 11.667ms in a cycle of 16.667ms on GPU-0, 70.0% of its time when every app is busy (2 processes)" {
		t.Errorf("chatbot: %+v", v)
	}
	if v := got[reportClaim]; v.Status != metav1.ConditionFalse || v.Reason != reasonNotEnforced ||
		!strings.Contains(v.Message, "wants a turn of 5ms, has 2ms: the driver said no") {
		t.Errorf("report: %+v", v)
	}
	if v := got[idleClaim]; v.Status != metav1.ConditionUnknown || v.Reason != reasonNoApp {
		t.Errorf("idle: %+v", v)
	}

	// One process of a claim without its turn makes the claim not enforced.
	r.GPUs[0].Queues[1].AppliedMicros = 0
	if v := verdicts(r, claims)[chatbotClaim]; v.Status != metav1.ConditionFalse || !strings.Contains(v.Message, "has its own") {
		t.Errorf("chatbot with one process behind: %+v", v)
	}

	off := verdicts(status.Report{Node: "n1", Reason: "driver 525 is not supported", GPUs: r.GPUs}, claims)
	for _, c := range claims {
		if v := off[c]; v.Status != metav1.ConditionFalse || v.Reason != reasonNodeOff || !strings.Contains(v.Message, "driver 525") {
			t.Errorf("%s on a node that is not enforcing: %+v", c, v)
		}
	}
}

// fakeStore records writes and can refuse them.
type fakeStore struct {
	claims []kube.ClaimRef
	err    error
	writes []string
}

func (f *fakeStore) ManagedClaims() []kube.ClaimRef { return f.claims }
func (f *fakeStore) SetClaimCondition(_ context.Context, ref kube.ClaimRef, v kube.Verdict) error {
	f.writes = append(f.writes, ref.Name+"="+v.Reason)
	return f.err
}

func TestClaimWriter(t *testing.T) {
	store := &fakeStore{claims: []kube.ClaimRef{chatbotClaim}}
	r := status.Report{Enforcing: true, Level: "full", GPUs: []status.GPU{{GPU: "GPU-0", CycleMicros: 10000,
		Queues: []status.Queue{queue("chatbot-gpu", 70, 10000, 0, "")}}}}
	var log strings.Builder
	w := newClaimWriter(store, func() status.Report { return r }, slog.New(slog.NewTextHandler(&log, nil)))
	ctx := context.Background()
	wrote := func(why string, want ...string) {
		t.Helper()
		if strings.Join(store.writes, " ") != strings.Join(want, " ") {
			t.Errorf("%s: wrote %v, want %v", why, store.writes, want)
		}
		store.writes = nil
	}

	w.once(ctx)
	wrote("the turn is not in force at the first look: wait")
	r.GPUs[0].Queues[0].AppliedMicros = 10000
	w.once(ctx)
	wrote("in force now, seen once: wait")
	w.once(ctx)
	wrote("seen twice", "chatbot-gpu=Enforced")
	w.once(ctx)
	wrote("nothing new")

	// A refused write is said loudly, once, and tried again only later.
	store.err = apierrors.NewForbidden(schema.GroupResource{Group: "resource.k8s.io", Resource: "resourceclaims"}, "chatbot-gpu", errors.New("no"))
	r.Enforcing, r.Reason = false, "why"
	w.once(ctx)
	w.once(ctx)
	w.once(ctx)
	wrote("refused, then left alone for a while", "chatbot-gpu=NodeNotEnforcing")
	if n := strings.Count(log.String(), "claim status NOT written"); n != 1 {
		t.Errorf("want the refusal logged once, got %d:\n%s", n, log.String())
	}
	store.err, w.retry = nil, 0
	w.once(ctx)
	wrote("tried again after the wait", "chatbot-gpu=NodeNotEnforcing")

	// A claim that left the node is forgotten, and not written on the way out.
	other := &fakeStore{claims: []kube.ClaimRef{reportClaim}}
	w2 := newClaimWriter(other, func() status.Report { return status.Report{} }, slog.New(slog.NewTextHandler(io.Discard, nil)))
	w2.every = time.Millisecond
	done, cancel := context.WithCancel(ctx)
	finished := make(chan struct{})
	go func() { w2.run(done); close(finished) }()
	time.Sleep(50 * time.Millisecond)
	cancel()
	<-finished
	if got := strings.Join(other.writes, " "); got != "report-gpu=NodeNotEnforcing report-gpu=AgentStopped" {
		t.Errorf("a whole run wrote %q", got)
	}
}

const kubeClaimStatus = kubeSource + `, "claimStatus": true`

// condition reads the agent's condition from a claim.
func (a *testAgent) condition(claim string) (metav1.Condition, bool) {
	a.t.Helper()
	c, err := a.kube.ResourceV1().ResourceClaims("default").Get(context.Background(), claim, metav1.GetOptions{})
	if err != nil {
		a.t.Fatal(err)
	}
	for _, d := range c.Status.Devices {
		for _, cond := range d.Conditions {
			if cond.Type == kube.ConditionTimeShare {
				return cond, true
			}
		}
	}
	return metav1.Condition{}, false
}

func (a *testAgent) conditionBecomes(claim string, status metav1.ConditionStatus, reason, inMessage string) {
	a.t.Helper()
	var c metav1.Condition
	for deadline := time.Now().Add(wait); ; time.Sleep(2 * time.Millisecond) {
		c, _ = a.condition(claim)
		if c.Status == status && c.Reason == reason && strings.Contains(c.Message, inMessage) {
			return
		}
		if time.Now().After(deadline) {
			a.t.Fatalf("claim %s: condition %+v, want %s %s with %q", claim, c, status, reason, inMessage)
		}
	}
}

// The owner of a claim reads what the claim really got from the claim.
func TestAgentWritesClaimStatus(t *testing.T) {
	a := newAgent(t, "610.57.04", kubeClaimStatus)
	a.kube = fake.NewClientset()
	a.create(gpuClaim("chatbot-gpu", "70"), gpuClaim("report-gpu", "30"),
		gpuPod("chatbot", "chatbot-gpu", containerID("a")), gpuPod("report", "report-gpu", containerID("b")))
	a.start()
	a.conditionBecomes("chatbot-gpu", metav1.ConditionUnknown, reasonNoApp, "")

	chatbot := shimtest.Start(t, a.sock)
	report := shimtest.Start(t, a.sock)
	a.inContainer(chatbot, containerID("a"))
	a.inContainer(report, containerID("b"))
	chatbot.Do("ctx 0")
	report.Do("ctx 0")
	a.conditionBecomes("chatbot-gpu", metav1.ConditionTrue, reasonEnforced, "level full; share 70: a turn of 11.667ms in a cycle of 16.667ms")
	a.conditionBecomes("report-gpu", metav1.ConditionTrue, reasonEnforced, "share 30: a turn of 5ms")

	// The report job's app goes away; its pod and claim are still there.
	report.Quit()
	a.conditionBecomes("report-gpu", metav1.ConditionUnknown, reasonNoApp, "")
	a.conditionBecomes("chatbot-gpu", metav1.ConditionTrue, reasonEnforced, "a turn of 10ms in a cycle of 10ms")

	if err := a.stop(); err != nil {
		t.Fatal(err)
	}
	for _, claim := range []string{"chatbot-gpu", "report-gpu"} {
		if c, _ := a.condition(claim); c.Status != metav1.ConditionUnknown || c.Reason != reasonAgentStopped {
			t.Errorf("%s after the agent stopped: %+v", claim, c)
		}
	}
}

// On a node that enforces nothing, the claims say so.
func TestAgentClaimStatusWhenNotEnforcing(t *testing.T) {
	a := newAgent(t, "525.147.05", kubeClaimStatus)
	a.kube = fake.NewClientset()
	a.create(gpuClaim("chatbot-gpu", "70"), gpuPod("chatbot", "chatbot-gpu", containerID("a")))
	a.start()
	a.conditionBecomes("chatbot-gpu", metav1.ConditionFalse, reasonNodeOff, "525.147.05")
}

// Without the setting the agent writes nothing.
func TestAgentWritesNothingByDefault(t *testing.T) {
	a := newAgent(t, "610.57.04", kubeSource)
	a.kube = fake.NewClientset()
	a.create(gpuClaim("chatbot-gpu", "70"), gpuPod("chatbot", "chatbot-gpu", containerID("a")))
	a.kube.(*fake.Clientset).ClearActions() // the test's own creates
	a.start()
	chatbot := shimtest.Start(t, a.sock)
	a.inContainer(chatbot, containerID("a"))
	chatbot.Do("ctx 0")
	chatbot.Eventually("its share", turn(chatbot, 10000))
	time.Sleep(50 * time.Millisecond)
	if c, ok := a.condition("chatbot-gpu"); ok {
		t.Errorf("a condition was written: %+v", c)
	}
	for _, act := range a.kube.(*fake.Clientset).Actions() {
		if v := act.GetVerb(); v != "get" && v != "list" && v != "watch" {
			t.Errorf("the agent did a %s on %s", v, act.GetResource().Resource)
		}
	}
}
