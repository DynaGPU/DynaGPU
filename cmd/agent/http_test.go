package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"

	"k8s.io/client-go/kubernetes/fake"

	"github.com/DynaGPU/DynaGPU/internal/shimtest"
	"github.com/DynaGPU/DynaGPU/internal/status"
)

const withMetrics = `"metricsAddr": "127.0.0.1:0", `

// served waits for the agent to serve its status, and returns the address.
func (a *testAgent) served() string {
	a.t.Helper()
	select {
	case addr := <-a.http:
		return addr
	case <-timeAfter():
		a.t.Fatalf("the agent never served its status; log:\n%s", a.log.String())
		return ""
	}
}

func get(t *testing.T, addr, path string) string {
	t.Helper()
	resp, err := http.Get("http://" + addr + path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET %s: %s\n%s", path, resp.Status, b)
	}
	return string(b)
}

func getStatus(t *testing.T, addr string) status.Report {
	t.Helper()
	var r status.Report
	if err := json.Unmarshal([]byte(get(t, addr, "/status")), &r); err != nil {
		t.Fatalf("/status is not a report: %v", err)
	}
	return r
}

// metric finds one sample in a /metrics page: the line that starts with
// name and holds every one of the label pairs.
func metric(page, name string, labels ...string) (value string, ok bool) {
next:
	for _, line := range strings.Split(page, "\n") {
		if !strings.HasPrefix(line, name+"{") && !strings.HasPrefix(line, name+" ") {
			continue
		}
		for _, l := range labels {
			if !strings.Contains(line, l) {
				continue next
			}
		}
		return line[strings.LastIndexByte(line, ' ')+1:], true
	}
	return "", false
}

func wantMetric(t *testing.T, page, want, name string, labels ...string) {
	t.Helper()
	if got, ok := metric(page, name, labels...); !ok || got != want {
		t.Errorf("%s%v = %q (found %v), want %s", name, labels, got, ok, want)
	}
}

// The 70/30 example as someone watching sees it: /status, /metrics, and
// both again after an app leaves.
func TestAgentServesStatusAndMetrics(t *testing.T) {
	a := newAgent(t, "610.57.04", withMetrics+shares7030)
	a.start()
	addr := a.served()
	if got := get(t, addr, "/healthz"); got != "ok\n" {
		t.Errorf("/healthz: %q", got)
	}
	if r := getStatus(t, addr); !r.Enforcing || r.Level != "full" || r.Backend != "nvidia" || len(r.GPUs) != 0 {
		t.Errorf("status with no apps: %+v", r)
	}

	chatbot := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=chatbot-gpu")
	report := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=report-gpu")
	other := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=something-else")
	chatbot.Do("ctx 0")
	report.Do("ctx 0")
	other.Do("ctx 0")
	chatbot.Eventually("70% share", turn(chatbot, 11667))
	report.Eventually("30% share", turn(report, 5000))

	// The driver has the turns a moment before the agent hears so.
	var r status.Report
	for deadline := time.Now().Add(wait); ; time.Sleep(5 * time.Millisecond) {
		r = getStatus(t, addr)
		if len(r.GPUs) == 1 && len(r.GPUs[0].Queues) == 3 && r.GPUs[0].Queues[0].Enforced() && r.GPUs[0].Queues[1].Enforced() {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("status never showed both apps enforced: %+v", r)
		}
	}
	g := r.GPUs[0]
	if g.CycleMicros != 16667 || g.TotalShare != 100 || g.Overcommitted {
		t.Errorf("GPU: %+v", g)
	}
	byClaim := map[string]status.Queue{}
	for _, q := range g.Queues {
		byClaim[q.Claim] = q
	}
	if q := byClaim["chatbot-gpu"]; q.Share != 70 || q.WantMicros != 11667 || q.PID != chatbot.Pid() {
		t.Errorf("chatbot: %+v", q)
	}
	if q := byClaim["something-else"]; q.Managed || q.AppliedMicros != 0 || q.Reason == "" {
		t.Errorf("the app with no share: %+v", q)
	}

	page := get(t, addr, "/metrics")
	wantMetric(t, page, "1", "dynagpu_enforcing")
	wantMetric(t, page, "4", "dynagpu_enforcement_level", `level="full"`)
	wantMetric(t, page, "70", "dynagpu_queue_share", `claim="chatbot-gpu"`)
	wantMetric(t, page, "0.011667", "dynagpu_queue_applied_turn_seconds", `claim="chatbot-gpu"`)
	wantMetric(t, page, "1", "dynagpu_queue_enforced", `claim="report-gpu"`)
	wantMetric(t, page, "0", "dynagpu_queue_managed", `claim="something-else"`)
	wantMetric(t, page, "2", "dynagpu_gpu_queues", `managed="true"`)
	wantMetric(t, page, "3", "dynagpu_queue_events_total", `event="added"`)
	if got, ok := metric(page, "dynagpu_control_calls_total", `op="set-timeslice"`, `result="ok"`); !ok || got == "0" {
		t.Errorf("no set-timeslice calls counted: %q", got)
	}
	if _, ok := metric(page, "dynagpu_control_calls_total", `result="error"`); ok {
		t.Error("a control call failed")
	}

	report.Quit()
	chatbot.Eventually("alone again: 10 ms", turn(chatbot, 10000))
	for deadline := time.Now().Add(wait); ; time.Sleep(5 * time.Millisecond) {
		page = get(t, addr, "/metrics")
		_, still := metric(page, "dynagpu_queue_share", `claim="report-gpu"`)
		if v, _ := metric(page, "dynagpu_queue_applied_turn_seconds", `claim="chatbot-gpu"`); !still && v == "0.01" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("metrics never showed the chatbot alone:\n%s", page)
		}
	}
	wantMetric(t, page, "1", "dynagpu_queue_events_total", `event="removed"`)

	// The endpoint goes away with the agent.
	if err := a.stop(); err != nil {
		t.Fatal(err)
	}
	if c, err := net.DialTimeout("tcp", addr, time.Second); err == nil {
		_ = c.Close()
		t.Error("the status is still served after the agent stopped")
	}
}

// With shares from Kubernetes, the names shown are the pod's real ones,
// not what the app says about itself.
func TestAgentStatusNamesPods(t *testing.T) {
	a := newAgent(t, "610.57.04", withMetrics+kubeSource)
	a.kube = fake.NewClientset()
	a.create(gpuClaim("chatbot-gpu", "70"), gpuPod("chatbot", "chatbot-gpu", containerID("a")))
	a.start()
	addr := a.served()

	chatbot := shimtest.Start(t, a.sock, "DYNAGPU_POD_UID=someone-else", "DYNAGPU_CLAIM=a-lie")
	onNode := shimtest.Start(t, a.sock)
	a.inContainer(chatbot, containerID("a"))
	chatbot.Do("ctx 0")
	onNode.Do("ctx 0")
	chatbot.Eventually("alone with a share: 10 ms", turn(chatbot, 10000))

	var r status.Report
	for deadline := time.Now().Add(wait); ; time.Sleep(5 * time.Millisecond) {
		r = getStatus(t, addr)
		if len(r.GPUs) == 1 && len(r.GPUs[0].Queues) == 2 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("status never showed both apps: %+v", r)
		}
	}
	if r.Node != "gpu-node-1" {
		t.Errorf("node %q", r.Node)
	}
	for _, q := range r.GPUs[0].Queues {
		switch q.PID {
		case chatbot.Pid():
			want := status.Identity{Namespace: "default", Pod: "chatbot", Container: "app", Claim: "chatbot-gpu"}
			if q.Identity != want || !q.Managed {
				t.Errorf("chatbot: %+v, want %+v", q, want)
			}
		case onNode.Pid():
			if q.Managed || q.Pod != "" || q.Reason == "" {
				t.Errorf("the process in no container: %+v", q)
			}
		default:
			t.Errorf("unexpected app: %+v", q)
		}
	}
	page := get(t, addr, "/metrics")
	wantMetric(t, page, "70", "dynagpu_queue_share", `namespace="default"`, `pod="chatbot"`, `container="app"`, `claim="chatbot-gpu"`)
	wantMetric(t, page, "1", "dynagpu_agent_info", `node="gpu-node-1"`)
}

// A node that does not enforce can still be asked why.
func TestAgentStatusWhenNotEnforcing(t *testing.T) {
	a := newAgent(t, "525.147.05", withMetrics+shares7030)
	a.start()
	addr := a.served()
	a.logged("NOT ENFORCING")
	r := getStatus(t, addr)
	if r.Enforcing || !strings.Contains(r.Reason, "525.147.05") {
		t.Errorf("status: %+v", r)
	}
	wantMetric(t, get(t, addr, "/metrics"), "0", "dynagpu_enforcing")
}

// An address that cannot be served must not stop the agent enforcing.
func TestAgentMetricsAddrTaken(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = l.Close() }()
	a := newAgent(t, "610.57.04", `"metricsAddr": "`+l.Addr().String()+`", `+shares7030)
	a.start()
	a.logged("metrics and status are NOT served")
	chatbot := shimtest.Start(t, a.sock, "DYNAGPU_CLAIM=chatbot-gpu")
	chatbot.Do("ctx 0")
	chatbot.Eventually("still enforced: 10 ms", turn(chatbot, 10000))
}

// Without metricsAddr nothing listens.
func TestAgentServesNothingByDefault(t *testing.T) {
	a := newAgent(t, "610.57.04", shares7030)
	a.start()
	a.logged("serving shims")
	if bytes.Contains([]byte(a.log.String()), []byte("serving metrics")) {
		t.Error("the agent serves metrics without being asked to")
	}
}
