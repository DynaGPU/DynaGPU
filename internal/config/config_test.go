package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/core"
)

func TestParse(t *testing.T) {
	c, err := Parse([]byte(`{
		"socket": "/tmp/a.sock",
		"lease": "2s",
		"cycle": "20ms",
		"minTurn": "8ms",
		"allowUntestedDriver": true,
		"shares": [
			{"claim": "chatbot-gpu", "share": 70},
			{"pod": "p1", "container": "report", "share": 30}
		],
		"defaultShare": 10
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if c.Socket != "/tmp/a.sock" || time.Duration(c.Lease) != 2*time.Second || !c.AllowUntestedDriver {
		t.Errorf("config %+v", c)
	}
	if p := c.Planner(); p.Cycle != 20*time.Millisecond || p.MinTurn != 8*time.Millisecond || p.MaxTurn != time.Second {
		t.Errorf("planner %+v", p)
	}

	share := c.ShareFunc()
	for _, tc := range []struct {
		p       core.ProcessInfo
		want    int
		managed bool
	}{
		{core.ProcessInfo{Claim: "chatbot-gpu"}, 70, true},
		{core.ProcessInfo{Claim: "chatbot-gpu", Pod: "anything"}, 70, true},
		{core.ProcessInfo{Pod: "p1", Container: "report"}, 30, true},
		{core.ProcessInfo{Pod: "p1", Container: "other"}, 10, true}, // both selectors must match
		{core.ProcessInfo{}, 10, true},                              // the default
	} {
		if got, managed := share(core.QueueID{}, tc.p); got != tc.want || managed != tc.managed {
			t.Errorf("share(%+v) = %d, %v; want %d, %v", tc.p, got, managed, tc.want, tc.managed)
		}
	}
}

func TestDefaults(t *testing.T) {
	c, err := Parse([]byte(`{"shares": []}`))
	if err != nil {
		t.Fatal(err)
	}
	if c.Planner() != core.DefaultPlannerConfig() {
		t.Errorf("planner %+v", c.Planner())
	}
	// With no default share, apps without a rule are left alone.
	if s, managed := c.ShareFunc()(core.QueueID{}, core.ProcessInfo{Claim: "x"}); managed || s != 0 {
		t.Errorf("an app with no rule: share %d, managed %v", s, managed)
	}
}

// The first rule that selects an app wins.
func TestFirstRuleWins(t *testing.T) {
	c, err := Parse([]byte(`{"shares": [
		{"pod": "p1", "container": "server", "share": 80},
		{"pod": "p1", "share": 20}
	]}`))
	if err != nil {
		t.Fatal(err)
	}
	share := c.ShareFunc()
	if s, _ := share(core.QueueID{}, core.ProcessInfo{Pod: "p1", Container: "server"}); s != 80 {
		t.Errorf("the specific rule: %d", s)
	}
	if s, _ := share(core.QueueID{}, core.ProcessInfo{Pod: "p1", Container: "sidecar"}); s != 20 {
		t.Errorf("the general rule: %d", s)
	}
}

func TestParseRejects(t *testing.T) {
	bad := map[string]string{
		"not JSON":             `shares: []`,
		"misspelt key":         `{"shares": [], "defualtShare": 10}`,
		"misspelt rule key":    `{"shares": [{"claim": "a", "shar": 70}]}`,
		"share 0":              `{"shares": [{"claim": "a", "share": 0}]}`,
		"share missing":        `{"shares": [{"claim": "a"}]}`,
		"share over 100":       `{"shares": [{"claim": "a", "share": 101}]}`,
		"negative share":       `{"shares": [{"claim": "a", "share": -5}]}`,
		"rule selects nothing": `{"shares": [{"share": 50}]}`,
		"same rule twice":      `{"shares": [{"claim": "a", "share": 50}, {"claim": "a", "share": 30}]}`,
		"default over 100":     `{"shares": [], "defaultShare": 150}`,
		"negative default":     `{"shares": [], "defaultShare": -1}`,
		"duration as number":   `{"shares": [], "lease": 1000}`,
		"bad duration":         `{"shares": [], "cycle": "ten"}`,
		"negative duration":    `{"shares": [], "lease": "-1s"}`,
		"min turn above cycle": `{"shares": [], "cycle": "5ms", "minTurn": "10ms"}`,
		"two values":           `{"shares": []} {"shares": []}`,
		"empty":                ``,
	}
	for name, in := range bad {
		if c, err := Parse([]byte(in)); err == nil {
			t.Errorf("%s: accepted as %+v", name, c)
		}
	}
}

func TestShareSource(t *testing.T) {
	c, err := Parse([]byte(`{"shares": []}`))
	if err != nil || c.ShareSource != SourceFile {
		t.Errorf("default source: %q, %v", c.ShareSource, err)
	}
	c, err = Parse([]byte(`{"shareSource": "kubernetes", "nodeName": "n1", "capacityName": "cores"}`))
	if err != nil || c.ShareSource != SourceKubernetes || c.NodeName != "n1" || c.CapacityName != "cores" {
		t.Errorf("kubernetes source: %+v, %v", c, err)
	}
	if !*c.InjectShim || c.ShimHostDir != "/var/lib/dynagpu/lib" || c.ShimSource != "/usr/lib/dynagpu/libdynagpu.so" {
		t.Errorf("kubernetes defaults: inject %v, %q, %q", *c.InjectShim, c.ShimHostDir, c.ShimSource)
	}
	if c, err := Parse([]byte(`{"shares": []}`)); err != nil || *c.InjectShim {
		t.Errorf("file source injects by default: %v", err)
	}
	if c, err := Parse([]byte(`{"shareSource": "kubernetes", "injectShim": false}`)); err != nil || *c.InjectShim {
		t.Errorf("injectShim false was not kept: %v", err)
	}
	for name, in := range map[string]string{
		"injection without kubernetes": `{"shares": [], "injectShim": true}`,
		"relative shim directory":      `{"shareSource": "kubernetes", "shimHostDir": "lib"}`,
		"unknown source":               `{"shareSource": "etcd"}`,
		"kubernetes with rules":        `{"shareSource": "kubernetes", "shares": [{"claim": "a", "share": 50}]}`,
		"kubernetes with default":      `{"shareSource": "kubernetes", "defaultShare": 10}`,
	} {
		if c, err := Parse([]byte(in)); err == nil {
			t.Errorf("%s: accepted as %+v", name, c)
		}
	}
}

func TestLoad(t *testing.T) {
	path := filepath.Join(t.TempDir(), "agent.json")
	if _, err := Load(path); err == nil {
		t.Error("a missing file was accepted")
	}
	if err := os.WriteFile(path, []byte(`{"shares": [{"share": 5}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil || !strings.Contains(err.Error(), path) {
		t.Errorf("the error should name the file: %v", err)
	}
}

// The example in the repository must stay valid.
func TestExample(t *testing.T) {
	c, err := Load("../../examples/agent.json")
	if err != nil {
		t.Fatal(err)
	}
	if s, ok := c.ShareFunc()(core.QueueID{}, core.ProcessInfo{Claim: "chatbot-gpu"}); !ok || s != 70 {
		t.Errorf("the example's chatbot share: %d, %v", s, ok)
	}
}

func TestMetricsAddr(t *testing.T) {
	for _, addr := range []string{":9494", "127.0.0.1:9494", "[::1]:9494", "localhost:0"} {
		c, err := Parse([]byte(`{"metricsAddr": "` + addr + `", "defaultShare": 50}`))
		if err != nil || c.MetricsAddr != addr {
			t.Errorf("metricsAddr %q: %v", addr, err)
		}
	}
	for _, addr := range []string{"9494", "localhost", "http://localhost:9494", "localhost:"} {
		if _, err := Parse([]byte(`{"metricsAddr": "` + addr + `", "defaultShare": 50}`)); err == nil ||
			!strings.Contains(err.Error(), "metricsAddr") {
			t.Errorf("metricsAddr %q was accepted: %v", addr, err)
		}
	}
	if c, err := Parse([]byte(`{"defaultShare": 50}`)); err != nil || c.MetricsAddr != "" {
		t.Errorf("default metricsAddr %q, want none: %v", c.MetricsAddr, err)
	}
}

func TestClaimStatus(t *testing.T) {
	if c, err := Parse([]byte(`{"shareSource": "kubernetes", "claimStatus": true}`)); err != nil || !c.ClaimStatus {
		t.Errorf("with kubernetes: %+v, %v", c, err)
	}
	if _, err := Parse([]byte(`{"claimStatus": true}`)); err == nil {
		t.Error("claimStatus was accepted with shares from the file")
	}
}

func TestMultiGPU(t *testing.T) {
	c, err := Parse([]byte(`{}`))
	if err != nil || c.MultiGPU != MultiGPUWarn || c.Gang().Align {
		t.Errorf("default: %+v, %v", c, err)
	}
	c, err = Parse([]byte(`{"multiGPU": "align", "multiGPUWindow": "50ms"}`))
	if err != nil || !c.Gang().Align || c.Gang().Window != 50*time.Millisecond {
		t.Errorf("align: %+v, %v", c, err)
	}
	for _, bad := range []string{`{"multiGPU": "yes"}`, `{"multiGPUWindow": "1ms"}`, `{"multiGPUWindow": "1h"}`} {
		if _, err := Parse([]byte(bad)); err == nil {
			t.Errorf("%s was accepted", bad)
		}
	}
}

func TestLimit(t *testing.T) {
	c, err := Parse([]byte(`{"shares": [{"claim": "batch", "share": 30, "limit": 40}, {"claim": "chat", "share": 70}]}`))
	if err != nil {
		t.Fatal(err)
	}
	limit := c.LimitFunc()
	for claim, want := range map[string]int{"batch": 40, "chat": 0, "other": 0} {
		if got := limit(core.QueueID{}, core.ProcessInfo{Claim: claim}); got != want {
			t.Errorf("limit of %s: %d, want %d", claim, got, want)
		}
	}
	for _, bad := range []string{
		`{"shares": [{"claim": "a", "share": 30, "limit": 20}]}`,
		`{"shares": [{"claim": "a", "share": 30, "limit": 101}]}`,
		`{"shares": [{"claim": "a", "share": 30, "limit": -1}]}`,
	} {
		if _, err := Parse([]byte(bad)); err == nil {
			t.Errorf("%s was accepted", bad)
		}
	}
}

func TestPriority(t *testing.T) {
	c, err := Parse([]byte(`{"shares": [{"claim": "chat", "share": 70, "priority": "high"}, {"claim": "batch", "share": 30}]}`))
	if err != nil {
		t.Fatal(err)
	}
	prio := c.PriorityFunc()
	for claim, want := range map[string]int{"chat": 1, "batch": 0, "other": 0} {
		if got := prio(core.QueueID{}, core.ProcessInfo{Claim: claim}); got != want {
			t.Errorf("priority of %s: %d, want %d", claim, got, want)
		}
	}
	if got := c.PriorityTurnOrDefault(); got != 2*time.Millisecond {
		t.Errorf("default priorityTurn %v", got)
	}
	c, err = Parse([]byte(`{"minTurn": "1500us", "cycle": "10ms"}`))
	if err != nil || c.PriorityTurnOrDefault() != 1500*time.Microsecond {
		t.Errorf("priorityTurn must not be above minTurn: %v, %v", c.PriorityTurnOrDefault(), err)
	}
	for _, bad := range []string{
		`{"shares": [{"claim": "a", "share": 30, "priority": "urgent"}]}`,
		`{"priorityTurn": "100us"}`,
		`{"priorityTurn": "6ms"}`,
	} {
		if _, err := Parse([]byte(bad)); err == nil {
			t.Errorf("%s was accepted", bad)
		}
	}
}
