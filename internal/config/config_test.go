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
		if got, managed := share(tc.p); got != tc.want || managed != tc.managed {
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
	if s, managed := c.ShareFunc()(core.ProcessInfo{Claim: "x"}); managed || s != 0 {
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
	if s, _ := share(core.ProcessInfo{Pod: "p1", Container: "server"}); s != 80 {
		t.Errorf("the specific rule: %d", s)
	}
	if s, _ := share(core.ProcessInfo{Pod: "p1", Container: "sidecar"}); s != 20 {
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
	if s, ok := c.ShareFunc()(core.ProcessInfo{Claim: "chatbot-gpu"}); !ok || s != 70 {
		t.Errorf("the example's chatbot share: %d, %v", s, ok)
	}
}
