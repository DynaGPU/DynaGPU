// Package config reads the node agent's configuration file.
//
// Until the agent reads shares from Kubernetes claims (docs/plan.md, Stage
// 5), the shares come from this file. See docs/agent.md.
package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// Duration is a time.Duration written as a string such as "10ms".
type Duration time.Duration

// UnmarshalJSON implements json.Unmarshaler.
func (d *Duration) UnmarshalJSON(b []byte) error {
	var s string
	if err := json.Unmarshal(b, &s); err != nil {
		return errors.New(`a duration must be a string such as "10ms"`)
	}
	v, err := time.ParseDuration(s)
	if err != nil {
		return fmt.Errorf("duration %q: %w", s, err)
	}
	*d = Duration(v)
	return nil
}

// Rule gives a share to the apps it selects. An app is selected when every
// selector the rule sets equals the app's tag.
type Rule struct {
	Pod       string `json:"pod,omitempty"`
	Container string `json:"container,omitempty"`
	Claim     string `json:"claim,omitempty"`
	// Share of a GPU's time, 1 to 100.
	Share int `json:"share"`
}

func (r Rule) matches(p core.ProcessInfo) bool {
	return (r.Pod == "" || r.Pod == p.Pod) &&
		(r.Container == "" || r.Container == p.Container) &&
		(r.Claim == "" || r.Claim == p.Claim)
}

// Config is the agent's configuration file.
type Config struct {
	// Socket is the path the shims connect to.
	Socket string `json:"socket,omitempty"`
	// Lease is how long an app keeps its settings without hearing from the
	// agent. Default 1s.
	Lease Duration `json:"lease,omitempty"`
	// Cycle and MinTurn are the planner's rules. Defaults 10ms and 5ms.
	Cycle   Duration `json:"cycle,omitempty"`
	MinTurn Duration `json:"minTurn,omitempty"`
	// AllowUntestedDriver enforces on NVIDIA driver branches outside the
	// checked range.
	AllowUntestedDriver bool `json:"allowUntestedDriver,omitempty"`
	// DriverVersionPath overrides where the driver version is read from.
	DriverVersionPath string `json:"driverVersionPath,omitempty"`

	// Shares are tried in order; the first rule that selects an app wins.
	Shares []Rule `json:"shares"`
	// DefaultShare is given to GPU apps that no rule selects. 0 leaves them
	// alone, with the GPU's default turn.
	DefaultShare int `json:"defaultShare,omitempty"`
}

// Load reads and checks a configuration file.
func Load(path string) (*Config, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	c, err := Parse(b)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return c, nil
}

// Parse reads and checks a configuration.
func Parse(b []byte) (*Config, error) {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields() // a misspelt key must not be silently ignored
	var c Config
	if err := dec.Decode(&c); err != nil {
		return nil, err
	}
	if dec.More() {
		return nil, errors.New("more than one JSON value")
	}
	if err := c.validate(); err != nil {
		return nil, err
	}
	return &c, nil
}

func (c *Config) validate() error {
	if c.Lease < 0 || c.Cycle < 0 || c.MinTurn < 0 {
		return errors.New("durations must not be negative")
	}
	if c.DefaultShare < 0 || c.DefaultShare > 100 {
		return fmt.Errorf("defaultShare %d: must be 0 to 100", c.DefaultShare)
	}
	seen := map[Rule]int{}
	for i, r := range c.Shares {
		if r.Share < 1 || r.Share > 100 {
			return fmt.Errorf("shares[%d]: share %d: must be 1 to 100", i, r.Share)
		}
		if r.Pod == "" && r.Container == "" && r.Claim == "" {
			return fmt.Errorf("shares[%d]: needs a pod, container or claim to select apps by; use defaultShare for all other apps", i)
		}
		key := Rule{Pod: r.Pod, Container: r.Container, Claim: r.Claim}
		if j, dup := seen[key]; dup {
			return fmt.Errorf("shares[%d] selects the same apps as shares[%d]", i, j)
		}
		seen[key] = i
	}
	if _, err := c.Planner().Plan(nil); err != nil {
		return err
	}
	return nil
}

// Planner returns the planner rules, with defaults filled in.
func (c *Config) Planner() core.PlannerConfig {
	p := core.DefaultPlannerConfig()
	if c.Cycle != 0 {
		p.Cycle = time.Duration(c.Cycle)
	}
	if c.MinTurn != 0 {
		p.MinTurn = time.Duration(c.MinTurn)
	}
	return p
}

// ShareFunc returns the share rules as the engine takes them.
func (c *Config) ShareFunc() core.ShareFunc {
	rules := append([]Rule(nil), c.Shares...)
	def := c.DefaultShare
	return func(p core.ProcessInfo) (int, bool) {
		for _, r := range rules {
			if r.matches(p) {
				return r.Share, true
			}
		}
		return def, def > 0
	}
}
