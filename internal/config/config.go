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
	"net"
	"os"
	"path/filepath"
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
	// Limit is the most GPU time the app may have, however idle the GPU
	// is: from Share to 100. 0 means no limit.
	Limit int `json:"limit,omitempty"`
	// Priority is "high" for an app whose work should not wait: when it
	// says it has work, the other apps on its GPUs are paused for it.
	Priority string `json:"priority,omitempty"`
}

// PriorityHigh is the one priority above the default.
const PriorityHigh = "high"

// ParsePriority turns a priority name into the number the engine takes.
func ParsePriority(s string) (int, error) {
	switch s {
	case "", "normal", "low":
		return 0, nil
	case PriorityHigh:
		return 1, nil
	}
	return 0, fmt.Errorf(`priority %q: must be "high", "normal" or "low"`, s)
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
	// PriorityTurn is the shortest turn on a GPU that has a high-priority
	// app. Default 2ms, the GPU's own default turn. At most MinTurn.
	PriorityTurn Duration `json:"priorityTurn,omitempty"`
	// AllowUntestedDriver enforces on NVIDIA driver branches outside the
	// checked range.
	AllowUntestedDriver bool `json:"allowUntestedDriver,omitempty"`
	// DriverVersionPath overrides where the driver version is read from.
	DriverVersionPath string `json:"driverVersionPath,omitempty"`

	// MultiGPU says what to do about an app with a share on several GPUs:
	// "warn" (the default) leaves each GPU to take turns on its own and
	// says so; "align" switches the app on all its GPUs together.
	MultiGPU string `json:"multiGPU,omitempty"`
	// MultiGPUWindow is how long one round of slots takes with "align".
	// Default 100ms.
	MultiGPUWindow Duration `json:"multiGPUWindow,omitempty"`

	// MetricsAddr is the address, such as ":9494" or "127.0.0.1:9494",
	// where the agent serves its metrics and its status. Default: not
	// served.
	MetricsAddr string `json:"metricsAddr,omitempty"`

	// ShareSource is where shares come from: "file" (the rules below, the
	// default) or "kubernetes" (the pods' resource claims).
	ShareSource string `json:"shareSource,omitempty"`
	// NodeName is this node's name in Kubernetes. Default: the NODE_NAME
	// environment variable. Only used with shareSource "kubernetes".
	NodeName string `json:"nodeName,omitempty"`
	// CapacityName is the DRA capacity that holds the share of GPU time.
	// Default "compute". Only used with shareSource "kubernetes".
	CapacityName string `json:"capacityName,omitempty"`

	// ClaimStatus makes the agent write, into each claim's status, whether
	// the claim's share is in force. Needs shareSource "kubernetes" and
	// permission to write there. Default false: the agent only reads.
	ClaimStatus bool `json:"claimStatus,omitempty"`

	// InjectShim makes the agent add the shim to new GPU containers through
	// the container runtime's NRI socket. Default true with shareSource
	// "kubernetes"; it cannot be used with "file".
	InjectShim *bool `json:"injectShim,omitempty"`
	// NRISocket is the container runtime's NRI socket.
	// Default /var/run/nri/nri.sock.
	NRISocket string `json:"nriSocket,omitempty"`
	// ShimSource is the shim library among the agent's own files.
	// Default /usr/lib/dynagpu/libdynagpu.so.
	ShimSource string `json:"shimSource,omitempty"`
	// ShimHostDir is the directory on the node the agent copies the shim
	// to, and containers get mounted. The agent must see it under the same
	// path as the node does. Default /var/lib/dynagpu/lib.
	ShimHostDir string `json:"shimHostDir,omitempty"`

	// Shares are tried in order; the first rule that selects an app wins.
	Shares []Rule `json:"shares,omitempty"`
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

// What to do about apps on several GPUs.
const (
	MultiGPUWarn  = "warn"
	MultiGPUAlign = "align"
)

// Gang returns the multi-GPU rules as the engine takes them.
func (c *Config) Gang() core.GangConfig {
	return core.GangConfig{Align: c.MultiGPU == MultiGPUAlign, Window: time.Duration(c.MultiGPUWindow)}
}

// Share sources.
const (
	SourceFile       = "file"
	SourceKubernetes = "kubernetes"
)

func (c *Config) validate() error {
	switch c.ShareSource {
	case "":
		c.ShareSource = SourceFile
	case SourceFile:
	case SourceKubernetes:
		// Rules by tag would let an app choose its own share by setting a
		// tag; with Kubernetes the share comes from the claim only.
		if len(c.Shares) != 0 || c.DefaultShare != 0 {
			return errors.New(`with shareSource "kubernetes" the shares come from the pods' claims: remove "shares" and "defaultShare"`)
		}
	default:
		return fmt.Errorf(`shareSource %q: must be "file" or "kubernetes"`, c.ShareSource)
	}
	if c.ShareSource != SourceKubernetes && (c.InjectShim != nil && *c.InjectShim) {
		return errors.New(`"injectShim" needs shareSource "kubernetes": the agent must know which containers have a share`)
	}
	if c.ShareSource != SourceKubernetes && c.ClaimStatus {
		return errors.New(`"claimStatus" needs shareSource "kubernetes": there are no claims to write to`)
	}
	if c.InjectShim == nil {
		on := c.ShareSource == SourceKubernetes
		c.InjectShim = &on
	}
	if c.ShimSource == "" {
		c.ShimSource = "/usr/lib/dynagpu/libdynagpu.so"
	}
	if c.ShimHostDir == "" {
		c.ShimHostDir = "/var/lib/dynagpu/lib"
	}
	for name, path := range map[string]string{"shimSource": c.ShimSource, "shimHostDir": c.ShimHostDir} {
		if !filepath.IsAbs(path) {
			return fmt.Errorf("%s %q: must be an absolute path", name, path)
		}
	}
	if c.MetricsAddr != "" {
		if _, port, err := net.SplitHostPort(c.MetricsAddr); err != nil || port == "" {
			return fmt.Errorf(`metricsAddr %q: must be an address such as ":9494" or "127.0.0.1:9494"`, c.MetricsAddr)
		}
	}
	switch c.MultiGPU {
	case "":
		c.MultiGPU = MultiGPUWarn
	case MultiGPUWarn, MultiGPUAlign:
	default:
		return fmt.Errorf(`multiGPU %q: must be "warn" or "align"`, c.MultiGPU)
	}
	if w := time.Duration(c.MultiGPUWindow); w != 0 && (w < core.DefaultGangMinSlot || w > 10*time.Second) {
		return fmt.Errorf("multiGPUWindow %v: must be from %v to 10s", w, core.DefaultGangMinSlot)
	}
	if c.Lease < 0 || c.Cycle < 0 || c.MinTurn < 0 {
		return errors.New("durations must not be negative")
	}
	if t := time.Duration(c.PriorityTurn); t != 0 && (t < time.Millisecond || t > c.Planner().MinTurn) {
		return fmt.Errorf("priorityTurn %v: must be from 1ms to minTurn (%v)", t, c.Planner().MinTurn)
	}
	if c.DefaultShare < 0 || c.DefaultShare > 100 {
		return fmt.Errorf("defaultShare %d: must be 0 to 100", c.DefaultShare)
	}
	seen := map[Rule]int{}
	for i, r := range c.Shares {
		if r.Share < 1 || r.Share > 100 {
			return fmt.Errorf("shares[%d]: share %d: must be 1 to 100", i, r.Share)
		}
		if _, err := ParsePriority(r.Priority); err != nil {
			return fmt.Errorf("shares[%d]: %w", i, err)
		}
		if r.Limit != 0 && (r.Limit < r.Share || r.Limit > 100) {
			return fmt.Errorf("shares[%d]: limit %d: must be from the share (%d) to 100", i, r.Limit, r.Share)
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
	return func(_ core.QueueID, p core.ProcessInfo) (int, bool) {
		for _, r := range rules {
			if r.matches(p) {
				return r.Share, true
			}
		}
		return def, def > 0
	}
}

// LimitFunc answers with the limit of the first rule that selects the
// process, as ShareFunc does with its share.
func (c *Config) LimitFunc() core.LimitFunc {
	rules := append([]Rule(nil), c.Shares...)
	return func(_ core.QueueID, p core.ProcessInfo) int {
		for _, r := range rules {
			if r.matches(p) {
				return r.Limit
			}
		}
		return 0
	}
}

// DefaultPriorityTurn is the GPU's own default turn, so a high-priority app
// waits no longer for its neighbours than it would without DynaGPU.
const DefaultPriorityTurn = 2 * time.Millisecond

// PriorityTurnOrDefault returns PriorityTurn with the default filled in,
// never longer than the planner's shortest turn.
func (c *Config) PriorityTurnOrDefault() time.Duration {
	t := time.Duration(c.PriorityTurn)
	if t == 0 {
		t = DefaultPriorityTurn
	}
	return min(t, c.Planner().MinTurn)
}

// PriorityFunc answers with the priority of the first rule that selects
// the process, as ShareFunc does with its share.
func (c *Config) PriorityFunc() func(core.QueueID, core.ProcessInfo) int {
	rules := append([]Rule(nil), c.Shares...)
	return func(_ core.QueueID, p core.ProcessInfo) int {
		for _, r := range rules {
			if r.matches(p) {
				n, _ := ParsePriority(r.Priority)
				return n
			}
		}
		return 0
	}
}
