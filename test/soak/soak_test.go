// Package soak runs the real agent for a long time while apps come and go
// and the agent is killed and restarted, and checks after every step that
// nothing is left wrong. It is skipped unless DYNAGPU_SOAK is set to how
// long to run, such as "30s" or "48h". See docs/soak.md.
package soak

import (
	"encoding/json"
	"fmt"
	"io"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/DynaGPU/DynaGPU/internal/shimtest"
	"github.com/DynaGPU/DynaGPU/internal/status"
)

// What the apps are called and what they are given. "train" runs as two
// processes, one per GPU, so the multi-GPU slots are part of the run.
const shares = `"shares": [{"claim": "a", "share": 70}, {"claim": "b", "share": 30, "limit": 30}, {"claim": "train", "share": 50}]`

type app struct {
	claim string
	gpu   int
	fake  *shimtest.App // on the fake driver
	cmd   *exec.Cmd     // or a real workload
}

func (a *app) pid() int {
	if a.fake != nil {
		return a.fake.Pid()
	}
	return a.cmd.Process.Pid
}

type soak struct {
	t        *testing.T
	dir      string
	sock     string
	addr     string
	agentBin string
	command  string // a real workload, or "" for the fake app
	gpus     int
	// keepAgent never stops the agent, so that the same process is looked
	// at from start to end and a leak in it shows.
	keepAgent bool
	agent     *exec.Cmd
	agentLog  *os.File
	apps      []*app
	rng       *rand.Rand
	counts    map[string]int
}

func TestSoak(t *testing.T) {
	length, err := time.ParseDuration(os.Getenv("DYNAGPU_SOAK"))
	if err != nil || length <= 0 {
		t.Skip(`DYNAGPU_SOAK is not set; set it to how long to run, such as "30s"`)
	}
	seed := time.Now().UnixNano()
	if v, err := strconv.ParseInt(os.Getenv("DYNAGPU_SOAK_SEED"), 10, 64); err == nil {
		seed = v
	}
	s := &soak{t: t, dir: t.TempDir(), sock: shimtest.SockPath(t), gpus: 2,
		agentBin: os.Getenv("DYNAGPU_AGENT_BIN"), command: os.Getenv("DYNAGPU_SOAK_APP"),
		rng: rand.New(rand.NewSource(seed)), counts: map[string]int{}}
	s.keepAgent = os.Getenv("DYNAGPU_SOAK_KEEP_AGENT") != ""
	if s.agentBin == "" {
		s.agentBin = "../../bin/dynagpu-agent"
	}
	if _, err := os.Stat(s.agentBin); err != nil {
		t.Fatalf("the agent binary is not built: %v (run: make build)", err)
	}
	if n, err := strconv.Atoi(os.Getenv("DYNAGPU_SOAK_GPUS")); err == nil && n > 0 {
		s.gpus = n
	}
	t.Logf("soak for %v, seed %d, %d GPU(s), real workload: %v", length, seed, s.gpus, s.command != "")

	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	s.addr = l.Addr().String()
	_ = l.Close()
	cfg := fmt.Sprintf(`{"socket": %q, "metricsAddr": %q, "multiGPU": "align", "multiGPUWindow": "40ms", %s`, s.sock, s.addr, shares)
	if s.command == "" {
		version := filepath.Join(s.dir, "driver-version")
		if err := os.WriteFile(version, []byte("610.57.04\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		cfg += fmt.Sprintf(`, "driverVersionPath": %q`, version)
	} else if version := os.Getenv("DYNAGPU_SOAK_DRIVER_VERSION"); version != "" {
		// For trying the real-workload mode where there is no driver.
		cfg += fmt.Sprintf(`, "driverVersionPath": %q`, version)
	}
	if err := os.WriteFile(filepath.Join(s.dir, "agent.json"), []byte(cfg+"}"), 0o644); err != nil {
		t.Fatal(err)
	}
	if s.agentLog, err = os.Create(filepath.Join(s.dir, "agent.log")); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		s.stopAgent(syscall.SIGKILL)
		for _, a := range s.apps {
			if a.cmd != nil {
				_ = syscall.Kill(-a.cmd.Process.Pid, syscall.SIGKILL)
			}
		}
		if t.Failed() {
			if b, err := os.ReadFile(s.agentLog.Name()); err == nil {
				t.Logf("the end of the agent's log:\n%s", b[max(0, len(b)-6000):])
			}
		}
	})

	s.startAgent()
	first := s.sample()
	end := time.Now().Add(length)
	for step := 1; time.Now().Before(end) && !t.Failed(); step++ {
		s.step()
		s.check(fmt.Sprintf("step %d", step))
	}

	// The end: every app leaves, and the agent must be as it began.
	for len(s.apps) > 0 {
		s.quit(0, false)
	}
	s.check("after every app left")
	s.eventually("the agent knows no app any more", 5*time.Second, func() string {
		if r := s.status(); len(r.GPUs) != 0 {
			return fmt.Sprintf("status still lists %d GPU(s)", len(r.GPUs))
		}
		return ""
	})
	last := s.sample()
	t.Logf("steps: %v", s.counts)
	t.Logf("agent at the start: %v", first)
	t.Logf("agent at the end:   %v", last)
	t.Logf("slowest control calls: %s", s.slowCalls())
	if s.counts["agent killed"]+s.counts["agent stopped"] == 0 {
		// Only then are the two samples of the same process.
		if last["go_goroutines"] > first["go_goroutines"]+5 {
			t.Errorf("the agent has %v goroutines, %v at the start: it leaks them", last["go_goroutines"], first["go_goroutines"])
		}
		if last["process_open_fds"] > first["process_open_fds"]+5 {
			t.Errorf("the agent has %v open files, %v at the start: it leaks them", last["process_open_fds"], first["process_open_fds"])
		}
	}
}

// step does one random thing.
func (s *soak) step() {
	n := s.rng.Intn(100)
	switch {
	case n < 40 && len(s.apps) < 8:
		claim := []string{"a", "b", "train", "none"}[s.rng.Intn(4)]
		if claim == "train" && s.gpus > 1 {
			for gpu := 0; gpu < 2; gpu++ {
				s.start(claim, gpu)
			}
		} else {
			s.start(claim, s.rng.Intn(s.gpus))
		}
	case n < 70 && len(s.apps) > 0:
		s.quit(s.rng.Intn(len(s.apps)), false)
	case n < 80 && len(s.apps) > 0:
		s.quit(s.rng.Intn(len(s.apps)), true)
	case s.keepAgent && n < 90:
		s.counts["wait"]++
		time.Sleep(time.Duration(s.rng.Intn(100)) * time.Millisecond)
	case n < 85:
		s.counts["agent killed"]++
		s.stopAgent(syscall.SIGKILL)
		s.failedOpen()
		s.startAgent()
	case n < 90:
		s.counts["agent stopped"]++
		s.stopAgent(syscall.SIGTERM)
		s.failedOpen()
		s.startAgent()
	case n < 95:
		s.counts["reload"]++
		_ = s.agent.Process.Signal(syscall.SIGHUP)
	default:
		s.counts["wait"]++
		time.Sleep(time.Duration(s.rng.Intn(300)) * time.Millisecond)
	}
}

func (s *soak) start(claim string, gpu int) {
	s.counts["app started"]++
	a := &app{claim: claim, gpu: gpu}
	if s.command == "" {
		a.fake = shimtest.Start(s.t, s.sock, "DYNAGPU_CLAIM="+claim)
		a.fake.Do("ctx " + strconv.Itoa(gpu))
	} else {
		a.cmd = exec.Command("sh", "-c", s.command)
		a.cmd.Env = append(os.Environ(), "CUDA_VISIBLE_DEVICES="+strconv.Itoa(gpu),
			"LD_PRELOAD="+os.Getenv("DYNAGPU_SOAK_SHIM"), "DYNAGPU_AGENT_SOCK="+s.sock, "DYNAGPU_CLAIM="+claim)
		a.cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
		if err := a.cmd.Start(); err != nil {
			s.t.Fatal(err)
		}
	}
	s.apps = append(s.apps, a)
}

// quit ends an app, cleanly or with SIGKILL.
func (s *soak) quit(i int, kill bool) {
	a := s.apps[i]
	s.apps = append(s.apps[:i], s.apps[i+1:]...)
	switch {
	case a.cmd != nil:
		s.counts["app ended"]++
		sig := syscall.SIGTERM
		if kill {
			sig = syscall.SIGKILL
		}
		_ = syscall.Kill(-a.cmd.Process.Pid, sig)
		_ = a.cmd.Wait()
	case kill:
		s.counts["app killed"]++
		_ = syscall.Kill(a.fake.Pid(), syscall.SIGKILL)
	default:
		s.counts["app ended"]++
		a.fake.Quit()
	}
}

func (s *soak) startAgent() {
	s.agent = exec.Command(s.agentBin, "-config", filepath.Join(s.dir, "agent.json"))
	s.agent.Stdout, s.agent.Stderr = s.agentLog, s.agentLog
	if err := s.agent.Start(); err != nil {
		s.t.Fatal(err)
	}
	s.eventually("the agent serves its status", 10*time.Second, func() string {
		resp, err := http.Get("http://" + s.addr + "/healthz")
		if err != nil {
			return err.Error()
		}
		_ = resp.Body.Close()
		return ""
	})
}

func (s *soak) stopAgent(sig syscall.Signal) {
	if s.agent == nil {
		return
	}
	_ = s.agent.Process.Signal(sig)
	done := make(chan struct{})
	go func() { _ = s.agent.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		s.t.Errorf("the agent did not exit within 10 s of signal %v", sig)
		_ = s.agent.Process.Kill()
		<-done
	}
	s.agent = nil
}

// failedOpen checks that, with the agent gone, every app is back to
// itself: running, with its own turn length. Only the fake driver shows it.
func (s *soak) failedOpen() {
	for _, a := range s.apps {
		if a.fake == nil {
			continue
		}
		s.eventually(fmt.Sprintf("app %d is back to itself with the agent gone", a.pid()), 2*time.Second, func() string {
			d := a.fake.Driver()
			if n, _ := d.PausedChannels(0); n != 0 {
				return fmt.Sprintf("%d of its channels are paused", n)
			}
			if ts := d.TS[shimtest.ComputeGroup(0)]; ts != shimtest.AppTS {
				return fmt.Sprintf("its turn is %d µs, not its own %d", ts, shimtest.AppTS)
			}
			return ""
		})
	}
}

// check is what must hold after every step, once things have settled.
func (s *soak) check(when string) {
	s.t.Helper()
	s.eventually(when+": the agent and the GPUs agree", 10*time.Second, func() string {
		r := s.status()
		if !r.Enforcing {
			return "the agent is not enforcing: " + r.Reason
		}
		seen := map[int]status.Queue{}
		listed, running := map[string]int{}, map[string]int{}
		for _, g := range r.GPUs {
			for _, q := range g.Queues {
				seen[q.PID] = q
				listed[q.Claim]++
				switch {
				case q.Managed != (q.Claim != "none"):
					return fmt.Sprintf("app %d (%s): managed is %v", q.PID, q.Claim, q.Managed)
				case q.Managed && !q.Enforced():
					return fmt.Sprintf("app %d (%s): wants turn %d µs, has %d: %s", q.PID, q.Claim, q.WantMicros, q.AppliedMicros, q.Error)
				}
			}
		}
		for _, a := range s.apps {
			running[a.claim]++
		}
		for _, claim := range []string{"a", "b", "train", "none"} {
			if listed[claim] != running[claim] {
				return fmt.Sprintf("the agent lists %d app(s) of %q, %d are running", listed[claim], claim, running[claim])
			}
		}
		for _, a := range s.apps {
			// A real workload started through a shell is not the process
			// the agent sees, so only the counts above are checked for it.
			q, ok := seen[a.pid()]
			if a.fake != nil && !ok {
				return fmt.Sprintf("app %d (%s) is not listed", a.pid(), a.claim)
			}
			if a.fake == nil {
				continue
			}
			d := a.fake.Driver()
			want := uint64(q.WantMicros)
			if !q.Managed {
				want = shimtest.AppTS
			}
			if got := d.TS[shimtest.ComputeGroup(0)]; got != want {
				return fmt.Sprintf("app %d (%s): the driver holds turn %d µs, the agent says %d", a.pid(), a.claim, got, want)
			}
			if d.Errors != 0 {
				return fmt.Sprintf("app %d (%s): the driver refused %d call(s)", a.pid(), a.claim, d.Errors)
			}
			if n, copyToo := d.PausedChannels(0); copyToo || (n != 0 && n != 8) || (n == 8 && !q.Managed) {
				return fmt.Sprintf("app %d (%s): %d of 8 compute channels paused, copy engine paused: %v", a.pid(), a.claim, n, copyToo)
			}
		}
		return ""
	})
}

// eventually waits until what returns "", and fails with its last answer.
func (s *soak) eventually(what string, limit time.Duration, problem func() string) {
	s.t.Helper()
	var last string
	for deadline := time.Now().Add(limit); ; time.Sleep(10 * time.Millisecond) {
		if last = problem(); last == "" {
			return
		}
		if time.Now().After(deadline) {
			s.t.Fatalf("%s: not within %v: %s", what, limit, last)
		}
	}
}

func (s *soak) get(path string) string {
	resp, err := http.Get("http://" + s.addr + path)
	if err != nil {
		return ""
	}
	defer func() { _ = resp.Body.Close() }()
	b, _ := io.ReadAll(resp.Body)
	return string(b)
}

func (s *soak) status() status.Report {
	var r status.Report
	_ = json.Unmarshal([]byte(s.get("/status")), &r)
	return r
}

// sample reads how big the agent is.
func (s *soak) sample() map[string]float64 {
	out := map[string]float64{}
	for _, line := range strings.Split(s.get("/metrics"), "\n") {
		for _, name := range []string{"go_goroutines", "process_open_fds", "process_resident_memory_bytes"} {
			if strings.HasPrefix(line, name+" ") {
				out[name], _ = strconv.ParseFloat(strings.TrimPrefix(line, name+" "), 64)
			}
		}
	}
	return out
}

// slowCalls says how many control calls took longer than 50 ms, since the
// agent last started.
func (s *soak) slowCalls() string {
	var total, fast float64
	for _, line := range strings.Split(s.get("/metrics"), "\n") {
		if !strings.HasPrefix(line, "dynagpu_control_call_duration_seconds_bucket") {
			continue
		}
		v, _ := strconv.ParseFloat(line[strings.LastIndexByte(line, ' ')+1:], 64)
		switch {
		case strings.Contains(line, `le="+Inf"`):
			total += v
		case strings.Contains(line, `le="0.05"`):
			fast += v
		}
	}
	return fmt.Sprintf("%.0f of %.0f took over 50 ms (since the agent last started)", total-fast, total)
}
