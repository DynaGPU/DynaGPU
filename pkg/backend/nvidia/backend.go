// Package nvidia is the NVIDIA backend.
//
// The NVIDIA driver only lets a process control its own GPU queues
// (spike/results/week1.md, E2). So this backend does not talk to the driver.
// It serves the socket that the shim inside each app connects to, and asks
// the shims to set turn lengths and to pause. The protocol is in
// docs/design/shim-protocol.md.
package nvidia

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/DynaGPU/DynaGPU/pkg/core"
	"github.com/DynaGPU/DynaGPU/pkg/shimproto"
)

// DefaultSocketPath is where shims look for the agent.
const DefaultSocketPath = "/run/dynagpu/agent.sock"

// The turn lengths the shim accepts.
const (
	minTimeslice = 100 * time.Microsecond
	maxTimeslice = time.Second
)

// Config configures the backend. The zero value of each field means its
// default.
type Config struct {
	// SocketPath is the Unix socket shims connect to.
	SocketPath string
	// Lease is how long a shim keeps its settings without hearing from the
	// backend. Keep it well above the 200 ms that a driver call can
	// occasionally take (spike/results/week2.md). Default 1 s.
	Lease time.Duration
	// Heartbeat is how often each shim's lease is renewed. Default Lease/4.
	Heartbeat time.Duration
	// CommandTimeout is how long a shim may take to answer. A shim that
	// does not answer is disconnected, which makes it undo everything.
	// Default 2 s.
	CommandTimeout time.Duration
	// DriverVersionPath is the file holding the loaded driver's version.
	DriverVersionPath string
	// AllowUntestedDriver enforces on driver branches outside the checked
	// range. Every turn length is still read back after it is set.
	AllowUntestedDriver bool
	// Logger defaults to slog.Default().
	Logger *slog.Logger
}

func (c Config) withDefaults() Config {
	if c.SocketPath == "" {
		c.SocketPath = DefaultSocketPath
	}
	if c.Lease == 0 {
		c.Lease = time.Second
	}
	if c.Heartbeat == 0 {
		c.Heartbeat = c.Lease / 4
	}
	if c.CommandTimeout == 0 {
		c.CommandTimeout = 2 * time.Second
	}
	if c.DriverVersionPath == "" {
		c.DriverVersionPath = DefaultDriverVersionPath
	}
	if c.Logger == nil {
		c.Logger = slog.Default()
	}
	return c
}

// CommandError is a command a shim refused.
type CommandError struct {
	Verb   string
	Code   string // the shim's error code, such as "driver"
	Status string // the driver's status code, if there was one
}

func (e *CommandError) Error() string {
	if e.Status != "" {
		return fmt.Sprintf("shim refused %s: %s (driver status %s)", e.Verb, e.Code, e.Status)
	}
	return fmt.Sprintf("shim refused %s: %s", e.Verb, e.Code)
}

// Backend implements core.Backend for NVIDIA GPUs.
type Backend struct {
	cfg Config
	log *slog.Logger

	probed atomic.Pointer[string] // the driver answer last logged by Probe

	mu     sync.Mutex
	conns  map[core.ProcessID]*conn
	nextID core.ProcessID
}

var _ core.Backend = (*Backend)(nil)

// New returns a backend. It does nothing until Run.
func New(cfg Config) (*Backend, error) {
	cfg = cfg.withDefaults()
	// The shim only takes leases in this range; outside it, it would quietly
	// use its own 1 s default and the heartbeats would not match.
	if cfg.Lease < 100*time.Millisecond || cfg.Lease > time.Minute {
		return nil, fmt.Errorf("lease %v: must be between 100 ms and 1 min", cfg.Lease)
	}
	if cfg.Heartbeat <= 0 || cfg.Heartbeat > cfg.Lease/2 {
		return nil, fmt.Errorf("heartbeat %v: must be at most half the lease %v", cfg.Heartbeat, cfg.Lease)
	}
	return &Backend{cfg: cfg, log: cfg.Logger.With("backend", "nvidia"), conns: map[core.ProcessID]*conn{}}, nil
}

// Name implements core.Backend.
func (b *Backend) Name() string { return "nvidia" }

// Probe implements core.Backend. It refuses driver versions outside the
// checked range unless AllowUntestedDriver is set.
func (b *Backend) Probe(context.Context) (core.Capabilities, error) {
	version, err := readDriverVersion(b.cfg.DriverVersionPath)
	if err != nil {
		return core.Capabilities{}, err
	}
	support, err := CheckDriver(version)
	if err != nil {
		return core.Capabilities{}, fmt.Errorf("%w: %w", err, core.ErrUnsupported)
	}
	// Probe is called more than once at start; say it once per answer.
	seen := version + "/" + support.String()
	if old := b.probed.Swap(&seen); old == nil || *old != seen {
		b.log.Info("NVIDIA driver", "version", version, "support", support.String())
	}
	if support == DriverUnsupported && !b.cfg.AllowUntestedDriver {
		return core.Capabilities{}, fmt.Errorf("NVIDIA driver %s is outside the checked range %d to %d: %w",
			version, oldestBranch, newestBranch, core.ErrUnsupported)
	}
	return core.Capabilities{
		WeightedTimeslice: true,
		PauseResume:       true,
		MidKernelPreempt:  true,
		// How to measure each app's GPU time is still open (docs/plan.md,
		// Stage 6). NVML's per-process figure is not reliable here.
		PerQueueUsage: false,
		MinTimeslice:  minTimeslice,
		MaxTimeslice:  maxTimeslice,
	}, nil
}

// Run implements core.Backend.
func (b *Backend) Run(ctx context.Context, sink func(core.Event)) error {
	l, err := b.listen()
	if err != nil {
		return err
	}
	b.log.Info("serving shims", "socket", b.cfg.SocketPath, "lease", b.cfg.Lease)

	var wg sync.WaitGroup
	stop := context.AfterFunc(ctx, func() { _ = l.Close() })
	defer stop()

	var acceptErr error
	for {
		c, err := l.AcceptUnix()
		if err != nil {
			if ctx.Err() == nil {
				acceptErr = fmt.Errorf("accept: %w", err)
			}
			break
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			b.serve(ctx, c, sink)
		}()
	}

	// Closing a shim's connection makes it resume its app and restore the
	// app's own turn length at once.
	_ = l.Close()
	b.mu.Lock()
	for _, k := range b.conns {
		k.close()
	}
	b.mu.Unlock()
	wg.Wait()
	return acceptErr
}

func (b *Backend) listen() (*net.UnixListener, error) {
	path := b.cfg.SocketPath
	if fi, err := os.Lstat(path); err == nil {
		if fi.Mode()&os.ModeSocket == 0 {
			return nil, fmt.Errorf("%s exists and is not a socket", path)
		}
		// A socket left by an agent that died is safe to replace; one that
		// still answers belongs to a running agent.
		if c, err := net.DialTimeout("unixpacket", path, time.Second); err == nil {
			_ = c.Close()
			return nil, fmt.Errorf("another agent is already serving %s", path)
		}
		if err := os.Remove(path); err != nil {
			return nil, err
		}
	}
	l, err := net.ListenUnix("unixpacket", &net.UnixAddr{Name: path, Net: "unixpacket"})
	if err != nil {
		return nil, err
	}
	// Apps run as any user, and each must be able to connect.
	if err := os.Chmod(path, 0o666); err != nil {
		_ = l.Close()
		return nil, err
	}
	return l, nil
}

// conn is one registered shim: one app process.
type conn struct {
	id   core.ProcessID
	c    *net.UnixConn
	info core.ProcessInfo
	log  *slog.Logger

	callMu  sync.Mutex // one command at a time
	nextCmd uint64
	replies chan shimproto.Message

	mu   sync.Mutex
	gpus map[string]int // compute queues per GPU, as the shim last reported

	done      chan struct{}
	closeOnce sync.Once
}

func (k *conn) close() {
	k.closeOnce.Do(func() {
		close(k.done)
		_ = k.c.Close()
	})
}

// serve handles one shim from hello until it disconnects.
func (b *Backend) serve(ctx context.Context, c *net.UnixConn, sink func(core.Event)) {
	defer func() { _ = c.Close() }()
	// When the backend stops, drop the shim, wherever this function is.
	stop := context.AfterFunc(ctx, func() { _ = c.Close() })
	defer stop()

	// The shim says hello straight after connecting, and gives up on us
	// after a second.
	_ = c.SetReadDeadline(time.Now().Add(time.Second))
	buf := make([]byte, 1024)
	n, err := c.Read(buf)
	if err != nil {
		b.log.Warn("shim connected but did not say hello", "err", err)
		return
	}
	_ = c.SetReadDeadline(time.Time{})
	hello, err := shimproto.Parse(buf[:n])
	if err != nil || hello.Verb != shimproto.VerbHello {
		b.log.Warn("shim sent something that is not a hello")
		return
	}
	if v, err := hello.Uint("v"); err != nil || v != shimproto.Version {
		got, _ := hello.Get("v")
		b.log.Warn("shim speaks another protocol version", "version", got)
		send(c, shimproto.New(shimproto.VerbBye, "reason", "version"))
		return
	}

	k := &conn{c: c, replies: make(chan shimproto.Message, 4), gpus: map[string]int{}, done: make(chan struct{})}
	// The PID in the hello is the app's own view; inside a container that is
	// not the node's. The kernel knows the real one.
	k.info.PID = peerPID(c)
	k.info.Pod, _ = hello.Get("pod")
	k.info.Container, _ = hello.Get("container")
	k.info.Claim, _ = hello.Get("claim")

	b.mu.Lock()
	b.nextID++
	k.id = b.nextID
	b.conns[k.id] = k
	b.mu.Unlock()
	shimVersion, _ := hello.Get("shim")
	k.log = b.log.With("process", uint64(k.id), "pid", k.info.PID)
	k.log.Info("shim registered", "shim", shimVersion, "pod", k.info.Pod, "container", k.info.Container)

	defer func() {
		k.close()
		b.mu.Lock()
		delete(b.conns, k.id)
		b.mu.Unlock()
		k.mu.Lock()
		gone := k.gpus
		k.gpus = map[string]int{}
		k.mu.Unlock()
		for gpu, n := range gone {
			if n > 0 {
				sink(core.QueueRemoved{Queue: core.QueueID{Process: k.id, GPU: gpu}})
			}
		}
		k.log.Info("shim gone")
	}()

	if !send(c, shimproto.New(shimproto.VerbWelcome, "v", strconv.Itoa(shimproto.Version),
		"lease_ms", strconv.FormatInt(b.cfg.Lease.Milliseconds(), 10))) {
		return
	}

	go b.heartbeat(ctx, k)

	for {
		n, err := c.Read(buf)
		if err != nil {
			if !errors.Is(err, io.EOF) && !errors.Is(err, net.ErrClosed) {
				k.log.Warn("reading from shim", "err", err)
			}
			return
		}
		m, err := shimproto.Parse(buf[:n])
		if err != nil {
			k.log.Warn("shim sent a malformed message")
			continue
		}
		switch m.Verb {
		case shimproto.VerbOK, shimproto.VerbErr:
			select {
			case k.replies <- m:
			default: // nobody is waiting for it any more
			}
		case shimproto.VerbGroups:
			k.onGroups(m, sink)
		case shimproto.VerbUrgent:
			v, _ := m.Get("ms")
			ms, err := strconv.ParseUint(v, 10, 32)
			if err != nil {
				k.log.Warn("shim sent an urgent message without a time")
				continue
			}
			sink(core.Urgent{Process: k.id, For: time.Duration(ms) * time.Millisecond})
		case shimproto.VerbReleased:
			// The shim's lease ran out and it undid everything.
			k.log.Warn("shim released its settings: the lease ran out")
			k.mu.Lock()
			var reset []string
			for gpu, n := range k.gpus {
				if n > 0 {
					reset = append(reset, gpu)
				}
			}
			k.mu.Unlock()
			for _, gpu := range reset {
				sink(core.QueueReset{Queue: core.QueueID{Process: k.id, GPU: gpu}})
			}
		}
	}
}

// onGroups turns the shim's count of compute queues on a GPU into a queue
// appearing or going away. Other changes of the count need nothing: the
// shim applies the GPU's settings to new queues by itself.
func (k *conn) onGroups(m shimproto.Message, sink func(core.Event)) {
	gpu, ok := m.Get("gpu")
	n, err := m.Uint("n")
	if !ok || err != nil {
		k.log.Warn("shim sent a bad groups message", "message", m.String())
		return
	}
	k.mu.Lock()
	before := k.gpus[gpu]
	k.gpus[gpu] = int(n)
	k.mu.Unlock()
	q := core.QueueID{Process: k.id, GPU: gpu}
	switch {
	case before == 0 && n > 0:
		sink(core.QueueAdded{Queue: q, Process: k.info})
	case before > 0 && n == 0:
		sink(core.QueueRemoved{Queue: q})
	}
}

// heartbeat renews the shim's lease until the connection ends. A shim that
// does not answer is disconnected.
func (b *Backend) heartbeat(ctx context.Context, k *conn) {
	t := time.NewTicker(b.cfg.Heartbeat)
	defer t.Stop()
	for {
		select {
		case <-k.done:
			return
		case <-ctx.Done():
			return
		case <-t.C:
			if _, err := b.call(ctx, k, shimproto.VerbHeartbeat); err != nil {
				return
			}
		}
	}
}

func send(c *net.UnixConn, m shimproto.Message) bool {
	b, err := m.Encode()
	if err != nil {
		return false
	}
	_ = c.SetWriteDeadline(time.Now().Add(time.Second))
	_, err = c.Write(b)
	return err == nil
}

// call sends one command and waits for its reply.
func (b *Backend) call(ctx context.Context, k *conn, verb string, kv ...string) (shimproto.Message, error) {
	k.callMu.Lock()
	defer k.callMu.Unlock()

	k.nextCmd++
	id := strconv.FormatUint(k.nextCmd, 10)
	if !send(k.c, shimproto.New(verb, append([]string{"id", id}, kv...)...)) {
		k.close()
		return shimproto.Message{}, fmt.Errorf("%s: shim is gone: %w", verb, core.ErrUnknownQueue)
	}
	timeout := time.NewTimer(b.cfg.CommandTimeout)
	defer timeout.Stop()
	for {
		select {
		case m := <-k.replies:
			if got, _ := m.Get("id"); got != id {
				continue // a late reply to an earlier command
			}
			if m.Verb == shimproto.VerbOK {
				return m, nil
			}
			code, _ := m.Get("code")
			status, _ := m.Get("status")
			cmdErr := &CommandError{Verb: verb, Code: code, Status: status}
			if code == "readback" {
				return m, fmt.Errorf("%w: %w", cmdErr, core.ErrNotEnforced)
			}
			return m, cmdErr
		case <-k.done:
			return shimproto.Message{}, fmt.Errorf("%s: shim is gone: %w", verb, core.ErrUnknownQueue)
		case <-timeout.C:
			// What the shim did is not known. Dropping it makes it undo
			// everything, which is known.
			k.log.Warn("shim did not answer, disconnecting it", "command", verb, "timeout", b.cfg.CommandTimeout)
			k.close()
			return shimproto.Message{}, fmt.Errorf("%s: shim did not answer in %v", verb, b.cfg.CommandTimeout)
		case <-ctx.Done():
			// The reply may still come; the next call skips it by its id.
			return shimproto.Message{}, ctx.Err()
		}
	}
}

// command sends a command about one queue.
func (b *Backend) command(ctx context.Context, q core.QueueID, verb string, kv ...string) error {
	b.mu.Lock()
	k := b.conns[q.Process]
	b.mu.Unlock()
	if k == nil {
		return fmt.Errorf("%s: %w", q, core.ErrUnknownQueue)
	}
	k.mu.Lock()
	n := k.gpus[q.GPU]
	k.mu.Unlock()
	if n == 0 {
		return fmt.Errorf("%s: %w", q, core.ErrUnknownQueue)
	}
	_, err := b.call(ctx, k, verb, append([]string{"gpu", q.GPU}, kv...)...)
	if err != nil {
		return fmt.Errorf("%s: %w", q, err)
	}
	return nil
}

// SetTimeslice implements core.Backend.
func (b *Backend) SetTimeslice(ctx context.Context, q core.QueueID, d time.Duration) error {
	if d < minTimeslice || d > maxTimeslice {
		return fmt.Errorf("timeslice %v outside %v to %v: %w", d, minTimeslice, maxTimeslice, core.ErrUnsupported)
	}
	return b.command(ctx, q, shimproto.VerbTimeslice, "us", strconv.FormatInt(d.Microseconds(), 10))
}

// ClearTimeslice implements core.Backend.
func (b *Backend) ClearTimeslice(ctx context.Context, q core.QueueID) error {
	return b.command(ctx, q, shimproto.VerbTimeslice, "us", "0")
}

// Pause implements core.Backend.
func (b *Backend) Pause(ctx context.Context, q core.QueueID) error {
	return b.command(ctx, q, shimproto.VerbPause)
}

// Resume implements core.Backend.
func (b *Backend) Resume(ctx context.Context, q core.QueueID) error {
	return b.command(ctx, q, shimproto.VerbResume)
}

// Usage implements core.Backend. Not available yet: see Probe.
func (b *Backend) Usage(context.Context, core.QueueID) (time.Duration, error) {
	return 0, fmt.Errorf("per-queue GPU time: %w", core.ErrUnsupported)
}

// peerPID returns the PID, on the node, of the process at the other end of
// the socket, or 0 if the kernel does not say.
func peerPID(c *net.UnixConn) int {
	raw, err := c.SyscallConn()
	if err != nil {
		return 0
	}
	pid := 0
	_ = raw.Control(func(fd uintptr) {
		if cred, err := syscall.GetsockoptUcred(int(fd), syscall.SOL_SOCKET, syscall.SO_PEERCRED); err == nil {
			pid = int(cred.Pid)
		}
	})
	return pid
}
