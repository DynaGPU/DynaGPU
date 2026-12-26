// Package nriplugin adds the DynaGPU shim to GPU containers as they are
// created, through the container runtime's NRI plug-in point.
//
// It also remembers which container belongs to which pod. The runtime tells
// the plugin that directly, earlier and more reliably than the pod's status
// in the API server shows it.
package nriplugin

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/containerd/nri/pkg/api"
	"github.com/containerd/nri/pkg/stub"

	"github.com/DynaGPU/DynaGPU/internal/kube"
)

// Where things appear inside a container.
const (
	// ContainerShimDir holds the shim library.
	ContainerShimDir = "/opt/dynagpu/lib"
	// ContainerSocketDir holds the agent's socket.
	ContainerSocketDir = "/run/dynagpu"
	// ShimFile is the shim library's file name.
	ShimFile = "libdynagpu.so"
)

// ContainerShimPath is what LD_PRELOAD is set to.
const ContainerShimPath = ContainerShimDir + "/" + ShimFile

// Grants is the part of kube.State the plugin needs.
type Grants interface {
	ByPodContainer(podUID, container string) (kube.Grant, bool)
}

// Options configures a Plugin.
type Options struct {
	// NRISocket is the runtime's NRI socket. Default /var/run/nri/nri.sock.
	NRISocket string
	// ShimHostDir is the directory on the node that holds the shim library.
	ShimHostDir string
	// AgentSocket is the agent's socket on the node. Its directory is what
	// gets mounted, so that a restarted agent's new socket is seen.
	AgentSocket string
	// PodWait is how long a container's creation may be held up while its
	// pod is not known yet. The runtime drops a plugin that takes over two
	// seconds, so keep it well below that. Default 1 s.
	PodWait time.Duration
	// OnSync is called, from another goroutine, when the runtime has told
	// the plugin about the containers that already exist.
	OnSync func()
	Logger *slog.Logger
}

// Plugin is the NRI plugin.
type Plugin struct {
	grants Grants
	opts   Options
	log    *slog.Logger

	mu         sync.RWMutex
	containers map[string]Owner // container ID -> owner
}

// Owner says which pod and container a container ID belongs to.
type Owner struct {
	PodUID    string
	Container string
}

// New returns a Plugin. It does nothing until Run.
func New(grants Grants, opts Options) (*Plugin, error) {
	if opts.ShimHostDir == "" || opts.AgentSocket == "" {
		return nil, fmt.Errorf("the shim directory and the agent socket must be set")
	}
	if opts.NRISocket == "" {
		opts.NRISocket = api.DefaultSocketPath
	}
	if opts.PodWait == 0 {
		opts.PodWait = time.Second
	}
	if opts.Logger == nil {
		opts.Logger = slog.Default()
	}
	return &Plugin{grants: grants, opts: opts, log: opts.Logger, containers: map[string]Owner{}}, nil
}

// OnSync sets the function called, from another goroutine, when the runtime
// has told the plugin about the containers that already exist. Set it
// before Run.
func (p *Plugin) OnSync(f func()) { p.opts.OnSync = f }

// Owner returns the pod and container a container ID belongs to, as the
// runtime reported it.
func (p *Plugin) Owner(containerID string) (Owner, bool) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	o, ok := p.containers[containerID]
	return o, ok
}

// Run connects to the runtime and serves until ctx is done. A lost
// connection, as when the runtime restarts, is made again.
func (p *Plugin) Run(ctx context.Context) error {
	const minDelay, maxDelay = time.Second, 30 * time.Second
	delay := minDelay
	for {
		started := time.Now()
		err := p.serve(ctx)
		if ctx.Err() != nil {
			return nil
		}
		if _, statErr := os.Stat(p.opts.NRISocket); statErr != nil {
			p.log.Error("cannot reach the container runtime's NRI socket: new GPU containers do NOT get the shim. Is NRI turned on in the runtime?",
				"socket", p.opts.NRISocket, "err", statErr, "retry_in", delay)
		} else {
			p.log.Warn("NRI connection ended, connecting again", "err", err, "retry_in", delay)
		}
		if time.Since(started) > maxDelay {
			delay = minDelay // it worked for a while
		}
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(delay):
		}
		if delay *= 2; delay > maxDelay {
			delay = maxDelay
		}
	}
}

func (p *Plugin) serve(ctx context.Context) error {
	st, err := stub.New(p,
		stub.WithPluginName("dynagpu"),
		// Late among plugins, so that LD_PRELOAD set by an earlier one is
		// seen and kept.
		stub.WithPluginIdx("90"),
		stub.WithSocketPath(p.opts.NRISocket),
		stub.WithLogger(nriLog{p.log}))
	if err != nil {
		return err
	}
	return st.Run(ctx)
}

// nriLog sends the NRI library's own messages to the agent's log. Its
// progress messages are of no use to an operator, so they are debug ones.
type nriLog struct{ log *slog.Logger }

func (l nriLog) Debugf(_ context.Context, format string, args ...any) {
	l.log.Debug("nri: " + fmt.Sprintf(format, args...))
}

func (l nriLog) Infof(_ context.Context, format string, args ...any) {
	l.log.Debug("nri: " + fmt.Sprintf(format, args...))
}

func (l nriLog) Warnf(_ context.Context, format string, args ...any) {
	l.log.Warn("nri: " + fmt.Sprintf(format, args...))
}

func (l nriLog) Errorf(_ context.Context, format string, args ...any) {
	l.log.Error("nri: " + fmt.Sprintf(format, args...))
}

// Synchronize is called by the runtime when the plugin connects, with every
// pod and container that exists. Containers that already run cannot be
// given the shim; they are only recorded.
func (p *Plugin) Synchronize(_ context.Context, pods []*api.PodSandbox, containers []*api.Container) ([]*api.ContainerUpdate, error) {
	uid := map[string]string{}
	for _, pod := range pods {
		uid[pod.GetId()] = pod.GetUid()
	}
	known := map[string]Owner{}
	for _, c := range containers {
		if u := uid[c.GetPodSandboxId()]; u != "" {
			known[c.GetId()] = Owner{PodUID: u, Container: c.GetName()}
		}
	}
	p.mu.Lock()
	p.containers = known
	p.mu.Unlock()
	p.log.Info("connected to the container runtime", "pods", len(pods), "containers", len(known))
	if p.opts.OnSync != nil {
		go p.opts.OnSync()
	}
	return nil, nil
}

// CreateContainer is called by the runtime before a container is created.
// What it returns changes the container.
func (p *Plugin) CreateContainer(ctx context.Context, pod *api.PodSandbox, ctr *api.Container) (*api.ContainerAdjustment, []*api.ContainerUpdate, error) {
	p.mu.Lock()
	p.containers[ctr.GetId()] = Owner{PodUID: pod.GetUid(), Container: ctr.GetName()}
	p.mu.Unlock()

	log := p.log.With("pod", pod.GetNamespace()+"/"+pod.GetName(), "container", ctr.GetName())
	g, ok := p.waitForGrant(ctx, pod.GetUid(), ctr.GetName())
	switch {
	case !ok:
		// Never fail the container for this: an app without the shim runs
		// normally, only without a share.
		log.Warn("pod not known yet, container left unchanged: if it has a GPU share, the share is NOT enforced until the container restarts",
			"waited", p.opts.PodWait)
		return nil, nil, nil
	case !g.Managed:
		log.Debug("container left unchanged", "reason", g.Reason)
		return nil, nil, nil
	}
	if v, set := env(ctr, "DYNAGPU_DISABLE"); set && v != "" && v != "0" {
		log.Warn("container sets DYNAGPU_DISABLE: its GPU share is NOT enforced")
	}
	log.Info("adding the shim", "share", g.Share, "claim", g.Claim)
	return p.adjust(ctr, g), nil, nil
}

// RemoveContainer is called by the runtime when a container is removed.
func (p *Plugin) RemoveContainer(_ context.Context, _ *api.PodSandbox, ctr *api.Container) error {
	p.mu.Lock()
	delete(p.containers, ctr.GetId())
	p.mu.Unlock()
	return nil
}

// waitForGrant gives the pod watcher a moment to catch up: the kubelet can
// create a pod's containers before the watcher has heard of the pod.
func (p *Plugin) waitForGrant(ctx context.Context, podUID, container string) (kube.Grant, bool) {
	deadline := time.Now().Add(p.opts.PodWait)
	for {
		if g, ok := p.grants.ByPodContainer(podUID, container); ok {
			return g, true
		}
		if !time.Now().Before(deadline) {
			return kube.Grant{}, false
		}
		select {
		case <-ctx.Done():
			return kube.Grant{}, false
		case <-time.After(10 * time.Millisecond):
		}
	}
}

// adjust returns the changes that make a container's processes load the
// shim and find the agent.
func (p *Plugin) adjust(ctr *api.Container, g kube.Grant) *api.ContainerAdjustment {
	adj := &api.ContainerAdjustment{}

	// Read-only: a container must not be able to replace the library other
	// containers load, or put its own socket where they look for the agent.
	// Connecting to a socket does not need a writable mount. The library's
	// mount must allow mapping it as code, so it is not "noexec".
	adj.AddMount(&api.Mount{
		Destination: ContainerShimDir, Source: p.opts.ShimHostDir,
		Type: "bind", Options: []string{"bind", "ro", "nosuid", "nodev"},
	})
	adj.AddMount(&api.Mount{
		Destination: ContainerSocketDir, Source: filepath.Dir(p.opts.AgentSocket),
		Type: "bind", Options: []string{"bind", "ro", "nosuid", "nodev", "noexec"},
	})

	// Keep what the image or the pod already preloads.
	preload := ContainerShimPath
	if old, _ := env(ctr, "LD_PRELOAD"); old != "" {
		if !contains(old, ContainerShimPath) {
			preload = old + ":" + ContainerShimPath
		} else {
			preload = old
		}
	}
	adj.AddEnv("LD_PRELOAD", preload)
	adj.AddEnv("DYNAGPU_AGENT_SOCK", ContainerSocketDir+"/"+filepath.Base(p.opts.AgentSocket))
	// Labels for logs. The agent does not trust them: it finds the pod from
	// the process's cgroup.
	adj.AddEnv("DYNAGPU_POD_UID", g.PodUID)
	adj.AddEnv("DYNAGPU_CONTAINER", g.Container)
	adj.AddEnv("DYNAGPU_CLAIM", g.Claim)
	return adj
}

// env returns a variable of the container as the runtime will set it.
func env(ctr *api.Container, key string) (string, bool) {
	for _, kv := range ctr.GetEnv() {
		if k, v, _ := strings.Cut(kv, "="); k == key {
			return v, true
		}
	}
	return "", false
}

// contains says whether an LD_PRELOAD value, a list separated by colons or
// spaces, names path.
func contains(preload, path string) bool {
	for _, f := range strings.FieldsFunc(preload, func(r rune) bool { return r == ':' || r == ' ' }) {
		if f == path {
			return true
		}
	}
	return false
}
