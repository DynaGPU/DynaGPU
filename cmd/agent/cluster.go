package main

import (
	"context"
	"fmt"
	"log/slog"
	"os"

	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/tools/clientcmd"

	"github.com/DynaGPU/DynaGPU/internal/config"
	"github.com/DynaGPU/DynaGPU/internal/kube"
	"github.com/DynaGPU/DynaGPU/internal/nriplugin"
	"github.com/DynaGPU/DynaGPU/internal/procfs"
	"github.com/DynaGPU/DynaGPU/internal/status"
	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// cluster gives shares from the pods' resource claims.
//
// An app is matched to its container by the kernel's record of the
// process's cgroup, not by the tags the app sends: those are the app's own
// word, and the cgroup is not.
type cluster struct {
	state    *kube.State
	plugin   *nriplugin.Plugin // nil when the agent does not inject the shim
	procRoot string
	node     string
	cfg      *config.Config
	log      *slog.Logger
}

func newCluster(cfg *config.Config, o *options) (*cluster, error) {
	node := cfg.NodeName
	if node == "" {
		node = os.Getenv("NODE_NAME")
	}
	client := o.kube
	if client == nil {
		rc, err := clientcmd.BuildConfigFromFlags("", o.kubeconfig) // in-cluster when empty
		if err != nil {
			return nil, fmt.Errorf("kubernetes client: %w", err)
		}
		if client, err = kubernetes.NewForConfig(rc); err != nil {
			return nil, fmt.Errorf("kubernetes client: %w", err)
		}
	}
	state, err := kube.New(client, kube.Options{NodeName: node, CapacityName: cfg.CapacityName, Logger: o.log})
	if err != nil {
		return nil, fmt.Errorf(`shareSource "kubernetes": %w (set "nodeName" or NODE_NAME)`, err)
	}
	c := &cluster{state: state, procRoot: o.procRoot, node: node, cfg: cfg, log: o.log}
	if c.procRoot == "" {
		c.procRoot = procfs.DefaultRoot
	}
	if *cfg.InjectShim {
		c.plugin, err = nriplugin.New(state, nriplugin.Options{
			NRISocket: cfg.NRISocket, ShimHostDir: cfg.ShimHostDir, AgentSocket: cfg.Socket, Logger: o.log,
		})
		if err != nil {
			return nil, err
		}
	}
	return c, nil
}

// run watches the cluster and the container runtime until ctx is done.
// replan is called whenever the answers of share may have changed.
//
// With inject false no container is touched: the cluster is only watched,
// which is all a node that enforces nothing may do.
func (c *cluster) run(ctx context.Context, replan func(), errs chan<- error, inject bool) {
	c.state.OnChange(replan)
	if c.plugin != nil && inject {
		if err := nriplugin.InstallShim(c.cfg.ShimSource, c.cfg.ShimHostDir); err != nil {
			// Without the library there is nothing to add to containers.
			// Apps that have the shim by other means still work.
			c.log.Error("shim library not installed on the node: new GPU containers do NOT get the shim", "err", err)
		} else {
			c.plugin.OnSync(replan)
			go func() { _ = c.plugin.Run(ctx) }()
		}
	}
	if err := c.state.Run(ctx); err != nil && ctx.Err() == nil {
		errs <- fmt.Errorf("watching pods: %w", err)
	}
}

// share is the engine's ShareFunc.
func (c *cluster) share(q core.QueueID, p core.ProcessInfo) (int, bool) {
	g, id, ok := c.grant(p.PID)
	if !ok || !g.Managed {
		c.log.Debug("app has no GPU share, leaving it alone", "queue", q, "pid", p.PID,
			"container_id", id, "reason", g.Reason)
		return 0, false
	}
	return g.Share, true
}

// group is the engine's GroupFunc: the processes of one container are one
// app, whichever GPUs they are on.
func (c *cluster) priority(_ core.QueueID, p core.ProcessInfo) int {
	g, _, ok := c.grant(p.PID)
	if !ok || !g.Managed {
		return 0
	}
	return g.Priority
}

func (c *cluster) limit(_ core.QueueID, p core.ProcessInfo) int {
	g, _, ok := c.grant(p.PID)
	if !ok || !g.Managed {
		return 0
	}
	return g.Limit
}

func (c *cluster) group(_ core.QueueID, p core.ProcessInfo) string {
	g, _, ok := c.grant(p.PID)
	if !ok || !g.Managed {
		return ""
	}
	if g.Group != "" {
		// Pods of one job: one app, whichever pod a process is in.
		return "group/" + g.Namespace + "/" + g.Group
	}
	return g.PodUID + "/" + g.Container
}

// identity says whose process a queue is, for people and metrics. Like
// share, it goes by the process's cgroup, not by what the app says.
func (c *cluster) identity(_ core.QueueID, p core.ProcessInfo) status.Identity {
	g, _, _ := c.grant(p.PID)
	return status.Identity{Namespace: g.Namespace, Pod: g.Pod, Container: g.Container,
		Claim: g.Claim, Reason: g.Reason}
}

// grant finds what the container of process pid was given.
func (c *cluster) grant(pid int) (g kube.Grant, containerID string, ok bool) {
	ids, err := procfs.ContainerIDs(c.procRoot, pid)
	if err != nil {
		return kube.Grant{Reason: err.Error()}, "", false
	}
	// Outermost first, and the first known one wins: see procfs.ContainerIDs.
	for _, id := range ids {
		if c.plugin != nil {
			if o, known := c.plugin.Owner(id); known {
				// The runtime's word on whose container this is.
				g, ok := c.state.ByPodContainer(o.PodUID, o.Container)
				if !ok {
					g.Reason = "its pod is not known yet"
				}
				return g, id, ok
			}
		}
		if g, known := c.state.ByContainerID(id); known {
			return g, id, true
		}
	}
	return kube.Grant{Reason: "its container is not known yet"}, ids[0], false
}
