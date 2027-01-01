// Command dynagpu-agent is the DynaGPU node agent: one per GPU server.
//
// It serves the socket that the shim inside each GPU app connects to, works
// out each app's turn length from its share, and has the shims apply it.
// See docs/agent.md.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"os"
	"os/signal"
	"syscall"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/DynaGPU/DynaGPU/internal/config"
	"github.com/DynaGPU/DynaGPU/internal/metrics"
	"github.com/DynaGPU/DynaGPU/internal/status"
	"github.com/DynaGPU/DynaGPU/pkg/backend/nvidia"
	"github.com/DynaGPU/DynaGPU/pkg/core"
	"github.com/DynaGPU/DynaGPU/pkg/version"
)

func main() {
	configPath := flag.String("config", "/etc/dynagpu/agent.json", "configuration file")
	kubeconfig := flag.String("kubeconfig", "", `kubeconfig file, for shareSource "kubernetes" outside a cluster`)
	check := flag.Bool("check", false, "check the configuration file and exit")
	showVersion := flag.Bool("version", false, "print the version and exit")
	flag.Parse()

	if *showVersion {
		fmt.Println(version.String("dynagpu-agent"))
		return
	}
	if *check {
		if _, err := config.Load(*configPath); err != nil {
			fmt.Fprintln(os.Stderr, "dynagpu-agent:", err)
			os.Exit(1)
		}
		fmt.Println("ok")
		return
	}

	log := slog.New(slog.NewTextHandler(os.Stderr, nil))
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	// SIGHUP reads the configuration again; SIGUSR1 logs the current plan.
	sigs := make(chan os.Signal, 4)
	signal.Notify(sigs, syscall.SIGHUP, syscall.SIGUSR1)
	reload, status := make(chan struct{}, 1), make(chan struct{}, 1)
	go func() {
		for s := range sigs {
			ch := reload
			if s == syscall.SIGUSR1 {
				ch = status
			}
			select {
			case ch <- struct{}{}:
			default:
			}
		}
	}()

	log.Info("starting", "version", version.Version, "config", *configPath)
	if err := run(ctx, options{configPath: *configPath, kubeconfig: *kubeconfig, reload: reload, status: status, log: log}); err != nil {
		log.Error("stopped", "err", err)
		os.Exit(1)
	}
	log.Info("stopped")
}

type options struct {
	configPath string
	kubeconfig string               // for running outside a cluster; empty = in-cluster
	kube       kubernetes.Interface // set by tests in place of a real cluster
	procRoot   string               // where the node's processes are; default /proc
	reload     <-chan struct{}      // read the configuration again
	status     <-chan struct{}      // log the current plan
	onListen   func(net.Addr)       // told where metrics and status are served
	claimEvery time.Duration        // how often claims are looked at; default 2s
	log        *slog.Logger
}

// run is the agent. It returns nil when ctx ends.
func run(ctx context.Context, o options) error {
	cfg, err := config.Load(o.configPath)
	if err != nil {
		return err
	}
	backend, err := nvidia.New(nvidia.Config{
		SocketPath:          cfg.Socket,
		Lease:               time.Duration(cfg.Lease),
		DriverVersionPath:   cfg.DriverVersionPath,
		AllowUntestedDriver: cfg.AllowUntestedDriver,
		Logger:              o.log,
	})
	if err != nil {
		return err
	}
	shares, groups, limits, prios := cfg.ShareFunc(), core.GroupFunc(fileGroup), cfg.LimitFunc(), cfg.PriorityFunc()
	src := &status.Source{Version: version.Version, Backend: backend.Name(), Identify: fileIdentity}
	var kc *cluster
	if cfg.ShareSource == config.SourceKubernetes {
		if kc, err = newCluster(cfg, &o); err != nil {
			return err
		}
		shares, groups, limits, prios = kc.share, kc.group, kc.limit, kc.priority
		src.Node, src.Identify = kc.node, kc.identity
	}
	meter := metrics.New(src.Report)
	engine, err := core.NewEngine(backend, core.EngineConfig{
		Planner: cfg.Planner(), Shares: shares, Groups: groups, Limits: limits, Priorities: prios, PriorityTurn: cfg.PriorityTurnOrDefault(), Gang: cfg.Gang(), Observer: meter, Logger: o.log,
	})
	if err != nil {
		return err
	}
	src.Engine = engine

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	if cfg.MetricsAddr != "" {
		// Being watched is not worth more than enforcing: if the address
		// cannot be served, say so and carry on.
		addr, err := serveHTTP(ctx, cfg.MetricsAddr, newHandler(src, meter), o.log)
		if err != nil {
			o.log.Error("metrics and status are NOT served", "addr", cfg.MetricsAddr, "err", err)
		} else {
			o.log.Info("serving metrics and status", "addr", addr.String())
			if o.onListen != nil {
				o.onListen(addr)
			}
		}
	}
	done := make(chan error, 2)
	go func() { done <- engine.Run(ctx) }()
	if kc != nil {
		// On a node that is not enforcing, no container is touched. The
		// cluster is still watched there if claims are to be told so.
		_, err := backend.Probe(ctx)
		if err == nil || cfg.ClaimStatus {
			go kc.run(ctx, engine.Replan, done, err == nil)
		}
		if cfg.ClaimStatus {
			w := newClaimWriter(kc.state, src.Report, o.log)
			if o.claimEvery != 0 {
				w.every = o.claimEvery
			}
			wrote := make(chan struct{})
			go func() { w.run(ctx); close(wrote) }()
			defer func() { cancel(); <-wrote }() // let it say the agent has stopped
		}
	}
	for {
		select {
		case err := <-done:
			if errors.Is(err, core.ErrUnsupported) {
				// Fail open for the whole node: serve no socket, so no app is
				// touched, and stay up so the reason can be read here rather
				// than in a restart loop.
				o.log.Error("NOT ENFORCING on this node: apps run with the GPU's default turns", "err", err)
				src.SetNotEnforcing(err.Error())
				<-ctx.Done()
				return nil
			}
			return err
		case <-o.reload:
			if cfg.ShareSource == config.SourceKubernetes {
				o.log.Warn("nothing to reload: the shares come from the pods' claims")
				continue
			}
			next, err := config.Load(o.configPath)
			if err != nil {
				o.log.Error("configuration not reloaded, keeping the old one", "err", err)
				continue
			}
			if next.Socket != cfg.Socket || next.Lease != cfg.Lease || next.Cycle != cfg.Cycle ||
				next.MinTurn != cfg.MinTurn || next.AllowUntestedDriver != cfg.AllowUntestedDriver ||
				next.DriverVersionPath != cfg.DriverVersionPath || next.MetricsAddr != cfg.MetricsAddr || next.MultiGPU != cfg.MultiGPU ||
				next.MultiGPUWindow != cfg.MultiGPUWindow || next.ClaimStatus != cfg.ClaimStatus {
				o.log.Warn("only the shares are reloaded; restart the agent for the other settings")
			}
			engine.SetLimits(next.LimitFunc())
			engine.SetPriorities(next.PriorityFunc())
			engine.SetShares(next.ShareFunc())
			o.log.Info("shares reloaded", "rules", len(next.Shares), "default_share", next.DefaultShare)
		case <-o.status:
			logStatus(o.log, engine.Snapshot())
		}
	}
}

// fileIdentity says whose process a queue is when the shares come from the
// configuration file: all there is to go by is what the app said.
func fileIdentity(_ core.QueueID, p core.ProcessInfo) status.Identity {
	return status.Identity{Pod: p.Pod, Container: p.Container, Claim: p.Claim,
		Reason: "no rule in the configuration file selects it"}
}

// fileGroup says which app a process is part of when the shares come from
// the configuration file: the processes that name the same claim, or else
// the same pod and container. A process that names neither is by itself.
func fileGroup(_ core.QueueID, p core.ProcessInfo) string {
	switch {
	case p.Claim != "":
		return "claim/" + p.Claim
	case p.Pod != "":
		return "pod/" + p.Pod + "/" + p.Container
	}
	return ""
}

func logStatus(log *slog.Logger, gpus []core.GPUStatus) {
	if len(gpus) == 0 {
		log.Info("status: no GPU apps registered")
	}
	for _, g := range gpus {
		log.Info("status", "gpu", g.GPU, "cycle", g.Cycle, "total_share", g.TotalShare,
			"overcommitted", g.Overcommitted, "queues", len(g.Queues))
		for _, q := range g.Queues {
			attrs := []any{"gpu", g.GPU, "queue", q.Queue.String(), "pid", q.Process.PID,
				"pod", q.Process.Pod, "container", q.Process.Container, "claim", q.Process.Claim,
				"managed", q.Managed, "share", q.Share, "want", q.Want, "applied", q.Applied}
			if q.Err != nil {
				attrs = append(attrs, "err", q.Err)
			}
			log.Info("status queue", attrs...)
		}
	}
}
