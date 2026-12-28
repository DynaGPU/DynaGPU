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
	"os"
	"os/signal"
	"syscall"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/DynaGPU/DynaGPU/internal/config"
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
	shares := cfg.ShareFunc()
	var kc *cluster
	if cfg.ShareSource == config.SourceKubernetes {
		if kc, err = newCluster(cfg, &o); err != nil {
			return err
		}
		shares = kc.share
	}
	engine, err := core.NewEngine(backend, core.EngineConfig{
		Planner: cfg.Planner(), Shares: shares, Logger: o.log,
	})
	if err != nil {
		return err
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	done := make(chan error, 2)
	go func() { done <- engine.Run(ctx) }()
	if kc != nil {
		// Not on a node that is not enforcing: there, no container is touched.
		if _, err := backend.Probe(ctx); err == nil {
			go kc.run(ctx, engine.Replan, done)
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
				next.DriverVersionPath != cfg.DriverVersionPath {
				o.log.Warn("only the shares are reloaded; restart the agent for the other settings")
			}
			engine.SetShares(next.ShareFunc())
			o.log.Info("shares reloaded", "rules", len(next.Shares), "default_share", next.DefaultShare)
		case <-o.status:
			logStatus(o.log, engine.Snapshot())
		}
	}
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
