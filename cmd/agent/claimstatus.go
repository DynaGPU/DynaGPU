package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sort"
	"strings"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/DynaGPU/DynaGPU/internal/kube"
	"github.com/DynaGPU/DynaGPU/internal/status"
)

// Reasons of the claim condition.
const (
	reasonEnforced     = "Enforced"
	reasonNotEnforced  = "NotEnforced"
	reasonNodeOff      = "NodeNotEnforcing"
	reasonNoApp        = "NoAppConnected"
	reasonAgentStopped = "AgentStopped"
)

// claimStore is where verdicts are written: kube.State, or a test.
type claimStore interface {
	ManagedClaims() []kube.ClaimRef
	SetClaimCondition(ctx context.Context, ref kube.ClaimRef, v kube.Verdict) error
}

// claimWriter tells each claim's owner what the claim really got, in the
// claim's own status, so they need not ask whoever runs the node.
type claimWriter struct {
	store  claimStore
	report func() status.Report
	log    *slog.Logger
	every  time.Duration // how often to look
	retry  time.Duration // how long to wait after a failed write

	seen    map[kube.ClaimRef]kube.Verdict // what the last look found
	written map[kube.ClaimRef]kube.Verdict
	failed  map[kube.ClaimRef]time.Time
}

func newClaimWriter(store claimStore, report func() status.Report, log *slog.Logger) *claimWriter {
	return &claimWriter{store: store, report: report, log: log, every: 2 * time.Second, retry: 30 * time.Second,
		seen: map[kube.ClaimRef]kube.Verdict{}, written: map[kube.ClaimRef]kube.Verdict{}, failed: map[kube.ClaimRef]time.Time{}}
}

// run writes until ctx is done, and then says that the agent has stopped:
// a condition nobody keeps up to date must not go on saying "enforced".
func (w *claimWriter) run(ctx context.Context) {
	t := time.NewTicker(w.every)
	defer t.Stop()
	for {
		select {
		case <-t.C:
			w.once(ctx)
		case <-ctx.Done():
			bye, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			v := kube.Verdict{Status: metav1.ConditionUnknown, Reason: reasonAgentStopped,
				Message: "the DynaGPU agent on the node has stopped; the app keeps its turn length for a short while, then has the GPU's default"}
			for ref := range w.written {
				if err := w.store.SetClaimCondition(bye, ref, v); err != nil && !errors.Is(err, kube.ErrClaimGone) {
					w.log.Warn("claim status not updated on the way out", "claim", ref.String(), "err", err)
				}
			}
			return
		}
	}
}

// once looks, and writes what has changed. A verdict is written only when
// two looks in a row found it, so the moment between an app connecting and
// its turn being in force is not reported as a failure.
func (w *claimWriter) once(ctx context.Context) {
	now := verdicts(w.report(), w.store.ManagedClaims())
	for ref := range w.written {
		if _, ok := now[ref]; !ok {
			delete(w.written, ref)
			delete(w.failed, ref)
		}
	}
	for ref, v := range now {
		if w.seen[ref] != v || w.written[ref] == v {
			continue
		}
		if at, bad := w.failed[ref]; bad && time.Since(at) < w.retry {
			continue
		}
		err := w.store.SetClaimCondition(ctx, ref, v)
		switch {
		case err == nil:
			w.written[ref] = v
			delete(w.failed, ref)
			w.log.Info("claim status", "claim", ref.String(), "status", string(v.Status), "reason", v.Reason)
		case errors.Is(err, kube.ErrClaimGone) || ctx.Err() != nil:
		case apierrors.IsForbidden(err):
			w.failed[ref] = time.Now()
			w.log.Error("claim status NOT written: the agent is not allowed to. Its role needs patch on resourceclaims/status, "+
				"and associated-node:patch on resourceclaims/driver for the claim's driver (Helm: claimStatus.drivers)",
				"claim", ref.String(), "err", err)
		default:
			w.failed[ref] = time.Now()
			w.log.Warn("claim status not written, trying again later", "claim", ref.String(), "err", err)
		}
	}
	w.seen = now
}

// verdicts works out what to say about each claim on the node.
func verdicts(r status.Report, claims []kube.ClaimRef) map[kube.ClaimRef]kube.Verdict {
	out := map[kube.ClaimRef]kube.Verdict{}
	for _, c := range claims {
		out[c] = kube.Verdict{Status: metav1.ConditionUnknown, Reason: reasonNoApp,
			Message: "no GPU app of this claim is connected to the DynaGPU agent, so no share is in force"}
		if !r.Enforcing {
			out[c] = kube.Verdict{Status: metav1.ConditionFalse, Reason: reasonNodeOff,
				Message: fmt.Sprintf("DynaGPU enforces nothing on node %s, the app runs with the GPU's default turns: %s", r.Node, r.Reason)}
		}
	}
	if !r.Enforcing {
		return out
	}
	good, bad := map[kube.ClaimRef][]string{}, map[kube.ClaimRef][]string{}
	for _, g := range r.GPUs {
		for _, q := range g.Queues {
			ref := kube.ClaimRef{Namespace: q.Namespace, Name: q.Claim}
			if _, known := out[ref]; !known || !q.Managed {
				continue
			}
			if q.Enforced() {
				line := fmt.Sprintf("share %d: a turn of %s in a cycle of %s on %s, %.1f%% of its time when every app is busy",
					q.Share, micros(q.AppliedMicros), micros(g.CycleMicros), g.GPU, 100*g.Guaranteed(q))
				switch {
				case q.Limit > 0 && g.RoundMicros > 0:
					line = fmt.Sprintf("share %d, limit %d: runs for %s in every %s on %s and is paused for the rest, %.1f%% of its time at most",
						q.Share, q.Limit, micros(q.SlotMicros), micros(g.RoundMicros), g.GPU, 100*g.Guaranteed(q))
				case q.MultiGPU && !q.OwnSlot:
					line += "; the app uses several GPUs and they switch apart, so work that needs all of them at once can run far below this"
				case q.MultiGPU && q.OwnSlot && q.SlotMicros > 0:
					line += fmt.Sprintf("; on all its GPUs at once for %s in every %s", micros(q.SlotMicros), micros(g.RoundMicros))
				}
				good[ref] = append(good[ref], line)
				continue
			}
			why := q.Error
			if why == "" && q.Limit > 0 && !q.OwnSlot {
				why = fmt.Sprintf("the limit of %d is not enforced: this node cannot pause apps", q.Limit)
			}
			if why == "" {
				why = "the turn is not in force yet"
			}
			bad[ref] = append(bad[ref], fmt.Sprintf("share %d on %s: wants a turn of %s, has %s: %s",
				q.Share, g.GPU, micros(q.WantMicros), micros(q.AppliedMicros), why))
		}
	}
	for ref, lines := range good {
		if len(bad[ref]) == 0 {
			out[ref] = kube.Verdict{Status: metav1.ConditionTrue, Reason: reasonEnforced,
				Message: fmt.Sprintf("level %s; %s", r.Level, summary(lines))}
		}
	}
	for ref, lines := range bad {
		out[ref] = kube.Verdict{Status: metav1.ConditionFalse, Reason: reasonNotEnforced,
			Message: fmt.Sprintf("level %s; %s", r.Level, summary(lines))}
	}
	return out
}

// summary joins what is true of a claim's processes, saying each thing once.
func summary(lines []string) string {
	sort.Strings(lines)
	var uniq []string
	for i, l := range lines {
		if i == 0 || l != lines[i-1] {
			uniq = append(uniq, l)
		}
	}
	s := strings.Join(uniq, "; ")
	if len(lines) > 1 {
		s += fmt.Sprintf(" (%d processes)", len(lines))
	}
	return s
}

func micros(us int64) string {
	if us == 0 {
		return "its own"
	}
	return (time.Duration(us) * time.Microsecond).String()
}
