package main

import (
	"fmt"
	"io"
	"strconv"
	"text/tabwriter"
	"time"

	"github.com/DynaGPU/DynaGPU/internal/status"
)

// render writes a report for people.
func render(w io.Writer, r status.Report) {
	node := r.Node
	if node == "" {
		node = "this machine"
	}
	say(w, "Agent %s on %s, %s backend\n", r.Version, node, r.Backend)
	if !r.Enforcing {
		say(w, "NOT ENFORCING: apps run with the GPU's default turns\n  why: %s\n", r.Reason)
	} else {
		say(w, "Enforcing shares at level %q\n", r.Level)
	}
	if len(r.GPUs) == 0 {
		say(w, "\nNo app is using a GPU through DynaGPU.\n")
		return
	}

	for _, g := range r.GPUs {
		say(w, "\nGPU %s\n", g.GPU)
		switch {
		case g.TotalShare == 0:
			say(w, "  no managed app\n")
		case g.Overcommitted:
			say(w, "  cycle %s, shares add up to %d: OVER 100, every app gets less than it asked for\n",
				micros(g.CycleMicros), g.TotalShare)
		default:
			say(w, "  cycle %s, shares add up to %d\n", micros(g.CycleMicros), g.TotalShare)
		}
		switch {
		case g.Aligned && g.RoundMicros > 0 && !g.SwitchedTogether():
			say(w, "  apps with a limit run only in slots of their own, in rounds of %s\n", micros(g.RoundMicros))
			if g.SlotWeight > 100 {
				say(w, "  the slots stand for %d: OVER 100, every app here gets less than it asked for\n", g.SlotWeight)
			}
		case g.Aligned && g.RoundMicros == 0:
			say(w, "  an app here uses several GPUs and has them to itself\n")
		case g.Aligned && g.SlotWeight > 100:
			say(w, "  apps that use several GPUs are switched on them together, in rounds of %s\n"+
				"  the slots stand for %d: OVER 100, every app here gets less than it asked for\n",
				micros(g.RoundMicros), g.SlotWeight)
		case g.Aligned:
			say(w, "  apps that use several GPUs are switched on them together, in rounds of %s\n", micros(g.RoundMicros))
		}
		if g.Clamped {
			say(w, "  the shares are too far apart to keep in proportion\n")
		}

		tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
		say(tw, "  POD\tCONTAINER\tCLAIM\tPID\tSHARE\tWHEN BUSY\tTURN\tIN FORCE\tSTATE\n")
		for _, q := range g.Queues {
			pod := q.Pod
			if q.Namespace != "" {
				pod = q.Namespace + "/" + q.Pod
			}
			share, busy, turn, applied := "-", "-", "-", "own"
			if q.Managed {
				share = strconv.Itoa(q.Share)
				busy = fmt.Sprintf("%.1f%%", 100*g.Guaranteed(q))
				turn = micros(q.WantMicros)
			}
			if q.AppliedMicros > 0 {
				applied = micros(q.AppliedMicros)
			}
			say(tw, "  %s\t%s\t%s\t%d\t%s\t%s\t%s\t%s\t%s\n",
				dash(pod), dash(q.Container), dash(q.Claim), q.PID, share, busy, turn, applied, state(g, q))
		}
		_ = tw.Flush()
	}
}

// state says in a few words how one queue is doing.
func state(g status.GPU, q status.Queue) string {
	switch {
	case q.Error != "":
		return "FAILING: " + q.Error
	case q.Enforced() && q.Priority > 0 && q.Limit == 0 && (!q.MultiGPU || q.OwnSlot):
		if q.Urgent {
			return "ok, high priority: the others are paused for it now"
		}
		return "ok, high priority"
	case q.Managed && q.Limit > 0 && !q.OwnSlot:
		return fmt.Sprintf("LIMIT of %d%% NOT ENFORCED", q.Limit)
	case q.Enforced() && q.Limit > 0 && g.RoundMicros > 0:
		return fmt.Sprintf("ok, held to %s in every %s (limit %d%%)", micros(q.SlotMicros), micros(g.RoundMicros), q.Limit)
	case q.Enforced() && q.MultiGPU && q.OwnSlot && q.SlotMicros > 0:
		return "ok, " + micros(q.SlotMicros) + " on all its GPUs at once"
	case q.Enforced() && q.MultiGPU && !q.OwnSlot:
		return "turn ok, but its GPUs switch apart: see multiGPU"
	case q.Enforced():
		return "ok"
	case q.Managed:
		return "being applied"
	case q.AppliedMicros > 0:
		return "being released"
	case q.Reason != "":
		return "left alone: " + q.Reason
	default:
		return "left alone"
	}
}

func micros(us int64) string {
	return (time.Duration(us) * time.Microsecond).String()
}

func dash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

// say writes to the terminal. If that fails there is nobody to tell.
func say(w io.Writer, format string, a ...any) {
	_, _ = fmt.Fprintf(w, format, a...)
}
