// Command dgctl shows what the DynaGPU node agent is doing: every GPU, the
// apps on it, their shares and their turns.
//
// It reads the agent's /status endpoint, which the agent serves when
// "metricsAddr" is set. See docs/visibility.md.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/DynaGPU/DynaGPU/internal/status"
	"github.com/DynaGPU/DynaGPU/pkg/version"
)

const defaultAddr = "127.0.0.1:9494"

const usage = `dgctl shows what the DynaGPU node agent is doing.

Usage:
  dgctl status [flags]    every GPU, its apps, their shares and turns
  dgctl version           print the version

Flags of status:
  -addr address   where the agent serves its status (default $DYNAGPU_ADDR,
                  or ` + defaultAddr + `)
  -o format       "table" (default) or "json"
  -watch period   show it again every period, such as 2s, until interrupted

Exit status of status: 0 if the agent enforces shares and every managed app
has the turn its share calls for, 1 if not, 2 if the agent cannot be reached.
`

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	os.Exit(run(ctx, os.Args[1:], os.Stdout, os.Stderr))
}

func run(ctx context.Context, args []string, out, errOut io.Writer) int {
	if len(args) == 0 {
		say(errOut, "%s", usage)
		return 2
	}
	switch args[0] {
	case "version", "-version", "--version":
		say(out, "%s\n", version.String("dgctl"))
		return 0
	case "help", "-h", "-help", "--help":
		say(out, "%s", usage)
		return 0
	case "status":
		return runStatus(ctx, args[1:], out, errOut)
	default:
		say(errOut, "dgctl: unknown command %q\n\n%s", args[0], usage)
		return 2
	}
}

func runStatus(ctx context.Context, args []string, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("dgctl status", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fs.Usage = func() { say(errOut, "%s", usage) }
	addr := fs.String("addr", envOr("DYNAGPU_ADDR", defaultAddr), "")
	format := fs.String("o", "table", "")
	watch := fs.Duration("watch", 0, "")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 || (*format != "table" && *format != "json") || *watch < 0 {
		say(errOut, "%s", usage)
		return 2
	}

	for {
		r, err := fetch(ctx, *addr)
		if err != nil {
			if ctx.Err() != nil {
				return 0 // interrupted
			}
			say(errOut, "dgctl: %v\n", err)
			if *watch == 0 {
				return 2
			}
		} else if *format == "json" {
			enc := json.NewEncoder(out)
			enc.SetIndent("", "  ")
			_ = enc.Encode(r)
		} else {
			if *watch > 0 {
				say(out, "\n%s\n", time.Now().Format(time.TimeOnly))
			}
			render(out, r)
		}
		if *watch == 0 {
			if err == nil && !healthy(r) {
				return 1
			}
			return 0
		}
		select {
		case <-ctx.Done():
			return 0
		case <-time.After(*watch):
		}
	}
}

func envOr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

// fetch reads the agent's status. addr is host:port or a URL.
func fetch(ctx context.Context, addr string) (status.Report, error) {
	var r status.Report
	url := addr
	if !strings.Contains(url, "://") {
		url = "http://" + url
	}
	url = strings.TrimSuffix(url, "/") + "/status"
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return r, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return r, fmt.Errorf(`cannot reach the agent at %s: %w
Is "metricsAddr" set in the agent's configuration, and is -addr right?`, addr, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return r, fmt.Errorf("%s answered %s", url, resp.Status)
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 16<<20)).Decode(&r); err != nil {
		return r, fmt.Errorf("%s did not answer with a status: %w", url, err)
	}
	return r, nil
}

// healthy reports whether the agent enforces and every managed app has the
// turn its share calls for.
func healthy(r status.Report) bool {
	if !r.Enforcing {
		return false
	}
	for _, g := range r.GPUs {
		for _, q := range g.Queues {
			if q.Managed && !q.Enforced() {
				return false
			}
		}
	}
	return true
}
