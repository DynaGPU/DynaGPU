package nriplugin

import (
	"context"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/containerd/nri/pkg/api"
	"github.com/containerd/nri/pkg/stub"

	"github.com/DynaGPU/DynaGPU/internal/kube"
)

// The plugin must offer the runtime exactly these calls.
var (
	_ stub.SynchronizeInterface     = (*Plugin)(nil)
	_ stub.CreateContainerInterface = (*Plugin)(nil)
	_ stub.RemoveContainerInterface = (*Plugin)(nil)
)

type grants struct {
	mu sync.Mutex
	m  map[string]kube.Grant // "uid/container"
}

func (g *grants) ByPodContainer(uid, name string) (kube.Grant, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	x, ok := g.m[uid+"/"+name]
	return x, ok
}

func (g *grants) set(uid, name string, x kube.Grant) {
	g.mu.Lock()
	defer g.mu.Unlock()
	x.PodUID, x.Container = uid, name
	g.m[uid+"/"+name] = x
}

func newPlugin(t *testing.T, g Grants) *Plugin {
	t.Helper()
	p, err := New(g, Options{
		ShimHostDir: "/var/lib/dynagpu/lib", AgentSocket: "/var/run/dynagpu/agent.sock",
		PodWait: 100 * time.Millisecond, Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

var (
	sandbox = &api.PodSandbox{Id: "sb1", Uid: "uid-1", Namespace: "default", Name: "chatbot"}
	managed = kube.Grant{Managed: true, Share: 70, Claim: "chatbot-gpu"}
)

func envOf(adj *api.ContainerAdjustment) map[string]string {
	m := map[string]string{}
	for _, kv := range adj.GetEnv() {
		m[kv.Key] = kv.Value
	}
	return m
}

func TestCreateContainerAddsTheShim(t *testing.T) {
	g := &grants{m: map[string]kube.Grant{}}
	g.set("uid-1", "server", managed)
	p := newPlugin(t, g)

	adj, updates, err := p.CreateContainer(context.Background(), sandbox,
		&api.Container{Id: "c1", PodSandboxId: "sb1", Name: "server", Env: []string{"PATH=/bin", "HOME=/root"}})
	if err != nil || updates != nil || adj == nil {
		t.Fatalf("adj %v, updates %v, err %v", adj, updates, err)
	}

	want := map[string]string{
		"LD_PRELOAD":         "/opt/dynagpu/lib/libdynagpu.so",
		"DYNAGPU_AGENT_SOCK": "/run/dynagpu/agent.sock",
		"DYNAGPU_POD_UID":    "uid-1",
		"DYNAGPU_CONTAINER":  "server",
		"DYNAGPU_CLAIM":      "chatbot-gpu",
	}
	if got := envOf(adj); len(got) != len(want) {
		t.Errorf("env %v, want %v", got, want)
	} else {
		for k, v := range want {
			if got[k] != v {
				t.Errorf("%s=%q, want %q", k, got[k], v)
			}
		}
	}

	if len(adj.GetMounts()) != 2 {
		t.Fatalf("%d mounts, want 2", len(adj.GetMounts()))
	}
	lib, sock := adj.GetMounts()[0], adj.GetMounts()[1]
	if lib.Source != "/var/lib/dynagpu/lib" || lib.Destination != "/opt/dynagpu/lib" {
		t.Errorf("library mount %s -> %s", lib.Source, lib.Destination)
	}
	// The directory, not the socket file: a restarted agent makes a new file.
	if sock.Source != "/var/run/dynagpu" || sock.Destination != "/run/dynagpu" {
		t.Errorf("socket mount %s -> %s", sock.Source, sock.Destination)
	}
	for _, m := range adj.GetMounts() {
		if m.Type != "bind" || !slices.Contains(m.Options, "ro") {
			t.Errorf("mount %s is not a read-only bind: %s %v", m.Destination, m.Type, m.Options)
		}
	}
	// A library cannot be loaded from a mount that forbids running code.
	if slices.Contains(lib.Options, "noexec") {
		t.Error("the library mount is noexec")
	}

	if o, ok := p.Owner("c1"); !ok || o != (Owner{PodUID: "uid-1", Container: "server"}) {
		t.Errorf("owner of c1: %+v, %v", o, ok)
	}
}

func TestExistingPreloadIsKept(t *testing.T) {
	g := &grants{m: map[string]kube.Grant{}}
	g.set("uid-1", "server", managed)
	p := newPlugin(t, g)
	for existing, want := range map[string]string{
		"/usr/lib/libjemalloc.so":                  "/usr/lib/libjemalloc.so:/opt/dynagpu/lib/libdynagpu.so",
		"/a.so /b.so":                              "/a.so /b.so:/opt/dynagpu/lib/libdynagpu.so",
		"/opt/dynagpu/lib/libdynagpu.so":           "/opt/dynagpu/lib/libdynagpu.so",
		"/a.so:/opt/dynagpu/lib/libdynagpu.so":     "/a.so:/opt/dynagpu/lib/libdynagpu.so",
		"/elsewhere/opt/dynagpu/lib/libdynagpu.so": "/elsewhere/opt/dynagpu/lib/libdynagpu.so:/opt/dynagpu/lib/libdynagpu.so",
		"": "/opt/dynagpu/lib/libdynagpu.so",
	} {
		adj, _, _ := p.CreateContainer(context.Background(), sandbox,
			&api.Container{Id: "c1", Name: "server", Env: []string{"LD_PRELOAD=" + existing}})
		if got := envOf(adj)["LD_PRELOAD"]; got != want {
			t.Errorf("LD_PRELOAD %q became %q, want %q", existing, got, want)
		}
	}
}

func TestContainersLeftUnchanged(t *testing.T) {
	g := &grants{m: map[string]kube.Grant{}}
	g.set("uid-1", "sidecar", kube.Grant{Reason: "the container uses no resource claim"})
	p := newPlugin(t, g)

	// A container without a share.
	adj, _, err := p.CreateContainer(context.Background(), sandbox, &api.Container{Id: "c2", Name: "sidecar"})
	if adj != nil || err != nil {
		t.Errorf("container without a share: adj %v, err %v", adj, err)
	}

	// A pod the watcher never hears of: the container still starts, after
	// the wait and not much later.
	start := time.Now()
	adj, _, err = p.CreateContainer(context.Background(),
		&api.PodSandbox{Id: "sb9", Uid: "uid-unknown"}, &api.Container{Id: "c3", Name: "app"})
	if adj != nil || err != nil {
		t.Errorf("unknown pod: adj %v, err %v", adj, err)
	}
	if d := time.Since(start); d < 100*time.Millisecond || d > time.Second {
		t.Errorf("waited %v for an unknown pod, want about 100 ms", d)
	}
	// Both are still recorded: the agent needs the owner of every container.
	for _, id := range []string{"c2", "c3"} {
		if _, ok := p.Owner(id); !ok {
			t.Errorf("container %s was not recorded", id)
		}
	}
}

// The kubelet can be ahead of the pod watcher by a moment.
func TestWaitsForThePod(t *testing.T) {
	g := &grants{m: map[string]kube.Grant{}}
	p := newPlugin(t, g)
	go func() {
		time.Sleep(30 * time.Millisecond)
		g.set("uid-1", "server", managed)
	}()
	adj, _, err := p.CreateContainer(context.Background(), sandbox, &api.Container{Id: "c1", Name: "server"})
	if adj == nil || err != nil {
		t.Fatalf("adj %v, err %v: the pod became known within the wait", adj, err)
	}
}

func TestSynchronizeAndRemove(t *testing.T) {
	synced := make(chan struct{}, 1)
	p := newPlugin(t, &grants{m: map[string]kube.Grant{}})
	p.opts.OnSync = func() { synced <- struct{}{} }

	// Something left from an earlier connection.
	if _, _, err := p.CreateContainer(context.Background(), sandbox, &api.Container{Id: "old", Name: "x"}); err != nil {
		t.Fatal(err)
	}

	updates, err := p.Synchronize(context.Background(),
		[]*api.PodSandbox{sandbox, {Id: "sb2", Uid: "uid-2"}},
		[]*api.Container{
			{Id: "c1", PodSandboxId: "sb1", Name: "server"},
			{Id: "c2", PodSandboxId: "sb2", Name: "job"},
			{Id: "c3", PodSandboxId: "gone", Name: "orphan"},
		})
	if updates != nil || err != nil {
		t.Fatalf("updates %v, err %v", updates, err)
	}
	select {
	case <-synced:
	case <-time.After(time.Second):
		t.Error("OnSync was not called")
	}
	for id, want := range map[string]Owner{"c1": {"uid-1", "server"}, "c2": {"uid-2", "job"}} {
		if o, ok := p.Owner(id); !ok || o != want {
			t.Errorf("owner of %s: %+v, %v; want %+v", id, o, ok, want)
		}
	}
	for _, id := range []string{"old", "c3"} {
		if _, ok := p.Owner(id); ok {
			t.Errorf("container %s should not be known", id)
		}
	}

	if err := p.RemoveContainer(context.Background(), sandbox, &api.Container{Id: "c1"}); err != nil {
		t.Fatal(err)
	}
	if _, ok := p.Owner("c1"); ok {
		t.Error("a removed container is still known")
	}
}

func TestNewNeedsPaths(t *testing.T) {
	if _, err := New(&grants{}, Options{AgentSocket: "/run/dynagpu/agent.sock"}); err == nil {
		t.Error("New without a shim directory was accepted")
	}
	if _, err := New(&grants{}, Options{ShimHostDir: "/var/lib/dynagpu/lib"}); err == nil {
		t.Error("New without an agent socket was accepted")
	}
}

// With no runtime to talk to, Run keeps trying and still stops when told.
func TestRunWithoutRuntime(t *testing.T) {
	p := newPlugin(t, &grants{})
	p.opts.NRISocket = filepath.Join(t.TempDir(), "no-such.sock")
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- p.Run(ctx) }()
	time.Sleep(50 * time.Millisecond)
	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("Run returned %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not stop")
	}
}

func TestInstallShim(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "src.so")
	host := filepath.Join(dir, "host", "lib")
	dst := filepath.Join(host, ShimFile)
	write := func(content string) {
		if err := os.WriteFile(src, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	write("version one")
	if err := InstallShim(src, host); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(dst)
	if err != nil || string(got) != "version one" {
		t.Fatalf("installed %q, %v", got, err)
	}
	// Apps run as any user: they must be able to read it.
	if st, _ := os.Stat(dst); st.Mode().Perm()&0o005 != 0o005 {
		t.Errorf("mode %v: not readable by others", st.Mode().Perm())
	}
	if st, _ := os.Stat(host); st.Mode().Perm()&0o005 != 0o005 {
		t.Errorf("directory mode %v: not open to others", st.Mode().Perm())
	}

	// The same content again: the file is left alone.
	before, _ := os.Stat(dst)
	if err := InstallShim(src, host); err != nil {
		t.Fatal(err)
	}
	if after, _ := os.Stat(dst); !os.SameFile(before, after) {
		t.Error("an identical library was replaced")
	}

	// A new version: replaced by a new file, so a running app's copy stays.
	write("version two")
	if err := InstallShim(src, host); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(dst); string(got) != "version two" {
		t.Errorf("after an upgrade: %q", got)
	}
	if after, _ := os.Stat(dst); os.SameFile(before, after) {
		t.Error("the library was overwritten in place: running apps would see it change under them")
	}
	entries, _ := os.ReadDir(host)
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".shim-") {
			t.Errorf("temporary file %s was left behind", e.Name())
		}
	}

	write("")
	if err := InstallShim(src, host); err == nil {
		t.Error("an empty library was installed")
	}
	if err := InstallShim(filepath.Join(dir, "missing.so"), host); err == nil {
		t.Error("a missing library was accepted")
	}
}
