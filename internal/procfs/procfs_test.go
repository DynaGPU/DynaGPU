package procfs

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const (
	id    = "4f1c1b0c7e0e9a2b6d3f5a8c9e7b1d2f4a6c8e0b2d4f6a8c0e2b4d6f8a0c2e4f"
	other = "aaaa1b0c7e0e9a2b6d3f5a8c9e7b1d2f4a6c8e0b2d4f6a8c0e2b4d6f8a0cbbbb"
)

func TestParseCgroup(t *testing.T) {
	tests := map[string]struct {
		content string
		want    []string
	}{
		"containerd, cgroup v2, systemd driver": {
			"0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod1234.slice/cri-containerd-" + id + ".scope\n", []string{id}},
		"containerd, cgroup v2, cgroupfs driver": {
			"0::/kubepods/burstable/pod1234-abcd/" + id + "\n", []string{id}},
		"cri-o": {
			"0::/kubepods.slice/kubepods-pod1234.slice/crio-" + id + ".scope\n", []string{id}},
		"docker": {
			"0::/system.slice/docker-" + id + ".scope\n", []string{id}},
		"cgroup v1, many hierarchies name it once": {
			"12:pids:/kubepods/pod1234/" + id + "\n11:memory:/kubepods/pod1234/" + id + "\n1:name=systemd:/kubepods/pod1234/" + id + "\n", []string{id}},
		"read from another cgroup namespace": {
			"0::/../../kubepods-burstable-pod1234.slice/cri-containerd-" + id + ".scope\n", []string{id}},
		"the app made a child cgroup": {
			"0::/kubepods/pod1234/" + id + "/workers/a\n", []string{id}},
		// The real container comes first, so a caller that takes the first
		// ID it knows cannot be fooled.
		"the app made a child cgroup named after another container": {
			"0::/kubepods/pod1234/" + id + "/" + other + "\n", []string{id, other}},
		"kind seen from outside: the node is a container too": {
			"0::/system.slice/docker-" + other + ".scope/kubelet.slice/kubelet-kubepods-pod1234.slice/cri-containerd-" + id + ".scope\n", []string{other, id}},
		"a process on the node":       {"0::/user.slice/user-1000.slice/session-3.scope\n", nil},
		"the root cgroup":             {"0::/\n", nil},
		"a pod slice is no container": {"0::/kubepods.slice/kubepods-pod1234.slice\n", nil},
		"63 hex digits":               {"0::/kubepods/pod1/" + id[1:] + "\n", nil},
		"65 hex digits":               {"0::/kubepods/pod1/a" + id + "\n", nil},
		"upper case is not an ID":     {"0::/kubepods/pod1/" + strings.ToUpper(id) + "\n", nil},
		"empty":                       {"", nil},
		"garbage":                     {"not a cgroup file\n", nil},
	}
	for name, tc := range tests {
		if got := parseCgroup(tc.content); !slices.Equal(got, tc.want) {
			t.Errorf("%s: got %q, want %q", name, got, tc.want)
		}
	}
}

func TestContainerIDs(t *testing.T) {
	root := t.TempDir()
	write := func(pid, content string) {
		if err := os.MkdirAll(filepath.Join(root, pid), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, pid, "cgroup"), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("100", "0::/kubepods/pod1/"+id+"\n")
	write("200", "0::/user.slice\n")

	if got, err := ContainerIDs(root, 100); err != nil || !slices.Equal(got, []string{id}) {
		t.Errorf("pid 100: %q, %v", got, err)
	}
	if _, err := ContainerIDs(root, 200); !errors.Is(err, ErrNoContainer) {
		t.Errorf("a process on the node: %v", err)
	}
	if _, err := ContainerIDs(root, 300); err == nil || errors.Is(err, ErrNoContainer) {
		t.Errorf("a process that is gone: %v", err)
	}
	for _, pid := range []int{0, -1} {
		if _, err := ContainerIDs(root, pid); !errors.Is(err, ErrNoContainer) {
			t.Errorf("pid %d: %v", pid, err)
		}
	}
}

// This test process's own cgroup file must at least be readable.
func TestRealProc(t *testing.T) {
	if _, err := ContainerIDs(DefaultRoot, os.Getpid()); err != nil && !errors.Is(err, ErrNoContainer) {
		t.Errorf("reading this process's cgroup: %v", err)
	}
}
