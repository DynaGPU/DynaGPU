// Package procfs finds out which container a process runs in.
//
// An app says which pod it belongs to, but an app can say anything. The
// kernel's record of the process's cgroup cannot be set by the app, and the
// container runtime names that cgroup after the container.
package procfs

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// DefaultRoot is where the kernel shows processes. The agent must see the
// node's processes there: it runs with the host's PID namespace.
const DefaultRoot = "/proc"

// ErrNoContainer means the process is not in a container: a process started
// by hand on the node, for example.
var ErrNoContainer = errors.New("process is not in a container")

// A container ID is 64 hex digits. Runtimes put it in the cgroup path as
// ".../<id>", ".../cri-containerd-<id>.scope", ".../crio-<id>.scope" or
// ".../docker-<id>.scope".
var containerID = regexp.MustCompile(`(?:^|[\-:])([0-9a-f]{64})(?:\.scope)?$`)

// ContainerIDs returns the container IDs found in process pid's cgroup
// path, outermost first.
//
// There can be more than one. A cluster node can itself be a container (as
// in kind), and a process that may write to its own cgroup can make a child
// cgroup with any name, including another container's ID. The caller must
// take the first ID it knows: a made-up child cgroup always comes after the
// real container.
func ContainerIDs(root string, pid int) ([]string, error) {
	if pid <= 0 {
		return nil, fmt.Errorf("pid %d: %w", pid, ErrNoContainer)
	}
	b, err := os.ReadFile(filepath.Join(root, strconv.Itoa(pid), "cgroup"))
	if err != nil {
		return nil, err
	}
	ids := parseCgroup(string(b))
	if len(ids) == 0 {
		return nil, fmt.Errorf("pid %d: %w", pid, ErrNoContainer)
	}
	return ids, nil
}

// parseCgroup reads the contents of /proc/<pid>/cgroup: one line per
// hierarchy, "<id>:<controllers>:<path>". With cgroup v2 there is a single
// line; with v1 every controller has one, all naming the same container.
// Read from another cgroup namespace the path starts with "/../", which
// changes nothing here.
func parseCgroup(content string) []string {
	var ids []string
	seen := map[string]bool{}
	for _, line := range strings.Split(content, "\n") {
		parts := strings.SplitN(line, ":", 3)
		if len(parts) != 3 {
			continue
		}
		for _, elem := range strings.Split(parts[2], "/") {
			if m := containerID.FindStringSubmatch(elem); m != nil && !seen[m[1]] {
				seen[m[1]] = true
				ids = append(ids, m[1])
			}
		}
	}
	return ids
}
