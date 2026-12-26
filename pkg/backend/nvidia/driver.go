package nvidia

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/DynaGPU/DynaGPU/pkg/core"
)

// The driver controls DynaGPU uses are not a documented, stable interface.
// So the backend only enforces on driver branches where they were checked.
//
// Branches 535 to 620: the control numbers, struct layouts and "callable
// without root" flags were compared for the newest release of every branch,
// and they are the same (spike/results/week3.md, E12). Branch 525 and older
// lay out the allocation call differently, and the shim would misread it.
const (
	oldestBranch = 535
	newestBranch = 620
)

// verifiedBranches ran the real tests on a GPU: weighted shares and 1,000
// pause cycles (E12), and 610 the whole spike.
var verifiedBranches = map[int]bool{535: true, 570: true, 580: true, 610: true}

// DefaultDriverVersionPath is where the loaded NVIDIA kernel module states
// its version.
const DefaultDriverVersionPath = "/sys/module/nvidia/version"

// DriverSupport says how far a driver version can be trusted.
type DriverSupport int

// Support levels.
const (
	// DriverUnsupported: outside the checked range. Enforce nothing.
	DriverUnsupported DriverSupport = iota
	// DriverCompatible: the interface was checked from the headers, but no
	// test has run on a GPU with this branch.
	DriverCompatible
	// DriverVerified: the tests passed on a GPU with this branch.
	DriverVerified
)

func (s DriverSupport) String() string {
	switch s {
	case DriverVerified:
		return "verified"
	case DriverCompatible:
		return "compatible"
	default:
		return "unsupported"
	}
}

// CheckDriver classifies a driver version such as "610.57.04".
func CheckDriver(version string) (DriverSupport, error) {
	branch, err := driverBranch(version)
	if err != nil {
		return DriverUnsupported, err
	}
	switch {
	case branch < oldestBranch || branch > newestBranch:
		return DriverUnsupported, nil
	case verifiedBranches[branch]:
		return DriverVerified, nil
	default:
		return DriverCompatible, nil
	}
}

// driverBranch returns the first number of a version: 610 for "610.57.04".
func driverBranch(version string) (int, error) {
	v := strings.TrimSpace(version)
	parts := strings.Split(v, ".")
	if len(parts) < 2 || len(parts) > 3 {
		return 0, fmt.Errorf("driver version %q: want NNN.NN or NNN.NN.NN", v)
	}
	for _, p := range parts {
		if p == "" || strings.Trim(p, "0123456789") != "" {
			return 0, fmt.Errorf("driver version %q: want NNN.NN or NNN.NN.NN", v)
		}
	}
	branch, err := strconv.Atoi(parts[0])
	if err != nil {
		return 0, fmt.Errorf("driver version %q: %w", v, err)
	}
	return branch, nil
}

// readDriverVersion reads the loaded driver's version.
func readDriverVersion(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("no NVIDIA driver loaded? %w: %w", err, core.ErrUnsupported)
	}
	return strings.TrimSpace(string(b)), nil
}
