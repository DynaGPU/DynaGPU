// Package version holds the build version shared by all DynaGPU binaries.
package version

// Version is set at build time with -ldflags "-X ...version.Version=<tag>".
var Version = "dev"

// String returns the version line a binary prints for --version.
func String(binary string) string {
	return binary + " " + Version
}
