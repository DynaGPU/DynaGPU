// Command dynagpu-nri-plugin adds the DynaGPU shim to each GPU app as its
// container starts. For now it only reports its version.
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/DynaGPU/DynaGPU/pkg/version"
)

func main() {
	showVersion := flag.Bool("version", false, "print the version and exit")
	flag.Parse()

	if *showVersion {
		fmt.Println(version.String("dynagpu-nri-plugin"))
		return
	}

	fmt.Fprintln(os.Stderr, "dynagpu-nri-plugin: not implemented yet (see docs/plan.md)")
	os.Exit(1)
}
