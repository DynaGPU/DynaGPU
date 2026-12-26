// Command dynagpu-agent is the DynaGPU node agent: one per GPU server.
//
// It will decide each app's turn length, limit and priority and tell the
// shim inside each app what to apply. For now it only reports its version.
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
		fmt.Println(version.String("dynagpu-agent"))
		return
	}

	fmt.Fprintln(os.Stderr, "dynagpu-agent: not implemented yet (see docs/plan.md)")
	os.Exit(1)
}
