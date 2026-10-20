package main

import (
	"flag"
	"fmt"
	"io"
	"runtime"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

const checkPackageUsage = `Usage: modelhostd check-package --package DIR

Opens the oa-ipc engine package in DIR for this platform, as serve-package
would before it installs it, and starts nothing. It prints the package's
name and chosen build on success and the reason it does not open otherwise.

Exit status: 0 the package opens, 1 it does not, 2 usage.
`

// runCheckPackage opens one engine package folder and reports whether this
// model host would serve it.
func runCheckPackage(args []string, stdout, stderr io.Writer) int {
	if wantsHelp(args) {
		if _, err := io.WriteString(stdout, checkPackageUsage); err != nil {
			return 1
		}
		return 0
	}
	fs := flag.NewFlagSet("check-package", flag.ContinueOnError)
	fs.SetOutput(stderr)
	//unchecked: usage text on a help/error path
	fs.Usage = func() { fmt.Fprint(stderr, checkPackageUsage) }
	dir := fs.String("package", "", "")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 || *dir == "" {
		//unchecked: CLI output; the exit status carries the outcome
		fmt.Fprint(stderr, "modelhostd check-package: --package DIR is required\n")
		return 2
	}
	pkg, err := host.OpenIPCPackage(*dir, runtime.GOOS, runtime.GOARCH)
	if err != nil {
		//unchecked: CLI output; the exit status carries the outcome
		fmt.Fprintf(stderr, "modelhostd check-package: %v\n", err)
		return 1
	}
	//unchecked: CLI output; the exit status carries the outcome
	fmt.Fprintf(stdout, "%s opens with build %s\n", pkg.Manifest.Name, pkg.BuildFolder)
	return 0
}
