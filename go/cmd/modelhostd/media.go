package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	registration "github.com/openabstractions/abstraction-facade/go/abstraction/facade/registration"
	"github.com/openabstractions/abstraction-facade/go/programfiles"

	"github.com/openabstractions/abstraction-provider-modelhost/go/declaration"
	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

// mediaPackageFlag selects the bundled picture package in serve, declare and
// engine install.
const mediaPackageFlag = "--media-package"

// mediaProviderName is the picture server's declaration name, beside the
// model host's own.
const mediaProviderName = "modelhost-media"

// The picture server's declared services: image@1 and the content store
// each picture is copied into.
var mediaServices = []string{"abstraction.inference/image@1", "abstraction.storage/content-reader@1"}

// mediaPackageArgs reports whether args select the bundled picture package,
// and returns them without the flag.
func mediaPackageArgs(args []string) ([]string, bool) {
	i := slices.Index(args, mediaPackageFlag)
	if i < 0 {
		return args, false
	}
	return slices.Delete(slices.Clone(args), i, i+1), true
}

// flagValue is the last value args give the flag name, as --name VALUE or
// --name=VALUE.
func flagValue(args []string, name string) string {
	value := ""
	for i, a := range args {
		if v, ok := strings.CutPrefix(a, "--"+name+"="); ok {
			value = v
		} else if a == "--"+name && i+1 < len(args) {
			value = args[i+1]
		}
	}
	return value
}

// mediaPackage is the bundled picture package for this platform.
var mediaPackage = func() (*host.IPCPackage, error) { return host.MediaPackage(runtime.GOOS, runtime.GOARCH) }

// runDeclareMedia writes the picture server's registration document while
// the bundled picture package's install record in the state folder verifies.
// Without a verified install it writes nothing and exits 3, so the declarer
// lists no picture server and pictures route as before.
func runDeclareMedia(args []string, stdout, stderr io.Writer) int {
	fail := func(status int, format string, a ...any) int {
		//unchecked: CLI output; the exit status carries the outcome
		fmt.Fprintf(stderr, "modelhostd declare --media-package: "+format+"\n", a...)
		return status
	}
	endpoint, model := flagValue(args, "endpoint"), flagValue(args, "model")
	if endpoint == "" || model == "" {
		return fail(2, "--endpoint and --model are required")
	}
	pkg, err := mediaPackage()
	if err != nil {
		return fail(2, "%v", err)
	}
	state, err := statePath(flagValue(args, "state"))
	if err != nil {
		return fail(2, "%v", err)
	}
	if _, err := pkg.InstalledTree(context.Background(), programfiles.NewVerifier(programfiles.Options{}), state); err != nil {
		return fail(3, "%v", err)
	}
	program, err := os.Executable()
	if err != nil {
		return fail(1, "%v", err)
	}
	if err := writeMediaDeclaration(stdout, program, args, endpoint, model, packageResource(pkg.Manifest)); err != nil {
		return fail(2, "%v", err)
	}
	return 0
}

// writeMediaDeclaration writes the picture server's registration document:
// image@1 for model, started as serve --media-package with args.
func writeMediaDeclaration(out io.Writer, program string, args []string, endpoint, model, resource string) error {
	facet := registration.ProviderFacet{Name: mediaProviderName, Endpoint: endpoint,
		Arguments:  append([]string{"serve", mediaPackageFlag}, args...),
		Activation: registration.ActivationOnDemand, Resources: []string{resource},
		Services: slices.Clone(mediaServices),
		Models:   []registration.ScopedModel{{Modality: "image", Model: model}}}
	spec, err := declaration.Build(program, facet, "", nil)
	if err != nil {
		return err
	}
	encoded := registration.EncodeRegistrationSpec(&spec)
	n, err := out.Write(encoded)
	if err == nil && n != len(encoded) {
		err = io.ErrShortWrite
	}
	return err
}

// installMediaPackage installs the bundled picture package from its build
// ZIP into the state folder and records it.
func installMediaPackage(ctx context.Context, archive, stateDir string, stdout io.Writer, fail func(int, string, ...any) int, refuseInstall func() error) int {
	if archive == "" || !filepath.IsAbs(archive) {
		return fail(2, "--archive names the absolute path of the picture package's build ZIP")
	}
	if err := refuseInstall(); err != nil {
		return fail(1, "%v", err)
	}
	pkg, err := host.MediaPackage(runtime.GOOS, runtime.GOARCH)
	if err != nil {
		return fail(1, "%v", err)
	}
	state, err := stateFolder(stateDir)
	if err != nil {
		return fail(2, "%v", err)
	}
	if err := os.MkdirAll(filepath.Dir(pkg.InstallRecord(state)), 0o700); err != nil {
		return fail(1, "%v", err)
	}
	tree, err := host.InstallMediaPackage(ctx, programfiles.NewVerifier(programfiles.Options{}), pkg, archive, state)
	if err != nil {
		return fail(1, "%v", err)
	}
	//unchecked: CLI output; the exit status carries the outcome
	fmt.Fprintf(stdout, "installed %s %s in %s\n", pkg.Name(), pkg.Pin.Release, tree.Root)
	return 0
}

// residencyName is the installed model residency's endpoint name.
const residencyName = "residency"
