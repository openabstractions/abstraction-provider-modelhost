package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"testing"

	registration "github.com/openabstractions/abstraction-facade/go/abstraction/facade/registration"
	"github.com/openabstractions/abstraction-facade/go/programfiles"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

// The picture server is declared only while the bundled picture package's
// install record in the state folder verifies: before the install, declare
// writes nothing; after it, the document lists image@1 for the model under
// modelhost-media, started as serve --media-package.
func TestMediaServerIsDeclaredOnlyWithAVerifiedInstall(t *testing.T) {
	bundled, err := host.MediaPackage("windows", "amd64")
	if err != nil {
		t.Fatal(err)
	}
	// The bundled manifest with a one-file build this test can install.
	raw := []byte("MZ engine")
	sum := sha256.Sum256(raw)
	pkg := *bundled
	pkg.Pin.Files = []programfiles.File{{Path: pkg.Pin.Program, Size: int64(len(raw)), SHA256: hex.EncodeToString(sum[:])}}
	pkg.Pin.Runtime = host.EngineRuntime{}
	previous := mediaPackage
	mediaPackage = func() (*host.IPCPackage, error) { return &pkg, nil }
	t.Cleanup(func() { mediaPackage = previous })

	state := t.TempDir()
	args := []string{"declare", "--media-package", "--endpoint", "modelhost-media", "--model", "user.Z-Image-Turbo",
		"--state", state, "--lend", "diffusion_model=user.Z-Image-Turbo"}
	var out, diagnostics bytes.Buffer
	if code := run(args, &out, &diagnostics, func(string) string { return "" }); code != 3 || out.Len() != 0 {
		t.Fatalf("declare without an install: exit %d, %d bytes, %s", code, out.Len(), &diagnostics)
	}

	files := programfiles.NewVerifier(programfiles.Options{})
	root := pkg.InstallRoot(state)
	if err := os.MkdirAll(root, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(pkg.InstallRecord(state)), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, pkg.Pin.Program), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := files.Install(context.Background(), pkg.InstallTree(root, pkg.InstallRecord(state))); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		//unchecked: a test folder left locked only costs temporary space
		_ = programfiles.Unlock(root)
	})
	out.Reset()
	diagnostics.Reset()
	if code := run(args, &out, &diagnostics, func(string) string { return "" }); code != 0 {
		t.Fatalf("declare with a verified install: exit %d, %s", code, &diagnostics)
	}
	spec, err := registration.DecodeRegistrationSpec(out.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	facet := spec.Providers[0]
	if facet.Name != "modelhost-media" || !slices.Contains(facet.Services, "abstraction.inference/image@1") ||
		len(facet.Models) != 1 || facet.Models[0] != (registration.ScopedModel{Modality: "image", Model: "user.Z-Image-Turbo"}) ||
		!slices.Equal(facet.Arguments[:2], []string{"serve", "--media-package"}) {
		t.Fatalf("the picture server's declaration: %+v", facet)
	}
}
