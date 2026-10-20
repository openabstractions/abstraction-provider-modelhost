package host

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/modelpack"
	"github.com/openabstractions/abstraction-provider-kit/go/modelplace"
)

// packageStore makes the runtime's model store under a test folder and
// opens the model host's loader over it.
func packageStore(t *testing.T) (*modelpack.Loader, *modelpack.Catalogue) {
	t.Helper()
	root := modelplace.ModelStoreIn(t.TempDir())
	c, err := modelpack.OpenCatalogue(modelpack.CatalogueOptions{Context: t.Context(), Dir: modelpack.Folders(root).Catalogue})
	if err != nil {
		t.Fatal(err)
	}
	l, err := modelpack.OpenLoader(root, modelpack.LoaderOptions{Context: t.Context(), Name: "modelhost"})
	if err != nil {
		t.Fatal(err)
	}
	return l, c
}

// MODELHOST-L1, provider kit INF-MP16 and INF-MP17: llama-server reads a
// model by path, so a pinned model's load records its file in OA's
// catalogue as read by path once the launch proved it: its plain file stays
// and no package of it is built.
func TestPinnedLoadRecordsItsPathRead(t *testing.T) {
	requireEnginePeer(t)
	loader, catalogue := packageStore(t)
	var path string
	h := composed(t, newFakeLeases(), func(options *Options) {
		path = fixtureModelPin(t, options)
		options.Packages = loader
	})
	if _, err := h.Ensure(context.Background(), "tiny:1b"); err != nil {
		t.Fatal(err)
	}
	pin := h.options.Models[0].Content
	e, ok := catalogue.Lookup("sha256:" + pin.SHA256)
	if !ok || !e.PathReaders || len(e.Representations) != 1 || e.Representations[0].Path != filepath.Clean(path) ||
		e.Representations[0].Kind != modelpack.KindPlain {
		t.Fatalf("entry %+v (%v)", e, ok)
	}
}

// A pinned file whose bytes differ from the pin never launches and is
// never recorded under the pin's digest.
func TestTamperedPinIsNotRecorded(t *testing.T) {
	loader, catalogue := packageStore(t)
	h := composed(t, newFakeLeases(), func(options *Options) {
		path := fixtureModelPin(t, options)
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		raw[len(raw)-1] ^= 1
		if err := os.WriteFile(path, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		options.Packages = loader
	})
	if _, err := h.Ensure(context.Background(), "tiny:1b"); WordOf(err) != Unavailable {
		t.Fatalf("tampered model: %v", err)
	}
	if _, ok := catalogue.Lookup("sha256:" + h.options.Models[0].Content.SHA256); ok {
		t.Fatal("a tampered file was recorded under the pin's digest")
	}
}

// Provider kit INF-MP16 ("Recorded path readers"): the host records the
// files its engines read by path when it is made, before any launch. A
// model with no content pin names no digest: a catalogue entry one of whose
// plain files is that file, here under another name of it, is recorded as
// read by path at the model's own path. Nothing launched.
func TestHostRecordsPlacedPathReadsBeforeAnyLaunch(t *testing.T) {
	loader, catalogue := packageStore(t)
	var link, object string
	launched := false
	h := composed(t, newFakeLeases(), func(options *Options) {
		path := options.Source.(fakeSource).objects["fake/tiny"].Path
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(raw)
		object = "sha256:" + hex.EncodeToString(sum[:])
		link = filepath.Join(t.TempDir(), "download.gguf")
		if err := os.Link(path, link); err != nil {
			t.Fatal(err)
		}
		if err := catalogue.RecordPathRead(link, object, int64(len(raw))); err != nil {
			t.Fatal(err)
		}
		options.Packages = loader
		options.Engine.beforeLaunch = func(*enginelaunch.SocketDir) { launched = true }
	})
	path := h.options.Source.(fakeSource).objects["fake/tiny"].Path
	e, ok := catalogue.Lookup(object)
	if !ok || !e.PathReaders || !slices.ContainsFunc(e.Representations, func(r modelpack.Representation) bool {
		return r.Kind == modelpack.KindPlain && r.Path == filepath.Clean(path)
	}) {
		t.Fatalf("entry %+v (%v)", e, ok)
	}
	if launched {
		t.Fatal("an engine launched")
	}
}
