package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	"github.com/openabstractions/abstraction-provider-kit/go/modelpack"
	"github.com/openabstractions/abstraction-provider-kit/go/modelplace"
	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

// Provider kit INF-MP16 ("Recorded path readers"): models install records
// each placed file of a video set, proved where it lies, as read by path in
// the runtime's model store, before sd-server first launches. With no store
// named nothing is written.
func TestModelsInstallRecordsPlacedVideoFiles(t *testing.T) {
	local := t.TempDir()
	getenv := func(k string) string {
		switch k {
		case "LOCALAPPDATA", "XDG_DATA_HOME":
			return local
		case "HOME":
			return local
		}
		return ""
	}
	store := modelplace.DefaultModelStore(getenv)
	if store == "" {
		t.Skip("no model store on this platform's test environment")
	}
	catalogue, err := modelpack.OpenCatalogue(modelpack.CatalogueOptions{Context: t.Context(), Dir: modelpack.Folders(store).Catalogue})
	if err != nil {
		t.Fatal(err)
	}
	data := bytes.Repeat([]byte("weights "), 512)
	sum := sha256.Sum256(data)
	path := filepath.Join(t.TempDir(), "video.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	set := host.ModelSet{Name: "test", Modality: "video", Files: []host.VideoModelFile{{Name: "video.gguf", Size: int64(len(data)), SHA256: hex.EncodeToString(sum[:])}}}
	var errs bytes.Buffer
	recordPlacedVideo(t.Context(), set, map[string]string{"video.gguf": path}, getenv, &errs)
	e, ok := catalogue.Lookup("sha256:" + hex.EncodeToString(sum[:]))
	if !ok || !e.PathReaders || len(e.Representations) != 1 || e.Representations[0].Path != path {
		t.Fatalf("entry %+v (%v); stderr %q", e, ok, errs.String())
	}
	errs.Reset()
	recordPlacedVideo(t.Context(), set, map[string]string{"video.gguf": path}, noEnv, &errs)
	if errs.Len() == 0 {
		t.Fatal("no line for a missing store")
	}
}
