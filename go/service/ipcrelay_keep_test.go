package service

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	storage "github.com/openabstractions/abstraction-storage/go"
)

// The relay keeps a completed speech operation's audio through blob.Put
// only when the engine's delivery names exactly those bytes.
func TestSpeechKeepCommitsOnlyTheDeliveredAudio(t *testing.T) {
	store, err := storage.NewContentStore("modelhost-speech", filepath.Join(t.TempDir(), "content"))
	if err != nil {
		t.Fatal(err)
	}
	relay := &speechRelay{ctx: context.Background(), store: store}
	data := bytes.Repeat([]byte("relayed speech audio. "), 64)
	sum := sha256.Sum256(data)
	delivery := wire.Delivery{Digest: "sha256:" + hex.EncodeToString(sum[:]), Size: int64(len(data)), Location: "local"}

	for _, wrong := range []wire.Delivery{
		{Digest: delivery.Digest, Size: delivery.Size - 1, Location: "local"},
		{Digest: delivery.Digest, Size: delivery.Size, Location: "nas"},
		{Digest: "sha256:" + hex.EncodeToString(make([]byte, 32)), Size: delivery.Size, Location: "local"},
	} {
		if err := relay.keep(data, wrong); err == nil {
			t.Fatalf("keep accepted a delivery naming other bytes: %+v", wrong)
		}
	}
	if _, ok := store.Find(delivery.Digest); ok {
		t.Fatal("a refused delivery published the audio")
	}
	if err := relay.keep(data, delivery); err != nil {
		t.Fatal(err)
	}
	found, ok := store.Find(delivery.Digest)
	if !ok {
		t.Fatal("keep committed nothing")
	}
	if got, err := os.ReadFile(store.Path(found)); err != nil || !bytes.Equal(got, data) {
		t.Fatalf("the committed audio: %v", err)
	}
}
