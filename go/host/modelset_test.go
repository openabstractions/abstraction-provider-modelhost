package host

import (
	"slices"
	"testing"

	router "github.com/openabstractions/abstraction-router/go"
)

// The picture set lists under image and not under video; the video sets
// list under video alone.
func TestPictureSetListsUnderImageAlone(t *testing.T) {
	names := func(modality string) []string {
		var out []string
		for _, s := range ModelSetsFor(modality) {
			out = append(out, s.Name)
		}
		return out
	}
	if got := names(router.ProfileImage); !slices.Equal(got, []string{ZImageTurbo.Name}) {
		t.Fatalf("image sets %v, want only %s", got, ZImageTurbo.Name)
	}
	if slices.Contains(names(router.ProfileVideo), ZImageTurbo.Name) {
		t.Fatal("the picture set lists under video")
	}
	if _, ok := ModelSetFor(router.ProfileVideo, ZImageTurbo.Name); ok {
		t.Fatal("a video picker found the picture set")
	}
	if err := ZImageTurbo.valid(); err != nil {
		t.Fatal(err)
	}
}
