package host

import (
	"testing"

	modelwire "github.com/openabstractions/abstraction-model/go/abstraction/model/api"
	"github.com/openabstractions/abstraction-provider-kit/go/modelpack"
)

// The model host records the representations it holds in the provider kit's
// catalogue under the model contract's kind words (MODEL-K13, INF-MP16). The
// kit spells them as untyped strings, and they stay the generated members'
// words (architect ruling 2026-11-23, vocabulary renames item 3).
func TestHeldRepresentationKindsAreTheModelContractsWords(t *testing.T) {
	for _, pair := range [][2]string{
		{modelpack.KindPlain, string(modelwire.RepresentationKindPlain)},
		{modelpack.KindArchive, string(modelwire.RepresentationKindOAArchive)},
	} {
		if pair[0] != pair[1] {
			t.Fatalf("the provider kit spells %q where the model contract spells %q", pair[0], pair[1])
		}
	}
}
