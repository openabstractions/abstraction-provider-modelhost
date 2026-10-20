package host

import (
	"context"

	"github.com/openabstractions/abstraction-provider-kit/go/modelfiles"
	bridge "github.com/openabstractions/abstraction-provider-modelbridge/go/bridge"
)

// fillMemory places the object b binds in a read-only section proved against
// digest, and answers the section with the memory binding that describes it
// (MODELHOST-L1). release ends the resource holding for the section's memory
// and is called exactly once: when the section is freed, or on a refusal.
// The model host's pinned engine reads files only, so no load calls this
// yet; an engine that reads an inherited section takes a Loan of it at
// launch through supervision's Options.Inherit.
func fillMemory(ctx context.Context, b bridge.ObjectBinding, digest string, release func()) (*modelfiles.Section, bridge.ObjectBinding, error) {
	extent, err := b.Extent()
	if err != nil {
		if release != nil {
			release()
		}
		return nil, bridge.ObjectBinding{}, err
	}
	section, err := modelfiles.Fill(ctx, extent, digest, release)
	if err != nil {
		return nil, bridge.ObjectBinding{}, err
	}
	from := b
	return section, bridge.ObjectBinding{Kind: bridge.BindMemory, Length: section.Length(), Handle: section.Handle(),
		Digest: section.Digest(), ChunkDigests: section.ChunkDigests(), Proven: section.Proven(), From: &from}, nil
}
