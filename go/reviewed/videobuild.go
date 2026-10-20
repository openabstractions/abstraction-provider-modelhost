package reviewed

import (
	"fmt"

	"github.com/openabstractions/abstraction-provider-kit/go/sdcpp"
)

// A VideoBuild is OA's own sd-server build as modelhostd installed it: the
// stable-diffusion.cpp-oa-vulkan package (adopters/sdcpp), binding
// http-inherited, kit sdcpp (provider kit KIT-PK2).
type VideoBuild struct {
	// Program is the absolute path of the installed sd-server.
	Program string
	// Pin is the package's build for this platform (PinnedOAVideoEngine).
	Pin EnginePin
	// Record is the installed folder's metadata record (INF-F2).
	Record string
}

// WithSwitches turns on every switch set carries in a; a person's own
// switches and values stay. A model set passes switches alone: one that
// carries a valued option is refused rather than dropped.
func WithSwitches(a, set sdcpp.Args) (sdcpp.Args, error) {
	if set.MaxVRAM != "" || set.Backend != "" || set.Threads != 0 || set.VAETileSize != "" {
		return sdcpp.Args{}, fmt.Errorf("the model set's options carry a valued option; a set passes switches only")
	}
	a.FlashAttention = a.FlashAttention || set.FlashAttention
	a.DiffusionFlashAttention = a.DiffusionFlashAttention || set.DiffusionFlashAttention
	a.DiffusionConvDirect = a.DiffusionConvDirect || set.DiffusionConvDirect
	a.VAEConvDirect = a.VAEConvDirect || set.VAEConvDirect
	a.OffloadToCPU = a.OffloadToCPU || set.OffloadToCPU
	a.AutoFit = a.AutoFit || set.AutoFit
	a.VAETiling = a.VAETiling || set.VAETiling
	a.TemporalTiling = a.TemporalTiling || set.TemporalTiling
	a.Verbose = a.Verbose || set.Verbose
	a.Color = a.Color || set.Color
	return a, nil
}
