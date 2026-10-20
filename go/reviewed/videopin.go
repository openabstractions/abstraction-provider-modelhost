package reviewed

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/openabstractions/abstraction-identity/go/trustedpath"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/sdcpp"
	router "github.com/openabstractions/abstraction-router/go"

	identity "github.com/openabstractions/abstraction-identity"
)

// VideoReview is the security review whose conditions the video engine kind
// meets (CONTRACT.md MODELHOST-V1..MODELHOST-V9).
const VideoReview = "research/security-reviews/stable-diffusion.cpp-master-843-462d675-video-addendum.md"

// hummingbirdReview is the file review of Hummingbird-XT image to video,
// whose conditions add to the video addendum's (amendment 1 there).
const hummingbirdReview = "research/security-reviews/hummingbird-xt-i2v-files.md"

// PinnedVideoEngine is the reviewed stable-diffusion.cpp release for a
// platform, read from the bundled stable-diffusion.cpp-vulkan package's
// manifest (KIT-PK2). Only the Windows x64 Vulkan build has a review.
func PinnedVideoEngine(goos, goarch string) (EnginePin, bool) {
	return bundledPin(VideoPackage, engine.KitSdcpp, VideoContract, goos, goarch)
}

// PinnedOAVideoEngine is OA's own sd-server build for a platform, read from
// the bundled stable-diffusion.cpp-oa-vulkan package's manifest: the same
// commit with OA's patch, serving its inherited endpoint (KIT-PK2,
// adopters/sdcpp).
func PinnedOAVideoEngine(goos, goarch string) (EnginePin, bool) {
	return bundledPin(OAVideoPackage, engine.KitSdcpp, VideoContract, goos, goarch)
}

// OAVideoBuild is OA's sd-server build as modelhostd installed it for the
// state folder, or nil when no installed folder is recorded there: the
// build a video launch runs when its folder proves (ENGINE-E7, point D).
func OAVideoBuild(state, goos, goarch string) *VideoBuild {
	pin, ok := PinnedOAVideoEngine(goos, goarch)
	if !ok {
		return nil
	}
	record := VideoEngineRecord(state, pin)
	root, err := RecordedRoot(record)
	if err != nil {
		return nil
	}
	return &VideoBuild{Program: filepath.Join(root, pin.Program), Pin: pin, Record: record}
}

// Model roles: the sd-server option each pinned file is passed with. An
// upscaler is passed by its folder, with --hires-upscalers-dir, and named
// in the request by its file name without the extension.
const (
	RoleDiffusionModel = "--diffusion-model"
	RoleT5XXL          = "--t5xxl"
	RoleTAE            = "--tae"
	RoleLLM            = "--llm"
	RoleVAE            = "--vae"
	RoleAudioVAE       = "--audio-vae"
	RoleUpscaler       = "--hires-upscalers-dir"
)

// setRoles are the role sets a video model set may pass: Wan 2.2's
// transformer, umT5 and tiny decoder, and LTX's transformer, Gemma
// encoder, video VAE and audio VAE with an optional latent upscaler.
var setRoles = [][]string{
	{RoleDiffusionModel, RoleT5XXL, RoleTAE},
	{RoleDiffusionModel, RoleLLM, RoleVAE, RoleAudioVAE},
	{RoleDiffusionModel, RoleLLM, RoleVAE, RoleAudioVAE, RoleUpscaler},
}

// setPartRoles maps a set file's role to the role of its entry in the set's
// manifest and to the engine package part it fills. The transformer is the
// manifest's weights.
var setPartRoles = map[string]struct{ entry, part string }{
	RoleDiffusionModel: {"weights", "diffusion_model"},
	RoleLLM:            {"text_encoder", "text_encoder"},
	RoleT5XXL:          {"text_encoder", "text_encoder"},
	RoleVAE:            {"vae", "vae"},
	RoleTAE:            {"vae", "vae"},
	RoleAudioVAE:       {"audio_vae", "audio_vae"},
	RoleUpscaler:       {"upscaler", "upscaler"},
}

// ManifestRole is the role a set file of role takes in the set's manifest.
func ManifestRole(role string) string { return setPartRoles[role].entry }

// PackagePart is the engine package part a set file of role fills.
func PackagePart(role string) string { return setPartRoles[role].part }

// SetEntryRole is the manifest role of the entry an engine package part
// takes from a set's loan.
func SetEntryRole(part string) string {
	for _, r := range setPartRoles {
		if r.part == part {
			return r.entry
		}
	}
	return part
}

// imageSetRoles are the roles a picture set passes: its transformer, its
// language-model text encoder and its VAE.
var imageSetRoles = []string{RoleDiffusionModel, RoleLLM, RoleVAE}

// A ModelSet is one sd.cpp model as data: the name callers ask for, the
// modality it serves, its reviewed files by role and digest, the reviewed
// switches it always runs with and, for video, its preset and the sizes,
// frames, rate and first frame it takes. A new model is a row of ModelSets
// plus the review its Review names; no code changes.
type ModelSet struct {
	// Name is the model name callers ask for and the router lists.
	Name string
	// Modality is the router modality the set serves: router.ProfileImage
	// or router.ProfileVideo. Pickers list a set only under its modality.
	Modality string
	// Title is the set's display name; empty reads Name.
	Title  string
	Review string
	Files  []VideoModelFile
	// Options are reviewed sd-server switches every launch of this set
	// passes beside the ones a person configured (video addendum condition
	// 3's list); a valued option is refused.
	Options []string
	// Preset is the set's generation preset (INF-G8); its width, height
	// and rate are what a request of size auto and rate zero gets.
	Preset sdcpp.VideoPreset
	// Sizes, MaxFrames and MaxFPS bound a caller's request, within the
	// engine's reviewed bounds (INF-SD6).
	Sizes     [][2]int
	MaxFrames int
	MaxFPS    int
	// FirstFrame is how the set takes a caller's first frame.
	FirstFrame FirstFrameUse
	// FrameStep is the frames one latent frame holds; a request's frames
	// align to FrameStep·n+1. Zero reads Wan's 4.
	FrameStep int
	// PeakBytes is the engine's measured peak commit at the set's largest
	// preset. The lease asks for it when it exceeds the files' size, and
	// the engine's memory limit is raised to MemoryLimit for it.
	PeakBytes int64
	// MemoryLimit is the per-process limit the set needs; a configured
	// limit below it is raised to it. Zero keeps the configured one.
	MemoryLimit uint64
	// UsePolicy is a use-based policy that travels with the set's weights;
	// wherever the set's licence is shown (Setup, Panel), it is shown too
	// and passed to the person. Zero names none.
	UsePolicy UsePolicy
	// Timings are measured runs of the set's presets on the reviewed
	// engine, which Setup's question states. Empty states none.
	Timings []VideoTiming
}

// VideoTiming is one measured run: its size, its frames and the seconds it
// took.
type VideoTiming struct {
	Width, Height, Frames int
	Seconds               int64
}

// ModelSets are the reviewed sd.cpp models, by name.
var ModelSets = []ModelSet{FastWan22TI2V5B, HummingbirdXTI2V, LTX25, ZImageTurbo}

// ModelSetNamed is the set of ModelSets named name.
func ModelSetNamed(name string) (ModelSet, bool) {
	for _, s := range ModelSets {
		if s.Name == name {
			return s, true
		}
	}
	return ModelSet{}, false
}

// ModelSetFor is the set named name that serves modality.
func ModelSetFor(modality, name string) (ModelSet, bool) {
	s, ok := ModelSetNamed(name)
	return s, ok && s.Modality == modality
}

// ModelSetsFor are the sets that serve modality, in table order.
func ModelSetsFor(modality string) []ModelSet {
	var out []ModelSet
	for _, s := range ModelSets {
		if s.Modality == modality {
			out = append(out, s)
		}
	}
	return out
}

// zImageRevision is the upstream repository revision the picture set's
// files are pinned at.
const zImageRevision = "6fc90a3b1b653e935a0d175e260736de25b84df5"

// zImageFiles is the pinned revision's file root on Hugging Face.
const zImageFiles = "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/" + zImageRevision

// ZImageTurbo is Z-Image-Turbo for OA's sd.cpp build: the bf16
// transformer, the Qwen3 4B text encoder and the Flux VAE, the files
// another engine host's picture declaration lists for the same model.
var ZImageTurbo = ModelSet{
	Name:     "user.Z-Image-Turbo",
	Title:    "Z-Image-Turbo",
	Modality: router.ProfileImage,
	Review:   "research/security-reviews/stable-diffusion.cpp-master-843-462d675-oa.2.md",
	Files: []VideoModelFile{
		{Name: "z_image_turbo_bf16.safetensors", Role: RoleDiffusionModel, Size: 12309866400,
			SHA256:   "2407613050b809ffdff18a4ac99af83ea6b95443ecebdf80e064a79c825574a6",
			Source:   zImageFiles + "/split_files/diffusion_models/z_image_turbo_bf16.safetensors",
			Revision: zImageRevision, License: "Apache-2.0"},
		{Name: "qwen_3_4b.safetensors", Role: RoleLLM, Size: 8044982048,
			SHA256:   "6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a",
			Source:   zImageFiles + "/split_files/text_encoders/qwen_3_4b.safetensors",
			Revision: zImageRevision, License: "Apache-2.0"},
		{Name: "ae.safetensors", Role: RoleVAE, Size: 335304388,
			SHA256:   "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
			Source:   zImageFiles + "/split_files/vae/ae.safetensors",
			Revision: zImageRevision, License: "Apache-2.0"},
	},
}

// FastWanPreset is FastWan 2.2 TI2V 5B's preset: three DMD steps, no
// classifier-free guidance, Euler with the discrete schedule and flow shift
// 3 (stable-diffusion.cpp's documented Wan 2.2 TI2V 5B recipe), 24 fps,
// 832×480 for size auto, WebM.
var FastWanPreset = sdcpp.VideoPreset{Steps: 3, TxtCfg: 1, FlowShift: 3, SampleMethod: "euler", Scheduler: "discrete",
	FPS: 24, Width: 832, Height: 480, OutputFormat: sdcpp.FormatWebM, OutputCompression: 90}

// FastWan22TI2V5B is FastWan 2.2 TI2V 5B q8_0 with the umt5-xxl Q8_0
// encoder and the taew2_2 decoder, pinned by the video addendum's model
// table (metadata from the Hugging Face and GitHub APIs on 2026-10-01).
var FastWan22TI2V5B = ModelSet{
	Modality: router.ProfileVideo,
	Name:     "fastwan2.2-ti2v-5b",
	Review:   VideoReview,
	// Without flash attention the diffusion model's attention at
	// 1280x704x121 passed 87 GB of commit and ran the device out of memory;
	// with it and a tiled decode the run peaked at 32.8 GB
	// (research/live-runs/2026-10-01.md, runs 3b and 3d).
	Options:    []string{"--diffusion-fa", "--vae-tiling"},
	Preset:     FastWanPreset,
	Sizes:      [][2]int{{832, 480}, {480, 832}, {1280, 704}, {704, 1280}},
	MaxFrames:  121,
	MaxFPS:     30,
	FirstFrame: FirstFrameOptional,
	Files: []VideoModelFile{
		{Name: "FastWan2.2-TI2V-5B-q8_0.gguf", Role: RoleDiffusionModel, Size: 5412844128,
			SHA256: "b62f50ff87c4dfa2910c6883d45015e05b709366581698b302e259e7f25c9208",
			Source: "https://huggingface.co/Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF", Revision: "3e8fe5537b1200654868aa24ea8d0f4012fb3a1e", License: "Apache-2.0"},
		umt5XXLEncoderQ8, taew22,
	},
}

// umt5XXLEncoderQ8 is the umt5-xxl encoder both Wan 2.2 TI2V 5B sets pass
// with --t5xxl (video addendum's model table).
var umt5XXLEncoderQ8 = VideoModelFile{Name: "umt5-xxl-encoder-Q8_0.gguf", Role: RoleT5XXL, Size: 6043068256,
	SHA256: "2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc",
	Source: "https://huggingface.co/city96/umt5-xxl-encoder-gguf", Revision: "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7", License: "Apache-2.0"}

// taew22 is the tiny Wan 2.2 autoencoder both sets pass with --tae. Its
// SHA-256 was recorded on 2026-10-01 from the owner-approved download whose
// Git blob SHA-1 matched the publisher's commit.
var taew22 = VideoModelFile{Name: "taew2_2.safetensors", Role: RoleTAE, Size: 22848048,
	SHA256:      "b84609b2a133d48434bd9636bfcb44bf05168dc436e2d3cecf26256faa1f5325",
	GitBlobSHA1: "9d0ef19504c0b918eb6a8efea1ed8596cf666400",
	Source:      "https://github.com/madebyollin/taehv/blob/011dfc2112197741c540e0bdd5b7b67bcc930771/safetensors/taew2_2.safetensors",
	Revision:    "011dfc2112197741c540e0bdd5b7b67bcc930771", License: "MIT"}

// HummingbirdPreset is AMD's Hummingbird-XT recipe as sd-server master-843
// runs it: three steps of the lcm sampler, which re-noises between steps as
// AMD's DMD backward simulation does, at guidance 1, on AMD's own sigma
// table (1, 0.9677, 0.9091: shift 10 at timesteps 1000, 750, 500;
// infer/run_i2v.sh at 929e90a2), 16 fps, 512x512, WebM. FlowShift is AMD's
// shift and goes unused beside the table.
var HummingbirdPreset = sdcpp.VideoPreset{Steps: 3, TxtCfg: 1, FlowShift: 10, SampleMethod: "lcm", Scheduler: "lcm",
	FPS: 16, Width: 512, Height: 512, OutputFormat: sdcpp.FormatWebM, OutputCompression: 90,
	Sigmas: []float64{1, 0.967742, 0.909091, 0}}

// HummingbirdXTI2V is AMD's Hummingbird-XT image-to-video transformer, the
// one a showcase app's Idea Clip runs, read where ASUS's AI store keeps it, with
// OA's pinned umt5-xxl encoder and the taew2_2 decoder (TurboVAED needs a
// PyTorch engine), under the file review hummingbirdReview names and AMD's
// Responsible AI Use Policy.
var HummingbirdXTI2V = ModelSet{
	Modality: router.ProfileVideo,
	Name:     "hummingbird-xt-i2v",
	Review:   hummingbirdReview,
	// Flash attention as for FastWan; 512x512 decodes without tiling.
	Options:    []string{"--diffusion-fa"},
	Preset:     HummingbirdPreset,
	Sizes:      [][2]int{{512, 512}},
	MaxFrames:  81,
	MaxFPS:     16,
	FirstFrame: FirstFrameRequired,
	UsePolicy: UsePolicy{Name: "AMD Responsible AI Use Policy", License: "Open RAIL-MS",
		URL: "https://github.com/AMD-AGI/HummingbirdXT/blob/929e90a26c2d023c89f4428aa43869c88817a55e/NOTICES"},
	Files: []VideoModelFile{
		{Name: "diffusion_pytorch_model_i2v.safetensors", Role: RoleDiffusionModel, Size: 9999659672,
			SHA256: "6937e10a78a130d5f3a4d44705db476d98af5932b3cad1e011180294ca2b8291",
			Source: "https://huggingface.co/amd/HummingbirdXT", Revision: "4d3bd2e3a8c96a189ed158ab74b575ec6a424d2c", License: "Apache-2.0",
			Locators: []string{"hummingbird/HM_2.2_5B/transformer_20251218/diffusion_pytorch_model_i2v.safetensors",
				"hm_2.2_5B/diffusion_pytorch_model.safetensors"}},
		umt5XXLEncoderQ8, taew22,
	},
}

// LTXReview is the launch review of LTX-2.5 on master-843, whose amendment
// 1 admits the set in this provider.
const LTXReview = "research/security-reviews/stable-diffusion.cpp-master-843-462d675-ltx-addendum.md"

// Hugging Face revisions of the LTX-2.5 files: the third-party Q8_0
// transformer and Lightricks' own repository, which is gated (a person's
// Hugging Face credential through OA credentials downloads it).
const (
	ltxGGUFRevision       = "9a5c1bed3ff27b5e5d055fc04e3ae884381c2343"
	ltxLightricksRevision = "5e6e71018ee1756ed329b697a7b4aedc934dfce9"
	ltxLicense            = "LTX-2 Community License"
)

// LTXUpscaler is the LTX-2.5 latent upscaler's name inside its folder.
const LTXUpscaler = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0"

// LTXDistilledSigmas is Lightricks' distilled sigma table for eight steps,
// and LTXRefineSigmas its stage-2 table for the three refine steps at the
// upscaled size (research/live-runs/2026-10-02.md, phase 3).
var (
	LTXDistilledSigmas = []float64{1, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0}
	LTXRefineSigmas    = []float64{0.909375, 0.725, 0.421875, 0}
)

// LTXPreset is the LTX-2.5 distilled recipe as research run 3c and 3d ran
// it: eight Euler steps at guidance 1 on the distilled sigma table, flow
// shift 2.37 (master-843's LTX default, which the runs used by passing
// none), 24 fps, WebM with the audio track. The quick preset is 512x512,
// the size auto reads (25 frames in 160 s). The quality preset is the
// two-stage 1280x704: generated at 640x352, upscaled x2 in latent space
// and refined three steps (121 frames in 903 s).
var LTXPreset = sdcpp.VideoPreset{Steps: 8, TxtCfg: 1, FlowShift: 2.37, SampleMethod: "euler", Scheduler: "ltx2",
	FPS: 24, Width: 512, Height: 512, OutputFormat: sdcpp.FormatWebM, OutputCompression: 90,
	Sigmas: LTXDistilledSigmas,
	Refine: []sdcpp.VideoRefine{{Width: 1280, Height: 704, Upscaler: LTXUpscaler, Steps: 3, Sigmas: LTXRefineSigmas}}}

// LTXGemmaQ8 is the LTX-2.5 Gemma 4 text encoder in Q8_0. The BF16 file
// aborts master-843 on Vulkan (its embedding table exceeds one Vulkan
// buffer; LTX addendum condition 3a). This file is the pinned sd-cli's
// `-M convert --type q8_0` of Lightricks' BF16 encoder, which Source and
// Revision name; it was converted on 2026-10-02 in 109 s on the CPU.
var LTXGemmaQ8 = VideoModelFile{Name: "gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf", Role: RoleLLM, Size: 15043601968,
	SHA256:   "0acd76d05ecf2c81a13d9b11885d4478a5c084cdc1a7841304a5063fe91cbe65",
	Source:   "https://huggingface.co/Lightricks/LTX-2.5/resolve/" + ltxLightricksRevision + "/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
	Revision: ltxLightricksRevision, License: ltxLicense}

// LTXGemmaBF16 is the Lightricks BF16 encoder LTXGemmaQ8 is converted from.
var LTXGemmaBF16 = VideoModelFile{Name: "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", Role: RoleLLM, Size: 26263858182,
	SHA256:   "ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1",
	Source:   LTXGemmaQ8.Source,
	Revision: ltxLightricksRevision, License: ltxLicense}

// LTX25 is LTX-2.5 distilled, video with sound, on master-843 (LTX
// addendum and its amendment 1). Each file is pinned by size and SHA-256:
// the transformer's equals its LFS SHA-256 at the GGUF revision, and each
// Lightricks file's LFS pointer rebuilt from its SHA-256 and size equals
// the pointer blob at Lightricks' revision.
var LTX25 = ModelSet{
	Modality: router.ProfileVideo,
	Name:     "ltx-2.5",
	Title:    "LTX-2.5 (video with sound)",
	Review:   LTXReview,
	// Flash attention in the transformer, and a decode tiled in space and
	// time: research runs 3c and 3d.
	Options:    []string{"--diffusion-fa", "--vae-tiling", "--temporal-tiling"},
	Preset:     LTXPreset,
	Sizes:      [][2]int{{512, 512}, {1280, 704}},
	MaxFrames:  121,
	MaxFPS:     24,
	FirstFrame: FirstFrameNone,
	FrameStep:  8,
	// Run 3d peaked at 52.4 GB of engine commit; the limit leaves about
	// 20 percent above it.
	PeakBytes:   53 << 30,
	MemoryLimit: 64 << 30,
	UsePolicy: UsePolicy{Name: "LTX-2 Community License Agreement", License: ltxLicense,
		URL: "https://huggingface.co/Lightricks/LTX-2.5/blob/" + ltxLightricksRevision + "/README.md"},
	// Research runs 3c and 3d (research/live-runs/2026-10-02.md): the quick
	// preset and the two-stage quality preset.
	Timings: []VideoTiming{{Width: 512, Height: 512, Frames: 25, Seconds: 160}, {Width: 1280, Height: 704, Frames: 121, Seconds: 903}},
	Files: []VideoModelFile{
		{Name: "ltx-2.5-22b-distilled-transformer-Q8_0.gguf", Role: RoleDiffusionModel, Size: 23604666752,
			SHA256:   "e268b018768e00fa987c128d76384f487f9cf2ac3e3bddb077b979224ded467a",
			Source:   "https://huggingface.co/vantagewithai/LTX-2.5-GGUF/resolve/" + ltxGGUFRevision + "/distilled/ltx-2.5-22b-distilled-transformer-Q8_0.gguf",
			Revision: ltxGGUFRevision, License: ltxLicense},
		LTXGemmaQ8,
		{Name: "ltx-2.5-video-vae-conv-bf16.safetensors", Role: RoleVAE, Size: 1452269922,
			SHA256:   "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d",
			Source:   "https://huggingface.co/Lightricks/LTX-2.5/resolve/" + ltxLightricksRevision + "/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
			Revision: ltxLightricksRevision, License: ltxLicense},
		{Name: "ltx-2.5-audio-vae-bf16.safetensors", Role: RoleAudioVAE, Size: 364866540,
			SHA256:   "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5",
			Source:   "https://huggingface.co/Lightricks/LTX-2.5/resolve/" + ltxLightricksRevision + "/vae/ltx-2.5-audio-vae-bf16.safetensors",
			Revision: ltxLightricksRevision, License: ltxLicense},
		{Name: LTXUpscaler + ".safetensors", Role: RoleUpscaler, Size: 995778752,
			SHA256:   "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8",
			Source:   "https://huggingface.co/Lightricks/LTX-2.5/resolve/" + ltxLightricksRevision + "/latent_upscale_models/" + LTXUpscaler + ".safetensors",
			Revision: ltxLightricksRevision, License: ltxLicense},
	},
}

// Derived is the file a set's file is made from when no publisher serves
// it, and whether there is one: LTX-2.5's Q8_0 encoder is converted from
// Lightricks' BF16 encoder by the pinned sd-cli.
func Derived(f VideoModelFile) (VideoModelFile, bool) {
	if f.SHA256 == LTXGemmaQ8.SHA256 {
		return LTXGemmaBF16, true
	}
	return VideoModelFile{}, false
}

// DisplayTitle is the set's title, or its name.
func (s ModelSet) DisplayTitle() string {
	if s.Title != "" {
		return s.Title
	}
	return s.Name
}

// LeaseBytes is what the set's lease asks for: the measured peak, or the
// files' size where no peak is recorded or the files are larger.
func (s ModelSet) LeaseBytes() int64 { return max(s.Size(), s.PeakBytes) }

// Size is the set's total size, the lease's admission estimate.
func (s ModelSet) Size() int64 {
	var n int64
	for _, f := range s.Files {
		n += f.Size
	}
	return n
}

// File is the file of the set passed with role.
func (s ModelSet) File(role string) (VideoModelFile, bool) {
	for _, f := range s.Files {
		if f.Role == role {
			return f, true
		}
	}
	return VideoModelFile{}, false
}

// valid refuses a set that cannot be enforced as written.
func (s ModelSet) Valid() error {
	if s.Name == "" || len(s.Files) == 0 {
		return errors.New("the model set names no files")
	}
	if err := validFiles(s.Name, s.Files); err != nil {
		return err
	}
	roles := map[string]bool{}
	for _, f := range s.Files {
		if roles[f.Role] {
			return fmt.Errorf("the model set names two files for %s", f.Role)
		}
		roles[f.Role] = true
	}
	switch s.Modality {
	case router.ProfileVideo:
		return s.ValidVideo(roles)
	case router.ProfileImage:
		if len(roles) != len(imageSetRoles) {
			return errors.New("the picture set's roles are not a transformer, a text encoder and a VAE")
		}
		for _, r := range imageSetRoles {
			if !roles[r] {
				return fmt.Errorf("the picture set has no %s file", r)
			}
		}
		return nil
	}
	return fmt.Errorf("the model set's modality %q is neither image nor video", s.Modality)
}

// validVideo refuses a video set that cannot be enforced as written.
func (s ModelSet) ValidVideo(roles map[string]bool) error {
	known := false
	for _, want := range setRoles {
		match := len(want) == len(roles)
		for _, role := range want {
			match = match && roles[role]
		}
		known = known || match
	}
	if !known {
		return errors.New("the video model set's roles are neither Wan's nor LTX's")
	}
	if len(s.Preset.Refine) > 0 {
		upscaler, ok := s.File(RoleUpscaler)
		if !ok {
			return errors.New("the video model set's two-stage preset has no upscaler file")
		}
		for _, r := range s.Preset.Refine {
			if r.Upscaler+filepath.Ext(upscaler.Name) != upscaler.Name || filepath.Ext(upscaler.Name) == "" {
				return fmt.Errorf("the refine pass names upscaler %q, not the set's %s", r.Upscaler, upscaler.Name)
			}
			if !slices.Contains(s.Sizes, [2]int{r.Width, r.Height}) {
				return fmt.Errorf("the refine size %dx%d is not one of the set's sizes", r.Width, r.Height)
			}
		}
	} else if roles[RoleUpscaler] {
		return errors.New("the video model set passes an upscaler its preset never names")
	}
	switch s.FrameStep {
	case 0, 4, 8:
	default:
		return fmt.Errorf("the video model set's frame step %d is neither 4 nor 8", s.FrameStep)
	}
	if s.PeakBytes < 0 {
		return errors.New("the video model set's peak is negative")
	}
	options, err := sdcpp.ParseArgs(s.Options)
	if err != nil {
		return fmt.Errorf("the video model set's options: %w", err)
	}
	if _, err := WithSwitches(sdcpp.Args{}, options); err != nil {
		return err
	}
	if err := s.Preset.Validate(); err != nil {
		return err
	}
	if len(s.Sizes) == 0 {
		return errors.New("the video model set takes no size")
	}
	auto := false
	for _, size := range s.Sizes {
		if err := sdcpp.CheckVideoSize(size[0], size[1]); err != nil {
			return err
		}
		auto = auto || size == [2]int{s.Preset.Width, s.Preset.Height}
	}
	if !auto {
		return errors.New("the video model set's preset size is not one of its sizes")
	}
	switch {
	case sdcpp.AlignFramesTo(s.MaxFrames, s.FrameStep) != s.MaxFrames || s.MaxFrames > sdcpp.MaxVideoFrames:
		return fmt.Errorf("the video model set's %d frames is not aligned within the engine's bound", s.MaxFrames)
	case s.MaxFPS < 1 || s.MaxFPS > sdcpp.MaxVideoFPS || s.Preset.FPS > s.MaxFPS:
		return fmt.Errorf("the video model set's rate %d is outside the engine's bound or below its preset", s.MaxFPS)
	}
	switch s.FirstFrame {
	case FirstFrameOptional, FirstFrameRequired, FirstFrameNone:
	default:
		return fmt.Errorf("the video model set's first frame %q is none of optional, required and none", s.FirstFrame)
	}
	if p := s.UsePolicy; p != (UsePolicy{}) && (p.Name == "" || p.License == "" || !strings.HasPrefix(p.URL, "https://")) {
		return fmt.Errorf("the video model set's use policy %+v needs a name, a licence and an https link", p)
	}
	return nil
}

// VideoModelPlaces is the record of where each pinned file of set was
// found, and VideoModelRecord the metadata record its placed proof keeps,
// both in the provider's private state.
func VideoModelPlaces(stateDir string, set ModelSet) string {
	return filepath.Join(stateDir, "models-"+set.Name+".places")
}

// VideoModelRecord is the metadata record of the set's placed files.
func VideoModelRecord(stateDir string, set ModelSet) string {
	return filepath.Join(stateDir, "models-"+set.Name+".files")
}

// VideoEngineRecord is the metadata record of the sd-server folder.
func VideoEngineRecord(stateDir string, pin EnginePin) string {
	return filepath.Join(stateDir, "engine-sd.cpp-"+pin.Release+".files")
}

// PlaceVideoModels finds each pinned file of set through searches, in
// order, and proves it where it lies by size, SHA-256 and, when pinned, Git
// blob SHA-1. It copies nothing (VISION 2026-10-01: OA never copies a model
// for an engine). A candidate whose digest differs is refused and the
// search goes on; a file no search proves is the error, naming each refused
// candidate. The record at places then names where each file was found.
func PlaceVideoModels(ctx context.Context, set ModelSet, searches []ModelSearch, places string) (map[string]string, error) {
	if err := set.Valid(); err != nil {
		return nil, err
	}
	return placeFiles(ctx, set.Files, searches, places)
}

// ReadPlaces reads the record PlaceVideoModels wrote, refusing one that
// names a file of no pin or misses one.
func ReadPlaces(places string, set ModelSet) (map[string]string, error) {
	where, _, err := ReadPlacesOwned(places, set)
	return where, err
}

// ReadPlacesOwned reads the record PlaceVideoModels wrote: where each file
// lies and the owners it may have to be trusted in place.
func ReadPlacesOwned(places string, set ModelSet) (map[string]string, map[string]trustedpath.Owners, error) {
	return readFilePlaces(places, set.Name, set.Files, kindSdCpp)
}

// RecordedSetFolders are the folders directly under root that a recorded
// set uses: one holding a file a places record in state names
// (VideoModelPlaces), or one named as a set of ModelSets is. Only these
// are the model host's set folders; the PyTorch provider records its own.
func RecordedSetFolders(root, state string) ([]string, error) {
	seen := map[string]bool{}
	var out []string
	// One folder named twice is listed once, keyed by file identity
	// (identity.FileKey); a path that is not an existing folder is skipped.
	add := func(dir string) {
		if dir == "" {
			return
		}
		key, err := identity.FileKey(dir)
		if err != nil || seen[key] {
			return
		}
		if info, err := os.Lstat(dir); err == nil && info.IsDir() {
			seen[key] = true
			out = append(out, dir)
		}
	}
	for _, set := range ModelSets {
		add(filepath.Join(root, set.Name))
		if state == "" {
			continue
		}
		where, err := ReadPlaces(VideoModelPlaces(state, set), set)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		for _, p := range where {
			add(SetFolderOf(root, p))
		}
	}
	slices.Sort(out)
	return out, nil
}

// kindSdCpp names the models install kind a refusal points to.
const kindSdCpp = "sdcpp"

// PlacedSetFiles is where an earlier models install found each file of set,
// from its places record in state: file name to path.
func PlacedSetFiles(state string, set ModelSet) (map[string]string, error) {
	return ReadPlaces(VideoModelPlaces(state, set), set)
}
