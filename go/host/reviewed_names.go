package host

// The reviewed pins, model sets and bundled package manifests live in
// package reviewed, which a program reads without the engine host.
import "github.com/openabstractions/abstraction-provider-modelhost/go/reviewed"

var ChatOutput = reviewed.ChatOutput
var DecodeEnginePackage = reviewed.DecodeEnginePackage
var Derived = reviewed.Derived

type EngineBundle = reviewed.EngineBundle
type EnginePin = reviewed.EnginePin
type EnginePinInfo = reviewed.EnginePinInfo

var EngineRecord = reviewed.EngineRecord

type EngineRuntime = reviewed.EngineRuntime

var FastWan22TI2V5B = reviewed.FastWan22TI2V5B
var FastWanPreset = reviewed.FastWanPreset

const GPUFamily = reviewed.GPUFamily

var HummingbirdPreset = reviewed.HummingbirdPreset
var HummingbirdXTI2V = reviewed.HummingbirdXTI2V
var KitPin = reviewed.KitPin
var LTX25 = reviewed.LTX25
var LTXDistilledSigmas = reviewed.LTXDistilledSigmas
var LTXGemmaBF16 = reviewed.LTXGemmaBF16
var LTXGemmaQ8 = reviewed.LTXGemmaQ8
var LTXPreset = reviewed.LTXPreset
var LTXRefineSigmas = reviewed.LTXRefineSigmas

const LTXUpscaler = reviewed.LTXUpscaler

var LaunchedEngineBindings = reviewed.LaunchedEngineBindings
var ManifestRole = reviewed.ManifestRole

type ModelSet = reviewed.ModelSet

var ModelSetFor = reviewed.ModelSetFor
var ModelSetNamed = reviewed.ModelSetNamed
var ModelSets = reviewed.ModelSets
var ModelSetsFor = reviewed.ModelSetsFor
var OAVideoBuild = reviewed.OAVideoBuild

const OutputProfileKey = reviewed.OutputProfileKey

var PackageOutput = reviewed.PackageOutput
var PackagePart = reviewed.PackagePart
var PackagePin = reviewed.PackagePin
var PinnedEngine = reviewed.PinnedEngine
var PinnedOAVideoEngine = reviewed.PinnedOAVideoEngine
var PinnedVideoEngine = reviewed.PinnedVideoEngine
var PlaceVideoModels = reviewed.PlaceVideoModels
var PlacedSetFiles = reviewed.PlacedSetFiles
var ReadEnginePackage = reviewed.ReadEnginePackage
var RecordedEngine = reviewed.RecordedEngine
var RecordedRoot = reviewed.RecordedRoot
var RecordedSetFolders = reviewed.RecordedSetFolders

const RoleAudioVAE = reviewed.RoleAudioVAE
const RoleDiffusionModel = reviewed.RoleDiffusionModel
const RoleLLM = reviewed.RoleLLM
const RoleT5XXL = reviewed.RoleT5XXL
const RoleTAE = reviewed.RoleTAE
const RoleUpscaler = reviewed.RoleUpscaler
const RoleVAE = reviewed.RoleVAE

var SetEntryRole = reviewed.SetEntryRole

type VideoBuild = reviewed.VideoBuild

var VideoEngineRecord = reviewed.VideoEngineRecord
var VideoModelPlaces = reviewed.VideoModelPlaces
var VideoModelRecord = reviewed.VideoModelRecord

type VideoTiming = reviewed.VideoTiming

var WithSwitches = reviewed.WithSwitches
var ZImageTurbo = reviewed.ZImageTurbo

var withSwitches = reviewed.WithSwitches

var buildPin = reviewed.BuildPin

var packagePlatform = reviewed.PackagePlatform

var readPlaces = reviewed.ReadPlaces

var bundledPackage = reviewed.BundledPackage

const oaMediaPackage = reviewed.OAMediaPackage

const chatPackage = reviewed.ChatPackage

const manifestFile = reviewed.ManifestFile

const oaVideoPackage = reviewed.OAVideoPackage

var packageReason = reviewed.PackageReason

var readPlacesOwned = reviewed.ReadPlacesOwned

const videoPackage = reviewed.VideoPackage

const videoReview = reviewed.VideoReview

var bundledPackages = reviewed.BundledPackages

const chatContract = reviewed.ChatContract

const videoContract = reviewed.VideoContract

const ltxReview = reviewed.LTXReview
