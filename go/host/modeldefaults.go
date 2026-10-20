package host

import (
	"context"
	"crypto/sha256"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-provider-kit/go/modelplace"
	"github.com/openabstractions/abstraction-storage-over-local-stores/go/gguf"

	modelwire "github.com/openabstractions/abstraction-model/go/abstraction/model/api"
	modelservice "github.com/openabstractions/abstraction-model/go/service"
	content "github.com/openabstractions/abstraction-storage/go/abstraction/storage/content"
)

// contentProver is optional on Source. Existing source implementations retain
// their behavior; a proof is current hashed evidence for the exact binding.
type contentProver interface {
	ContentProof(string, string) (content.Object, bool)
}

func (h *Host) modelEngine(model Model, object Object) Engine {
	return h.modelEngines(model, object)[0]
}

// modelEngines is model's launch for object, then the smaller launches the
// same curated model can run instead, largest first: the planned context in
// fewer resident slots, down to one. The holder loads the largest that fits
// what is free. The context per conversation never drops:
// that is the person's choice. A model without a context plan has one launch.
func (h *Host) modelEngines(model Model, object Object) []Engine {
	engine := h.options.Engine
	engine.Arguments = slices.Clone(engine.Arguments)
	engine.modelPin = nil
	engine.modelRecord = ""
	engine.promptModel = ""
	// An explicit private provider recipe (including inert test probes) keeps
	// its forecast. Production chat engines always receive a data profile.
	profiled := engine.cache == nil
	if !engine.Embeddings && profiled {
		cache := profileCache("default", engine.Arguments, 0)
		engine.cache = &cache
	}
	if model.Content != nil {
		engine.modelPin = &programfiles.Placed{Size: model.Content.Size, SHA256: model.Content.SHA256,
			Owners: modelplace.FolderSearch(filepath.Dir(object.Path)).Owners()}
		id := sha256.Sum256([]byte(model.Store + "/" + model.Object))
		engine.modelRecord = filepath.Join(filepath.Dir(engine.Record), "models", fmt.Sprintf("gguf-%x.json", id[:]))
		engine.promptModel = model.Content.SHA256 + ":" + strconv.FormatInt(model.Content.Size, 10)
	} else if proof, ok := h.contentProof(model, object); ok {
		engine.promptModel = strings.TrimPrefix(proof.Digest, "sha256:") + ":" + strconv.FormatInt(proof.Size, 10)
	}
	if engine.Embeddings {
		return []Engine{engine}
	}
	parts := launchParts(engine, h.fileParts(object.Path))
	entry, curated := h.curatedEntry(model, object)
	if !curated {
		engine.Arguments = fileArguments(engine.Arguments, parts)
		return []Engine{engine}
	}
	plan := h.contextPlan(entry, profiled)
	engines := []Engine{planEngine(engine, entry, parts, plan, profiled)}
	// The plan with the smaller RAM prompt cache comes before fewer slots,
	// and every smaller plan keeps that cache.
	if lower, ok := smallerCache(engines[0], entry.Family, profiled); ok {
		engines = append(engines, lower)
	}
	for _, smaller := range smallerPlans(entry.Family, plan) {
		e := planEngine(engine, entry, parts, smaller, profiled)
		if lower, ok := smallerCache(e, entry.Family, profiled); ok {
			e = lower
		}
		engines = append(engines, e)
	}
	return engines
}

// curatedEntry is the catalogue entry object is, by current hashed content
// evidence: its digest and size. False for a source without evidence, stale
// evidence, or a file no entry names.
func (h *Host) curatedEntry(model Model, object Object) (modelwire.FitEntry, bool) {
	proof, ok := h.contentProof(model, object)
	if !ok {
		return modelwire.FitEntry{}, false
	}
	// The existing model-owned parser returns curated entries even when a
	// zero pool fits none. This is an in-process metadata read, with no IPC.
	fit := modelservice.FitCatalog(context.Background(), modelwire.CatalogUseCode, modelservice.CatalogSources{
		Pool:   func(context.Context) (int64, error) { return 0, nil },
		Served: func(context.Context, string) ([]modelservice.ServedFamily, error) { return nil, nil },
	})
	for _, entry := range fit.Entries {
		if entry.Digest == proof.Digest && entry.DownloadBytes == proof.Size {
			return entry, true
		}
	}
	if entry, ok := modelservice.CatalogEntry(proof.Digest, proof.Size); ok {
		return entry, true
	}
	return modelwire.FitEntry{}, false
}

// contentProof is the source's current hashed evidence for object, the
// file model binds: false for a source without evidence, stale or partial
// evidence, or evidence for another file or size.
func (h *Host) contentProof(model Model, object Object) (content.Object, bool) {
	prover, ok := h.options.Source.(contentProver)
	if !ok {
		return content.Object{}, false
	}
	proof, current := prover.ContentProof(model.Store, model.Object)
	if !current || proof.Evidence != content.EvidenceHashed || proof.Partial || proof.Modified == "" || proof.Size != object.Size ||
		proof.Locator != object.Locator || !strings.HasPrefix(proof.Digest, "sha256:") {
		return content.Object{}, false
	}
	return proof, true
}

// planEngine is engine launched at plan: its context arguments, its cache
// profile for the plan's slots and the plan it records.
func planEngine(engine Engine, entry modelwire.FitEntry, parts gguf.Facts, plan enginePlan, profiled bool) Engine {
	engine.Arguments = planArguments(slices.Clone(engine.Arguments), entry, parts, plan)
	if plan.family != "" {
		engine.contextLoad = &plan
	}
	if profiled {
		resident := residentPlanSlots(entry.Family, plan, engine.Arguments)
		cache := profileCache(entry.Family, engine.Arguments, resident)
		cache.residentSlots = resident
		engine.cache = &cache
	}
	return engine
}

// smallerCache is engine with its family's smaller RAM prompt cache, for a
// launch whose free memory does not hold the full cache. ok is false when
// the profile names none.
func smallerCache(engine Engine, family string, profiled bool) (Engine, bool) {
	ram := profileForFamily(family).RAMMinMiB
	if !profiled || engine.cache == nil || ram <= 0 || ram >= engine.cache.ramMiB {
		return engine, false
	}
	cache := engine.cache.withRAM(ram)
	engine.cache = &cache
	return engine, true
}

// smallerPlans are the loads below plan that keep the model serving at
// plan's context, largest first: one fewer resident slot each, down to one.
// Each carries its own memory need. A plan without a family, or without a
// known need, has none.
func smallerPlans(family string, plan enginePlan) []enginePlan {
	if plan.family == "" || plan.need <= 0 {
		return nil
	}
	var out []enginePlan
	for slots := plan.slots - 1; slots >= 1; slots-- {
		need, ok := modelservice.ContextNeed(family, plan.context, slots)
		if !ok || need >= plan.need {
			continue
		}
		smaller := plan
		smaller.slots, smaller.need = slots, need
		out = append(out, smaller)
	}
	return out
}

// enginePlan is a curated model's context plan as the adapter maps it:
// context tokens for each of slots resident conversations. Slots zero keeps
// the engine's automatic slots with context as the whole window.
type enginePlan struct {
	context int64
	slots   int
	// family names the planned family, empty for no plan; smaller is the
	// next smaller per-conversation size that fits, zero for none: the size
	// a load that did not fit offers the person (offerSmallerContext).
	family  string
	smaller int64
	// need is the model owner's memory for this plan: weights, the KV of
	// context × slots tokens, the startup residual and the margin
	// (modelservice.ContextNeed). The load leases it. Zero when unknown.
	need int64
	// sizes are the per-conversation sizes the machine fits, smallest first.
	sizes []int64
}

// contextPlan resolves entry's plan when its engine profile declares how the
// engine splits context across slots: the model
// owner's PlanContext from this machine's memory and the person's chosen
// size. A private recipe or a profile without slot_context keeps the use's
// context in the engine's automatic slots.
func (h *Host) contextPlan(entry modelwire.FitEntry, profiled bool) enginePlan {
	profile := profileForFamily(entry.Family)
	if !profiled || profile.SlotContext == "" {
		return enginePlan{context: entry.Context}
	}
	var capacity, chosen int64
	if h.options.Capacity != nil {
		capacity = h.options.Capacity(context.Background())
	}
	if h.options.ContextChoice != nil {
		chosen = h.options.ContextChoice(context.Background(), entry.Family)
	}
	plan, ok := modelservice.PlanContext(entry.Family, capacity, chosen)
	if !ok {
		return enginePlan{context: entry.Context}
	}
	out := enginePlan{context: plan.Context, slots: plan.Slots, family: entry.Family, need: plan.NeedBytes, sizes: plan.Sizes}
	if need, ok := modelservice.ContextNeed(entry.Family, out.context, max(out.slots, 1)); ok {
		out.need = need
	}
	for _, size := range plan.Sizes {
		if size < plan.Context {
			out.smaller = size
		}
	}
	return out
}

// engineWindow is the engine's whole context for plan under the family's
// slot_context: each divided slot holds an equal share.
func engineWindow(family string, plan enginePlan) (int64, bool) {
	if plan.slots <= 0 || profileForFamily(family).SlotContext != slotContextDivided {
		return plan.context, plan.context > 0
	}
	if plan.context <= 0 || plan.context > math.MaxInt64/int64(plan.slots) {
		return 0, false
	}
	return plan.context * int64(plan.slots), true
}

func curatedModelArguments(configured []string, entry modelwire.FitEntry, parts gguf.Facts) []string {
	h := &Host{}
	return planArguments(configured, entry, parts, h.contextPlan(entry, true))
}

// planArguments maps plan onto llama.cpp's --ctx-size and --parallel. An
// operator's explicit --parallel, --ctx-size or --kv-unified that disagrees
// with the plan keeps the operator's whole choice and drops the resident
// slots; without their own --ctx-size each conversation still gets the
// plan's context. The table and draft settings follow parts, what the
// model's own file holds.
func planArguments(configured []string, entry modelwire.FitEntry, parts gguf.Facts, plan enginePlan) []string {
	args, err := EngineArguments(configured)
	if err != nil {
		return slices.Clone(configured)
	}
	flags := map[string]bool{}
	values := map[string]string{}
	for i := 0; i < len(args); i++ {
		flags[args[i]] = true
		if engineFlags[args[i]].value != nil {
			values[args[i]] = args[i+1]
			i++
		}
	}
	window, ok := engineWindow(entry.Family, plan)
	resident := ok && plan.slots > 0
	if flags["--parallel"] && values["--parallel"] != strconv.Itoa(plan.slots) {
		resident = false
	}
	if flags["--kv-unified"] {
		resident = false
	}
	if resident && flags["--ctx-size"] && values["--ctx-size"] != strconv.FormatInt(window, 10) {
		resident = false
	}
	if !resident {
		// The operator's slots still serve the plan's per-conversation
		// context: each divided slot holds a share of --ctx-size.
		window = plan.context
		if n, err := strconv.Atoi(values["--parallel"]); err == nil && n > 1 && !flags["--kv-unified"] &&
			profileForFamily(entry.Family).SlotContext == slotContextDivided && window <= math.MaxInt64/int64(n) {
			window *= int64(n)
		}
	}
	if window > 0 && !flags["--ctx-size"] {
		args = append(args, "--ctx-size", strconv.FormatInt(window, 10))
	}
	if resident && !flags["--parallel"] {
		args = append(args, "--parallel", strconv.Itoa(plan.slots))
	}
	return partArguments(args, flags, parts)
}

// launchParts is parts as engine's launch can use them. A launch that
// borrows its model reads a row table from the loan only on a build whose
// package states it (EnginePin.LazyLoan); b13171-oa.1 exits after loading a
// lent model with --lazy-mode on. Such a launch keeps the table resident.
func launchParts(engine Engine, parts gguf.Facts) gguf.Facts {
	if parts.RowTable && engine.Pin.Loans && engine.Borrowing != nil && !engine.Pin.LazyLoan {
		parts.RowTable = false
	}
	return parts
}

// fileArguments is configured with the table and draft settings the model
// file's parts call for: a launch of a file no catalogue entry names.
func fileArguments(configured []string, parts gguf.Facts) []string {
	args, err := EngineArguments(configured)
	if err != nil {
		return slices.Clone(configured)
	}
	flags := map[string]bool{}
	for i := 0; i < len(args); i++ {
		flags[args[i]] = true
		if engineFlags[args[i]].value != nil {
			i++
		}
	}
	return partArguments(args, flags, parts)
}

// partArguments adds to args the table and draft settings parts call for,
// except those the operator's own flags set.
func partArguments(args []string, flags map[string]bool, parts gguf.Facts) []string {
	// Provider-owned optimization for a file with its own MTP draft
	// layer. The file's
	// header decides: a fine-tune of the same family may ship without the
	// layer. No store supplies flags. An explicit speculation mode keeps its
	// entire operator choice.
	if parts.DraftLayers > 0 && !flags["--spec-type"] {
		args = append(args, "--spec-type", "draft-mtp")
		if !flags["--spec-draft-n-max"] {
			args = append(args, "--spec-draft-n-max", "3")
		}
	}
	// A per-layer token table (Qwen4's n-gram table, 20.5B values) is read
	// row by row from the model's mapping. llama.cpp's automatic mode keeps
	// it resident under --load-mode none on a device without mmap support,
	// such as the Radeon 8060S. An operator's own --lazy-mode keeps their
	// choice.
	if parts.RowTable && !flags["--lazy-mode"] {
		args = append(args, "--lazy-mode", "on")
	}
	return args
}

// residentPlanSlots is plan's slots when the final arguments carry exactly
// its --parallel and --ctx-size pair without unified KV, and zero otherwise.
// Only that pair activates provider slot affinity.
func residentPlanSlots(family string, plan enginePlan, configured []string) int {
	window, ok := engineWindow(family, plan)
	if plan.slots <= 0 || !ok {
		return 0
	}
	args, err := EngineArguments(configured)
	if err != nil {
		return 0
	}
	values := map[string]string{}
	for i := 0; i < len(args); i++ {
		if args[i] == "--kv-unified" {
			return 0
		}
		if engineFlags[args[i]].value != nil {
			values[args[i]] = args[i+1]
			i++
		}
	}
	if values["--parallel"] != strconv.Itoa(plan.slots) || values["--ctx-size"] != strconv.FormatInt(window, 10) {
		return 0
	}
	return plan.slots
}
