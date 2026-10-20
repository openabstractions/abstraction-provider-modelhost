package host

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	modelwire "github.com/openabstractions/abstraction-model/go/abstraction/model/api"
	modelservice "github.com/openabstractions/abstraction-model/go/service"
	res "github.com/openabstractions/abstraction-resource/go/client"
	"github.com/openabstractions/abstraction-resource/go/holder"
	content "github.com/openabstractions/abstraction-storage/go/abstraction/storage/content"
)

func profileCatalog(use modelwire.CatalogUse) modelwire.FitResult {
	return modelservice.FitCatalog(context.Background(), use, modelservice.CatalogSources{Pool: func(context.Context) (int64, error) { return 0, nil }, Served: func(context.Context, string) ([]modelservice.ServedFamily, error) { return nil, nil }})
}

// profileEntry is the catalogue's Qwen3.6 35B entry for use. The adapter
// fixtures below encode its size and profile numbers; Qwen4 35B ranks first
// and has its own defaults test.
func profileEntry(t testing.TB, use modelwire.CatalogUse) modelwire.FitEntry {
	t.Helper()
	return familyEntry(t, use, contextFamily)
}

func familyEntry(t testing.TB, use modelwire.CatalogUse, family string) modelwire.FitEntry {
	t.Helper()
	for _, e := range profileCatalog(use).Entries {
		if e.Family == family {
			return e
		}
	}
	t.Fatalf("no %s entry for %v", family, use)
	return modelwire.FitEntry{}
}

// The production profile keeps the model's trained context in non-unified
// resident slots; with the machine's memory unknown that is one slot. A file
// with no draft layer and no per-layer table starts with neither setting.
func TestEngineProfileProductionArgumentsGolden(t *testing.T) {
	testEngineProfileArgumentsGolden(t, contextFamily, true, 0)
}

// Qwen4 35B, the default, starts like Qwen3.6; its file's draft layer gives
// MTP drafting and its per-layer table is read on demand.
func TestEngineProfileQwen4ArgumentsGolden(t *testing.T) {
	testEngineProfileArgumentsGolden(t, "qwen4-35b-a3b", true, partsTable|partsDraft)
}

// A profile without resident slots keeps the engine's automatic slots.
func TestEngineProfileAutomaticSlotsArgumentsGolden(t *testing.T) {
	testEngineProfileArgumentsGolden(t, contextFamily, false, partsDraft)
}

func TestEngineProfileProductionKeepsTwoResidentSlots(t *testing.T) {
	p := engineProfiles["qwen3.6-35b-a3b"]
	plan, _ := modelservice.PlanContext("qwen3.6-35b-a3b", 128<<30, 0)
	if p.SlotContext != slotContextDivided || plan.Slots != 2 || plan.Context != 262144 {
		t.Fatalf("production resident profile %+v", p)
	}
}

// The adapter maps the model owner's plan onto llama.cpp flags from profile
// data: divided slots multiply --ctx-size by --parallel.
func TestEngineProfileAdapterFollowsContextPlan(t *testing.T) {
	entry := profileEntry(t, modelwire.CatalogUseCode)
	model := Model{Store: "fixture", Object: "weights"}
	object := Object{Locator: "weights.gguf", Size: entry.DownloadBytes}
	proof := content.Object{Locator: object.Locator, Size: object.Size, Modified: "current", Digest: entry.Digest, Evidence: content.EvidenceHashed}
	value := func(args []string, flag string) string {
		for i := 0; i+1 < len(args); i++ {
			if args[i] == flag {
				return args[i+1]
			}
		}
		return ""
	}
	// One checkpoint is 64 MiB plus 2080 bytes for each token of its slot,
	// and a slot's checkpoints stay within 4 GiB at its full context.
	for _, tc := range []struct {
		name                string
		capacity            int64
		chosen              int64
		ctx, parallel       string
		resident, cache     int
		checkpoints, ramMiB string
	}{
		// A 128 GB gfx1151 machine: Automatic is the trained 262144 tokens in
		// each of two slots. A 584-MiB checkpoint keeps 7 under the cap.
		{"automatic-large", 128 << 30, 0, "524288", "2", 2, 1536 + 7*2*584, "7", "1536"},
		// 262144 fits once and not twice: raising context drops to one slot.
		{"chosen-one-slot", 36 << 30, 262144, "262144", "1", 1, 1536 + 7*584, "7", "1536"},
		{"chosen-two-slots", 36 << 30, 131072, "262144", "2", 2, 1536 + 12*2*324, "12", "1536"},
		// Unknown memory serves the trained context in one slot (ruling BB).
		{"unknown-memory", 0, 0, "262144", "1", 1, 1536 + 7*584, "7", "1536"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var asked string
			h := &Host{options: Options{Source: defaultProofSource{proof: proof, current: true},
				Capacity:      func(context.Context) int64 { return tc.capacity },
				ContextChoice: func(_ context.Context, family string) int64 { asked = family; return tc.chosen }}}
			engine := h.modelEngine(model, object)
			if asked != entry.Family {
				t.Fatalf("choice read for %q", asked)
			}
			if got := value(engine.Arguments, "--ctx-size"); got != tc.ctx {
				t.Fatalf("--ctx-size %s, want %s: %v", got, tc.ctx, engine.Arguments)
			}
			if got := value(engine.Arguments, "--parallel"); got != tc.parallel {
				t.Fatalf("--parallel %s, want %s: %v", got, tc.parallel, engine.Arguments)
			}
			recipe := engine.cacheRecipe()
			if got := recipe.arguments(); value(got, "--ctx-checkpoints") != tc.checkpoints || value(got, "--cache-ram") != tc.ramMiB {
				t.Fatalf("cache arguments %v, want %s checkpoints and %s MiB", got, tc.checkpoints, tc.ramMiB)
			}
			if recipe.residentSlots != tc.resident {
				t.Fatalf("resident slots %d, want %d", recipe.residentSlots, tc.resident)
			}
			amount, err := recipe.leaseBytes(object.Size)
			if err != nil || amount != object.Size+int64(tc.cache)<<20 {
				t.Fatalf("lease %d err=%v, want cache %d MiB", amount, err, tc.cache)
			}
		})
	}
}

func disableResidentFixture(t *testing.T) {
	t.Helper()
	const family = "qwen3.6-35b-a3b"
	original := engineProfiles[family]
	automatic := original
	automatic.SlotContext = ""
	engineProfiles[family] = automatic
	t.Cleanup(func() { engineProfiles[family] = original })
}

// parts is the model file's content as partsBytes writes it.
func testEngineProfileArgumentsGolden(t *testing.T, family string, resident bool, parts int) {
	requireEnginePeer(t)
	if !resident {
		disableResidentFixture(t)
	}
	entry := familyEntry(t, modelwire.CatalogUseCode, family)
	argsFile := filepath.Join(t.TempDir(), "arguments")
	h := composed(t, newFakeLeases(), func(o *Options) {
		o.Engine.cache = nil
		o.Engine.fixture = []string{"--fake-args-file", argsFile}
		original := o.Source.(fakeSource)
		object := original.objects["fake/tiny"]
		object.Size = entry.DownloadBytes
		original.objects["fake/tiny"] = object
		if err := os.WriteFile(object.Path, partsBytes(parts), 0o644); err != nil {
			t.Fatal(err)
		}
		o.Source = defaultProofSource{Source: original, current: true, proof: content.Object{Locator: object.Locator, Size: object.Size, Modified: "current", Digest: entry.Digest, Evidence: content.EvidenceHashed}}
	})
	if _, err := h.Ensure(context.Background(), "tiny:1b"); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(argsFile)
	if err != nil {
		t.Fatal(err)
	}
	args := strings.Split(string(raw), "\n")[1:]
	endpoint, ok := h.EngineEndpoint(h.hosts["tiny:1b"])
	if !ok {
		t.Fatal("no engine endpoint")
	}
	object, err := h.options.Source.Resolve("fake", "tiny", h.options.Engine.accepts())
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"--model", object.Path, "--host", endpoint.Path, "--no-webui", "--alias", "tiny:1b", "--load-mode", "none", "--ctx-size", "32768"}
	checkpoints := "16"
	if resident {
		// Unknown memory: the trained context in one resident slot.
		want[len(want)-1] = "262144"
		want = append(want, "--parallel", "1")
		checkpoints = "7"
	}
	if parts&partsDraft != 0 {
		want = append(want, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3")
	}
	if parts&partsTable != 0 {
		want = append(want, "--lazy-mode", "on")
	}
	want = append(want, "--cache-ram", "1536", "--ctx-checkpoints", checkpoints)
	if resident {
		want = append(want, "--slot-prompt-similarity", "0")
	}
	want = append(want, "--fake-args-file", argsFile)
	if !reflect.DeepEqual(args, want) {
		t.Fatalf("production arguments\n got %q\nwant %q", args, want)
	}
	slots := h.engines[h.hosts["tiny:1b"]].cacheSlots
	if resident && (slots == nil || len(slots.slots) != 1) {
		t.Fatal("resident profile did not activate its provider slot")
	}
	if !resident && slots != nil {
		t.Fatal("automatic-slot profile pinned provider slots")
	}
}

func TestEngineProfileSelectionAndForecast(t *testing.T) {
	entry := profileEntry(t, modelwire.CatalogUseCode)
	model := Model{Store: "fixture", Object: "weights"}
	object := Object{Locator: "weights.gguf", Size: entry.DownloadBytes}
	proof := content.Object{Locator: object.Locator, Size: object.Size, Modified: "current", Digest: entry.Digest, Evidence: content.EvidenceHashed}
	for _, tc := range []struct {
		name       string
		source     Source
		embeddings bool
		args       []string
		mib        int64
		// checkpoints is --ctx-checkpoints: 7 of 584 MiB fit the 4 GiB cap
		// of a 262144-token slot.
		checkpoints string
	}{
		// Curated: 1536 MiB cache plus up to 16 checkpoints of 64 MiB and
		// 2080 bytes per token of each slot's window, 4 GiB at most per slot;
		// each conversation holds the trained 262144 tokens. Unknown: the default
		// profile's 1024 MiB and two flat 128-MiB checkpoints per slot.
		{"catalogue", defaultProofSource{proof: proof, current: true}, false, nil, 1536 + 7*584, "7"},
		{"unknown", legacyDefaultSource{}, false, nil, 1024 + 2*4*128, "2"},
		{"embedding", defaultProofSource{proof: proof, current: true}, true, nil, 0, "0"},
		{"parallel", defaultProofSource{proof: proof, current: true}, false, []string{"-np", "8"}, 1536 + 7*8*584, "7"},
		{"explicit-one", defaultProofSource{proof: proof, current: true}, false, []string{"--parallel", "1"}, 1536 + 7*584, "7"},
		{"unknown-explicit-two", legacyDefaultSource{}, false, []string{"--parallel", "2"}, 1024 + 2*2*128, "2"},
		{"automatic", defaultProofSource{proof: proof, current: true}, false, []string{"--parallel", "-1"}, 1536 + 7*4*584, "7"},
		{"explicit-two", defaultProofSource{proof: proof, current: true}, false, []string{"--parallel", "2"}, 1536 + 7*2*584, "7"},
		{"explicit-context", defaultProofSource{proof: proof, current: true}, false, []string{"--ctx-size", "4096"}, 1536 + 16*4*73, "16"},
		{"explicit-unified", defaultProofSource{proof: proof, current: true}, false, []string{"--kv-unified"}, 1536 + 7*4*584, "7"},
		{"explicit-pair", defaultProofSource{proof: proof, current: true}, false, []string{"--parallel", "2", "--ctx-size", "65536"}, 1536 + 16*2*129, "16"},
		{"different-pair", defaultProofSource{proof: proof, current: true}, false, []string{"--parallel", "2", "--ctx-size", "4096"}, 1536 + 16*2*69, "16"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := &Host{options: Options{Source: tc.source, Engine: Engine{Embeddings: tc.embeddings, Arguments: tc.args}}}
			engine := h.modelEngine(model, object)
			recipe := engine.cacheRecipe()
			amount, err := recipe.leaseBytes(object.Size)
			if err != nil || amount != object.Size+tc.mib*(1<<20) {
				t.Fatalf("lease=%d err=%v recipe=%+v", amount, err, recipe)
			}
			want := []string{"--cache-ram", "1536", "--ctx-checkpoints", tc.checkpoints}
			if _, unknown := tc.source.(legacyDefaultSource); unknown {
				want = []string{"--cache-ram", "1024", "--ctx-checkpoints", "2"}
			}
			if tc.embeddings {
				want = []string{"--cache-ram", "0", "--ctx-checkpoints", "0"}
			}
			wantResident := 0
			if tc.name == "catalogue" || tc.name == "explicit-one" {
				// Unknown memory plans the trained context in one slot.
				wantResident = 1
				// A pinned slot never loads another partition's parked prompt.
				want = append(want, "--slot-prompt-similarity", "0")
			}
			if !reflect.DeepEqual(recipe.arguments(), want) || recipe.slots != 0 {
				t.Fatalf("profile changed concurrency: %+v args=%v", recipe, recipe.arguments())
			}
			if err := recipe.checkArguments(engine.Arguments); err != nil {
				t.Fatal(err)
			}
			if recipe.residentSlots != wantResident {
				t.Fatalf("resident slots=%d want=%d args=%v", recipe.residentSlots, wantResident, engine.Arguments)
			}
		})
	}
	h := &Host{options: Options{Source: defaultProofSource{proof: proof, current: true}, Engine: Engine{cache: &engineCache{ramMiB: 256, checkpoints: 2, checkpointMiB: 64}}}}
	explicit := h.modelEngine(model, object)
	if strings.Contains(strings.Join(explicit.Arguments, " "), "--parallel") || explicit.cache.residentSlots != 0 {
		t.Fatal("private recipe gained resident policy", explicit.Arguments)
	}
}

// The b10825 checkpoint sizes on the owner's Qwen3.6 MTP slot, 2026-11-12:
// the recurrent snapshot plus the draft layer's KV of the tokens held. The
// forecast for a slot holding that many tokens covers each.
func TestEngineProfileCheckpointForecastCoversMeasuredSizes(t *testing.T) {
	profile := engineProfiles["qwen3.6-35b-a3b"]
	for _, m := range []struct {
		tokens int64
		mib    float64
	}{{388, 63.6}, {12276, 87.0}, {31241, 124.5}, {35800, 133.6}} {
		each, count := checkpointForecast(profile, m.tokens)
		if float64(each) < m.mib || count != profile.Checkpoints {
			t.Errorf("%d tokens: forecast %d MiB x %d, measured %.1f MiB", m.tokens, each, count, m.mib)
		}
	}
	// The cap holds a slot's checkpoints at the trained context.
	each, count := checkpointForecast(profile, 262144)
	if each != 584 || count != 7 || each*count > profile.CheckpointCapMiB {
		t.Fatalf("262144-token slot: %d MiB x %d", each, count)
	}
	// An unknown window forecasts the cap for one checkpoint.
	if each, count := checkpointForecast(profile, 0); each != profile.CheckpointCapMiB || count != 1 {
		t.Fatalf("unknown window: %d MiB x %d", each, count)
	}
}

// Every engine profile names a curated family.
func TestEngineProfileFamiliesAreCatalogued(t *testing.T) {
	seen := map[string]bool{}
	for _, use := range []modelwire.CatalogUse{modelwire.CatalogUseCode, modelwire.CatalogUseChat} {
		for _, entry := range profileCatalog(use).Entries {
			seen[entry.Family] = true
		}
	}
	for family := range engineProfiles {
		if family != "default" && !seen[family] {
			t.Fatalf("profile has no catalogue entry: %s", family)
		}
	}
}

// Independent startup oracle from the b10825 Windows Vulkan 32k-per-slot,
// MTP-n3, two-non-unified-resident-slot run of 2026-11-05 (model digest
// 55983c5a...). Buffer lines print two decimal MiB: add <.01 MiB uncertainty,
// then round positive values up to whole MiB. Repeated draft reserve lines
// describe the same buffer. This sums observed buffers, not the catalogue's
// private Need formula.
func TestEngineProfileStartupWithinFitNeed(t *testing.T) {
	const family = "qwen3.6-35b-a3b"
	weightsMiB := int64(21270 + 516)
	kvMiB := int64(1280 + 128) // Main KV across both slots plus one draft KV.
	recurrentMiB := int64(503)
	computeMiB := int64(114 + 41 + 77 + 41) // Target and draft, once each.
	outputMiB := int64(2 + 2)
	observedMiB := weightsMiB + kvMiB + recurrentMiB + computeMiB + outputMiB
	for _, use := range []modelwire.CatalogUse{modelwire.CatalogUseCode, modelwire.CatalogUseChat} {
		found := false
		for _, entry := range profileCatalog(use).Entries {
			if entry.Family != family {
				continue
			}
			found = true
			if entry.Context != 32768 || engineProfiles[family].AutoSlots != 4 {
				t.Fatal("startup facts need a new context/slot measurement")
			}
			// The prompt cache and checkpoints are leased beside the need.
			need := observedMiB*(1<<20) + (1 << 30)
			if need > entry.NeedBytes {
				t.Errorf("%s observed startup+margin=%d exceeds Fit Need=%d", use, need, entry.NeedBytes)
			}
		}
		if !found {
			t.Fatalf("recorded family absent for %s", use)
		}
	}
}

func TestEngineProfileComponentAmountAndFailure(t *testing.T) {
	leases := newFakeLeases()
	h := composed(t, leases, func(o *Options) { o.Engine.cache = nil })
	var weight, charged int64
	var leased atomic.Bool
	component, err := h.component(context.Background(), "tiny:1b", h.options.Models[0], &weight, &charged, &leased)()
	want := int64(4096) + 2048*(1<<20)
	if err != nil || component.Amount != want || charged != want || weight != 4096 {
		t.Fatalf("component=%+v weight=%d charged=%d err=%v", component, weight, charged, err)
	}
	if leased.Load() {
		t.Fatal("component preparation started engine")
	}
	failure := &holder.Failure{Stage: holder.StageAcquire, Result: res.AcquireResult{Outcome: res.AcquireOutcomeInsufficient}}
	refusal := h.mapFailure("tiny:1b", charged, failure)
	if WordOf(refusal) != Insufficient || !strings.Contains(refusal.Error(), fmt.Sprint(want)+"-byte") {
		t.Fatalf("charged refusal=%v", refusal)
	}
	if n, _, _ := leases.counts(); n != 0 {
		t.Fatalf("component acquired %d leases", n)
	}
}

// A launch of two resident slots reads a long prompt in shares beside the
// other slot's decoding when its build states prefill_share; a build that
// states none gets no --prefill-share.
func TestEngineProfileTwoSlotsCarryPrefillShare(t *testing.T) {
	requireEnginePeer(t)
	entry := familyEntry(t, modelwire.CatalogUseCode, contextFamily)
	share := engineProfiles[contextFamily].PrefillShareTokens
	if share <= 0 {
		t.Fatalf("profile %s states no prefill share", contextFamily)
	}
	for _, stated := range []bool{true, false} {
		t.Run(fmt.Sprint("stated=", stated), func(t *testing.T) {
			argsFile := filepath.Join(t.TempDir(), "arguments")
			h := composed(t, newFakeLeases(), func(o *Options) {
				o.Engine.cache = nil
				o.Engine.Pin.PrefillShare = stated
				o.Engine.fixture = []string{"--fake-args-file", argsFile}
				o.Capacity = func(context.Context) int64 { return 128 << 30 }
				original := o.Source.(fakeSource)
				object := original.objects["fake/tiny"]
				object.Size = entry.DownloadBytes
				original.objects["fake/tiny"] = object
				o.Source = defaultProofSource{Source: original, current: true, proof: content.Object{Locator: object.Locator, Size: object.Size, Modified: "current", Digest: entry.Digest, Evidence: content.EvidenceHashed}}
			})
			if _, err := h.Ensure(context.Background(), "tiny:1b"); err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(argsFile)
			if err != nil {
				t.Fatal(err)
			}
			args := " " + strings.Join(strings.Split(string(raw), "\n")[1:], " ") + " "
			if !strings.Contains(args, " --parallel 2 ") {
				t.Fatalf("launch is not two resident slots: %s", args)
			}
			want := fmt.Sprintf(" --prefill-share %d ", share)
			if strings.Contains(args, want) != stated || !stated && strings.Contains(args, "--prefill-share") {
				t.Fatalf("stated=%v: arguments %s", stated, args)
			}
		})
	}
}
