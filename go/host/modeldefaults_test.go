package host

import (
	"context"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-storage-over-local-stores/go/source"

	modelwire "github.com/openabstractions/abstraction-model/go/abstraction/model/api"
	modelservice "github.com/openabstractions/abstraction-model/go/service"
	content "github.com/openabstractions/abstraction-storage/go/abstraction/storage/content"
)

type defaultProofSource struct {
	Source
	proof   content.Object
	current bool
}

func (s defaultProofSource) ContentProof(string, string) (content.Object, bool) {
	return s.proof, s.current
}

type legacyDefaultSource struct{ Source }

func TestCuratedModelDefaultsRequireCurrentMatchingProof(t *testing.T) {
	fit := modelservice.FitCatalog(context.Background(), modelwire.CatalogUseCode, modelservice.CatalogSources{Pool: func(context.Context) (int64, error) { return 0, nil }, Served: func(context.Context, string) ([]modelservice.ServedFamily, error) { return nil, nil }})
	if len(fit.Entries) == 0 {
		t.Fatal("no curated code model")
	}
	entry := fit.Entries[0]
	if entry.Family != "qwen4-35b-a3b" {
		t.Fatalf("the default code model is %q", entry.Family)
	}
	model := Model{Name: "legacy-alias", Store: "store", Object: "opaque-object"}
	object := Object{Store: model.Store, ID: model.Object, Locator: "weights.gguf", Size: entry.DownloadBytes}
	proof := content.Object{Locator: object.Locator, Size: object.Size, Modified: "2026-11-02T00:00:00Z", Digest: entry.Digest, Evidence: content.EvidenceHashed}
	base := []string{"--parallel", "1"}
	h := &Host{options: Options{Engine: Engine{Arguments: base}, Source: defaultProofSource{proof: proof, current: true}}}
	got := h.modelEngine(model, object)
	if got.modelPin != nil {
		t.Fatal("current Hashed observation created a launch pin without Content")
	}
	// With the memory unknown the plan serves the model's own context in one slot.
	plan, ok := modelservice.PlanContext(entry.Family, 0, 0)
	if !ok {
		t.Fatal("no context plan for the curated code model")
	}
	want := []string{"--parallel", "1", "--ctx-size", strconv.FormatInt(plan.Context, 10), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--lazy-mode", "on"}
	if !reflect.DeepEqual(got.Arguments, want) {
		t.Fatalf("defaults %v", got.Arguments)
	}
	got.Arguments[0] = "changed"
	if !reflect.DeepEqual(h.options.Engine.Arguments, base) {
		t.Fatal("per-model defaults mutated shared engine")
	}
	for name, change := range map[string]func(*content.Object){"named": func(p *content.Object) { p.Evidence = content.EvidenceNamed }, "digest": func(p *content.Object) {
		p.Digest = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	}, "size": func(p *content.Object) { p.Size-- }, "binding": func(p *content.Object) { p.Locator = "other.gguf" }, "stamp": func(p *content.Object) { p.Modified = "" }, "partial": func(p *content.Object) { p.Partial = true }} {
		t.Run(name, func(t *testing.T) {
			p := proof
			change(&p)
			h.options.Source = defaultProofSource{proof: p, current: true}
			if args := h.modelEngine(model, object).Arguments; !reflect.DeepEqual(args, base) {
				t.Fatalf("unproven defaults %v", args)
			}
		})
	}
	for _, src := range []Source{legacyDefaultSource{}, defaultProofSource{proof: proof, current: false}} {
		h.options.Source = src
		if args := h.modelEngine(model, object).Arguments; !reflect.DeepEqual(args, base) {
			t.Fatalf("missing/stale optional proof changed args %v", args)
		}
	}
	h.options.Source = defaultProofSource{proof: proof, current: true}
	h.options.Engine.Arguments = []string{"-c", "4096", "--spec-type", "draft-mtp", "--spec-draft-n-max", "5"}
	want, err := EngineArguments(h.options.Engine.Arguments)
	if err != nil {
		t.Fatal(err)
	}
	want = append(want, "--lazy-mode", "on")
	if args := h.modelEngine(model, object).Arguments; !reflect.DeepEqual(args, want) {
		t.Fatalf("operator override lost: %v", args)
	}
}

func TestExplicitContentPinSurvivesOptionalDefaultsEarlyReturns(t *testing.T) {
	model := Model{Store: "oa-chat-spoof", Object: "opaque", Content: &programfiles.File{Size: 7, SHA256: strings.Repeat("a", 64)}}
	for _, source := range []Source{legacyDefaultSource{}, defaultProofSource{current: false}} {
		for _, embeddings := range []bool{false, true} {
			h := &Host{options: Options{Source: source, Engine: Engine{Record: "record", Embeddings: embeddings}}}
			engine := h.modelEngine(model, Object{Path: "model.gguf", Size: 7})
			if engine.modelPin == nil || engine.modelPin.SHA256 != model.Content.SHA256 || engine.modelPin.Size != 7 || !engine.modelPin.Owners.Account {
				t.Fatalf("explicit pin bypassed: %+v", engine.modelPin)
			}
			model.Content = nil
			if engine := h.modelEngine(model, Object{}); engine.modelPin != nil {
				t.Fatal("a store prefix created Content")
			}
			model.Content = &programfiles.File{Size: 7, SHA256: strings.Repeat("a", 64)}
		}
	}
}

func TestReservedExtraRootConfigurationSuppliesNoLaunchPin(t *testing.T) {
	root := t.TempDir()
	src := NewLocalStores(Env{GOOS: "test", Home: t.TempDir(), Getenv: func(string) string { return "" },
		Config: source.Config{ExtraRoots: []source.ExtraRoot{{Store: "oa-chat-spoof", Path: root}}}})
	h := &Host{options: Options{Source: src}}
	model := Model{Name: "coding", Store: "oa-chat-spoof", Object: "opaque"}
	if engine := h.modelEngine(model, Object{Path: root + "/model.gguf", Size: 7}); model.Content != nil || engine.modelPin != nil {
		t.Fatal("caller-authored extra root configuration supplied origin or a launch pin")
	}
}

// The compiled catalogue ranks Qwen4 35B first and Qwen3.6 35B second for
// code and chat. Each launches with its own file's MTP draft layer; only
// Qwen4 reads its per-layer table on demand, and an operator's --lazy-mode
// keeps their choice.
func TestCatalogueDefaultsForQwen4AndQwen36(t *testing.T) {
	for _, use := range []modelwire.CatalogUse{modelwire.CatalogUseCode, modelwire.CatalogUseChat} {
		fit := modelservice.FitCatalog(context.Background(), use, modelservice.CatalogSources{Pool: func(context.Context) (int64, error) { return 0, nil }, Served: func(context.Context, string) ([]modelservice.ServedFamily, error) { return nil, nil }})
		var families []string
		for _, e := range fit.Entries {
			families = append(families, e.Family)
		}
		if !reflect.DeepEqual(families, []string{"qwen4-35b-a3b", "qwen3.6-35b-a3b"}) {
			t.Fatalf("%v ranks %v", use, families)
		}
		qwen4, qwen36 := fit.Entries[0], fit.Entries[1]
		if qwen4.Digest != "sha256:f471cd0986419792f35f7f8459f710490375c91eec7960a3a72bbde8fd50b88b" || qwen4.DownloadBytes != 36078191840 ||
			qwen4.Source.Repo != "lmstudio-community/Qwen4-35B-A3B-GGUF" || qwen4.Source.File != "Qwen4-35B-A3B-Q4_K_M.gguf" {
			t.Fatalf("qwen4 entry %+v", qwen4)
		}
		args := curatedModelArguments(nil, qwen4)
		if !hasPair(args, "--spec-type", "draft-mtp") || !hasPair(args, "--spec-draft-n-max", "3") || !hasPair(args, "--lazy-mode", "on") {
			t.Fatalf("qwen4 defaults %v", args)
		}
		if args := curatedModelArguments([]string{"--lazy-mode", "off"}, qwen4); !hasPair(args, "--lazy-mode", "off") || strings.Count(strings.Join(args, " "), "--lazy-mode") != 1 {
			t.Fatalf("operator lazy mode lost: %v", args)
		}
		args = curatedModelArguments(nil, qwen36)
		if !hasPair(args, "--spec-type", "draft-mtp") || strings.Contains(strings.Join(args, " "), "--lazy-mode") {
			t.Fatalf("qwen3.6 defaults %v", args)
		}
	}
}

func hasPair(args []string, flag, value string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag && args[i+1] == value {
			return true
		}
	}
	return false
}
