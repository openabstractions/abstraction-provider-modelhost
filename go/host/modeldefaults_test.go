package host

import (
	"bytes"
	"context"
	"encoding/binary"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-storage-over-local-stores/go/gguf"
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
	object := Object{Store: model.Store, ID: model.Object, Locator: "weights.gguf", Size: entry.DownloadBytes,
		Path: partsFile(t, partsTable|partsDraft)}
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
	// Without current matching proof the file's own parts still set the
	// table and draft settings; the catalogue's context plan needs the proof.
	fileOnly := []string{"--parallel", "1", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--lazy-mode", "on"}
	for name, change := range map[string]func(*content.Object){"named": func(p *content.Object) { p.Evidence = content.EvidenceNamed }, "digest": func(p *content.Object) {
		p.Digest = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	}, "size": func(p *content.Object) { p.Size-- }, "binding": func(p *content.Object) { p.Locator = "other.gguf" }, "stamp": func(p *content.Object) { p.Modified = "" }, "partial": func(p *content.Object) { p.Partial = true }} {
		t.Run(name, func(t *testing.T) {
			p := proof
			change(&p)
			h.options.Source = defaultProofSource{proof: p, current: true}
			if args := h.modelEngine(model, object).Arguments; !reflect.DeepEqual(args, fileOnly) {
				t.Fatalf("unproven defaults %v", args)
			}
		})
	}
	for _, src := range []Source{legacyDefaultSource{}, defaultProofSource{proof: proof, current: false}} {
		h.options.Source = src
		if args := h.modelEngine(model, object).Arguments; !reflect.DeepEqual(args, fileOnly) {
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
// code and chat. A file with its own MTP draft layer launches with it; only a
// file with a per-layer table reads it on demand, and an operator's
// --lazy-mode keeps their choice.
func TestCatalogueDefaultsForQwen4AndQwen36(t *testing.T) {
	both := gguf.Facts{Parts: true, RowTable: true, DraftLayers: 1}
	draft := gguf.Facts{Parts: true, DraftLayers: 1}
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
		args := curatedModelArguments(nil, qwen4, both)
		if !hasPair(args, "--spec-type", "draft-mtp") || !hasPair(args, "--spec-draft-n-max", "3") || !hasPair(args, "--lazy-mode", "on") {
			t.Fatalf("qwen4 defaults %v", args)
		}
		if args := curatedModelArguments([]string{"--lazy-mode", "off"}, qwen4, both); !hasPair(args, "--lazy-mode", "off") || strings.Count(strings.Join(args, " "), "--lazy-mode") != 1 {
			t.Fatalf("operator lazy mode lost: %v", args)
		}
		args = curatedModelArguments(nil, qwen36, draft)
		if !hasPair(args, "--spec-type", "draft-mtp") || strings.Contains(strings.Join(args, " "), "--lazy-mode") {
			t.Fatalf("qwen3.6 defaults %v", args)
		}
	}
}

// What a curated model's own file holds decides its table and draft
// settings, read from its header once per file version. The owner's Qwen4
// 35B Heretic carries the per-layer table and no draft layer; its family is
// a fine-tune of Qwen4, whose regular file carries both.
func TestLaunchSettingsFollowTheModelFile(t *testing.T) {
	heretic, ok := modelservice.CatalogEntry("sha256:412000bbbca3f164ba0912a88ee0b6e24758221f40274ca7c73871738c2276d5", 36007915232)
	if !ok || heretic.Family != "qwen4-35b-a3b-heretic" {
		t.Fatalf("heretic entry %+v %v", heretic, ok)
	}
	var log bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&log, nil))
	object := Object{Store: "store", ID: "opaque", Locator: "weights.gguf", Size: heretic.DownloadBytes}
	proof := content.Object{Locator: object.Locator, Size: object.Size, Modified: "2026-12-20T00:00:00Z", Digest: heretic.Digest, Evidence: content.EvidenceHashed}
	host := func(configured ...string) *Host {
		return &Host{options: Options{Engine: Engine{Arguments: configured, logger: logger}, Source: defaultProofSource{proof: proof, current: true}}}
	}
	launchOn := func(h *Host, path string) []string {
		object.Path = path
		return h.modelEngine(Model{Name: "heretic", Store: "store", Object: "opaque"}, object).Arguments
	}
	launch := func(t *testing.T, path string, configured ...string) []string {
		return launchOn(host(configured...), path)
	}
	has := func(args []string, flag string) bool { return slices.Contains(args, flag) }
	t.Run("table without draft", func(t *testing.T) {
		args := launch(t, partsFile(t, partsTable))
		if !hasPair(args, "--lazy-mode", "on") || has(args, "--spec-type") || has(args, "--spec-draft-n-max") {
			t.Fatalf("args %v", args)
		}
	})
	t.Run("table and draft", func(t *testing.T) {
		args := launch(t, partsFile(t, partsTable|partsDraft))
		if !hasPair(args, "--lazy-mode", "on") || !hasPair(args, "--spec-type", "draft-mtp") || !hasPair(args, "--spec-draft-n-max", "3") {
			t.Fatalf("args %v", args)
		}
	})
	t.Run("draft key without its layer", func(t *testing.T) {
		if args := launch(t, partsFile(t, partsDraftKey)); has(args, "--lazy-mode") || has(args, "--spec-type") {
			t.Fatalf("args %v", args)
		}
	})
	t.Run("neither", func(t *testing.T) {
		if args := launch(t, partsFile(t, 0)); has(args, "--lazy-mode") || has(args, "--spec-type") {
			t.Fatalf("args %v", args)
		}
	})
	t.Run("operator flags keep their choice", func(t *testing.T) {
		args := launch(t, partsFile(t, partsTable|partsDraft), "--lazy-mode", "off", "--spec-type", "ngram-simple")
		if !hasPair(args, "--lazy-mode", "off") || !hasPair(args, "--spec-type", "ngram-simple") || has(args, "--spec-draft-n-max") ||
			strings.Count(strings.Join(args, " "), "--lazy-mode") != 1 || strings.Count(strings.Join(args, " "), "--spec-type") != 1 {
			t.Fatalf("args %v", args)
		}
	})
	t.Run("a file no catalogue names", func(t *testing.T) {
		h := &Host{options: Options{Engine: Engine{logger: logger}, Source: defaultProofSource{proof: proof, current: false}}}
		args := launchOn(h, partsFile(t, partsTable|partsDraft))
		if !hasPair(args, "--lazy-mode", "on") || !hasPair(args, "--spec-type", "draft-mtp") || !hasPair(args, "--spec-draft-n-max", "3") {
			t.Fatalf("args %v", args)
		}
	})
	t.Run("a loan reads the table on a build that states it", func(t *testing.T) {
		path := partsFile(t, partsTable|partsDraft)
		for _, lazyLoan := range []bool{false, true} {
			h := host()
			h.options.Engine.Pin = EnginePin{Release: "b13171-oa.1", Loans: true, LazyLoan: lazyLoan}
			h.options.Engine.Borrowing = &fakeBorrowing{}
			args := launchOn(h, path)
			if has(args, "--lazy-mode") != lazyLoan || !hasPair(args, "--spec-type", "draft-mtp") {
				t.Fatalf("lazy_loan %v: args %v", lazyLoan, args)
			}
		}
		h := host()
		h.options.Engine.Pin = EnginePin{Release: "b13171-oa.1", Loans: true}
		if args := launchOn(h, path); !hasPair(args, "--lazy-mode", "on") {
			t.Fatalf("a launch without residency reads the file: args %v", args)
		}
	})
	t.Run("damaged header", func(t *testing.T) {
		whole := partsBytes(partsTable | partsDraft)
		path := filepath.Join(t.TempDir(), "damaged.gguf")
		// The file ends inside its tensor table.
		if err := os.WriteFile(path, whole[:bytes.Index(whole, []byte("blk.40.nextn"))+5], 0o644); err != nil {
			t.Fatal(err)
		}
		log.Reset()
		h := host()
		for range 3 {
			if args := launchOn(h, path); has(args, "--lazy-mode") || has(args, "--spec-type") {
				t.Fatalf("args %v", args)
			}
		}
		if n := strings.Count(log.String(), "tensor table unreadable"); n != 1 {
			t.Fatalf("%d log lines for one damaged file:\n%s", n, log.String())
		}
		if err := os.WriteFile(path, []byte("GGUF\x03"), 0o644); err != nil {
			t.Fatal(err)
		}
		log.Reset()
		if args := launch(t, path); has(args, "--lazy-mode") || has(args, "--spec-type") || !strings.Contains(log.String(), "header unreadable") {
			t.Fatalf("args %v log %s", args, log.String())
		}
	})
}

const (
	partsTable = 1 << iota
	partsDraft
	partsDraftKey // the draft layer count without the layer's tensors
)

// partsFile writes a small GGUF file of a 40-block qwen4exp model holding
// the parts asked for, and answers its path.
func partsFile(t *testing.T, parts int) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, partsBytes(parts), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func partsBytes(parts int) []byte {
	type kv struct {
		key string
		val uint32
	}
	blocks := uint32(40)
	nums := []kv{{"qwen4exp.block_count", blocks}, {"qwen4exp.ple.ngram_size", 3}}
	tensors := []string{"token_embd.weight", "blk.0.attn_norm.weight"}
	if parts&partsTable != 0 {
		tensors = append(tensors, "per_layer_token_embd.weight")
	}
	if parts&(partsDraft|partsDraftKey) != 0 {
		blocks++
		nums = []kv{{"qwen4exp.block_count", blocks}, {"qwen4exp.nextn_predict_layers", 1}}
	}
	if parts&partsDraft != 0 {
		tensors = append(tensors, "blk.40.nextn.eh_proj.weight")
	}
	str := func(b []byte, s string) []byte {
		b = binary.LittleEndian.AppendUint64(b, uint64(len(s)))
		return append(b, s...)
	}
	b := append([]byte(nil), "GGUF"...)
	b = binary.LittleEndian.AppendUint32(b, 3)
	b = binary.LittleEndian.AppendUint64(b, uint64(len(tensors)))
	b = binary.LittleEndian.AppendUint64(b, uint64(len(nums)+1))
	b = str(b, "general.architecture")
	b = binary.LittleEndian.AppendUint32(b, 8)
	b = str(b, "qwen4exp")
	for _, n := range nums {
		b = str(b, n.key)
		b = binary.LittleEndian.AppendUint32(b, 4)
		b = binary.LittleEndian.AppendUint32(b, n.val)
	}
	for i, name := range tensors {
		b = str(b, name)
		b = binary.LittleEndian.AppendUint32(b, 1)
		b = binary.LittleEndian.AppendUint64(b, 32)
		b = binary.LittleEndian.AppendUint32(b, 0)
		b = binary.LittleEndian.AppendUint64(b, uint64(i*128))
	}
	return append(b, make([]byte, 32+128*len(tensors))...)
}

func hasPair(args []string, flag, value string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag && args[i+1] == value {
			return true
		}
	}
	return false
}
