package host

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	inference "github.com/openabstractions/abstraction-inference/go"
)

// The persisted prompt cache at work (CONTRACT.md MODELHOST-W1; ruling BB
// section 3; ruling 13 of 2026-11-24).
//
// A launch with a store gets --slot-save-path naming a folder inside its own
// private launch folder, which goes with the launch. The engine writes and
// reads plaintext slot files only there, and only for the moment between a
// save and its seal, or an unseal and its restore.
//
//   - Before a conversation's request takes a slot that does not hold that
//     conversation, the conversation's envelope, when one exists, is
//     restored into the slot. A conversation that continued as it was saved
//     resumes from its saved tokens; any other prompt is read afresh by the
//     engine as before.
//   - Before an engine stops, each resident conversation whose request
//     allowed retention is saved and sealed.
//   - A preload@1 restores its prefix's envelope into the slot the first
//     conversation takes, or evaluates the prefix there and seals it. The
//     prefix is the caller's own (MODELHOST-W1); no prefix is learned from
//     a chat request.

// slotStateWithDraft is the package profile's slot_state for a build whose
// slot files carry the draft context's state in a <file>.draft sidecar
// (OA's b10825 patch). slotStateDraftInline is the slot_state of a build
// whose slot file itself carries the draft context's state after the
// target's (upstream save_slot_draft, b13122 and later).
const (
	slotStateWithDraft   = "target+draft"
	slotStateDraftInline = "target+draft-inline"
)

// promptLayoutFlags are the launch options that change what a saved slot
// holds: the KV cache types and the draft context.
var promptLayoutFlags = []string{"--cache-type-k", "--cache-type-v", "--spec-type"}

// enginePrompts is one launch's persisted prompt cache.
type enginePrompts struct {
	store *promptStore
	// staging is the engine's --slot-save-path.
	staging string
	// model, engine and layout are what every envelope of this launch binds.
	model, engine, layout string
	// draft is set when the launch has a draft context whose state a
	// <file>.draft sidecar holds; a build that keeps it inside the slot file
	// leaves it unset.
	draft bool
}

// promptsFor is the persisted prompt cache of a launch with args inside
// launchDir, or nil when the launch keeps none: no store, no model content
// it binds (promptModel), or a draft context the build's slot files do not carry.
func (e Engine) promptsFor(args []string, launchDir string) *enginePrompts {
	if e.prompts == nil || e.promptModel == "" || e.Embeddings || launchDir == "" {
		return nil
	}
	values := map[string]string{}
	var layout []string
	for i := 0; i < len(args); i++ {
		switch {
		case args[i] == "--swa-full":
			layout = append(layout, args[i])
		case slices.Contains(promptLayoutFlags, args[i]) && i+1 < len(args):
			values[args[i]] = args[i+1]
			layout = append(layout, args[i]+"="+args[i+1])
			i++
		}
	}
	draft := values["--spec-type"] != ""
	if draft && e.Pin.SlotState != slotStateWithDraft && e.Pin.SlotState != slotStateDraftInline {
		return nil
	}
	sidecar := draft && e.Pin.SlotState == slotStateWithDraft
	staging := filepath.Join(launchDir, "slots")
	if err := os.Mkdir(staging, 0o700); err != nil {
		e.record("prompt cache", slog.String("result", "off"), slog.String("error", err.Error()))
		return nil
	}
	slices.Sort(layout)
	return &enginePrompts{store: e.prompts, staging: staging, model: e.promptModel,
		engine: e.promptEngine(), layout: strings.Join(layout, " "), draft: sidecar}
}

// promptEngine is the engine build every envelope of this engine binds: its
// release and its program's digest. Another build reads none of them.
func (e Engine) promptEngine() string {
	program := ""
	for _, f := range e.Pin.Files {
		if f.Path == e.Pin.Program {
			program = f.SHA256
		}
	}
	return engineBuild(e.Pin.Release, program)
}

// engineBuild names an engine build by its release and its program's
// SHA-256.
func engineBuild(release, programSHA string) string { return release + ":" + programSHA }

func (p *enginePrompts) key(kind, partition, scope, prefix string) promptKey {
	return promptKey{Kind: kind, Partition: partition, Scope: scope, Prefix: prefix, Model: p.model, Engine: p.engine, Layout: p.layout}
}

// files are the plaintext slot files of name in staging.
func (p *enginePrompts) files(name string) []string {
	files := []string{filepath.Join(p.staging, name)}
	if p.draft {
		files = append(files, files[0]+".draft")
	}
	return files
}

func (p *enginePrompts) remove(name string) {
	for _, f := range p.files(name) {
		//unchecked: a plaintext slot file goes with its launch folder in any case
		os.Remove(f)
	}
}

// slotFile is a fresh plaintext slot file name the engine accepts
// (fs_validate_filename).
func slotFile(kind string, slot int) string {
	return fmt.Sprintf("%s-%d-%d.bin", kind, slot, time.Now().UnixNano())
}

// slotAction posts one slot action to the engine at base.
func (h *Host) slotAction(ctx context.Context, base string, slot int, action, file string) error {
	body, err := json.Marshal(map[string]string{"filename": file})
	if err != nil {
		return err
	}
	return postEngine(ctx, h.warmClient, fmt.Sprintf("%s/slots/%d?action=%s", base, slot, action), body, nil)
}

// restorePrompt unseals key's envelope and has the engine at base restore
// it into slot. It reports whether the slot now holds it; any failure is a
// miss and one log line.
func (h *Host) restorePrompt(ctx context.Context, base string, p *enginePrompts, slot int, key promptKey) bool {
	started := time.Now()
	name := slotFile("r", slot)
	files := p.files(name)
	defer p.remove(name)
	parts, err := p.store.open(ctx, key, files)
	if errors.Is(err, errPromptMiss) || errors.Is(err, errPromptRefused) {
		return false
	}
	if err == nil && parts != len(files) {
		err = fmt.Errorf("the envelope holds %d slot files, this launch reads %d", parts, len(files))
	}
	if err == nil {
		err = h.slotAction(ctx, base, slot, "restore", name)
	}
	h.recordPrompt("restore", key, slot, started, err)
	return err == nil
}

// savePrompt has the engine at base save slot and seals it as key, once
// the store made room for it. It reports whether the state is kept.
func (h *Host) savePrompt(ctx context.Context, base string, p *enginePrompts, slot int, key promptKey) bool {
	if p.store.off.Load() || p.store.refused.Load() || !p.store.reserve(key) {
		return false
	}
	started := time.Now()
	name := slotFile("s", slot)
	defer p.remove(name)
	err := h.slotAction(ctx, base, slot, "save", name)
	if err == nil && p.draft {
		if _, statErr := os.Stat(p.files(name)[1]); statErr != nil {
			err = errors.New("the engine saved no draft state")
		}
	}
	if err == nil {
		err = p.store.seal(ctx, key, p.files(name))
	}
	if errors.Is(err, errPromptRefused) {
		return false
	}
	h.recordPrompt("save", key, slot, started, err)
	return err == nil
}

func (h *Host) recordPrompt(action string, key promptKey, slot int, started time.Time, err error) {
	if h.loadLogger == nil {
		return
	}
	attrs := []slog.Attr{slog.String("action", action), slog.String("kind", key.Kind), slog.Int("slot", slot),
		slog.Int64("elapsed_ms", time.Since(started).Milliseconds())}
	if err != nil {
		attrs = append(attrs, slog.String("error", err.Error()))
	}
	h.loadLogger.LogAttrs(context.Background(), slog.LevelInfo, "prompt cache", attrs...)
}

// saveConversations saves every resident conversation of p that allowed
// retention, before p stops. It runs while
// the engine still serves and ends with the engine.
func (h *Host) saveConversations(host string, p *Process) {
	if p == nil || p.prompts == nil || p.cacheSlots == nil {
		return
	}
	ctx, cancel := p.serving()
	defer cancel()
	for _, held := range p.cacheSlots.persisted() {
		if ctx.Err() != nil {
			return
		}
		h.saveConversation(ctx, host, p, held)
	}
}

// saveConversation saves one conversation p holds and marks it saved. A
// conversation whose last turn the store still keeps is not written again.
func (h *Host) saveConversation(ctx context.Context, host string, p *Process, held heldConversation) {
	key := p.prompts.key("conversation", held.partition, held.scope, "")
	if held.saved && p.prompts.store.holds(key) {
		return
	}
	if h.savePrompt(ctx, "http://"+host, p.prompts, held.id, key) {
		p.cacheSlots.markSaved(held)
	}
}

// serving is a context that ends when the engine p exits.
func (p *Process) serving() (context.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		select {
		case <-p.exited:
			cancel()
		case <-ctx.Done():
		}
	}()
	return ctx, cancel
}

// keptPrefix is a preload's persisted prefix on engine p at base, nil when
// p keeps no persisted prompt cache or the preload's caller has no cache
// partition or allowed no retention.
func (h *Host) keptPrefix(ctx context.Context, base string, p *Process) *keptPrefix {
	partition := inference.ExecutionCachePartition(ctx)
	_, _, persist := inference.ExecutionCacheScope(ctx)
	if p == nil || p.prompts == nil || partition == "" || !persist {
		return nil
	}
	key := func(tokens []int64) promptKey { return p.prompts.key("prefix", partition, "", prefixDigest(tokens)) }
	return &keptPrefix{
		restore: func(ctx context.Context, tokens []int64) bool {
			return h.restorePrompt(ctx, base, p.prompts, keptPrefixSlot, key(tokens))
		},
		save: func(ctx context.Context, tokens []int64) {
			h.savePrompt(ctx, base, p.prompts, keptPrefixSlot, key(tokens))
		},
	}
}

// prefixDigest names a prefix by its tokens.
func prefixDigest(tokens []int64) string {
	b := make([]byte, 0, 8*len(tokens))
	for _, t := range tokens {
		b = binary.BigEndian.AppendUint64(b, uint64(t))
	}
	return digestHex(b)
}

// SetPromptCachePolicy applies the person's Faster replies settings live:
// prompt_cache_persist and prompt_cache_max_use (ruling 14). Persist off
// removes every persisted envelope; a running request keeps its context.
func (h *Host) SetPromptCachePolicy(persist bool, max int64) error {
	if h.options.Engine.prompts == nil {
		return nil
	}
	return h.options.Engine.prompts.setPolicy(persist, max)
}

// ClearPromptCacheOnce applies Clear's token (prompt_cache_clear): the first
// time the store sees a token it removes every persisted envelope, and the
// conversations running engines hold now are not saved. Engine slots drop at
// the engine's next unload. An empty token clears nothing.
func (h *Host) ClearPromptCacheOnce(token string) error {
	store := h.options.Engine.prompts
	if store == nil {
		return nil
	}
	cleared, err := store.clearOnce(token)
	if !cleared {
		return err
	}
	h.engineMu.Lock()
	for _, p := range h.engines {
		if p.cacheSlots != nil {
			p.cacheSlots.forgetPersisted()
		}
	}
	h.engineMu.Unlock()
	return err
}

// ClearPromptCache removes the persisted prompt cache of partition, an
// app's cache partition, or of every app when partition is empty (ruling
// 14). An engine's resident slots are unchanged.
func (h *Host) ClearPromptCache(partition string) error {
	if h.options.Engine.prompts == nil {
		return nil
	}
	return h.options.Engine.prompts.clear(partition)
}
