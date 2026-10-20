package host

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/openabstractions/abstraction-credentials/go/sealed"
)

// The persisted prompt cache's envelope store (CONTRACT.md MODELHOST-W1's
// persisted prompt cache; ruling 13 of 2026-11-24).
//
// An envelope holds one saved engine slot: the slot file llama-server wrote
// and, for a launch with a draft context, its .draft sidecar. Each envelope
// is sealed with its own fresh 256-bit data key in AES-256-GCM, in frames of
// promptFrame bytes, with the binding header as associated data of every
// frame. The credentials service wraps the data key (wrap@1); the wrapped
// key travels in the envelope, and the wrapping key never leaves that
// service. Only 32-byte keys cross IPC.
//
// A restore reads the header back and compares it byte for byte with the
// header the restore asks for, so an envelope restores only into the model,
// engine build, KV layout, app and conversation it was saved from. A
// mismatch, a failed unwrap or a failed frame is a miss, and the envelope is
// removed. The folder is private to the account and marked no-backup by its
// creator; the store keeps its total under its bound, least recently used
// first.

const (
	promptMagic   = "OAPC1\n"
	promptExt     = ".oapc"
	promptFrame   = 4 << 20
	promptVersion = 1
	// maxPromptHeader and maxPromptWrapped bound what a restore reads
	// before it authenticates anything.
	maxPromptHeader  = 4 << 10
	maxPromptWrapped = 128
	maxPromptParts   = 4
)

// promptKey is everything an envelope binds. Kind is "conversation", a
// conversation's slot kept across an engine restart under its chat binding
// (Scope), or "prefix", the slot a preload@1 evaluated, under the hash of
// its prefix tokens (Prefix).
type promptKey struct {
	Version   int    `json:"v"`
	Kind      string `json:"kind"`
	Partition string `json:"partition"`
	Scope     string `json:"scope,omitempty"`
	Prefix    string `json:"prefix,omitempty"`
	Model     string `json:"model"`
	Engine    string `json:"engine"`
	Layout    string `json:"layout"`
}

// header is the key as the envelope's associated data.
func (k promptKey) header() []byte {
	k.Version = promptVersion
	out, err := json.Marshal(k)
	if err != nil {
		// A struct of strings and an int always encodes.
		panic(err)
	}
	return out
}

// name is the envelope's file name: its partition's tag, so a Clear of
// one app finds its envelopes, its engine build's tag, so each build keeps
// to its own states in a folder it shares, then the header's digest.
func (k promptKey) name() string {
	return partitionTag(k.Partition) + "-" + buildTag(k.Engine) + "-" + digestHex(k.header())[:32] + promptExt
}

// legacyName is the name saves before the build tag gave an envelope.
func (k promptKey) legacyName() string {
	return partitionTag(k.Partition) + "-" + digestHex(k.header())[:32] + promptExt
}

func buildTag(engine string) string { return digestHex([]byte(engine))[:12] }

// nameBuild is the build tag of an envelope's file name; ok is false for a
// name without one.
func nameBuild(name string) (string, bool) {
	parts := strings.Split(strings.TrimSuffix(name, promptExt), "-")
	if len(parts) != 3 {
		return "", false
	}
	return parts[1], true
}

func partitionTag(partition string) string { return digestHex([]byte(partition))[:16] }

func digestHex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// errPromptRefused is a seal or restore after wrap@1 refused this model
// host and its one log line was written.
var errPromptRefused = errors.New("modelhost: the prompt cache is kept in memory only")

// refuse records wrap@1's refusal of this model host. The first refusal
// answers err for its one log line; every later one answers
// errPromptRefused, which nobody logs.
func (s *promptStore) refuse(err error) error {
	if s.refused.CompareAndSwap(false, true) {
		return fmt.Errorf("modelhost: the prompt cache is kept in memory only: %w", err)
	}
	return errPromptRefused
}

// promptStore is the account's envelope folder.
type promptStore struct {
	dir    string
	wrap   KeyWrapper
	logger *slog.Logger
	// free reads the free space of the store's volume; nil is the
	// operating system's own reading (promptFreeBytes).
	free func(dir string) (uint64, error)
	// max is the operator's limit, prompt_cache_max_use, zero for none; the
	// free space of the volume bounds the store either way. Guarded by mu.
	max int64
	// off is prompt_cache_persist turned off: nothing is sealed or opened.
	off atomic.Bool
	// cleared counts the store's clears; guarded by mu. A seal that began
	// before a clear keeps nothing, so a Clear or Off removes the
	// conversations being sealed beside it too.
	cleared uint64
	// dropped counts drops per model and engine build (drop); guarded by
	// mu. A seal of that model and build that began before one keeps
	// nothing.
	dropped map[string]uint64
	// refused is wrap@1 refusing this model host: the store keeps nothing
	// on disk from then on and leaves the envelopes there untouched.
	refused atomic.Bool
	// mu serialises writes, eviction and Clear; reads of distinct envelopes
	// run beside them and see a whole file or none (rename).
	mu sync.Mutex
}

// setPolicy applies the person's Faster replies settings live (ruling 14):
// persist off removes every envelope and keeps none from then on; max, the
// operator's limit, evicts down to it at once. Zero or less sets none.
func (s *promptStore) setPolicy(persist bool, limit int64) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.max = max(limit, 0)
	s.off.Store(!persist)
	if !persist {
		return s.clearLocked("")
	}
	s.fitLocked(0, 0, "")
	return nil
}

// errPromptMiss is a restore that found nothing usable.
var errPromptMiss = errors.New("modelhost: no usable persisted prompt")

// seal writes parts, plaintext slot files, as key's envelope, replacing any
// older one, and keeps the store within its budget (fitLocked).
func (s *promptStore) seal(ctx context.Context, key promptKey, parts []string) error {
	if len(parts) == 0 || len(parts) > maxPromptParts {
		return fmt.Errorf("modelhost: an envelope holds 1 to %d parts", maxPromptParts)
	}
	s.mu.Lock()
	began, beganDrop := s.cleared, s.dropped[dropKey(key.Model, key.Engine)]
	s.mu.Unlock()
	header := key.header()
	dataKey := make([]byte, 32)
	if _, err := rand.Read(dataKey); err != nil {
		return err
	}
	wrapped, err := s.wrap.WrapKey(ctx, key.Partition, dataKey, header)
	if errors.Is(err, ErrKeyWrapRefused) {
		return s.refuse(err)
	}
	if err != nil {
		return fmt.Errorf("modelhost: wrap the prompt cache key: %w", err)
	}
	if len(wrapped) == 0 || len(wrapped) > maxPromptWrapped {
		return fmt.Errorf("modelhost: the wrapped key is %d bytes", len(wrapped))
	}
	var salt [sealed.SaltBytes]byte
	if _, err := rand.Read(salt[:]); err != nil {
		return err
	}
	digest := sha256.Sum256(header)
	frames, err := sealed.New(dataKey, salt, digest[:], promptFrame)
	if err != nil {
		return err
	}
	final := filepath.Join(s.dir, key.name())
	// The save holds its lock file's lock while its envelope is unfinished:
	// a sweep leaves the envelope of a save in progress (sweep).
	lock, err := os.CreateTemp(s.dir, "seal-*"+saveLockExt)
	if err != nil {
		return err
	}
	defer func() {
		//unchecked: closing releases the lock; the file is removed after
		lock.Close()
		//unchecked: an empty lock file left behind holds nothing
		os.Remove(lock.Name())
	}()
	if !tryLockSave(lock) {
		return errors.New("modelhost: the save's own lock file is locked")
	}
	tmp, err := os.OpenFile(strings.TrimSuffix(lock.Name(), saveLockExt)+saveExt, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	committed := false
	defer func() {
		if !committed {
			//unchecked: an unfinished envelope is removed; the seal's own error is returned
			tmp.Close()
			//unchecked: as above
			os.Remove(tmp.Name())
		}
	}()
	w := bufio.NewWriterSize(tmp, 1<<20)
	var head []byte
	head = append(head, promptMagic...)
	head = binary.BigEndian.AppendUint32(head, uint32(len(header)))
	head = append(head, header...)
	head = binary.BigEndian.AppendUint32(head, uint32(len(wrapped)))
	head = append(head, wrapped...)
	if _, err := w.Write(head); err != nil {
		return err
	}
	if _, err := w.Write(salt[:]); err != nil {
		return err
	}
	// The plaintext stream is each part's size and its bytes, in order.
	var stream []io.Reader
	for _, part := range parts {
		f, err := os.Open(part)
		if err != nil {
			return err
		}
		defer f.Close()
		info, err := f.Stat()
		if err != nil {
			return err
		}
		stream = append(stream, bytes.NewReader(binary.BigEndian.AppendUint64(nil, uint64(info.Size()))), io.LimitReader(f, info.Size()))
	}
	if err := frames.Seal(ctx, io.MultiReader(stream...), w); err != nil {
		return err
	}
	// No flush to the disk is awaited: every frame authenticates, and an
	// envelope a crash cut short is a miss that is removed.
	if err := w.Flush(); err != nil {
		return err
	}
	info, err := tmp.Stat()
	if err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.off.Load() || s.cleared != began || s.dropped[dropKey(key.Model, key.Engine)] != beganDrop {
		// Turned off or cleared while this envelope was written: it is
		// not kept.
		s.discard(info.Size(), "cleared during save")
		return nil
	}
	if !s.fitLocked(info.Size(), 0, final) {
		s.discard(info.Size(), "no room: larger than the operator's limit or than the free space it would leave")
		return nil
	}
	if err := os.Rename(tmp.Name(), final); err != nil {
		return err
	}
	committed = true
	return nil
}

// open restores key's envelope into dest, one file per sealed part, and
// reports how many parts it wrote. A missing envelope is errPromptMiss; an
// envelope that does not authenticate is removed and is errPromptMiss too.
// Any part it wrote is removed on failure.
func (s *promptStore) open(ctx context.Context, key promptKey, dest []string) (int, error) {
	if s.off.Load() || s.refused.Load() {
		return 0, errPromptMiss
	}
	path := filepath.Join(s.dir, key.name())
	f, err := os.Open(path)
	if errors.Is(err, fs.ErrNotExist) {
		return 0, errPromptMiss
	}
	if err != nil {
		return 0, err
	}
	original, statErr := f.Stat()
	n, err := s.decrypt(ctx, key, bufio.NewReaderSize(f, 1<<20), dest)
	f.Close()
	if err != nil {
		for _, d := range dest {
			//unchecked: a part of a failed restore is removed; the restore's error is returned
			os.Remove(d)
		}
		if errors.Is(err, errPromptMiss) {
			s.mu.Lock()
			// A save may have replaced the envelope since it was read: only
			// the envelope read, by its size and time, is removed.
			if current, e := os.Stat(path); statErr == nil && e == nil && current.Size() == original.Size() &&
				current.ModTime().Equal(original.ModTime()) && os.Remove(path) == nil {
				s.discard(original.Size(), "invalid envelope")
			}
			s.mu.Unlock()
		}
		return 0, err
	}
	now := time.Now()
	//unchecked: recency only orders eviction
	os.Chtimes(path, now, now)
	return n, nil
}

func (s *promptStore) decrypt(ctx context.Context, key promptKey, r io.Reader, dest []string) (int, error) {
	want := key.header()
	magic := make([]byte, len(promptMagic))
	if _, err := io.ReadFull(r, magic); err != nil || string(magic) != promptMagic {
		return 0, errPromptMiss
	}
	header, err := readPromptField(r, maxPromptHeader)
	if err != nil || string(header) != string(want) {
		return 0, errPromptMiss
	}
	wrapped, err := readPromptField(r, maxPromptWrapped)
	if err != nil {
		return 0, errPromptMiss
	}
	dataKey, err := s.wrap.UnwrapKey(ctx, key.Partition, wrapped, header)
	if errors.Is(err, ErrKeyWrapRefused) {
		return 0, s.refuse(err)
	}
	if err != nil || len(dataKey) != 32 {
		if ctx.Err() != nil {
			return 0, ctx.Err()
		}
		return 0, errPromptMiss
	}
	var salt [sealed.SaltBytes]byte
	if _, err := io.ReadFull(r, salt[:]); err != nil {
		return 0, errPromptMiss
	}
	digest := sha256.Sum256(header)
	opening, err := sealed.New(dataKey, salt, digest[:], promptFrame)
	if err != nil {
		return 0, err
	}
	frames := opening.Reader(r)
	//unchecked: Close stops the reading and reports nothing
	defer frames.Close()
	parts := 0
	size := make([]byte, 8)
	for {
		if _, err := io.ReadFull(frames, size); err == io.EOF {
			break
		} else if err != nil {
			return 0, errPromptMiss
		}
		if parts >= len(dest) {
			return 0, errPromptMiss
		}
		n := int64(binary.BigEndian.Uint64(size))
		out, err := os.OpenFile(dest[parts], os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
		if err != nil {
			return 0, err
		}
		copied, err := frames.CopyTo(out, n)
		if cerr := out.Close(); err == nil {
			err = cerr
		}
		if err != nil || copied != n {
			if err != nil && !errors.Is(err, sealed.ErrDamaged) {
				return 0, err
			}
			return 0, errPromptMiss
		}
		parts++
		if err := ctx.Err(); err != nil {
			return 0, err
		}
	}
	// The loop ends on io.EOF, which the frames give only after the last
	// frame with nothing behind it.
	if parts == 0 {
		return 0, errPromptMiss
	}
	return parts, nil
}

func readPromptField(r io.Reader, most int) ([]byte, error) {
	var size [4]byte
	if _, err := io.ReadFull(r, size[:]); err != nil {
		return nil, err
	}
	n := binary.BigEndian.Uint32(size[:])
	if n == 0 || n > uint32(most) {
		return nil, errPromptMiss
	}
	out := make([]byte, n)
	_, err := io.ReadFull(r, out)
	return out, err
}

// sweep runs once when the provider starts. It deletes the unfinished
// envelopes a stopped save left, and leaves those of a save in progress in
// another provider sharing the folder. It keeps the envelopes of engine,
// this provider's build, and of every build in installed, the builds whose
// launches can restore them; it deletes the rest. Each deletion is logged
// with its reason and size. An envelope of engine saved before names held a
// build tag takes its new name.
func (s *promptStore) sweep(engine string, installed []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return
	}
	readable := map[string]bool{buildTag(engine): true}
	for _, build := range installed {
		readable[buildTag(build)] = true
	}
	for _, e := range entries {
		name := e.Name()
		info, err := e.Info()
		if err != nil || !e.Type().IsRegular() {
			continue
		}
		path := filepath.Join(s.dir, name)
		reason := ""
		switch {
		case strings.HasPrefix(name, "seal-") && strings.HasSuffix(name, saveExt):
			if !saveInProgress(path) {
				reason = "an unfinished save"
				//unchecked: a lock file nobody holds locks nothing; a later start finds none
				os.Remove(strings.TrimSuffix(path, saveExt) + saveLockExt)
			}
		case strings.HasSuffix(name, promptExt):
			tag, ok := nameBuild(name)
			if !ok {
				key, read := envelopeKey(path)
				if !read {
					continue
				}
				tag = buildTag(key.Engine)
				if key.Engine == engine && key.legacyName() == name {
					//unchecked: an envelope left under its old name is only missed by a restore
					os.Rename(path, filepath.Join(s.dir, key.name()))
					continue
				}
			}
			if !readable[tag] {
				reason = "no installed engine build reads it"
			}
		}
		if reason != "" && os.Remove(path) == nil {
			s.discard(info.Size(), reason)
		}
	}
}

// envelopeKey reads the key an envelope's plaintext header binds; ok is
// false for a file that is no readable envelope.
func envelopeKey(path string) (promptKey, bool) {
	f, err := os.Open(path)
	if err != nil {
		return promptKey{}, false
	}
	defer f.Close()
	magic := make([]byte, len(promptMagic))
	if _, err := io.ReadFull(f, magic); err != nil || string(magic) != promptMagic {
		return promptKey{}, false
	}
	header, err := readPromptField(f, maxPromptHeader)
	if err != nil {
		return promptKey{}, false
	}
	var key promptKey
	if json.Unmarshal(header, &key) != nil || key.Engine == "" {
		return promptKey{}, false
	}
	return key, true
}

// A save in progress holds the lock of seal-<n>.lock and writes its
// envelope to seal-<n>.tmp.
const (
	saveLockExt = ".lock"
	saveExt     = ".tmp"
)

// holds reports whether the store keeps an envelope of key.
func (s *promptStore) holds(key promptKey) bool {
	_, err := os.Stat(filepath.Join(s.dir, key.name()))
	return err == nil
}

// saveInProgress reports whether a save still writes the unfinished
// envelope at path: its lock file is there and locked.
func saveInProgress(path string) bool {
	lock, err := os.OpenFile(strings.TrimSuffix(path, saveExt)+saveLockExt, os.O_RDWR, 0)
	if err != nil {
		return false
	}
	defer lock.Close()
	return !tryLockSave(lock)
}

// reserve makes room before the engine writes a save of key: the engine's
// plain file and its envelope, each estimated at the size of key's last
// envelope or else of the largest envelope the store holds. Least recently
// used envelopes go first. A save that would not fit is discarded, logged
// with its estimate, and reserve reports false; with no estimate it
// reports true.
func (s *promptStore) reserve(key promptKey) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	estimate := int64(0)
	if info, err := os.Stat(filepath.Join(s.dir, key.name())); err == nil {
		estimate = info.Size()
	} else if entries, err := os.ReadDir(s.dir); err == nil {
		for _, e := range entries {
			if info, err := e.Info(); err == nil && strings.HasSuffix(e.Name(), promptExt) {
				estimate = max(estimate, info.Size())
			}
		}
	}
	if estimate == 0 || s.fitLocked(estimate, estimate, "") {
		return true
	}
	s.discard(estimate, "no room: the save and its plain file would fill the volume")
	return false
}

// discard logs one saved state the store let go, with its reason and size.
func (s *promptStore) discard(size int64, reason string) {
	if s.logger != nil {
		s.logger.Info("prompt cache: discarded a saved chat state", "bytes", size, "reason", reason)
	}
}

// fitLocked discards least recently used envelopes until an envelope of
// incoming bytes fits: the store takes at most as much space as it leaves
// free on its volume, measured now, and at most the operator's limit when
// one is set. transient bytes are still to be written beside it and taken
// back after, the engine's plain file of a save not yet written; they count
// against the free space alone. replacing is the envelope incoming
// replaces, whose bytes it frees. It reports whether incoming fits; one
// that would not fit alone discards nothing. A free space that cannot be
// read leaves the operator's limit alone, logged. The envelopes of every
// engine build share the space and its order: a build no launch uses goes
// on aging, and its states are the first discarded. An envelope another
// provider holds open to restore it stays.
func (s *promptStore) fitLocked(incoming, transient int64, replacing string) bool {
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return true
	}
	type held struct {
		path string
		size int64
		used time.Time
	}
	var all []held
	var others, replaced int64
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), promptExt) || !e.Type().IsRegular() {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		path := filepath.Join(s.dir, e.Name())
		if path == replacing {
			replaced = info.Size()
			continue
		}
		all = append(all, held{path, info.Size(), info.ModTime()})
		others += info.Size()
	}
	read := s.free
	if read == nil {
		read = promptFreeBytes
	}
	free, freeErr := read(s.dir)
	if freeErr != nil && s.logger != nil {
		s.logger.Warn("prompt cache: the free space of its volume is unknown; only the operator's limit bounds it", "error", freeErr)
	}
	room := int64(min(free, uint64(1<<62))) + replaced
	fits := func() (bool, string) {
		if s.max > 0 && others+incoming > s.max {
			return false, "least recently used; the operator's limit"
		}
		if freeErr == nil && others+incoming+transient > room {
			return false, "least recently used; the store keeps no more than it leaves free on its volume"
		}
		return true, ""
	}
	// A state that would not fit with every other one gone costs none of them.
	if s.max > 0 && incoming > s.max || freeErr == nil && incoming+transient > room+others {
		return false
	}
	slices.SortFunc(all, func(a, b held) int { return a.used.Compare(b.used) })
	for _, h := range all {
		ok, reason := fits()
		if ok {
			return true
		}
		if os.Remove(h.path) == nil {
			others -= h.size
			room += h.size
			s.discard(h.size, reason)
		}
	}
	ok, _ := fits()
	return ok
}

// clear removes every envelope of partition, or every envelope when
// partition is empty (ruling 14: the person's Clear and an app's removal).
// clearedMark starts the name of the marker of the last Clear token the
// store applied; the marker is empty and its name carries the token's digest.
const clearedMark = "cleared-"

// clearOnce removes every persisted envelope the first time it sees token,
// and answers whether it did. The marker survives restarts, so a token is
// applied once. An empty token clears nothing.
func (s *promptStore) clearOnce(token string) (bool, error) {
	if token == "" {
		return false, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	mark := clearedMark + digestHex([]byte(token))
	if _, err := os.Lstat(filepath.Join(s.dir, mark)); err == nil {
		return false, nil
	}
	errs := []error{s.clearLocked("")}
	old, _ := filepath.Glob(filepath.Join(s.dir, clearedMark+"*"))
	for _, name := range old {
		if err := os.Remove(name); err != nil && !errors.Is(err, fs.ErrNotExist) {
			errs = append(errs, err)
		}
	}
	f, err := os.OpenFile(filepath.Join(s.dir, mark), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err == nil {
		err = f.Close()
	}
	return true, errors.Join(append(errs, err)...)
}

func (s *promptStore) clear(partition string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.clearLocked(partition)
}

func (s *promptStore) clearLocked(partition string) error {
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return err
	}
	s.cleared++
	prefix := ""
	if partition != "" {
		prefix = partitionTag(partition) + "-"
	}
	var errs []error
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), promptExt) && strings.HasPrefix(e.Name(), prefix) {
			info, statErr := e.Info()
			if err := os.Remove(filepath.Join(s.dir, e.Name())); err == nil && statErr == nil {
				s.discard(info.Size(), "cleared")
			} else if err != nil && !errors.Is(err, fs.ErrNotExist) {
				errs = append(errs, err)
			}
		}
	}
	return errors.Join(errs...)
}
