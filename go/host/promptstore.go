package host

import (
	"bufio"
	"context"
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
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
// one app finds its envelopes, then the header's digest.
func (k promptKey) name() string {
	return partitionTag(k.Partition) + "-" + digestHex(k.header())[:32] + promptExt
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
	dir  string
	wrap KeyWrapper
	// max is the store's bound, prompt_cache_max_use; guarded by mu.
	max int64
	// off is prompt_cache_persist turned off: nothing is sealed or opened.
	off atomic.Bool
	// cleared counts the store's clears; guarded by mu. A seal that began
	// before a clear keeps nothing, so a Clear or Off removes the
	// conversations being sealed beside it too.
	cleared uint64
	// refused is wrap@1 refusing this model host: the store keeps nothing
	// on disk from then on and leaves the envelopes there untouched.
	refused atomic.Bool
	// mu serialises writes, eviction and Clear; reads of distinct envelopes
	// run beside them and see a whole file or none (rename).
	mu sync.Mutex
}

// setPolicy applies the person's Faster replies settings live (ruling 14):
// persist off removes every envelope and keeps none from then on; max, the
// store's bound, evicts down to it at once. A max of zero or less is
// DefaultPromptCacheMax.
func (s *promptStore) setPolicy(persist bool, max int64) error {
	if max <= 0 {
		max = DefaultPromptCacheMax
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.max = max
	s.off.Store(!persist)
	if !persist {
		return s.clearLocked("")
	}
	s.evictLocked("")
	return nil
}

// errPromptMiss is a restore that found nothing usable.
var errPromptMiss = errors.New("modelhost: no usable persisted prompt")

// seal writes parts, plaintext slot files, as key's envelope, replacing any
// older one, and keeps the store under its bound.
func (s *promptStore) seal(ctx context.Context, key promptKey, parts []string) error {
	if len(parts) == 0 || len(parts) > maxPromptParts {
		return fmt.Errorf("modelhost: an envelope holds 1 to %d parts", maxPromptParts)
	}
	s.mu.Lock()
	began := s.cleared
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
	aead, err := promptAEAD(dataKey)
	if err != nil {
		return err
	}
	final := filepath.Join(s.dir, key.name())
	tmp, err := os.CreateTemp(s.dir, "seal-*.tmp")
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
	frames := &promptFrames{aead: aead, bound: sha256.Sum256(header), out: w}
	if _, err := rand.Read(frames.salt[:]); err != nil {
		return err
	}
	if _, err := w.Write(frames.salt[:]); err != nil {
		return err
	}
	var plain []byte
	for _, part := range parts {
		f, err := os.Open(part)
		if err != nil {
			return err
		}
		info, err := f.Stat()
		if err != nil {
			f.Close()
			return err
		}
		plain = binary.BigEndian.AppendUint64(plain[:0], uint64(info.Size()))
		if err := frames.write(plain); err != nil {
			f.Close()
			return err
		}
		_, err = io.Copy(frames, f)
		f.Close()
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if err := frames.close(); err != nil {
		return err
	}
	if err := w.Flush(); err != nil {
		return err
	}
	if err := tmp.Sync(); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.off.Load() || s.cleared != began {
		// Turned off or cleared while this envelope was written: it is
		// not kept.
		return nil
	}
	if err := os.Rename(tmp.Name(), final); err != nil {
		return err
	}
	committed = true
	s.evictLocked(final)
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
	n, err := s.decrypt(ctx, key, bufio.NewReaderSize(f, 1<<20), dest)
	f.Close()
	if err != nil {
		for _, d := range dest {
			//unchecked: a part of a failed restore is removed; the restore's error is returned
			os.Remove(d)
		}
		if errors.Is(err, errPromptMiss) {
			s.mu.Lock()
			//unchecked: a damaged or foreign envelope is dropped; the miss is the answer
			os.Remove(path)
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
	aead, err := promptAEAD(dataKey)
	if err != nil {
		return 0, err
	}
	frames := &promptFrames{aead: aead, bound: sha256.Sum256(header), in: r}
	if _, err := io.ReadFull(r, frames.salt[:]); err != nil {
		return 0, errPromptMiss
	}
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
		copied, err := io.Copy(out, io.LimitReader(frames, n))
		if cerr := out.Close(); err == nil {
			err = cerr
		}
		if err != nil || copied != n {
			if err != nil && !errors.Is(err, errPromptMiss) {
				return 0, err
			}
			return 0, errPromptMiss
		}
		parts++
		if err := ctx.Err(); err != nil {
			return 0, err
		}
	}
	if !frames.ended || parts == 0 {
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

func promptAEAD(key []byte) (cipher.AEAD, error) {
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	return cipher.NewGCM(block)
}

// promptFrames is the envelope's framed stream: each frame is a 4-byte
// ciphertext length and the ciphertext of at most promptFrame plaintext
// bytes. Its nonce is the envelope's random salt and the frame's counter,
// and its associated data is the header's digest, the counter and whether it
// is the last frame. A reordered, dropped or truncated frame fails.
type promptFrames struct {
	aead  cipher.AEAD
	bound [32]byte
	salt  [4]byte
	count uint64
	// writing
	out     io.Writer
	pending []byte
	// reading
	in    io.Reader
	plain []byte
	ended bool
}

func (f *promptFrames) nonce() []byte {
	n := make([]byte, 0, 12)
	n = append(n, f.salt[:]...)
	return binary.BigEndian.AppendUint64(n, f.count)
}

func (f *promptFrames) aad(last bool) []byte {
	a := append([]byte{}, f.bound[:]...)
	a = binary.BigEndian.AppendUint64(a, f.count)
	if last {
		return append(a, 1)
	}
	return append(a, 0)
}

func (f *promptFrames) Write(p []byte) (int, error) {
	n := len(p)
	for len(p) > 0 {
		take := min(promptFrame-len(f.pending), len(p))
		f.pending = append(f.pending, p[:take]...)
		p = p[take:]
		if len(f.pending) == promptFrame {
			if err := f.emit(false); err != nil {
				return 0, err
			}
		}
	}
	return n, nil
}

func (f *promptFrames) write(p []byte) error { _, err := f.Write(p); return err }

func (f *promptFrames) emit(last bool) error {
	sealed := f.aead.Seal(nil, f.nonce(), f.pending, f.aad(last))
	var size [4]byte
	binary.BigEndian.PutUint32(size[:], uint32(len(sealed)))
	if _, err := f.out.Write(size[:]); err != nil {
		return err
	}
	if _, err := f.out.Write(sealed); err != nil {
		return err
	}
	f.count++
	f.pending = f.pending[:0]
	return nil
}

// close writes the last frame, which may be empty.
func (f *promptFrames) close() error { return f.emit(true) }

func (f *promptFrames) Read(p []byte) (int, error) {
	for len(f.plain) == 0 {
		if f.ended {
			return 0, io.EOF
		}
		if err := f.next(); err != nil {
			return 0, err
		}
	}
	n := copy(p, f.plain)
	f.plain = f.plain[n:]
	return n, nil
}

func (f *promptFrames) next() error {
	var size [4]byte
	if _, err := io.ReadFull(f.in, size[:]); err != nil {
		return errPromptMiss
	}
	n := binary.BigEndian.Uint32(size[:])
	if n < uint32(f.aead.Overhead()) || n > uint32(promptFrame+f.aead.Overhead()) {
		return errPromptMiss
	}
	sealed := make([]byte, n)
	if _, err := io.ReadFull(f.in, sealed); err != nil {
		return errPromptMiss
	}
	// The frame says whether it is the last by which associated data opens it.
	for _, last := range []bool{false, true} {
		if plain, err := f.aead.Open(sealed[:0:0], f.nonce(), sealed, f.aad(last)); err == nil {
			f.plain, f.ended = plain, last
			f.count++
			if last {
				// Nothing may follow the last frame.
				var extra [1]byte
				if k, _ := f.in.Read(extra[:]); k != 0 {
					return errPromptMiss
				}
			}
			return nil
		}
	}
	return errPromptMiss
}

// evictLocked removes the least recently used envelopes until the store
// holds at most its bound; keep, the envelope just written, goes last.
func (s *promptStore) evictLocked(keep string) {
	if s.max <= 0 {
		return
	}
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return
	}
	type held struct {
		path string
		size int64
		used time.Time
	}
	var all []held
	var total int64
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), promptExt) || !e.Type().IsRegular() {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		path := filepath.Join(s.dir, e.Name())
		all = append(all, held{path, info.Size(), info.ModTime()})
		total += info.Size()
	}
	slices.SortFunc(all, func(a, b held) int {
		if (a.path == keep) != (b.path == keep) {
			if a.path == keep {
				return 1
			}
			return -1
		}
		return a.used.Compare(b.used)
	})
	for _, h := range all {
		if total <= s.max {
			return
		}
		if os.Remove(h.path) == nil {
			total -= h.size
		}
	}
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
			if err := os.Remove(filepath.Join(s.dir, e.Name())); err != nil && !errors.Is(err, fs.ErrNotExist) {
				errs = append(errs, err)
			}
		}
	}
	return errors.Join(errs...)
}
