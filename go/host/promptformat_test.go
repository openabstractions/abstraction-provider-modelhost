package host

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"io"
	"testing"

	"github.com/openabstractions/abstraction-credentials/go/sealed"
)

// oldFrames is an envelope's frame stream as saves before the shared sealing
// wrote it, one frame at a time: promptFrame bytes a frame, each frame's
// nonce the salt and its counter, its associated data the header digest,
// the counter and whether it is the last frame, which alone holds less.
func oldFrames(t *testing.T, key []byte, salt [sealed.SaltBytes]byte, digest [32]byte, plain []byte) []byte {
	t.Helper()
	block, err := aes.NewCipher(key)
	if err != nil {
		t.Fatal(err)
	}
	aead, err := cipher.NewGCM(block)
	if err != nil {
		t.Fatal(err)
	}
	var out []byte
	for count := uint64(0); ; count++ {
		take := min(promptFrame, len(plain))
		last := take < promptFrame
		nonce := binary.BigEndian.AppendUint64(append([]byte(nil), salt[:]...), count)
		aad := binary.BigEndian.AppendUint64(append([]byte(nil), digest[:]...), count)
		if last {
			aad = append(aad, 1)
		} else {
			aad = append(aad, 0)
		}
		ciphertext := aead.Seal(nil, nonce, plain[:take], aad)
		out = binary.BigEndian.AppendUint32(out, uint32(len(ciphertext)))
		out = append(out, ciphertext...)
		plain = plain[take:]
		if last {
			return out
		}
	}
}

// Saved chats sealed before the shared sealing stay readable: the store's
// frames are the same bytes the old saves wrote, for every size, an exact
// multiple of a frame included, and they open back whole.
func TestSavedChatsBeforeTheSharedSealingStillOpen(t *testing.T) {
	key, salt, err := sealed.NewKey()
	if err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256([]byte("binding header"))
	stream, err := sealed.New(key, salt, digest[:], promptFrame)
	if err != nil {
		t.Fatal(err)
	}
	for _, size := range []int{0, 1, promptFrame, 3*promptFrame + 7} {
		plain := make([]byte, size)
		if _, err := rand.Read(plain); err != nil {
			t.Fatal(err)
		}
		old := oldFrames(t, key, salt, digest, plain)
		var now bytes.Buffer
		if err := stream.Seal(t.Context(), bytes.NewReader(plain), &now); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(now.Bytes(), old) {
			t.Fatalf("%d bytes: the store seals other bytes than the old saves", size)
		}
		r := stream.Reader(bytes.NewReader(old))
		back, err := io.ReadAll(r)
		r.Close()
		if err != nil || !bytes.Equal(back, plain) {
			t.Fatalf("%d bytes: an old save read back %d bytes, %v", size, len(back), err)
		}
	}
	whole := oldFrames(t, key, salt, digest, make([]byte, 2*promptFrame+1))
	for name, broken := range map[string][]byte{
		"cut short":  whole[:len(whole)-1],
		"two joined": append(append([]byte(nil), whole...), whole...),
	} {
		r := stream.Reader(bytes.NewReader(broken))
		_, err := io.ReadAll(r)
		r.Close()
		if !errors.Is(err, sealed.ErrDamaged) {
			t.Fatalf("a save %s read %v", name, err)
		}
	}
	if err := stream.Seal(t.Context(), bytes.NewReader(make([]byte, 3*promptFrame)), &failingWriter{n: 2}); err == nil {
		t.Fatal("a seal whose writes fail reported success")
	}
}

// failingWriter fails its nth write.
type failingWriter struct{ n int }

func (w *failingWriter) Write(p []byte) (int, error) {
	if w.n--; w.n <= 0 {
		return 0, errors.New("disk full")
	}
	return len(p), nil
}
