package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	credentials "github.com/openabstractions/abstraction-credentials/go"
	credwire "github.com/openabstractions/abstraction-credentials/go/abstraction/credentials/api"
	credservice "github.com/openabstractions/abstraction-credentials/go/service"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

// memoryStore is a platform credential store held in this test's memory.
type memoryStore struct {
	mu    sync.Mutex
	items map[string][]byte
}

func (m *memoryStore) Name() string        { return "memory-test" }
func (m *memoryStore) MaxSecretBytes() int { return credentials.MaxSecretBytes }
func (m *memoryStore) Put(key string, secret []byte) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.items[key] = bytes.Clone(secret)
	return nil
}
func (m *memoryStore) Get(key string) ([]byte, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	v, ok := m.items[key]
	if !ok {
		return nil, credentials.ErrNotFound
	}
	return bytes.Clone(v), nil
}
func (m *memoryStore) Delete(key string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.items, key)
	return nil
}

// TestKeyWrapRoundTripThroughCredentials runs the model host's key wrapping
// (credentials CRED-W1) on its production path: modelhostd's --key-wrap
// client, trusting the credentials server by program, against a real
// credentials host on its own endpoint, which admits only the program it
// designates. A key round-trips; another aad, another scope and a revoked
// wrapping key read mismatch; an undesignated caller reads forbidden.
func TestKeyWrapRoundTripThroughCredentials(t *testing.T) {
	endpoint := fmt.Sprintf(`\\.\pipe\modelhost-keywrap-test-%d-%d`, os.Getpid(), fixtureEndpointSequence.Add(1))
	if runtime.GOOS != "windows" {
		dir, err := os.MkdirTemp("", "kw-")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { os.RemoveAll(dir) })
		endpoint = filepath.Join(dir, "s")
	}
	if err := listen.CanEver(endpoint, listen.Program); err != nil {
		t.Skipf("this platform's socket endpoint cannot carry Program proof: %v", err)
	}
	holder, err := credentials.Open(credentials.Config{Backend: &memoryStore{items: map[string][]byte{}}})
	if err != nil {
		t.Fatal(err)
	}
	decide := func(context.Context, credwire.Subject, string, string) (string, error) { return "not_granted", nil }
	h, err := credservice.Listen(endpoint, holder, decide, nil)
	if err != nil {
		t.Fatal(err)
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	var designated atomic.Bool
	var caller atomic.Pointer[credwire.Subject]
	h.KeyWrapCaller = func(_ context.Context, peer *identity.Peer) bool {
		subject, err := credservice.SubjectFromPeer(peer)
		if err != nil {
			return false
		}
		caller.Store(&subject)
		return designated.Load() && identity.SameSubjectProgram(subject.Program, self)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- h.Serve(ctx) }()
	t.Cleanup(func() {
		cancel()
		if err := <-done; err != nil {
			t.Error(err)
		}
	})

	wrapper, err := credentialsKeyWrap(endpoint, func(string) string { return "" }, []string{self})
	if err != nil || wrapper == nil {
		t.Fatalf("key wrap client: %v %v", wrapper, err)
	}
	call, stop := context.WithTimeout(context.Background(), 30*time.Second)
	defer stop()
	key := bytes.Repeat([]byte{7}, credentials.WrapKeyBytes)
	scope, aad := "account/app:opencode", []byte("binding header")

	if _, err := wrapper.WrapKey(call, scope, key, aad); !errors.Is(err, host.ErrKeyWrapRefused) {
		t.Fatalf("an undesignated caller wrapped a key: %v", err)
	}
	designated.Store(true)
	wrapped, err := wrapper.WrapKey(call, scope, key, aad)
	if err != nil || len(wrapped) == 0 || bytes.Contains(wrapped, key) {
		t.Fatalf("wrap: %x %v", wrapped, err)
	}
	got, err := wrapper.UnwrapKey(call, scope, wrapped, aad)
	if err != nil || !bytes.Equal(got, key) {
		t.Fatalf("unwrap: %x %v", got, err)
	}
	var refusal unwrapRefusal
	if _, err := wrapper.UnwrapKey(call, scope, wrapped, []byte("another header")); !errors.As(err, &refusal) || refusal.outcome != credwire.UnwrapKeyOutcomeMismatch {
		t.Fatalf("another aad: %v", err)
	}
	if _, err := wrapper.UnwrapKey(call, "account/app:other", wrapped, aad); !errors.As(err, &refusal) || refusal.outcome != credwire.UnwrapKeyOutcomeMismatch {
		t.Fatalf("another scope: %v", err)
	}

	// The wrapping key is a runtime-internal record: List shows it, Store
	// refuses its kind, and revoking it clears every envelope at once.
	bound := *caller.Load()
	page := holder.List(bound.Account, "", 16)
	var record *credwire.Metadata
	for i := range page.Records {
		if page.Records[i].Kind == credentials.KindWrapKey {
			record = &page.Records[i]
		}
	}
	if record == nil {
		t.Fatalf("List shows no wrapping key: %+v", page)
	}
	stored := holder.Store(bound, "", credwire.Registration{Name: "forged", Kind: credentials.KindWrapKey,
		Scope: credwire.Scope{Targets: []string{"localhost"}, Consumers: []string{credentials.WrapContract}}, Secret: []byte("00")})
	if stored.Outcome != credwire.StoreOutcomeUnsupportedKind {
		t.Fatalf("Store of the wrap-key kind: %s", stored.Outcome)
	}
	if revoked := holder.Revoke(bound, record.Revision, record.Name); revoked.Outcome != credwire.RevokeOutcomeRevoked {
		t.Fatalf("revoke: %s", revoked.Outcome)
	}
	if _, err := wrapper.UnwrapKey(call, scope, wrapped, aad); !errors.As(err, &refusal) || refusal.outcome != credwire.UnwrapKeyOutcomeMismatch {
		t.Fatalf("after revoke: %v", err)
	}
	again, err := wrapper.WrapKey(call, scope, key, aad)
	if err != nil {
		t.Fatalf("wrap after revoke: %v", err)
	}
	if got, err := wrapper.UnwrapKey(call, scope, again, aad); err != nil || !bytes.Equal(got, key) {
		t.Fatalf("unwrap under the new key: %v", err)
	}
}
