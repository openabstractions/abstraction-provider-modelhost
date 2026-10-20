package host

import (
	"context"
	"errors"
)

// KeyWrapper wraps the 32-byte data keys the persisted prompt cache seals
// its envelopes with: the credentials service's wrap@1 (credentials
// CRED-W1; ruling 13 of 2026-11-24). scope is the account and app an
// envelope binds; aad is its binding header.
type KeyWrapper interface {
	WrapKey(ctx context.Context, scope string, key, aad []byte) ([]byte, error)
	UnwrapKey(ctx context.Context, scope string, wrapped, aad []byte) ([]byte, error)
}

// ErrKeyWrapRefused is a KeyWrapper's answer when the credentials service
// refuses this model host (wrap@1 forbidden; ruling 2026-12-05 batch 2
// addendum A2). The prompt cache then stays in memory only: nothing is
// sealed, opened or removed on disk, and one log line says so.
var ErrKeyWrapRefused = errors.New("credentials wrap@1 refused this model host")
