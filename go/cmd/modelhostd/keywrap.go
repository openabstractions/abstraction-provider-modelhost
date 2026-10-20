package main

import (
	"context"
	"errors"
	"fmt"
	"io"

	credwire "github.com/openabstractions/abstraction-credentials/go/abstraction/credentials/api"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
	"github.com/openabstractions/abstraction-storage/go/layout"
)

// keyWrapService is the runtime's credentials endpoint name: --key-wrap
// naming it reaches the starting runtime's own instance, which the runtime
// names in credentialsEndpointVar (facade FAC-R8), else the installed one.
const (
	keyWrapService         = "credentials-v1"
	credentialsEndpointVar = "ABSTRACTION_CREDENTIALS_ENDPOINT"
)

// keyWrapMaxFrame bounds one wrap@1 exchange: a 32-byte key, a bounded
// scope and associated data, and the frame around them.
const keyWrapMaxFrame = 64 << 10

// credentialsKeyWrap is host.KeyWrapper over the credentials service's
// wrap@1 (credentials CRED-W1), on the endpoint name names, trusted only
// when its server is runtime, the runtime program that started this
// provider, run by this account. Nil for an empty name.
func credentialsKeyWrap(name string, getenv func(string) string, runtime []string) (host.KeyWrapper, error) {
	if name == "" {
		return nil, nil
	}
	var endpoint string
	var err error
	if name == keyWrapService {
		endpoint, err = runtimeEndpoint(getenv, credentialsEndpointVar, keyWrapService)
	} else {
		endpoint, err = serveEndpoint(name)
	}
	if err != nil {
		return nil, err
	}
	if len(runtime) == 0 {
		return nil, errors.New("no runtime program is named to trust as the credentials server; pass --runtime-program")
	}
	principal, err := identity.Self()
	if err != nil {
		return nil, err
	}
	// The starting runtime, which handed this provider its runtime leaf, is
	// the credentials server's process; a provider started without one names
	// the program alone.
	var starter *identity.Process
	if parent, err := identity.StartingRuntime(); err == nil {
		starter = &parent
	} else if !errors.Is(err, identity.ErrNoRuntimeLeaf) {
		return nil, err
	}
	client := listen.FrameClient{Endpoint: endpoint, MaxFrame: keyWrapMaxFrame,
		Server: &listen.ServerExpectation{Principal: principal, Program: identity.CanonicalProgramPath(runtime[0]), Process: starter}}
	return keyWrap{client: credwire.NewWrapClient(client)}, nil
}

type keyWrap struct{ client *credwire.WrapClient }

func (k keyWrap) WrapKey(ctx context.Context, scope string, key, aad []byte) ([]byte, error) {
	result, err := k.client.WithContext(ctx).WrapKey(scope, key, aad)
	if err != nil {
		return nil, err
	}
	if result.Outcome == credwire.WrapKeyOutcomeForbidden {
		return nil, fmt.Errorf("credentials wrap@1 WrapKey: %w", host.ErrKeyWrapRefused)
	}
	if result.Outcome != credwire.WrapKeyOutcomeWrapped {
		return nil, fmt.Errorf("credentials wrap@1 WrapKey: %s", result.Outcome)
	}
	return result.Wrapped, nil
}

func (k keyWrap) UnwrapKey(ctx context.Context, scope string, wrapped, aad []byte) ([]byte, error) {
	result, err := k.client.WithContext(ctx).UnwrapKey(scope, wrapped, aad)
	if err != nil {
		return nil, err
	}
	if result.Outcome == credwire.UnwrapKeyOutcomeForbidden {
		return nil, fmt.Errorf("credentials wrap@1 UnwrapKey: %w", host.ErrKeyWrapRefused)
	}
	if result.Outcome != credwire.UnwrapKeyOutcomeUnwrapped {
		return nil, fmt.Errorf("credentials wrap@1 UnwrapKey: %w", unwrapRefusal{result.Outcome})
	}
	return result.Key, nil
}

// unwrapRefusal is an UnwrapKey outcome other than unwrapped; mismatch is a
// cache miss to the caller.
type unwrapRefusal struct{ outcome credwire.UnwrapKeyOutcome }

func (u unwrapRefusal) Error() string { return u.outcome.String() }

// promptCacheDir is the account's persisted prompt cache folder, private to
// the account and marked no-backup (storage STO-L7, STO-L9), or "" with one
// line on stderr when it cannot be made: the cache then stays off.
func promptCacheDir(stderr io.Writer) string {
	dir, root, err := layout.DefaultPromptCacheDir()
	if err == nil {
		err = layout.Ensure(root, dir)
	}
	if err == nil {
		err = layout.MarkNoBackup(dir)
	}
	if err != nil {
		//unchecked: CLI output; the cache stays off and serving goes on
		fmt.Fprintf(stderr, "modelhostd serve: the persisted prompt cache is off: %v\n", err)
		return ""
	}
	return dir
}
