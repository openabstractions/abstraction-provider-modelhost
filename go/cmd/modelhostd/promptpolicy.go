package main

import (
	"context"
	"fmt"

	configwire "github.com/openabstractions/abstraction-config/go/abstraction/config"
	"github.com/openabstractions/abstraction-provider-modelhost/go/declaration"
)

// promptPolicyKeys are the person's Faster replies settings the model host
// reads live (ruling 14 of 2026-11-24).
var promptPolicyKeys = []string{declaration.PromptCachePersistKey, declaration.PromptCacheMaxUseKey, declaration.PromptCacheClearKey}

// promptPolicy is prompt_cache_persist, prompt_cache_max_use and
// prompt_cache_clear's token from a typed read; an absent value is its
// catalogue default (on, zero for the model host's own default size, and no
// token).
func promptPolicy(result configwire.ReadResult) (persist bool, max int64, clear string, err error) {
	if result.Outcome != configwire.ReadOutcomeRead {
		return true, 0, "", fmt.Errorf("Faster replies settings read answered %s%s", result.Outcome, refusalText(result.Refusal))
	}
	persist = true
	for _, entry := range result.Entries {
		switch {
		case entry.Value == nil:
		case entry.Key == declaration.PromptCachePersistKey && entry.Value.Kind == configwire.ValueKindBoolean:
			persist = entry.Value.Boolean
		case entry.Key == declaration.PromptCacheMaxUseKey && entry.Value.Kind == configwire.ValueKindBytes:
			max = entry.Value.Bytes
		case entry.Key == declaration.PromptCacheClearKey && entry.Value.Kind == configwire.ValueKindText:
			clear = entry.Value.Text
		}
	}
	return persist, max, clear, nil
}

// watchPromptPolicy applies the Faster replies settings once and again at
// each change of any of its keys, until ctx ends. A failed read or observation
// keeps the settings in force and is logged once per distinct failure; the
// next observation waits the model_context watch's pause.
func watchPromptPolicy(ctx context.Context, config interface {
	typedReader
	typedObserver
}, apply func(persist bool, max int64, clear string) error, logf func(error)) {
	applied := false
	read := func(result configwire.ReadResult) {
		persist, max, clear, err := promptPolicy(result)
		if err == nil {
			err = apply(persist, max, clear)
			applied = true
		}
		if err != nil {
			logf(err)
		}
	}
	if result, err := config.ReadTypedContext(ctx, promptPolicyKeys); err != nil {
		logf(fmt.Errorf("Faster replies settings read failed; the defaults apply: %w", err))
	} else {
		read(result)
	}
	if !applied {
		//unchecked: the defaults apply; a failure is the store's own and is logged by it
		apply(true, 0, "")
	}
	cursor, backoff, logged := "", contextWatchBackoff, ""
	for ctx.Err() == nil {
		observation, err := config.ObserveTypedKeysContext(ctx, promptPolicyKeys, cursor, contextWatchWait.Milliseconds())
		if ctx.Err() != nil {
			return
		}
		if err == nil && observation.Outcome != configwire.ObservationOutcomeV2Unchanged && observation.Outcome != configwire.ObservationOutcomeV2Changed &&
			observation.Outcome != configwire.ObservationOutcomeV2Gap {
			err = fmt.Errorf("answered %s%s", observation.Outcome, refusalText(observation.Refusal))
		}
		if err != nil {
			if text := err.Error(); text != logged {
				logged = text
				logf(fmt.Errorf("Faster replies settings watch: %w", err))
			}
			cursor = ""
			if !contextWatchPause(ctx, backoff) {
				return
			}
			backoff = min(backoff*2, contextWatchBackoffMax)
			continue
		}
		backoff, logged, cursor = contextWatchBackoff, "", observation.Cursor
		if observation.Outcome != configwire.ObservationOutcomeV2Unchanged && observation.Snapshot != nil {
			read(*observation.Snapshot)
		}
	}
}
