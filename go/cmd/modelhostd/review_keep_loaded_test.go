package main

import (
	"testing"

	configwire "github.com/openabstractions/abstraction-config/go/abstraction/config"
	"github.com/openabstractions/abstraction-provider-modelhost/go/declaration"
)

// A person who never chose a size gets a store bounded by free space alone:
// the catalogue default of prompt_cache_max_use, as a typed read answers
// it, sets no operator limit.
func TestReviewUnsetSizeSetsNoOperatorLimit(t *testing.T) {
	var entry configwire.Entry
	for _, d := range configwire.ConfigKeyDescriptors() {
		if d.Key == declaration.PromptCacheMaxUseKey {
			entry = configwire.Entry{Key: d.Key, Value: d.Default, Origin: configwire.KeyOrigin{State: configwire.KeyState("default")}}
		}
	}
	_, max, _, err := promptPolicy(configwire.ReadResult{Outcome: configwire.ReadOutcomeRead, Entries: []configwire.Entry{entry}})
	if err != nil {
		t.Fatal(err)
	}
	if max != 0 {
		t.Fatalf("an unset Faster replies size bounds the store at %d bytes", max)
	}
}
