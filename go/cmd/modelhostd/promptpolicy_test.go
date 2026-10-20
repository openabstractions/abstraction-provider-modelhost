package main

import (
	"context"
	"fmt"
	"slices"
	"testing"

	configwire "github.com/openabstractions/abstraction-config/go/abstraction/config"
	"github.com/openabstractions/abstraction-provider-modelhost/go/declaration"
)

// Ruling 14: the model host applies the Faster replies settings when it
// starts and again at each change; an absent value is its default.
func TestTheFasterRepliesSettingsApplyAtStartAndAtEachChange(t *testing.T) {
	policy := func(persist bool, max int64, clear string) *configwire.ReadResult {
		return &configwire.ReadResult{Outcome: configwire.ReadOutcomeRead, Entries: []configwire.Entry{
			{Key: declaration.PromptCachePersistKey, Value: &configwire.Value{Kind: configwire.ValueKindBoolean, Boolean: persist}},
			{Key: declaration.PromptCacheMaxUseKey, Value: &configwire.Value{Kind: configwire.ValueKindBytes, Bytes: max}},
			{Key: declaration.PromptCacheClearKey, Value: &configwire.Value{Kind: configwire.ValueKindText, Text: clear}}}}
	}
	config := struct {
		fakeConfig
		*fakeObserver
	}{fakeConfig{result: configwire.ReadResult{Outcome: configwire.ReadOutcomeRead}}, &fakeObserver{answers: []configwire.ConfigObservationV2{
		{Outcome: configwire.ObservationOutcomeV2Unchanged, Cursor: "1"},
		{Outcome: configwire.ObservationOutcomeV2Changed, Cursor: "2", Snapshot: policy(false, 1<<30, "")},
		{Outcome: configwire.ObservationOutcomeV2Changed, Cursor: "3", Snapshot: policy(true, 8<<30, "token-1")},
	}}}
	want := []string{"true 0 ", "false 1073741824 ", "true 8589934592 token-1"}
	var applied []string
	each := make(chan string)
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() {
		defer close(done)
		watchPromptPolicy(ctx, config, func(persist bool, max int64, clear string) error {
			select {
			case each <- fmt.Sprintf("%t %d %s", persist, max, clear):
			case <-ctx.Done():
			}
			return nil
		}, func(err error) { t.Error(err) })
	}()
	for len(applied) < len(want) {
		select {
		case got := <-each:
			applied = append(applied, got)
		case <-t.Context().Done():
			t.Fatalf("applied %q before the test ended, want %q", applied, want)
		}
	}
	cancel()
	<-done
	if !slices.Equal(applied, want) {
		t.Fatalf("applied %q, want %q", applied, want)
	}
}
