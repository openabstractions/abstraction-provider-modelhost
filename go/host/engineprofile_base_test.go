package host

import (
	"bytes"
	"log/slog"
	"reflect"
	"strings"
	"testing"
	"time"

	modelservice "github.com/openabstractions/abstraction-model/go/service"
)

const hereticFamily = "qwen4-35b-a3b-heretic"

func TestFineTuneUsesItsBaseEngineProfile(t *testing.T) {
	if got := modelservice.FamilyBase(hereticFamily); got != "qwen4-35b-a3b" {
		t.Fatalf("catalogue base of %s = %q", hereticFamily, got)
	}
	if got := profileForFamily(hereticFamily); got.SlotContext != slotContextDivided {
		t.Fatalf("fine-tune slot context = %q, want divided", got.SlotContext)
	}
	recipe := profileCache(hereticFamily, nil, 0)
	base := profileCache("qwen4-35b-a3b", nil, 0)
	if recipe.idle != 30*time.Minute || !reflect.DeepEqual(recipe, base) {
		t.Fatalf("fine-tune recipe idle=%s equal=%v, want 30m and base recipe", recipe.idle, reflect.DeepEqual(recipe, base))
	}
	entry, ok := modelservice.CatalogEntry("sha256:412000bbbca3f164ba0912a88ee0b6e24758221f40274ca7c73871738c2276d5", 36007915232)
	if !ok || entry.Family != hereticFamily || entry.DownloadBytes != 36007915232 {
		t.Fatalf("fine-tune own catalogue entry = %+v, %v", entry, ok)
	}
	h := &Host{}
	plan := h.contextPlan(entry, true)
	if plan.family != hereticFamily || plan.context != 262144 || plan.slots != 1 {
		t.Fatalf("fine-tune plan = %+v", plan)
	}
}

func TestFamilyWithoutProfileOrBaseUsesDefault(t *testing.T) {
	got := profileCache("unprofiled-family-without-base", nil, 0)
	want := profileCache("default", nil, 0)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("unprofiled family recipe %+v, want default %+v", got, want)
	}
}

func TestWrongBaseFallsBackToDefaultWithOneLogLine(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })
	const family = "wrong-base-family-for-test"
	if got := profileForFamilyBase(family, "missing-base-family"); !reflect.DeepEqual(got, engineProfiles["default"]) {
		t.Fatalf("wrong base profile = %+v, want default", got)
	}
	_ = profileForFamilyBase(family, "missing-base-family")
	if lines := strings.Count(buf.String(), "\n"); lines != 1 {
		t.Fatalf("wrong base logged %d lines, want 1: %q", lines, buf.String())
	}
	if !strings.Contains(buf.String(), family) || !strings.Contains(buf.String(), "missing-base-family") {
		t.Fatalf("wrong base log = %q", buf.String())
	}
}
