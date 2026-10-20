package host

import (
	"os"
	"path/filepath"
	"strings"
)

// drop removes every envelope saved for model on engine, the build that
// computed it, and discards any save of them still being written:
// a proof of a part the model's launch read failed, and nothing computed
// from that part may be restored. Each deletion is logged
// with its reason and size.
// dropKey names a model and engine build in promptStore.dropped.
func dropKey(model, engine string) string { return model + "\x00" + engine }

func (s *promptStore) drop(model, engine string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	// A seal of model on engine that began before this drop finds the
	// count changed and discards its envelope.
	if s.dropped == nil {
		s.dropped = map[string]uint64{}
	}
	s.dropped[dropKey(model, engine)]++
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return
	}
	for _, e := range entries {
		name := e.Name()
		if !strings.HasSuffix(name, promptExt) || !e.Type().IsRegular() {
			continue
		}
		if tag, ok := nameBuild(name); ok && tag != buildTag(engine) {
			continue
		}
		path := filepath.Join(s.dir, name)
		key, ok := envelopeKey(path)
		if !ok || key.Model != model || key.Engine != engine {
			continue
		}
		info, err := e.Info()
		if err == nil && os.Remove(path) == nil {
			s.discard(info.Size(), "the proof of a part its model read failed")
		}
	}
}
