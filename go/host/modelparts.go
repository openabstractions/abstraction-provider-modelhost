package host

import (
	"log/slog"
	"os"
	"sync"
	"time"

	"github.com/openabstractions/abstraction-storage-over-local-stores/go/gguf"
)

// headerState keeps each model file's header facts, read once per file
// version (its path, size and modification time). The chat facts and the
// launch arguments both read them here.
type headerState struct {
	mu   sync.Mutex
	read map[headerKey]*headerRead
}

type headerKey struct {
	path     string
	size     int64
	modified time.Time
}

type headerRead struct {
	once  sync.Once
	facts gguf.Facts
	err   error
}

// headerFacts is the header facts of the model file at path. A file whose
// header cannot be read, or whose tensor table this reader cannot finish,
// writes one log line per file version; its facts state no parts.
func (h *Host) headerFacts(path string) (gguf.Facts, error) {
	st, err := os.Stat(path)
	if err != nil {
		return gguf.Facts{}, err
	}
	key := headerKey{path: path, size: st.Size(), modified: st.ModTime()}
	h.headers.mu.Lock()
	if h.headers.read == nil {
		h.headers.read = map[headerKey]*headerRead{}
	}
	r := h.headers.read[key]
	if r == nil {
		r = &headerRead{}
		h.headers.read[key] = r
	}
	h.headers.mu.Unlock()
	r.once.Do(func() {
		r.facts, r.err = gguf.ReadFacts(path)
		switch {
		case r.err != nil:
			recordEngine(h.options.Engine.logger, "model header unreadable; the launch adds no table or draft settings",
				slog.String("file", path), slog.String("error", r.err.Error()))
		case !r.facts.Parts:
			recordEngine(h.options.Engine.logger, "model tensor table unreadable; the launch adds no table or draft settings",
				slog.String("file", path))
		}
	})
	return r.facts, r.err
}

// fileParts is what the launch of the file at path follows: its per-layer
// table and its own draft layer. A file without readable facts states
// neither, and llama.cpp keeps its own defaults.
func (h *Host) fileParts(path string) gguf.Facts {
	if path == "" {
		return gguf.Facts{}
	}
	f, err := h.headerFacts(path)
	if err != nil || !f.Parts {
		return gguf.Facts{}
	}
	return f
}
