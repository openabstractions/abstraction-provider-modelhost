package host

import (
	"strings"

	router "github.com/openabstractions/abstraction-router/go"
)

// ResidentModels details each loaded model for the router's resident view
// (router.thrift ResidentModel): the card its lease holds, the lease's bytes,
// its last use, and when the idle check unloads it, which is the last use
// plus the model's own idle time (MODELHOST-H8). A lease on system memory
// names no card. Each model's row says what loaded it: OA, or the engine
// with the reason (ruling BB section 5).
func (h *Host) ResidentModels() []router.ResidentModel {
	loaded := h.resources.Loaded()
	out := make([]router.ResidentModel, 0, len(loaded))
	for _, l := range loaded {
		m := router.ResidentModel{Model: l.Name, Bytes: l.Amount, LastUsed: l.LastUsed, UnloadAt: l.UnloadAt}
		if strings.HasPrefix(l.Resource, cardResourcePrefix) {
			m.Cards = []string{l.Resource}
		}
		h.engineMu.Lock()
		if p := h.engines[h.hosts[l.Name]]; p != nil {
			m.LoadedBy, m.LoadReason = p.loadedBy, p.loadReason
		}
		h.engineMu.Unlock()
		out = append(out, m)
	}
	return out
}
