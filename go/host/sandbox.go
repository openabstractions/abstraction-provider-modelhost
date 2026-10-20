package host

import (
	"crypto/sha256"
	"encoding/hex"
	"path/filepath"

	identity "github.com/openabstractions/abstraction-identity"
)

// The chat engine runs where the kernel refuses it every network socket
// (provider kit KIT-P7; MODELHOST-L7): on Windows in an AppContainer with
// no network capability. Each served model has its own sandbox, made at its
// first launch from what this provider resolved in its own declaration's
// stores: read on the model file and its projector, and nothing else. The
// engine folder's read-only engine ACL lets every AppContainer read and run
// it (programfiles). A caller names a model of the allowlist and never a
// path. The launch folder of the engine's socket admits the container for
// that launch alone (enginelaunch.NewSocketDirAdmitting) and is the
// engine's temporary folder. A launch the sandbox cannot
// hold runs without the deny, with its reason recorded, and keeps the
// sampled socket check (engineproc.Owned.Sampled).

// SandboxFolder holds the chat engine's sandbox manifests in the provider's
// state folder, one per model and engine release.
func SandboxFolder(state string) string { return filepath.Join(state, "engine-sandbox") }

// sandboxLabel names one launch set's sandbox: the state folder, the engine
// release, the model file and its projector. A model or release that
// changes gets a sandbox of its own, so a file that is gone leaves only its
// own sandbox unusable.
func sandboxLabel(state, release, model, projector string) string {
	sum := sha256.Sum256([]byte(identity.PathNameKey(state) + "\x00" + release + "\x00" +
		identity.PathNameKey(model) + "\x00" + identity.PathNameKey(projector)))
	return hex.EncodeToString(sum[:6])
}
