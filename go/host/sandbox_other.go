//go:build !windows

package host

import (
	"runtime"

	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
)

// containChat has no AppContainer to prepare outside Windows; the chat
// engine's deny there is the kit's DenyNetwork (KIT-P7), and this provider
// pins no chat engine outside Windows.
func (e Engine) containChat(string, string) (*sandbox.Launch, error) { return nil, nil }

// containVideo has no AppContainer to prepare outside Windows either.
func (e VideoEngine) containVideo(videoBuild, []string) (*sandbox.Launch, error) { return nil, nil }

// denyByStart reports whether this platform's deny is made by the start
// itself (engineproc.Spec.DenyNetwork).
func denyByStart() bool { return runtime.GOOS == "linux" || runtime.GOOS == "darwin" }
