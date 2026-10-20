package main

import (
	"errors"
	"fmt"
	"os"
	"regexp"
	"runtime"
	"strings"
	"syscall"

	"github.com/openabstractions/abstraction-facade/go-core/bootstrap"
	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
)

// leaseRuntime is the runtime whose resource service a modelhostd command
// leases from when its starter names that runtime: the endpoint, the
// runtime's program, and the exact process serving it.
//
// modelhostd leases only from that one process, run by this account from
// that program, and a scratch runtime is never the account's installed
// runtime. A program that starts a runtime of its own and names it here
// gains only leases granted by that runtime, which governs nothing the
// person's engines hold, and an engine started under them is a program of
// the account the caller could start itself.
type leaseRuntime struct {
	endpoint, program string
	process           identity.Process
}

// installedLeaseEndpoint is the account's installed runtime's resource
// service.
var installedLeaseEndpoint = func() (string, error) { return bootstrap.InstalledEndpoint("resource-table-v1") }

// errInstalledRuntime is a named runtime that is the account's installed one.
var errInstalledRuntime = errors.New("the named runtime is this account's installed runtime; this command leases only from an engine check's own runtime")

// verify proves the live server at the endpoint is the named process of
// the named program, run by this account. With scratch it also proves that
// process is not the installed runtime's, read from the installed
// runtime's live server. It returns the expectation every later connection
// checks again.
func (r leaseRuntime) verify(scratch bool) (*listen.ServerExpectation, error) {
	principal, err := identity.Self()
	if err != nil {
		return nil, fmt.Errorf("this account: %w", err)
	}
	expect := &listen.ServerExpectation{Principal: principal, Program: r.program, Process: &r.process}
	if r.process.PID <= 0 || r.process.StartTime.IsZero() && r.process.Generation == 0 {
		return nil, errors.New("the runtime's process is not named by its id and creation time")
	}
	if listen.MessageEndpoint(r.endpoint) {
		// A message endpoint's server is proved as the named process by
		// the first call.
		if scratch && !scratchMessageEndpoint(r.endpoint, runtime.GOOS) {
			return nil, errInstalledRuntime
		}
		return expect, nil
	}
	peer, err := liveServer(r.endpoint)
	if err != nil {
		return nil, fmt.Errorf("the runtime at %s: %w", r.endpoint, err)
	}
	user, err := peer.User.AtLeast(identity.ProofBound)
	if err != nil {
		return nil, fmt.Errorf("the runtime at %s: %w", r.endpoint, err)
	}
	path, err := peer.Path.AtLeast(identity.ProofBound)
	if err != nil {
		return nil, fmt.Errorf("the runtime at %s: %w", r.endpoint, err)
	}
	process, err := peer.Process.AtLeast(identity.ProofKernel)
	if err != nil {
		return nil, fmt.Errorf("the runtime at %s: %w", r.endpoint, err)
	}
	switch {
	case user.Kind != principal.Kind || user.SID != principal.SID || user.UID != principal.UID:
		return nil, fmt.Errorf("the runtime at %s runs as another account", r.endpoint)
	case !identity.SameSubjectProgram(path, r.program):
		return nil, fmt.Errorf("the runtime at %s is %s, not %s", r.endpoint, path, r.program)
	}
	if err := identity.SameProcessInstance(process, r.process); err != nil {
		return nil, fmt.Errorf("the runtime at %s is not the process its starter named: %w", r.endpoint, err)
	}
	if !scratch {
		return expect, nil
	}
	installed, err := installedLeaseEndpoint()
	if errors.Is(err, bootstrap.ErrNoTrustedInstallation) {
		return expect, nil
	}
	if err != nil {
		return nil, fmt.Errorf("the installed runtime's endpoint: %w", err)
	}
	if installed == r.endpoint {
		return nil, errInstalledRuntime
	}
	if listen.MessageEndpoint(installed) {
		// The named runtime serves a pipe or socket, which the installed
		// runtime's message endpoint is not.
		return expect, nil
	}
	other, err := liveServer(installed)
	if absentServer(err) {
		return expect, nil
	}
	if err != nil {
		return nil, fmt.Errorf("the installed runtime could not be told apart: %w", err)
	}
	if theirs, err := other.Process.AtLeast(identity.ProofKernel); err != nil {
		return nil, fmt.Errorf("the installed runtime could not be told apart: %w", err)
	} else if identity.SameProcessInstance(theirs, r.process) == nil {
		return nil, errInstalledRuntime
	}
	return expect, nil
}

// isolatedXPCPrefix starts every name in the isolated development
// namespace, where the installed macOS runtime publishes none.
const isolatedXPCPrefix = "xpc:com.openabstractions.isolated."

// scratchMessageEndpoint reports a message endpoint a scratch runtime may
// serve on system: on macOS a name in the isolated namespace. Every other
// message endpoint may be the installed runtime's.
func scratchMessageEndpoint(endpoint, system string) bool {
	return system == "darwin" && len(endpoint) > len(isolatedXPCPrefix) && strings.HasPrefix(endpoint, isolatedXPCPrefix)
}

// liveServer reads the identity of the process serving a pipe or socket
// endpoint.
func liveServer(endpoint string) (*identity.Peer, error) {
	conn, err := listen.Dial(endpoint)
	if err != nil {
		return nil, err
	}
	defer conn.Close()
	b, err := identity.BindServerConn(conn, &identity.Options{SkipCodeSignature: true})
	if err != nil {
		return nil, err
	}
	defer b.Close()
	return b.Peer()
}

// absentServer is a dial error that means nothing serves the endpoint.
func absentServer(err error) bool {
	return err != nil && (errors.Is(err, os.ErrNotExist) || errors.Is(err, syscall.ECONNREFUSED))
}

// scratchResource is a device resource an engine leases: memory, a card or
// an NPU. A scratch check leases nothing else.
var scratchResource = regexp.MustCompile(`^(memory|card:[0-9]+|npu:[0-9]+)$`)
