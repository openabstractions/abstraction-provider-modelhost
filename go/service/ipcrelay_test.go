package service

import (
	"context"
	"errors"
	"fmt"
	"net"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-identity/listen"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	resource "github.com/openabstractions/abstraction-resource/go/client"
	"github.com/openabstractions/abstraction-resource/go/holder"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

func TestIPCPackageDoesNotStartWhenLeaseEndpointIsUnreachable(t *testing.T) {
	const endpoint = "configured-resource"
	unreachable := errors.New("resource connection failed")
	leases := resource.NewWithTransport(listen.FrameClient{
		Endpoint: endpoint,
		Dialer: func(_ context.Context, address string) (net.Conn, error) {
			if address != endpoint {
				return nil, fmt.Errorf("unexpected resource endpoint %q", address)
			}
			return nil, unreachable
		},
	})
	h, err := holder.New(holder.Options{Leases: leases, Resource: "memory"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(h.Close)
	r := &IPCRelay{
		Package: &host.IPCPackage{Manifest: &engine.EngineManifest{Name: "fixture"}},
		// An attempted start would reach the unconfigured launcher's package.
		Launcher: &host.IPCEngine{},
		Holder:   h,
		Amount:   1,
	}
	_, err = r.ensure(t.Context())
	var failure *holder.Failure
	if !errors.As(err, &failure) || failure.Stage != holder.StageAcquire || !errors.Is(err, unreachable) {
		t.Fatalf("ensure: %v; want an acquire failure from %s", err, endpoint)
	}
}

// MODELHOST-P3: the relay keeps a speech operation's audio only for the
// launch that admitted it, for at most speechIdle unobserved, and for at
// most speechKept operations at once, so an engine started again cannot
// extend an earlier launch's operation of the same name.
func TestSpeechCaptureBelongsToItsLaunchAndIsBounded(t *testing.T) {
	var c speechCapture
	now := time.Now()
	first, second := &engineproc.Process{}, &engineproc.Process{}
	c.admit("speech-1", first, now)
	if c.entry("speech-1", first, now) == nil {
		t.Fatal("the admitting launch reads no entry")
	}
	if c.entry("speech-1", second, now) != nil {
		t.Fatal("another launch read the first launch's operation of the same name")
	}
	if c.entry("speech-1", first, now.Add(speechIdle+time.Second)) != nil {
		t.Fatal("an entry unobserved past speechIdle is still held")
	}
	for i := 0; i < speechKept+6; i++ {
		c.admit(fmt.Sprintf("speech-%d", i), first, now.Add(time.Duration(i)*time.Millisecond))
	}
	if len(c.ops) != speechKept {
		t.Fatalf("%d operations held; at most %d", len(c.ops), speechKept)
	}
	if c.entry("speech-0", first, now) != nil {
		t.Fatal("the oldest operation was kept beyond the bound")
	}
}
