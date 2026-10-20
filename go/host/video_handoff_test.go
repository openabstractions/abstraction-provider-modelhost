package host

import (
	"context"
	"errors"
	"slices"
	"sync"
	"testing"
	"testing/synctest"

	"github.com/openabstractions/abstraction-resource/go/holder"
)

func TestVideoHandoffFailureKeepsTheOccurrenceUntilConfirmedExit(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		book := newFakeLeases()
		resources, err := holder.New(holder.Options{Leases: book, Resource: "card:0"})
		if err != nil {
			t.Fatal(err)
		}
		defer resources.Close()
		h := &Host{resources: resources}
		v := &videoHost{opts: VideoOptions{Model: testVideoModel}, host: h}
		h.video = v

		exited := make(chan struct{})
		confirmExit := sync.OnceFunc(func() { close(exited) })
		defer confirmExit()
		cleanupAllowed := make(chan struct{})
		allowCleanup := sync.OnceFunc(func() { close(cleanupAllowed) })
		defer allowCleanup()
		process := &Process{exited: exited}
		handoffErr := errors.New("fixture endpoint handoff failed")
		starts, cleanupStarts, cleanups := 0, 0, 0
		const amount = 4096
		prepare := func() (holder.Component, error) {
			return holder.Component{Amount: amount, Start: func(context.Context) (holder.Owned, error) {
				starts++
				err := v.opts.Engine.finishHandoff(process, handoffErr, func() error {
					cleanupStarts++
					select {
					case <-exited:
						<-cleanupAllowed
					default:
					}
					cleanups++
					return nil
				})
				return v.ownStartedVideo(process, err)
			}}, nil
		}
		checkRefusal := func(err error) {
			t.Helper()
			var failure *holder.Failure
			if !errors.As(err, &failure) || failure.Stage != holder.StageStart {
				t.Fatalf("want the original start failure, got %v", err)
			}
			var refusal *Refusal
			if err := h.mapFailure(v.opts.Model, amount, err); !errors.As(err, &refusal) ||
				refusal.Word != Unavailable || refusal.Detail != "closing the launcher's copy of the endpoint: "+handoffErr.Error() {
				t.Fatalf("video refusal: %v", err)
			}
		}
		checkRefusal(resources.Ensure(t.Context(), v.opts.Model, prepare))
		checkRefusal(resources.Ensure(t.Context(), v.opts.Model, prepare))
		synctest.Wait()
		if client, err := v.engine(""); client != nil || !errors.Is(err, errVideoEngineGone) || v.process != nil || h.videoAlive() {
			t.Fatalf("rejected video was published: client %v, error %v", client, err)
		}
		lease, loaded := resources.Snapshot(v.opts.Model)
		if starts != 1 || book.acquires != 1 || loaded || lease != "lease-1" || len(book.released) != 0 || cleanupStarts != 0 {
			t.Fatalf("unconfirmed video: starts %d, acquires %d, loaded %v, lease %q, released %v, cleanups %d",
				starts, book.acquires, loaded, lease, book.released, cleanupStarts)
		}

		confirmExit()
		book.beforeRelease = func() {
			if cleanups != 1 {
				t.Errorf("lease released after %d cleanups", cleanups)
			}
		}
		unloaded := make(chan bool, 1)
		go func() { unloaded <- resources.Unload(v.opts.Model, "confirmed exit") }()
		synctest.Wait()
		if cleanupStarts != 1 {
			t.Fatalf("confirmed exit started %d cleanups", cleanupStarts)
		}
		select {
		case <-unloaded:
			t.Fatal("unload finished before cleanup")
		default:
		}
		allowCleanup()
		if !<-unloaded || resources.Unload(v.opts.Model, "repeat") {
			t.Fatal("confirmed occurrence must unload once")
		}
		if cleanups != 1 || !slices.Equal(book.released, []string{lease}) {
			t.Fatalf("confirmed video: cleanups %d, released %v", cleanups, book.released)
		}
	})
}
