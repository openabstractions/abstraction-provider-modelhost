package host

import (
	"context"
	"errors"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	"github.com/openabstractions/abstraction-resource/go/holder"
)

func TestRejectedIPCLaunchCannotServeOrStartAgainBeforeExit(t *testing.T) {
	refusal := errors.New("endpoint handoff failed")
	engine := &IPCEngine{running: &ipcLaunch{process: &engineproc.Process{}, startErr: refusal}}
	if _, ok := engine.Client(); ok {
		t.Fatal("rejected launch exposed a client")
	}
	if engine.Process() != nil {
		t.Fatal("rejected launch exposed a serving process")
	}
	if owned, err := engine.Start(t.Context()); owned != nil || !errors.Is(err, refusal) {
		t.Fatalf("rejected launch allowed another start: owned %v, error %v", owned, err)
	}
}

type ipcCleanupTestProcess struct {
	exited <-chan struct{}
	stop   func() bool
}

func (p ipcCleanupTestProcess) PID() int                    { return 0 }
func (p ipcCleanupTestProcess) Ready(context.Context) error { return nil }
func (p ipcCleanupTestProcess) Stop() bool {
	if p.stop != nil {
		return p.stop()
	}
	return !p.Alive()
}
func (p ipcCleanupTestProcess) Alive() bool {
	select {
	case <-p.exited:
		return false
	default:
		return true
	}
}

func TestIPCPackageLeaseWaitsForItsLaunchCleanup(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		book := newFakeLeases()
		resources, err := holder.New(holder.Options{Leases: book, Resource: "card:0"})
		if err != nil {
			t.Fatal(err)
		}
		defer resources.Close()

		exited := make(chan struct{})
		confirmExit := sync.OnceFunc(func() { close(exited) })
		defer confirmExit()
		cleanupAllowed := make(chan struct{})
		allowCleanup := sync.OnceFunc(func() { close(cleanupAllowed) })
		defer allowCleanup()
		cleanupStarted := make(chan struct{})
		cleanupErr := errors.New("fixture endpoint cleanup failed")
		reported := make(chan error, 2)
		reportAllowed := make(chan struct{})
		defer close(reportAllowed)
		launcher := &IPCEngine{opts: IPCEngineOptions{Report: func(err error) {
			reported <- err
			<-reportAllowed
		}}}
		launch := &ipcLaunch{Owned: ipcCleanupTestProcess{exited: exited}, cleaned: make(chan struct{})}
		const name = "fixture"
		if err := resources.Ensure(t.Context(), name, func() (holder.Component, error) {
			return holder.Component{Amount: 1, Start: func(context.Context) (holder.Owned, error) {
				launcher.running = launch
				go launcher.cleanLaunch(launch, exited, func() error {
					close(cleanupStarted)
					<-cleanupAllowed
					return cleanupErr
				})
				return launch, nil
			}}, nil
		}); err != nil {
			t.Fatal(err)
		}
		lease, _ := resources.Snapshot(name)
		if lease == "" || resources.Unload(name, "exit unconfirmed") {
			t.Fatal("package lease was released before confirmed exit")
		}

		confirmExit()
		<-cleanupStarted
		if owned, err := launcher.Start(t.Context()); owned != nil || WordOf(err) != Unavailable {
			t.Fatalf("package admitted another launch during cleanup: owned %v, error %v", owned, err)
		}
		if resources.Unload(name, "cleanup still pending") {
			t.Fatal("package lease was released at the stop deadline with cleanup pending")
		}
		if held, _ := resources.Snapshot(name); held != lease || len(book.released) != 0 {
			t.Fatalf("package lease changed before cleanup: held %q, released %v", held, book.released)
		}

		unloaded, stopped := make(chan bool, 1), make(chan bool, 1)
		go func() { unloaded <- resources.Unload(name, "retry after exit") }()
		go func() { stopped <- launch.Stop() }()
		synctest.Wait()
		select {
		case <-unloaded:
			t.Fatal("unload finished before cleanup")
		case <-stopped:
			t.Fatal("concurrent stop finished before cleanup")
		default:
		}
		allowCleanup()
		if !<-unloaded || !<-stopped || resources.Unload(name, "repeat") {
			t.Fatal("completed cleanup did not release the exact package occurrence while the reporter was held")
		}
		synctest.Wait()
		if !slices.Equal(book.released, []string{lease}) || len(reported) != 1 || !errors.Is(<-reported, cleanupErr) {
			t.Fatalf("package cleanup release or diagnostic differed: released %v", book.released)
		}
		if launcher.running != nil {
			t.Fatal("cleaned package occurrence is still published")
		}
	})
}

func TestIPCPackageConcurrentStopsShareOneNativeAttemptAndDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		firstAllowed := make(chan struct{})
		allowFirst := sync.OnceFunc(func() { close(firstAllowed) })
		defer allowFirst()
		exited := make(chan struct{})
		confirmExit := sync.OnceFunc(func() { close(exited) })
		defer confirmExit()
		attempts := 0
		launch := &ipcLaunch{cleaned: make(chan struct{})}
		launch.Owned = ipcCleanupTestProcess{exited: exited, stop: func() bool {
			attempts++
			if attempts == 1 {
				<-firstAllowed
				return false
			}
			<-exited
			return true
		}}
		type stopResult struct {
			ok bool
			at time.Time
		}
		results := make(chan stopResult, 2)
		stop := func() { results <- stopResult{ok: launch.Stop(), at: time.Now()} }
		started := time.Now()
		go stop()
		synctest.Wait()
		time.Sleep(stopWithin / 2)
		go stop()
		for range 2 {
			result := <-results
			if result.ok || !result.at.Equal(started.Add(stopWithin)) {
				t.Fatalf("shared stop deadline: %+v", result)
			}
		}
		if launch.Stop() || attempts != 1 {
			t.Fatalf("pending native stop was repeated: %d attempts", attempts)
		}
		allowFirst()
		synctest.Wait()

		go stop()
		synctest.Wait()
		if attempts != 2 {
			t.Fatalf("completed refusal did not allow one retry: %d attempts", attempts)
		}
		confirmExit()
		close(launch.cleaned)
		if result := <-results; !result.ok || !launch.Stop() || attempts != 2 {
			t.Fatalf("confirmed retry was lost or repeated: %+v, %d attempts", result, attempts)
		}
	})
}

func TestIPCPackageLateStopsShareTheCleanupDeadline(t *testing.T) {
	for _, mode := range []string{"confirmed stop", "natural exit"} {
		t.Run(mode, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				exited := make(chan struct{})
				confirmExit := sync.OnceFunc(func() { close(exited) })
				defer confirmExit()
				wantAttempts := 1
				if mode == "natural exit" {
					confirmExit()
					wantAttempts = 0
				}
				attempts := 0
				launch := &ipcLaunch{
					cleaned: make(chan struct{}),
					Owned: ipcCleanupTestProcess{exited: exited, stop: func() bool {
						attempts++
						confirmExit()
						return true
					}},
				}
				type stopResult struct {
					ok bool
					at time.Time
				}
				results := make(chan stopResult, 2)
				stop := func() { results <- stopResult{ok: launch.Stop(), at: time.Now()} }
				started := time.Now()
				go stop()
				synctest.Wait()
				if launch.Alive() || attempts != wantAttempts {
					t.Fatalf("first caller did not reach cleanup: alive %t, %d native attempts", launch.Alive(), attempts)
				}

				time.Sleep(stopWithin / 2)
				go stop()
				for range 2 {
					result := <-results
					if result.ok || !result.at.Equal(started.Add(stopWithin)) {
						t.Fatalf("late caller did not share the cleanup deadline: %+v", result)
					}
				}

				go stop()
				synctest.Wait()
				select {
				case result := <-results:
					t.Fatalf("later cleanup observation completed before cleanup: %+v", result)
				default:
				}
				close(launch.cleaned)
				if result := <-results; !result.ok || !launch.Stop() || attempts != wantAttempts {
					t.Fatalf("cleanup-only retry: %+v, %d native attempts", result, attempts)
				}
			})
		})
	}
}
