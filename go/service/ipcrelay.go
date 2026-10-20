package service

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	identity "github.com/openabstractions/abstraction-identity"
	"github.com/openabstractions/abstraction-identity/listen"
	inference "github.com/openabstractions/abstraction-inference/go"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	"github.com/openabstractions/abstraction-provider-kit/go/providerhost"
	"github.com/openabstractions/abstraction-provider-kit/go/refusal"
	"github.com/openabstractions/abstraction-resource/go/holder"
	storage "github.com/openabstractions/abstraction-storage/go"
	contentapi "github.com/openabstractions/abstraction-storage/go/abstraction/storage/content"
	"github.com/openabstractions/abstraction-storage/go/blob"
	contentdigest "github.com/openabstractions/abstraction-storage/go/digest"

	"github.com/openabstractions/abstraction-provider-modelhost/go/host"
)

// RelayCallBudget is this relay's own limit for one call, the engine's
// on-demand load included. It bounds a call whose frame carries no
// timeout_ms and clamps one that does (abstraction-ipc IPC-D2).
const RelayCallBudget = 2 * time.Minute

// speechContract is the speech@1 service whose audio the relay keeps for
// the runtime's content read.
const speechContract = "abstraction.inference/speech@1"

// chatV4Contract is chat@4, served on the same chat as chat@3.
const chatV4Contract = "abstraction.inference/chat@4"

// IPCRelay serves an oa-ipc engine package's contracts on this provider's
// endpoint for its designated runtimes (MODELHOST-P1..P3). Every call that
// names a served contract loads the engine through the holder, under its
// lease (RES-L9), and travels to the engine as the same frame on the
// engine's inherited endpoint. endpoint@1 Describe answers each served
// contract ready, since a call starts the engine on demand. Speech audio is
// relayed as the engine pages it; the relay keeps the bytes of a completed
// reply whose delivery names exactly them, and serves them on
// content-reader@1, the read the runtime makes of a native speech delivery
// (INF-S7). Each image@1 result and completed video@1 clip is copied from
// the engine's content-reader@1 into that store before the runtime sees its
// delivery. An oa-engine package's chat@3 is served here, on the engine's
// chat-engine@1 (host.ChatService).
type IPCRelay struct {
	Package  *host.IPCPackage
	Launcher *host.IPCEngine
	// Holder owns the engine's lease and its yields; nil starts the engine
	// on the first call and keeps it.
	Holder *holder.Holder
	// Content is this provider's content store, served on its endpoint.
	Content *providerhost.DesignatedContent
	// Runtimes are the designated runtime programs, the only callers.
	Runtimes []string
	// Amount is the lease the engine's load asks for, in bytes.
	Amount  int64
	OnError func(error)

	listener listen.Listener
	started  sync.Mutex
	// last is the launch a relay without a Holder started; a call after it
	// ends joins its cleanup before the next launch, as the holder's unload
	// does.
	last     holder.Owned
	direct   bool
	inFlight atomic.Int64
	// endedWatched is the loan end of the launch watchLoanEnd watches.
	endedMu      sync.Mutex
	endedWatched <-chan struct{}
	speech       speechCapture
}

// ListenIPCRelay takes the runtime leaf the starting runtime handed this
// provider for r (listen.ListenRuntimeLeaf). A provider started without a
// runtime leaf serves no relay.
func ListenIPCRelay(r *IPCRelay) error {
	if r.Package == nil || r.Launcher == nil || r.Content == nil || len(r.Runtimes) == 0 {
		return errors.New("modelhost: the relay needs its package, engine, content store and designated runtimes")
	}
	l, err := listen.ListenRuntimeLeaf(func(err error) { r.report(fmt.Errorf("modelhost: runtime leaf: %w", err)) })
	if err != nil {
		return fmt.Errorf("modelhost: %w", err)
	}
	// Every frame reaches a generated dispatcher here, or is retimed before
	// it travels to the engine (relay), so the relay reads timeout_ms.
	r.listener = listen.Sessions(l, listen.SessionOptions{MaxSessions: 64, Capabilities: listen.CapabilityTimeout,
		MaxRequest: listen.MaxRequestFrame, Requests: listen.NewRequestTable()})
	return nil
}

// InFlight is the number of relayed calls running now; the holder's yield
// waits for it to reach zero (RES-L3).
func (r *IPCRelay) InFlight(string) int {
	n := int(r.inFlight.Load())
	if chat, ok := r.Launcher.Chat(); ok {
		n += chat.Running()
	}
	return n
}

// Serve accepts calls until ctx ends.
func (r *IPCRelay) Serve(ctx context.Context) error {
	if r.listener == nil {
		return errors.New("modelhost: the relay is not listening")
	}
	stop := context.AfterFunc(ctx, func() { _ = r.listener.Close() })
	defer stop()
	defer r.listener.Close()
	slots := listen.NewCallAdmission(64)
	var workers sync.WaitGroup
	defer workers.Wait()
	for {
		conn, err := r.listener.Accept()
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
		release, admitted := slots.Take(conn)
		if !admitted {
			continue
		}
		workers.Add(1)
		go func() {
			defer workers.Done()
			defer release()
			defer conn.Close()
			r.report(r.serveCall(ctx, conn))
		}()
	}
}

func (r *IPCRelay) report(err error) {
	if err != nil && r.OnError != nil {
		r.OnError(err)
	}
}

// serveCall binds the caller before the body (IPC-P1), admits only a
// designated runtime, and answers. The runtime leaf admits only the
// starting runtime's process.
func (r *IPCRelay) serveCall(parent context.Context, conn listen.Conn) error {
	callCtx, cancel := context.WithCancel(parent)
	defer cancel()
	call, err := listen.ReceiveFramed(callCtx, conn, listen.Program, MaxFrameBytes)
	if call != nil {
		defer call.Close()
	}
	if err != nil {
		return err
	}
	if err := call.Weigh(inference.RequestWeight(call.Frame)); err != nil {
		return err
	}
	// The relayed call, the engine's load included, runs until the caller's
	// timeout_ms, and a caller past it reads no reply.
	ctx, done := wire.CallContext(callCtx, call.Frame)
	defer done()
	service, _, err := wire.ServiceMethod(call.Frame)
	if err != nil {
		reply, _ := wire.ServeEndpointContext(listen.CallContext(call), call.Frame, r.Package.Name(), r.Package.Pin.Release)
		return call.Reply(reply)
	}
	peer, err := call.Peer()
	if err != nil {
		return err
	}
	program, err := identity.SubjectProgram(peer, listen.Program.Path)
	if err != nil {
		return fmt.Errorf("modelhost: relay caller unproven: %w", err)
	}
	runtime := slices.ContainsFunc(r.Runtimes, func(p string) bool { return identity.SameSubjectProgram(program, p) })
	var reply []byte
	switch {
	case strings.HasPrefix(service, "abstraction.storage/content-"):
		// The content store admits the designated runtimes and this program
		// (providerhost.NewDesignatedContent).
		reply, err = contentapi.ServeEndpointContext(listen.CallContext(call), call.Frame, r.Package.Name(), r.Package.Pin.Release, r.Content.Component.Services(call, ctx)...)
	case !runtime:
		return fmt.Errorf("modelhost: relay caller %s is not a designated runtime", program)
	case service == "abstraction.facade/endpoint@1" || service == "abstraction.facade/endpoint@2":
		reply, err = wire.DescribeEndpoint(call.Frame, r.Package.Name(), r.Package.Pin.Release, r.described()...)
	case slices.Contains(r.Package.Contracts(), service):
		reply, err = r.relay(ctx, service, call)
	default:
		reply, err = wire.ServeEndpointContext(listen.CallContext(call), call.Frame, r.Package.Name(), r.Package.Pin.Release)
	}
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return call.Reply(reply)
}

// described is each served contract as ready: a call starts the engine.
func (r *IPCRelay) described() []wire.DescribedService {
	out := make([]wire.DescribedService, 0, len(r.Package.Contracts()))
	for _, contract := range r.Package.Contracts() {
		out = append(out, readyService(contract))
	}
	return out
}

type readyService string

func (s readyService) DescribeService() (string, bool, string) { return string(s), true, "" }

// relay loads the engine and exchanges frame with it. A load that fails
// answers the call with the load's word as an unavailable service error.
func (r *IPCRelay) relay(ctx context.Context, service string, call *listen.FramedCall) ([]byte, error) {
	frame := call.Frame
	r.inFlight.Add(1)
	defer r.inFlight.Add(-1)
	client, err := r.ensure(ctx)
	if err != nil {
		return serviceRefusal(frame, host.WordOf(err))
	}
	if r.Package.OnChannel() {
		// chat@3 is the one app contract an oa-engine package reaches
		// (IPCPackage.Contracts).
		chat, ok := r.Launcher.Chat()
		if !ok {
			return serviceRefusal(frame, "engine:unavailable")
		}
		if service == chatV4Contract {
			return (&wire.ChatV4Dispatcher{Handler: chat.HoldingV4(call.KeepRequest)}).ExchangeFrame(frame)
		}
		return (&wire.ChatV3Dispatcher{Handler: chat.Holding(call.KeepRequest)}).ExchangeFrame(frame)
	}
	if service == speechContract {
		dispatcher := &wire.SpeechDispatcher{Handler: &speechRelay{ctx: ctx, client: client, launch: r.Launcher.Process(),
			capture: &r.speech, store: r.Content.Store}}
		return dispatcher.ExchangeFrame(frame)
	}
	switch service {
	case imageContract:
		dispatcher := &wire.ImageDispatcher{Handler: &imageRelay{ctx: ctx, client: client, store: r.Content.Store}}
		return dispatcher.ExchangeFrame(frame)
	case videoContract:
		dispatcher := &wire.VideoDispatcher{Handler: &videoRelay{ctx: ctx, client: client, store: r.Content.Store, onError: r.report}}
		return dispatcher.ExchangeFrame(frame)
	}
	// The engine reads the caller's remaining time only when it advertised
	// timeout_ms (IPC-S6); every other engine is sent the frame without it.
	plain, err := wire.RetimedFrame(frame, nil)
	if err != nil {
		return nil, err
	}
	reply, err := client.ExchangeFrameTimedContext(ctx, plain, func(ms int64) ([]byte, error) { return wire.RetimedFrame(frame, &ms) })
	if err != nil {
		if admission, refused := engineRefusal(err); refused {
			return refusedReply(frame, admission)
		}
		return serviceRefusal(frame, "engine:unreachable")
	}
	return reply, nil
}

// engineRefusal reads a request the engine's hop refused for its size before
// it was dispatched: too large ends as a context overflow, and a full engine
// as busy. A reply that was too large is no refusal, since the request ran.
func engineRefusal(err error) (wire.ChatAdmission, bool) {
	if !errors.Is(err, listen.ErrRequestNotSent) || errors.Is(err, listen.ErrRequestUncertain) {
		return wire.ChatAdmission{}, false
	}
	switch {
	case errors.Is(err, listen.ErrRequestBusy):
		retry := int64(1000)
		return wire.ChatAdmission{Outcome: wire.ChatStartOutcomeUnavailable, Reason: "busy:request_bytes", RetryAfterMs: &retry}, true
	case errors.Is(err, listen.ErrFrameTooLarge):
		return wire.ChatAdmission{Outcome: wire.ChatStartOutcomeInvalid, Reason: "upstream:context_length_exceeded:0:0"}, true
	}
	return wire.ChatAdmission{}, false
}

// refusedReply answers frame with the Start refusal a; the engine's other
// contracts read an unavailable hop.
func refusedReply(frame []byte, admission wire.ChatAdmission) ([]byte, error) {
	failed := loadFailed(host.Unavailable)
	return wire.ServeEndpoint(frame, "modelhost", "",
		&wire.ChatV3Dispatcher{Handler: startRefused{loadFailed: failed, admission: admission}},
		&wire.ChatV4Dispatcher{Handler: startRefusedV4{startRefused{loadFailed: failed, admission: admission}}},
		&wire.SpeechDispatcher{Handler: loadFailedSpeech{failed}},
		&wire.ImageDispatcher{Handler: loadFailedImage{failed}},
		&wire.VideoDispatcher{Handler: loadFailedVideo{failed}})
}

// startRefused is loadFailed with one Start refusal of its own.
type startRefused struct {
	loadFailed
	admission wire.ChatAdmission
}

func (w startRefused) Start(wire.RequestV3) (wire.ChatAdmission, error) { return w.admission, nil }

// watchLoanEnd stops the running launch at its request boundary once a
// lender ends one of its loans: at once when no call uses it,
// otherwise when its calls end, while it is still the running launch. One
// watch runs per launch.
func (r *IPCRelay) watchLoanEnd(name string) {
	fired, cleaned, current, ok := r.Launcher.LaunchEnded()
	if !ok {
		return
	}
	r.endedMu.Lock()
	if r.endedWatched == fired {
		r.endedMu.Unlock()
		return
	}
	r.endedWatched = fired
	r.endedMu.Unlock()
	go func() {
		select {
		case <-fired:
		case <-cleaned:
			return
		}
		switch {
		case !current():
		case r.Launcher.ProofFailed():
			// A failed proof stops the launch at once; its calls end
			// failed.
			r.Holder.Unload(name, "the proof of a part its model read failed")
		default:
			r.Holder.UnloadIdleWhile(name, "its lender ended its loan", current)
		}
	}()
}

type startRefusedV4 struct{ startRefused }

func (w startRefusedV4) Start(wire.RequestV4) (wire.ChatAdmission, error) { return w.admission, nil }

// ensure is the running engine's client, loading it first.
func (r *IPCRelay) ensure(ctx context.Context) (listen.FrameClient, error) {
	name := r.Package.Name()
	// A loan its lender ended stops the engine at this request, which reads
	// unavailable; the next request launches it again.
	// A launch whose proof failed was stopped at once, and this request
	// launches it again.
	if r.Launcher.ProofFailed() {
		if r.Holder != nil {
			r.Holder.Unload(name, "the proof of a part its model read failed")
		} else {
			r.started.Lock()
			if r.last != nil && r.last.Stop() {
				r.last = nil
			}
			r.started.Unlock()
		}
	} else if r.Launcher.LoanEnded() {
		if r.Holder != nil {
			r.Holder.Unload(name, "its lender ended its loan")
		} else {
			r.started.Lock()
			if r.last != nil && r.last.Stop() {
				r.last = nil
			}
			r.started.Unlock()
		}
		return listen.FrameClient{}, refusal.New(host.LoanEnded, "the lender of %s ended its loan; the next request launches it again", name)
	}
	if r.Holder != nil {
		end, err := r.Holder.Begin(ctx, name)
		if err != nil {
			return listen.FrameClient{}, err
		}
		defer end()
		if err := r.Holder.Ensure(ctx, name, func() (holder.Component, error) {
			return holder.Component{Amount: r.Amount, Start: r.Launcher.Start}, nil
		}); err != nil {
			return listen.FrameClient{}, err
		}
		r.watchLoanEnd(name)
	} else {
		r.started.Lock()
		if _, ok := r.Launcher.Client(); !ok {
			if r.last != nil {
				if !r.last.Stop() {
					r.started.Unlock()
					return listen.FrameClient{}, errors.New("engine:unavailable")
				}
				r.last = nil
			}
			owned, err := r.Launcher.Start(ctx)
			if owned != nil {
				r.last = owned
			}
			if err == nil {
				if err = owned.Ready(ctx); err != nil {
					owned.Stop()
				}
			} else if owned != nil {
				// The launcher keeps this rejected occurrence unavailable
				// until the entire tree exits.
				owned.Stop()
			}
			if err != nil {
				r.started.Unlock()
				return listen.FrameClient{}, err
			}
		}
		r.started.Unlock()
	}
	if r.Package.OnChannel() {
		return listen.FrameClient{}, nil
	}
	client, ok := r.Launcher.Client()
	if !ok {
		return listen.FrameClient{}, errors.New("engine:unavailable")
	}
	return client, nil
}

// serviceRefusal answers frame when the engine could not load or be
// reached: a Start reads unavailable with word as its reason, in its
// contract's own outcome, and any other method a handler error naming word.
// A contract without a refusal shape here reads unknown_service.
func serviceRefusal(frame []byte, word string) ([]byte, error) {
	if word == "" {
		word = host.Unavailable
	}
	failed := loadFailed(word)
	return wire.ServeEndpoint(frame, "modelhost", "", &wire.ChatV3Dispatcher{Handler: failed}, &wire.ChatV4Dispatcher{Handler: loadFailedV4{failed}}, &wire.SpeechDispatcher{Handler: loadFailedSpeech{failed}},
		&wire.ImageDispatcher{Handler: loadFailedImage{failed}}, &wire.VideoDispatcher{Handler: loadFailedVideo{failed}})
}

// loadFailedImage is loadFailed's image@1 shape.
type loadFailedImage struct{ loadFailed }

func (w loadFailedImage) Start(wire.ImageRequest) (wire.Admission, error) {
	return wire.Admission{Outcome: wire.StartOutcomeUnavailable, Reason: string(w.loadFailed)}, nil
}

func (w loadFailedImage) Observe(string, int64, int64, int64, int64) (wire.DeltaPage, error) {
	return wire.DeltaPage{}, w.err()
}

func (w loadFailedImage) Cancel(string) (wire.Cancellation, error) {
	return wire.Cancellation{}, w.err()
}

// loadFailedVideo is loadFailed's video@1 shape: an operation the engine
// never reached is unknown to it.
type loadFailedVideo struct{ loadFailed }

func (w loadFailedVideo) Start(wire.VideoRequest) (wire.VideoAdmission, error) {
	return wire.VideoAdmission{Outcome: wire.StartOutcomeUnavailable, Reason: string(w.loadFailed)}, nil
}

func (w loadFailedVideo) Observe(string) (wire.VideoObservation, error) {
	return wire.VideoObservation{Status: wire.VideoStateUnavailable, Reason: string(w.loadFailed)}, nil
}

func (w loadFailedVideo) Cancel(string) (wire.Cancellation, error) {
	return wire.Cancellation{}, w.err()
}

// loadFailed is a chat@3, speech@1, image@1 and video@1 handler for a call the engine never
// reached.
type loadFailed string

func (w loadFailed) err() error {
	return &wire.ServiceError{Code: wire.ServiceErrorCodeHandlerError, Message: string(w)}
}

func (w loadFailed) GetHistoryWindow() (wire.ChatHistoryRead, error) {
	return wire.ChatHistoryRead{}, w.err()
}

func (w loadFailed) Start(wire.RequestV3) (wire.ChatAdmission, error) {
	return wire.ChatAdmission{Outcome: wire.ChatStartOutcomeUnavailable, Reason: string(w)}, nil
}

// loadFailedV4 is loadFailed's chat@4 shape.
type loadFailedV4 struct{ loadFailed }

func (w loadFailedV4) Start(wire.RequestV4) (wire.ChatAdmission, error) {
	return wire.ChatAdmission{Outcome: wire.ChatStartOutcomeUnavailable, Reason: string(w.loadFailed)}, nil
}

func (w loadFailed) Observe(string, int64, int64, int64, int64) (wire.ChatPage, error) {
	return wire.ChatPage{}, w.err()
}

func (w loadFailed) Cancel(string) (wire.ChatCancellation, error) {
	return wire.ChatCancellation{}, w.err()
}

// loadFailedSpeech is loadFailed's speech@1 shape.
type loadFailedSpeech struct{ loadFailed }

func (w loadFailedSpeech) Start(wire.SpeechRequest) (wire.Admission, error) {
	return wire.Admission{Outcome: wire.StartOutcomeUnavailable, Reason: string(w.loadFailed)}, nil
}

// StartByPolicy refuses: a provider resolves no caller's selection policy.
func (w loadFailedSpeech) StartByPolicy(string, wire.SpeechRequest) (wire.Admission, error) {
	return wire.Admission{Outcome: wire.StartOutcomeUnavailable, Reason: "selection:unavailable"}, nil
}

func (w loadFailedSpeech) Observe(string, int64, int64, int64, int64) (wire.DeltaPage, error) {
	return wire.DeltaPage{}, w.err()
}

func (w loadFailedSpeech) Cancel(string) (wire.Cancellation, error) {
	return wire.Cancellation{}, w.err()
}

// speechCapture holds each speech operation's audio as the relay pages it,
// by sequence, until its end. An entry belongs to the launch that admitted
// its operation: an engine that starts again numbers operations afresh, so
// an entry of an ended launch is dropped, as is one unobserved for
// speechIdle, and at most speechKept are held.
type speechCapture struct {
	mu  sync.Mutex
	ops map[string]*speechAudio
}

type speechAudio struct {
	launch  *engineproc.Process
	next    int64
	data    []byte
	touched time.Time
	// ended is set once the operation's end was relayed, and delivered when
	// its bytes were kept; a page observed again repeats that answer.
	ended, delivered bool
}

const (
	// maxCapturedSpeech bounds one operation's kept audio, inference's
	// MaxSpeechBytes default.
	maxCapturedSpeech = 64 << 20
	// speechKept bounds the operations whose audio is held at once.
	speechKept = 64
	// speechIdle is how long an operation's audio is held unobserved.
	speechIdle = 5 * time.Minute
)

// entry is operation's audio of launch, or nil. Ended launches, idle entries
// and entries beyond speechKept are dropped first. The caller holds mu.
func (c *speechCapture) entry(operation string, launch *engineproc.Process, now time.Time) *speechAudio {
	if c.ops == nil {
		c.ops = map[string]*speechAudio{}
	}
	for op, a := range c.ops {
		if a.launch == nil || a.launch.Gone() || now.Sub(a.touched) > speechIdle {
			delete(c.ops, op)
		}
	}
	a := c.ops[operation]
	if a == nil || a.launch != launch {
		return nil
	}
	a.touched = now
	return a
}

// admit starts operation's audio for launch, dropping the oldest entry
// beyond speechKept. The caller holds mu.
func (c *speechCapture) admit(operation string, launch *engineproc.Process, now time.Time) {
	c.entry(operation, launch, now)
	for len(c.ops) >= speechKept {
		oldest := ""
		for op, a := range c.ops {
			if oldest == "" || a.touched.Before(c.ops[oldest].touched) {
				oldest = op
			}
		}
		delete(c.ops, oldest)
	}
	c.ops[operation] = &speechAudio{launch: launch, touched: now}
}

// speechRelay is the speech@1 handler of one relayed call: each method goes
// to the engine through client, and Observe keeps the audio it pages.
type speechRelay struct {
	ctx     context.Context
	client  listen.FrameClient
	launch  *engineproc.Process
	capture *speechCapture
	store   *storage.ContentStore
}

func (s *speechRelay) engine() *wire.SpeechClient {
	return wire.NewSpeechClient(s.client.WithContext(s.ctx))
}

// Start relays the admission and begins keeping an accepted operation's
// audio.
func (s *speechRelay) Start(request wire.SpeechRequest) (wire.Admission, error) {
	admission, err := s.engine().Start(request)
	if err == nil && admission.Outcome == wire.StartOutcomeAccepted && admission.Operation != "" {
		s.capture.mu.Lock()
		s.capture.admit(admission.Operation, s.launch, time.Now())
		s.capture.mu.Unlock()
	}
	return admission, err
}

// StartByPolicy refuses: the runtime resolves a caller's selection policy
// and relays Start for the chosen model.
func (s *speechRelay) StartByPolicy(string, wire.SpeechRequest) (wire.Admission, error) {
	return wire.Admission{Outcome: wire.StartOutcomeUnavailable, Reason: "selection:unavailable"}, nil
}

func (s *speechRelay) Cancel(operation string) (wire.Cancellation, error) {
	s.capture.mu.Lock()
	delete(s.capture.ops, operation)
	s.capture.mu.Unlock()
	return s.engine().Cancel(operation)
}

// Observe relays one page. Audio deltas extend the operation's bytes in
// sequence; a completed end whose delivery names other bytes than those
// relayed, or of an operation this launch's Start did not admit through the
// relay, becomes an unavailable end, and one that names them commits the
// bytes to the content store before the page is answered.
func (s *speechRelay) Observe(operation string, cursor, maxDeltas, maxBytes, waitMs int64) (wire.DeltaPage, error) {
	page, err := s.engine().Observe(operation, cursor, maxDeltas, maxBytes, waitMs)
	if err != nil || page.Outcome != wire.PageOutcomePage {
		return page, err
	}
	s.capture.mu.Lock()
	defer s.capture.mu.Unlock()
	audio := s.capture.entry(operation, s.launch, time.Now())
	refuse := func(d *wire.Delta) {
		if d.Kind == wire.DeltaKindEnd && d.SpeechEnd != nil && d.SpeechEnd.Outcome == wire.ReplyOutcomeCompleted {
			d.SpeechEnd = &wire.SpeechReply{Outcome: wire.ReplyOutcomeUnavailable, Reason: "engine:delivery"}
		}
	}
	for i := range page.Deltas {
		d := &page.Deltas[i]
		if audio == nil {
			refuse(d)
			continue
		}
		if d.Sequence < audio.next {
			// A page observed again repeats what is already kept, and the
			// end's answer.
			if audio.ended && !audio.delivered {
				refuse(d)
			}
			continue
		}
		if d.Sequence != audio.next || audio.ended {
			delete(s.capture.ops, operation)
			return wire.DeltaPage{}, &wire.ServiceError{Code: wire.ServiceErrorCodeHandlerError, Message: "engine:invalid_page"}
		}
		audio.next++
		switch {
		case d.Kind == wire.DeltaKindAudio && d.Audio != nil:
			if len(audio.data)+len(d.Audio.Data) > maxCapturedSpeech {
				delete(s.capture.ops, operation)
				return wire.DeltaPage{}, &wire.ServiceError{Code: wire.ServiceErrorCodeHandlerError, Message: "engine:audio"}
			}
			audio.data = append(audio.data, d.Audio.Data...)
		case d.Kind == wire.DeltaKindEnd && d.SpeechEnd != nil:
			audio.ended = true
			audio.delivered = d.SpeechEnd.Outcome == wire.ReplyOutcomeCompleted && s.keep(audio.data, d.SpeechEnd.Delivery) == nil
			audio.data = nil
			if !audio.delivered {
				refuse(d)
			}
		}
	}
	return page, nil
}

// keep commits data to the content store when delivery names exactly it.
func (s *speechRelay) keep(data []byte, delivery wire.Delivery) error {
	sum := sha256.Sum256(data)
	digest := contentdigest.Hex(sum[:])
	if len(data) == 0 || delivery.Digest != digest || delivery.Size != int64(len(data)) || delivery.Location != "local" {
		return errors.New("modelhost: the engine's speech delivery does not name the relayed audio")
	}
	_, err := blob.Put(s.ctx, s.store, digest, int64(len(data)), func(w io.Writer) error {
		_, err := w.Write(data)
		return err
	})
	return err
}
