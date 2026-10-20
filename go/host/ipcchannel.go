package host

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	inference "github.com/openabstractions/abstraction-inference/go/abstraction/inference/engine"
	"github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine/base"
	"github.com/openabstractions/abstraction-provider-kit/go/enginechannel"
	"github.com/openabstractions/abstraction-provider-kit/go/enginelaunch"
	"github.com/openabstractions/abstraction-provider-kit/go/engineproc"
	"github.com/openabstractions/abstraction-resource/go/holder"
)

// startOnChannel starts an oa-engine package: the program inherits its end
// of a channel (ABSTRACTION_ENGINE) and the weights loan, and is ready once
// its ready frame lists every type in serves ready and its load of the lent
// model returns. Each type's app contract is then served on the channel
// (ChatService for chat-engine@1). Every part whose shape takes a loan is
// lent (IPCEngine.lend): from model residency, or from its file when
// residency does not lend it.
func (e *IPCEngine) startOnChannel(hold *programfiles.Hold) (holder.Owned, error) {
	p := e.opts.Package
	if _, ok := e.opts.Parts["weights"]; !ok {
		//unchecked: the hold of a launch refused before it started
		hold.Release()
		return nil, refuse(NoEngine, "the engine package %s needs its weights part", p.Name())
	}
	parts, loans, err := e.lend(p)
	if err != nil {
		//unchecked: the hold of a launch refused before it started
		hold.Release()
		return nil, err
	}
	lent := engineLoans(loans)
	handle, err := strconv.ParseInt(strings.TrimPrefix(parts["weights"], "oa-loan:"), 10, 64)
	if err != nil {
		lent.close()
		//unchecked: the hold of a launch refused before it started
		hold.Release()
		return nil, refuse(NoEngine, "the engine package %s's weights are no loan: %v", p.Name(), err)
	}
	h, err := enginechannel.NewHandoff()
	if err != nil {
		lent.close()
		//unchecked: the hold of a launch refused before it started
		hold.Release()
		return nil, refuse(EngineUnreachable, "the engine channel: %v", err)
	}
	args, err := p.arguments("", parts, e.opts.Options)
	env, omitted, envErr := engineEnvironment(e.opts.Temp)
	if err = errors.Join(err, envErr); err != nil {
		lent.close()
		e.report(errors.Join(h.Close(), hold.Release()))
		return nil, refuse(Unavailable, "the engine package %s's launch: %v", p.Name(), err)
	}
	for _, diagnostic := range omitted {
		e.report(diagnostic)
	}
	program := filepath.Join(e.opts.Tree.Root, p.Pin.Program)
	recordEngine(e.opts.Logger, "engine launch", slog.String("engine", p.Name()), slog.String("release", p.Pin.Release),
		slog.String("binding", "oa-engine"), slog.String("args.private", fmt.Sprintf("%q", args)))
	recordEngine(e.opts.Logger, "engine network", slog.String("engine", p.Name()), slog.String("deny", "sampled"), slog.String("reason", ipcSampled))
	process, err := engineproc.Start(engineproc.Spec{Program: program, Args: args, Env: sortedEnvironment(append(env, h.Environment()...)),
		Log: newEngineLog(e.opts.Logger, program), MemoryLimit: e.opts.MemoryLimit, Inherit: append(h.Inherit(), lent.inherit...), Files: h.Files(),
		Engine: p.Name(), Model: p.Name(), Provider: "modelhost", Exited: e.opts.Exited})
	lent.handOver(err == nil)
	lent.closeCopies()
	handedErr := h.Handed()
	if err != nil {
		e.report(errors.Join(handedErr, h.Close(), hold.Release()))
		return nil, refuse(NoEngine, "the engine package %s did not start: %v", p.Name(), err)
	}
	ch := h.Channel(enginechannel.Options{})
	ctx, cancel := context.WithCancel(e.opts.Context)
	owned := &engineproc.Owned{Name: p.Name(), Process: process}
	launch := &ipcLaunch{Owned: owned, process: process, cleaned: make(chan struct{}), ended: lent.ended}
	if handedErr != nil {
		launch.startErr = refuse(Unavailable, "closing the launcher's end of the engine channel: %v", handedErr)
	} else {
		owned.ReadyWithin = e.opts.Ready
		// A turn nobody observes within one relayed call's bound has lost
		// its caller.
		chat := &ChatService{Context: ctx, Idle: e.opts.CallTimeout, Turn: ChatEngineTurn{Client: inference.ChatEngineClient{Channel: ch}, Model: p.Name(), Proof: lent.ended}, Server: "modelhost"}
		owned.Probe = func(probe context.Context) (bool, error) { return e.loadOnChannel(probe, launch, ch, handle, chat) }
		owned.Sockets = func() error { return enginelaunch.CheckSocketOnly(nil, process.Contains()) }
		owned.SocketWord = EngineNetworkSocket
		owned.Watch = e.opts.Watch
		owned.Report = e.opts.Report
		owned.Sampled = ipcSampled
	}
	e.mu.Lock()
	e.running = launch
	e.mu.Unlock()
	go e.cleanLaunch(launch, process.Exited(), func() error {
		cancel()
		return errors.Join(ch.Close(), hold.Release())
	})
	e.report(handedErr)
	return launch, launch.startErr
}

// loadOnChannel is an oa-engine launch's readiness: its ready frame and its
// load of the lent model, once, then an engine that answers. Each probe
// asks the engine its memory within one call's bound, so an engine wedged
// after its load reads as not ready. chat is served from the first
// successful probe on.
func (e *IPCEngine) loadOnChannel(probe context.Context, launch *ipcLaunch, ch *enginechannel.Channel, handle int64, chat *ChatService) (bool, error) {
	p := e.opts.Package
	e.mu.Lock()
	loaded := launch.chat != nil || launch.loaded
	e.mu.Unlock()
	if !loaded {
		ready, cancel := context.WithTimeout(probe, e.opts.Ready)
		defer cancel()
		services, err := ch.Ready(ready)
		if err != nil {
			return false, refuse(NoEngine, "the engine package %s did not become ready: %v", p.Name(), err)
		}
		for _, contract := range p.Manifest.Serves {
			i := slices.IndexFunc(services, func(s base.ServiceState) bool { return s.Contract == contract })
			if i < 0 || services[i].Readiness != base.ServiceReadinessReady {
				return false, refuse(NoEngine, "the engine package %s does not serve %s ready", p.Name(), contract)
			}
		}
		if _, err := (base.BaseClient{Channel: ch}).Load(ready, &base.Load{Model: p.Name()}, handle); err != nil {
			return false, refuse(NoEngine, "the engine package %s did not load its model: %v", p.Name(), err)
		}
		e.mu.Lock()
		launch.loaded = true
		e.mu.Unlock()
	}
	answer, cancel := context.WithTimeout(probe, e.opts.CallTimeout)
	defer cancel()
	if _, err := (base.BaseClient{Channel: ch}).Memory(answer); err != nil {
		return false, refuse(EngineUnreachable, "the engine package %s does not answer after its load: %v", p.Name(), err)
	}
	e.mu.Lock()
	launch.chat = chat
	e.mu.Unlock()
	return true, nil
}
