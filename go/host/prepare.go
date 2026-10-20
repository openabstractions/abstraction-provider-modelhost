package host

// Preparation. The graphics driver keeps its compiled pipelines in a cache
// keyed by the engine program, so the first load of a model after an engine
// install or update compiles them while the person waits. A preparation is
// that first load, run ahead: an ordinary load at the lowest standing, a few
// small requests whose batch sizes reach the pipelines a first prompt and
// reply pick, then the engine stops. The lender's fill of the same load
// proves a file never proven here, so the preparation waits for that proof
// before the engine goes.
//
// Only events start a preparation: an engine install or update, and a model
// download. One runs at a time, never beside a load or a call; a request,
// a system yield or a closing host cancels it. Its record is a hint: when
// the driver's cache is cleared, the next load compiles once and is never
// wrong.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	cas "github.com/openabstractions/abstraction-cas/go"
	"github.com/openabstractions/abstraction-provider-kit/go/gpufamily"
	"github.com/openabstractions/abstraction-resource/go/platform"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
)

// prepareSizes are the prompt lengths a preparation posts, one request each.
// A batch of 2 to 8 tokens takes the vector product for its column count;
// larger batches pick their matrix tile and its aligned form by size. The
// prompt chunk of the context's own batch size is walked by every load.
var prepareSizes = []int{2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384}

// prepareRecordName is the preparation record in the engine record's folder.
const prepareRecordName = "prepared.json"

// prepareRecord is what the host keeps between runs: the models loaded here,
// most recent first, with the context each last ran at, and the keys of the
// preparations done.
type prepareRecord struct {
	Used     []preparedUse `json:"used"`
	Prepared []string      `json:"prepared"`
	// Failed are the keys of preparations that failed; each is tried again
	// only once its key changes.
	Failed []preparedFailure `json:"failed,omitempty"`
	// Known are the models this host held at its last start; a model not
	// among them is new, a download since then. Seen is false before the
	// first start wrote the list.
	Known []string `json:"known"`
	Seen  bool     `json:"seen"`
}

type preparedFailure struct {
	Key   string `json:"key"`
	Cause string `json:"cause"`
}

type preparedUse struct {
	Model   string `json:"model"`
	Context int64  `json:"context,omitempty"`
}

// preparer runs this host's preparations, one at a time.
type preparer struct {
	mu      sync.Mutex
	queue   []string
	running bool
	// name is the model the running preparation loads.
	name   string
	cancel context.CancelCauseFunc
	closed bool
	// adapters reads the card's hardware id and driver version; tests
	// replace it.
	adapters func() (string, error)
	// onBattery reports a machine running from its battery; tests
	// replace it.
	onBattery func() bool
	// posting hears each sized request just before it is posted; tests
	// set it.
	posting func(n int)
	// finished hears each preparation's end; tests set it.
	finished func(name string)
}

// errPrepareCancelled is the cause a system yield or a closing host gives.
var errPrepareCancelled = errors.New("preparation cancelled")

// errPrepareOnBattery stops a preparation on a machine that runs from its
// battery; the model stays queued.
var errPrepareOnBattery = fmt.Errorf("%w: the computer runs from its battery", errPrepareCancelled)

// battery reports whether the machine runs from its battery now.
func (h *Host) battery() bool {
	if h.prep.onBattery != nil {
		return h.prep.onBattery()
	}
	power, err := platform.ReadPower()
	return err == nil && power.OnBattery
}

// errPrepareTakenOver is the cause a request gives: the request keeps the
// engine the preparation loaded.
var errPrepareTakenOver = fmt.Errorf("%w: a request takes the engine", errPrepareCancelled)

func (h *Host) prepareRecordPath() string {
	if h.options.Engine.Record == "" {
		return ""
	}
	return filepath.Join(filepath.Dir(h.options.Engine.Record), prepareRecordName)
}

// prepareRecordLimit bounds the preparation record.
const prepareRecordLimit = 1 << 20

// readPrepareRecord reads the record; a missing or unreadable record reads
// empty and logs a line, as a display field does.
func (h *Host) readPrepareRecord() prepareRecord {
	var r prepareRecord
	path := h.prepareRecordPath()
	if path == "" {
		return r
	}
	raw, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return r
	}
	if err == nil {
		err = json.Unmarshal(raw, &r)
	}
	if err != nil {
		h.prepareLog("the preparation record %s reads empty: %v", path, err)
		return prepareRecord{}
	}
	return r
}

// writePrepareRecord replaces the record whole through the shared atomic
// writer, so an engine killed mid-preparation leaves the old record.
func (h *Host) writePrepareRecord(r prepareRecord) {
	path := h.prepareRecordPath()
	if path == "" {
		return
	}
	raw, err := json.Marshal(r)
	if err == nil {
		err = cas.ReplaceLimit(path, prepareRecordLimit, raw)
	}
	if err != nil {
		h.prepareLog("the preparation record %s was not written: %v", path, err)
	}
}

// recordUse notes name as loaded here at the context its engine runs: the
// newest use comes first.
func (h *Host) recordUse(name string) {
	h.context.mu.Lock()
	tokens := h.context.loaded[name].context
	h.context.mu.Unlock()
	h.prep.mu.Lock()
	defer h.prep.mu.Unlock()
	r := h.readPrepareRecord()
	r.Used = slices.DeleteFunc(r.Used, func(u preparedUse) bool { return u.Model == name })
	r.Used = slices.Insert(r.Used, 0, preparedUse{Model: name, Context: tokens})
	h.writePrepareRecord(r)
}

// prepareAtStart is the host's start: an engine build, card or driver
// version other than a used model's preparation was made with, and a model
// new since the last start, each queue a preparation. A start on battery
// or in battery saver queues nothing.
func (h *Host) prepareAtStart() {
	if !h.options.Engine.Pin.Promise {
		return
	}
	h.prep.mu.Lock()
	r := h.readPrepareRecord()
	var fresh []string
	for name := range h.allow {
		if r.Seen && !slices.Contains(r.Known, name) {
			fresh = append(fresh, name)
		}
	}
	slices.Sort(fresh)
	r.Known = slices.Sorted(maps.Keys(h.allow))
	r.Seen = true
	h.writePrepareRecord(r)
	h.prep.mu.Unlock()
	h.PrepareAfterEngineChange()
	h.queuePrepare(fresh...)
}

// PrepareAfterEngineChange queues a preparation of every model loaded on
// this computer, most recently used first. The engine installer calls it
// after an install or update.
func (h *Host) PrepareAfterEngineChange() {
	h.prep.mu.Lock()
	r := h.readPrepareRecord()
	h.prep.mu.Unlock()
	var names []string
	for _, u := range r.Used {
		names = append(names, u.Model)
	}
	h.queuePrepare(names...)
}

// PrepareAfterDownload queues a preparation of name, a model just
// downloaded.
func (h *Host) PrepareAfterDownload(name string) { h.queuePrepare(name) }

func (h *Host) queuePrepare(names ...string) {
	h.prep.mu.Lock()
	for _, n := range names {
		if _, ok := h.allow[n]; ok && !slices.Contains(h.prep.queue, n) {
			h.prep.queue = append(h.prep.queue, n)
		}
	}
	h.prep.mu.Unlock()
	h.startPrepare()
}

// startPrepare starts the next queued preparation when none runs and the
// host is idle: no engine runs and no load is under way. An engine's stop
// starts the queue again.
func (h *Host) startPrepare() {
	h.prep.mu.Lock()
	if h.prep.running || h.prep.closed || len(h.prep.queue) == 0 || !h.hostIdle() {
		h.prep.mu.Unlock()
		return
	}
	h.prep.mu.Unlock()
	if h.battery() {
		return
	}
	h.prep.mu.Lock()
	if h.prep.running || h.prep.closed || len(h.prep.queue) == 0 {
		h.prep.mu.Unlock()
		return
	}
	name := h.prep.queue[0]
	h.prep.queue = h.prep.queue[1:]
	ctx, cancel := context.WithCancelCause(context.Background())
	h.prep.running, h.prep.cancel, h.prep.name = true, cancel, name
	h.prep.mu.Unlock()
	go func() {
		requeued := false
		defer func() {
			cancel(nil)
			h.prep.mu.Lock()
			h.prep.running, h.prep.cancel, h.prep.name = false, nil, ""
			h.prep.mu.Unlock()
			// A requeued preparation and the rest of the queue wait for the
			// next event: the next model would meet the same refusal.
			if !requeued {
				h.startPrepare()
			}
		}()
		requeued = h.prepareOne(ctx, name)
		if h.prep.finished != nil {
			h.prep.finished(name)
		}
	}()
}

// preparing reports whether name's load is a preparation's: its loan asks
// the lender to give the holding up when it ends.
func (h *Host) preparing(name string) bool {
	h.prep.mu.Lock()
	defer h.prep.mu.Unlock()
	return h.prep.running && h.prep.name == name
}

// hostIdle reports that no engine runs and no load is under way.
func (h *Host) hostIdle() bool {
	h.engineMu.Lock()
	engines := len(h.engines)
	h.engineMu.Unlock()
	h.loadMu.Lock()
	loads := len(h.loads)
	h.loadMu.Unlock()
	return engines == 0 && loads == 0
}

// cancelPrepare stops a running preparation and keeps its model queued, so
// the next idle moment an event brings prepares it.
func (h *Host) cancelPrepare(cause error) {
	h.prep.mu.Lock()
	cancel := h.prep.cancel
	h.prep.mu.Unlock()
	if cancel != nil {
		cancel(cause)
	}
}

// closePrepare ends preparations for good.
func (h *Host) closePrepare() {
	h.prep.mu.Lock()
	h.prep.closed = true
	h.prep.queue = nil
	h.prep.mu.Unlock()
	h.cancelPrepare(fmt.Errorf("%w: the model host closes", errPrepareCancelled))
}

// prepareKey names one preparation: engine build, card and driver, model
// and context.
func (h *Host) prepareKey(name string, tokens int64) (string, error) {
	model := h.allow[name]
	read := h.prep.adapters
	if read == nil {
		read = adapterDrivers
	}
	card, err := read()
	if err != nil {
		return "", err
	}
	return strings.Join([]string{h.options.Engine.Pin.Release, card, model.Store, model.Object, fmt.Sprint(tokens)}, "|"), nil
}

// prepareOne prepares name, or logs why it did not.
func (h *Host) prepareOne(ctx context.Context, name string) (requeued bool) {
	began := time.Now()
	if !h.options.Engine.Pin.Promise {
		return
	}
	h.prep.mu.Lock()
	r := h.readPrepareRecord()
	h.prep.mu.Unlock()
	var asked int64
	if i := slices.IndexFunc(r.Used, func(u preparedUse) bool { return u.Model == name }); i >= 0 {
		asked = r.Used[i].Context
	}
	// A model no app has used yet runs at the host's own context, which a
	// past preparation of it recorded.
	asks, err := h.prepareKey(name, asked)
	matches := func(keys []string) bool {
		if asked == 0 {
			base := strings.TrimSuffix(asks, "0")
			return slices.ContainsFunc(keys, func(k string) bool { return strings.HasPrefix(k, base) })
		}
		return slices.Contains(keys, asks)
	}
	var failedKeys []string
	for _, f := range r.Failed {
		failedKeys = append(failedKeys, f.Key)
	}
	if err == nil && (matches(r.Prepared) || matches(failedKeys)) {
		return
	}
	key, compiled, err := h.prepareRun(ctx, name)
	if err == nil && h.battery() {
		err = errPrepareOnBattery
	}
	if err != nil {
		cause := context.Cause(ctx)
		if cause == nil && errors.Is(err, errPrepareOnBattery) {
			cause = err
		}
		if cause != nil {
			err = cause
		}
		switch {
		case errors.Is(cause, errPrepareTakenOver):
			// The person's own load compiles what the preparation would.
		case errors.Is(cause, errPrepareCancelled) || WordOf(err) == resourcesHeld:
			// A cancelled preparation, or one whose memory another holder
			// has, runs again at the next event.
			{
				h.prep.mu.Lock()
				if !slices.Contains(h.prep.queue, name) {
					h.prep.queue = append(h.prep.queue, name)
				}
				h.prep.mu.Unlock()
				requeued = true
			}
		default:
			// A failed preparation waits for its key to change.
			h.prep.mu.Lock()
			r = h.readPrepareRecord()
			failed := cmpOr(key, asks)
			// Failures of other engine builds no longer apply.
			build := h.options.Engine.Pin.Release + "|"
			r.Failed = slices.DeleteFunc(r.Failed, func(f preparedFailure) bool { return !strings.HasPrefix(f.Key, build) })
			if failed != "" && !slices.ContainsFunc(r.Failed, func(f preparedFailure) bool { return f.Key == failed }) {
				r.Failed = append(r.Failed, preparedFailure{Key: failed, Cause: err.Error()})
				h.writePrepareRecord(r)
			}
			h.prep.mu.Unlock()
		}
		h.prepareLog("%s was not prepared after %.1f s: %v", name, time.Since(began).Seconds(), err)
		return
	}
	h.prep.mu.Lock()
	r = h.readPrepareRecord()
	// Preparations of other engine builds no longer apply.
	build := h.options.Engine.Pin.Release + "|"
	r.Prepared = slices.DeleteFunc(r.Prepared, func(k string) bool { return !strings.HasPrefix(k, build) })
	if !slices.Contains(r.Prepared, key) {
		r.Prepared = append(r.Prepared, key)
	}
	h.writePrepareRecord(r)
	h.prep.mu.Unlock()
	h.prepareLog("%s was prepared in %.1f s (%d requests)", name, time.Since(began).Seconds(), compiled)
	return false
}

// prepareRun loads name at the lowest standing, posts the sized requests,
// waits for the loan's proof and stops the engine. It answers the record
// key and the requests posted.
func (h *Host) prepareRun(ctx context.Context, name string) (string, int, error) {
	base, err := h.EnsureSpeculative(ctx, name)
	if err != nil {
		return "", 0, err
	}
	var p *Process
	h.engineMu.Lock()
	p = h.engines[h.hosts[name]]
	h.engineMu.Unlock()
	defer func() {
		// A request that took over keeps the engine. Its loan still asks the
		// lender to give the holding up, which keepHolding's loan prevents.
		// The engine keeps its prompt store, which the preparation's own
		// requests never write.
		if errors.Is(context.Cause(ctx), errPrepareTakenOver) {
			return
		}
		h.resources.Unload(name, "its preparation ended")
	}()
	h.context.mu.Lock()
	plan := h.context.loaded[name]
	h.context.mu.Unlock()
	key, err := h.prepareKey(name, plan.context)
	if err != nil {
		return "", 0, fmt.Errorf("the card: %w", err)
	}
	if p != nil {
		h.preparePriority(p, true)
		// A request that takes the engine over gets it at normal priority,
		// and its model stays in memory as after any load.
		tookOver := make(chan struct{})
		stop := context.AfterFunc(ctx, func() {
			defer close(tookOver)
			if errors.Is(context.Cause(ctx), errPrepareTakenOver) {
				h.preparePriority(p, false)
				h.keepHolding(name, p)
			}
		})
		defer func() {
			if !stop() {
				<-tookOver
			}
		}()
	}
	posted, err := h.prepareRequests(ctx, base)
	if err != nil {
		return key, posted, err
	}
	if h.battery() {
		return key, posted, errPrepareOnBattery
	}
	if p != nil && p.loan != nil && p.loan.ended != nil {
		if err := p.loan.ended.settle(ctx); err != nil {
			return key, posted, fmt.Errorf("the proof of its file: %w", err)
		}
	}
	return key, posted, nil
}

// prepareRequests posts one request per prepareSizes entry to the engine at
// base: a prompt of that many copies of one token, no prompt cache, one
// token generated. Every request is the warm's own and counts as no use.
func (h *Host) prepareRequests(ctx context.Context, base string) (int, error) {
	request, err := json.Marshal(map[string]any{"content": " the", "add_special": false, "parse_special": false})
	if err != nil {
		return 0, err
	}
	var tokenized struct {
		Tokens []int64 `json:"tokens"`
	}
	if err := postEngine(ctx, h.warmClient, base+tokenizePath, request, &tokenized); err != nil {
		return 0, err
	}
	if len(tokenized.Tokens) == 0 {
		return 0, errors.New("the engine tokenized nothing")
	}
	posted := 0
	for _, n := range prepareSizes {
		if h.prep.posting != nil {
			h.prep.posting(n)
		}
		if h.battery() {
			return posted, errPrepareOnBattery
		}
		tokens := slices.Repeat([]int64{tokenized.Tokens[0]}, n)
		body, err := json.Marshal(map[string]any{"prompt": tokens, "n_predict": 2, "cache_prompt": false, "stream": false})
		if err != nil {
			return posted, err
		}
		if err := postEngine(ctx, h.warmClient, base+completionPath, body, nil); err != nil {
			return posted, err
		}
		posted++
	}
	return posted, nil
}

// keepHolding takes and returns one loan of p's model without
// give_up_after. A holding any such loan was lent from stays in memory
// after its loans end; the loan reuses the resident holding.
func (h *Host) keepHolding(name string, p *Process) {
	h.engineMu.Lock()
	model := p.loanModel
	h.engineMu.Unlock()
	lender := h.options.Engine.Borrowing
	if model == "" || lender == nil {
		return
	}
	h.loadMu.Lock()
	ctx := h.loadCtx
	h.loadMu.Unlock()
	if ctx == nil {
		return
	}
	lender, _, stop := watchedLending(lender, ctx, h.options.Engine.lenderCheck, h.options.Engine.record)
	defer stop()
	result, err := lendFor(lender, false, model, "llama-server "+name, []lend2.Delivery{lend2.DeliveryMapping}, "")
	if err == nil && result.Outcome != lend2.LendOutcomeLent {
		err = fmt.Errorf("%s: %s", result.Outcome, result.Detail)
	}
	if err != nil {
		h.prepareLog("%s may leave memory when its engine stops: the loan that keeps it: %v", name, err)
		return
	}
	if result.Loan != nil {
		if lent, err := prepareLoan(result.Loan, ""); err == nil {
			lent.close()
		}
		//unchecked: the loan ends with its handles in any case
		lender.Return(result.Loan.ID)
	}
	discardEnded(result)
}

// preparePriority sets p's processor priority; a failure costs only speed
// and writes a line.
func (h *Host) preparePriority(p *Process, background bool) {
	if err := setPreparePriority(p.PID(), background); err != nil {
		h.prepareLog("the engine's processor priority was not changed: %v", err)
	}
}

// prepareLog writes a preparation's one line to the load log.
func (h *Host) prepareLog(format string, args ...any) {
	if h.loadLogger != nil {
		h.loadLogger.Info("modelhost: " + fmt.Sprintf(format, args...))
	}
}

// adapterDrivers is this computer's display adapters and their driver
// versions, in one string.
func adapterDrivers() (string, error) {
	drivers, err := gpufamily.AdapterDrivers()
	if err != nil {
		return "", err
	}
	slices.Sort(drivers)
	return strings.Join(drivers, ";"), nil
}

// cmpOr answers the first of keys that is not empty.
func cmpOr(keys ...string) string {
	for _, k := range keys {
		if k != "" {
			return k
		}
	}
	return ""
}
