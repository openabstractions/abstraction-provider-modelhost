package service

import (
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/openabstractions/abstraction-identity/listen"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	storage "github.com/openabstractions/abstraction-storage/go"
	contentapi "github.com/openabstractions/abstraction-storage/go/abstraction/storage/content"
	"github.com/openabstractions/abstraction-storage/go/blob"
	contentdigest "github.com/openabstractions/abstraction-storage/go/digest"
)

// The media contracts whose results the relay copies into its content store.
const (
	imageContract = "abstraction.inference/image@1"
	videoContract = "abstraction.inference/video@1"
)

// maxRelayedMedia bounds one image or clip the relay copies from an engine.
const maxRelayedMedia = 4 << 30

// mediaReadBytes is one content-reader@1 Read, its largest max_bytes.
const mediaReadBytes = 65536

// engineDelivery is the word a completed image or clip ends with when its
// bytes could not be copied from the engine.
const engineDelivery = "engine:delivery"

// keepEngineMedia copies the bytes d names from the engine's
// content-reader@1 into store, where the runtime reads a native delivery
// (INF-S7). An engine keeps each result in memory and serves reads of
// exactly its own results; it writes no file. The store verifies the bytes
// against the digest as it commits them. A delivery already in the store is
// kept as it is.
func keepEngineMedia(ctx context.Context, engine listen.FrameClient, store *storage.ContentStore, d wire.Delivery) error {
	if err := checkEngineDelivery(d); err != nil {
		return err
	}
	if _, ok := store.Find(d.Digest); ok {
		return nil
	}
	_, err := blob.Put(ctx, store, d.Digest, d.Size, func(w io.Writer) error {
		return ReadEngineMedia(ctx, engine, d, w)
	})
	return err
}

// checkEngineDelivery refuses a delivery that names no local result of a
// size the relay copies.
func checkEngineDelivery(d wire.Delivery) error {
	if d.Location != "local" || !contentdigest.Valid(d.Digest) || d.Size <= 0 || d.Size > maxRelayedMedia {
		return fmt.Errorf("modelhost: the engine's delivery %s of %d bytes is not a local result", d.Digest, d.Size)
	}
	return nil
}

// ReadEngineMedia writes the bytes of the engine's result d to w, read
// through the engine's content-reader@1 in its largest reads. The caller
// verifies the bytes against d's digest.
func ReadEngineMedia(ctx context.Context, engine listen.FrameClient, d wire.Delivery, w io.Writer) error {
	if err := checkEngineDelivery(d); err != nil {
		return err
	}
	reader := contentapi.NewContentReaderClient(engine.WithContext(ctx))
	opened, err := reader.Open(d.Digest)
	if err != nil {
		return fmt.Errorf("modelhost: opening the engine's result %s: %w", d.Digest, err)
	}
	if opened.Outcome != contentapi.OpenOutcomeOpened || opened.Resource == nil {
		return fmt.Errorf("modelhost: opening the engine's result %s: %s", d.Digest, opened.Outcome)
	}
	handle := opened.Resource.Handle
	defer func() {
		//unchecked: the engine drops an idle handle on its own
		_, _ = reader.Close(handle)
	}()
	if opened.Resource.Size != d.Size {
		return fmt.Errorf("modelhost: the engine's result %s holds %d bytes, its delivery names %d", d.Digest, opened.Resource.Size, d.Size)
	}
	for offset := int64(0); offset < d.Size; {
		read, err := reader.Read(handle, offset, mediaReadBytes)
		if err != nil {
			return err
		}
		c := read.Chunk
		if read.Outcome != contentapi.ReadOutcomeData || c == nil || c.Offset != offset || len(c.Data) == 0 || c.Total != d.Size {
			return fmt.Errorf("modelhost: reading the engine's result %s at %d: %s", d.Digest, offset, read.Outcome)
		}
		if _, err := w.Write(c.Data); err != nil {
			return err
		}
		offset += int64(len(c.Data))
	}
	return nil
}

// imageRelay is the image@1 handler of one relayed call. Observe copies each
// completed image into the content store before the page is answered; an
// image that cannot be copied fails the call with engine:delivery.
type imageRelay struct {
	ctx    context.Context
	client listen.FrameClient
	store  *storage.ContentStore
}

func (r *imageRelay) engine() *wire.ImageClient {
	return wire.NewImageClient(r.client.WithContext(r.ctx))
}

func (r *imageRelay) Start(request wire.ImageRequest) (wire.Admission, error) {
	return r.engine().Start(request)
}

func (r *imageRelay) Cancel(operation string) (wire.Cancellation, error) {
	return r.engine().Cancel(operation)
}

func (r *imageRelay) Observe(operation string, cursor, maxDeltas, maxBytes, waitMs int64) (wire.DeltaPage, error) {
	page, err := r.engine().Observe(operation, cursor, maxDeltas, maxBytes, waitMs)
	if err != nil || page.Outcome != wire.PageOutcomePage {
		return page, err
	}
	for i := range page.Deltas {
		d := &page.Deltas[i]
		var deliveries []wire.Delivery
		switch {
		case d.Kind == wire.DeltaKindImageResult && d.ImageResult != nil:
			deliveries = []wire.Delivery{d.ImageResult.Delivery}
		case d.Kind == wire.DeltaKindEnd && d.ImageEnd != nil && d.ImageEnd.Outcome == wire.ReplyOutcomeCompleted:
			deliveries = d.ImageEnd.Deliveries
		}
		for _, delivery := range deliveries {
			if err := keepEngineMedia(r.ctx, r.client, r.store, delivery); err != nil {
				return wire.DeltaPage{}, errors.Join(&wire.ServiceError{Code: wire.ServiceErrorCodeHandlerError, Message: engineDelivery}, err)
			}
		}
	}
	return page, nil
}

// videoRelay is the video@1 handler of one relayed call. A completed
// observation's clip is copied into the content store before it is
// answered; a clip that cannot be copied reads failed with engine:delivery.
type videoRelay struct {
	ctx     context.Context
	client  listen.FrameClient
	store   *storage.ContentStore
	onError func(error)
}

func (r *videoRelay) engine() *wire.VideoClient {
	return wire.NewVideoClient(r.client.WithContext(r.ctx))
}

func (r *videoRelay) Start(request wire.VideoRequest) (wire.VideoAdmission, error) {
	return r.engine().Start(request)
}

func (r *videoRelay) Cancel(operation string) (wire.Cancellation, error) {
	return r.engine().Cancel(operation)
}

func (r *videoRelay) Observe(operation string) (wire.VideoObservation, error) {
	seen, err := r.engine().Observe(operation)
	if err != nil || seen.Status != wire.VideoStateCompleted || seen.Delivery == nil {
		return seen, err
	}
	if err := keepEngineMedia(r.ctx, r.client, r.store, *seen.Delivery); err != nil {
		if r.onError != nil {
			r.onError(err)
		}
		return wire.VideoObservation{Status: wire.VideoStateFailed, Reason: engineDelivery}, nil
	}
	return seen, nil
}
