package host

import (
	"context"
	"errors"
	"fmt"
	"io"

	storageclient "github.com/openabstractions/abstraction-storage/go/client"
)

// StoredContent is ChatEngineTurn.Stored over the runtime's content-reader@1:
// each open streams one stored list or part text, read in the reader's own
// steps and checked against its digest. The runtime serves the model host
// only text a running request relayed to it names; content
// it does not serve reads errStoreLacksContent.
func StoredContent(reader *storageclient.Client) func(context.Context, string) (io.ReadCloser, error) {
	return func(ctx context.Context, digest string) (io.ReadCloser, error) {
		r, w := io.Pipe()
		done := make(chan struct{})
		go func() {
			defer close(done)
			_, err := reader.ReadVerified(ctx, digest, w)
			var refused *storageclient.OutcomeError
			switch {
			case errors.As(err, &refused) && refused.Outcome != "unavailable" && refused.Outcome != "exhausted":
				err = fmt.Errorf("%w: %v", errStoreLacksContent, err)
			case errors.Is(err, storageclient.ErrDigestMismatch):
				err = fmt.Errorf("%w: %v", errStoreLacksContent, err)
			}
			w.CloseWithError(err)
		}()
		return &pipedStored{r, done}, nil
	}
}

// pipedStored is a stored stream whose Close returns once its reader has
// ended.
type pipedStored struct {
	*io.PipeReader
	done chan struct{}
}

func (r *pipedStored) Close() error {
	err := r.PipeReader.Close()
	<-r.done
	return err
}
