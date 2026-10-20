package host

// A call that reads a part whose proof is pending streams its output as it
// comes, and its terminal state waits for the proof. The model host holds it: the lender tells the proof
// on the loan's ended pipe, which only the model host reads.

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime"
)

// ProofFailed is the detail word of a call that read a part whose proof
// failed.
const ProofFailed = "part:proof_failed"

// errProofFailed ends a call that read a part whose proof failed. Its
// ReadCause names the word the inference relay ends the call with.
var errProofFailed proofFailedError

type proofFailedError struct{}

func (proofFailedError) Error() string {
	return "modelhost: the proof of a part this call read failed"
}

// ReadCause is the detail word of the call this error ends.
func (proofFailedError) ReadCause() string { return ProofFailed }

// doneLine is the line that ends an OpenAI-compatible event stream.
const doneLine = "data: [DONE]"

// proofBody is an engine's reply to a call that began while proof was
// pending. Its bytes pass as they come, up to what completes the reply or
// one of its tool calls, which waits for the proof: a tool run cannot be
// taken back. In an event stream that is the first line that completes a
// tool call (its arguments parse, or the finish reason is tool_calls), the
// "data: [DONE]" line, or the stream's end; text and reasoning go on
// streaming before it. Any other body holds its last byte that is not white
// space, so a reader that stops at the end of a JSON value still waits.
type proofBody struct {
	io.ReadCloser
	ctx   context.Context
	proof *loanEnded
	sse   bool
	// held is read and not yet given; end is the inner body's end once read.
	held    []byte
	end     error
	settled bool
	// scanned is how many held bytes are whole lines that may pass; stop
	// is set once the line after them waits for the proof.
	scanned int
	stop    bool
	// calls is each streamed tool call's arguments so far, by index.
	calls map[int]*streamedCall
	buf   [32 << 10]byte
}

type streamedCall struct {
	named     bool
	arguments []byte
}

func newProofBody(body io.ReadCloser, ctx context.Context, proof *loanEnded, contentType string) *proofBody {
	return &proofBody{ReadCloser: body, ctx: ctx, proof: proof, sse: eventStream(contentType)}
}

// eventStream reports whether contentType names a server-sent event stream.
func eventStream(contentType string) bool {
	media, _, err := mime.ParseMediaType(contentType)
	return err == nil && media == "text/event-stream"
}

func (b *proofBody) Read(p []byte) (int, error) {
	for {
		if n := b.free(); n > 0 {
			n = copy(p, b.held[:n])
			b.held = b.held[n:]
			if !b.settled {
				b.scanned -= n
			}
			return n, nil
		}
		if !b.settled && (b.end != nil || b.stop) {
			if err := b.proof.settle(b.ctx); err != nil {
				return 0, err
			}
			b.settled = true
			continue
		}
		if b.end != nil {
			return 0, b.end
		}
		n, err := b.ReadCloser.Read(b.buf[:])
		b.held = append(b.held, b.buf[:n]...)
		if err != nil {
			if err != io.EOF && b.proof.failedNow() {
				// The engine stopped because the proof failed.
				err = errProofFailed
			}
			b.end = err
		}
	}
}

// free is how many held bytes come before what waits for the proof, or all
// of them once the proof settled.
func (b *proofBody) free() int {
	if b.settled {
		return len(b.held)
	}
	if !b.sse {
		return len(bytes.TrimRight(b.held, " \t\r\n")) - 1
	}
	for !b.stop {
		line, _, complete := bytes.Cut(b.held[b.scanned:], []byte("\n"))
		if !complete {
			break
		}
		if b.completes(bytes.TrimSuffix(line, []byte("\r"))) {
			b.stop = true
			break
		}
		b.scanned += len(line) + 1
	}
	return b.scanned
}

// completes reports whether an event-stream line ends the reply or
// completes a tool call: a client may start the tool on it.
func (b *proofBody) completes(line []byte) bool {
	if string(line) == doneLine {
		return true
	}
	data, ok := bytes.CutPrefix(line, []byte("data:"))
	if !ok {
		return false
	}
	var chunk struct {
		Choices []struct {
			Delta struct {
				ToolCalls []struct {
					Index    int `json:"index"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"delta"`
			FinishReason *string `json:"finish_reason"`
		} `json:"choices"`
	}
	if json.Unmarshal(bytes.TrimSpace(data), &chunk) != nil {
		return false
	}
	complete := false
	for _, choice := range chunk.Choices {
		if choice.FinishReason != nil && *choice.FinishReason == "tool_calls" {
			complete = true
		}
		for _, delta := range choice.Delta.ToolCalls {
			if b.calls == nil {
				b.calls = map[int]*streamedCall{}
			}
			call := b.calls[delta.Index]
			if call == nil {
				call = &streamedCall{}
				b.calls[delta.Index] = call
			}
			call.named = call.named || delta.Function.Name != ""
			call.arguments = append(call.arguments, delta.Function.Arguments...)
			// A client such as the AI SDK starts a named call once its
			// arguments parse.
			if call.named && json.Valid(call.arguments) {
				complete = true
			}
		}
	}
	return complete
}

// heldTerminal reports whether a request on path is a call whose caller
// reads a terminal state: chat, completion and embedding.
func heldTerminal(path string) bool {
	switch path {
	case "/v1/chat/completions", "/v1/completions", "/v1/embeddings":
		return true
	}
	return false
}
