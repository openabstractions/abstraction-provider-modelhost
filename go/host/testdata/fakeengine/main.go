// Command fakeengine is a stand-in for llama-server: enough of the
// OpenAI-compatible API to report readiness and answer one completion. It is
// the engine the model host's tests spawn, so those tests measure this
// provider's own behaviour — the lease, the load, the reuse, the unload — and
// not llama.cpp's.
//
// It lives under testdata so the module's own build never produces it; the
// tests build it by path into a temporary directory.
package main

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

var heldMemory []byte

// Tests outside package host can choose slow readiness at link time without
// exposing the host's private fixture arguments to production configuration.
var defaultLoadTime = "0s"

func main() {
	initialLoad, initialLoadErr := time.ParseDuration(defaultLoadTime)
	if initialLoadErr != nil {
		panic(initialLoadErr)
	}
	model := flag.String("model", "", "the model file this engine was told to load")
	loanArgument := flag.Bool("fake-loan-argument", false, "accept a loan argument and leave the pipe for the fixture observer")
	alias := flag.String("alias", "", "the name it answers under")
	host := flag.String("host", "127.0.0.1", "")
	port := flag.Int("port", 0, "")
	embeddings := flag.Bool("embeddings", false, "")
	load := flag.Duration("fake-load", initialLoad, "how long this engine pretends to be loading")
	loadPhases := flag.Bool("fake-load-phases", false, "emit pinned genuine load phase lines while pretending to load")
	outputLine := flag.String("fake-output", "", "write this line to stdout and stderr")
	failAfter := flag.Duration("fake-fail-after", 0, "delay a requested failure")
	alloc := flag.Uint64("fake-alloc", 0, "commit this many bytes before readiness")
	childPIDFile := flag.String("fake-child-pid-file", "", "write a spawned child's PID here")
	childMode := flag.Bool("fake-child-mode", false, "wait as a test descendant")
	exitAfterChild := flag.Bool("fake-exit-after-child", false, "exit after spawning a test descendant")
	cwdFile := flag.String("fake-cwd-file", "", "write the working directory here")
	envFile := flag.String("fake-env-file", "", "write the environment's names here")
	argsFile := flag.String("fake-args-file", "", "write the command line here")
	pidFile := flag.String("fake-pid-file", "", "write this engine's process id here")
	requestFile := flag.String("fake-request-file", "", "append the path of each request this engine serves here")
	noListen := flag.Bool("fake-no-listen", false, "start without serving, as an engine whose socket path another process took")
	warmFile := flag.String("fake-warm-file", "", "append the prompt length of each /completion here")
	tokenizeDelay := flag.Duration("fake-tokenize-delay", 0, "delay /tokenize until elapsed or its caller cancels")
	completionGate := flag.String("fake-completion-gate", "", "hold each /completion until this file exists")
	failLine := flag.String("fake-fail-line", "", "print this line to stderr and exit 1 before serving, as a load that failed")
	flag.Bool("no-webui", false, "")
	// The vision projector the provider resolves beside the model; like
	// llama-server, the engine refuses to start when the file is missing.
	mmproj := flag.String("mmproj", "", "")
	// The placement options the provider passes by default (MODELHOST-L9)
	// and a person may give instead.
	flag.String("n-gpu-layers", "", "")
	flag.String("load-mode", "", "")
	flag.String("lazy-mode", "", "")
	// Provider cache bounds are accepted without allocating model state.
	flag.Int("cache-ram", 0, "")
	flag.Int("ctx-checkpoints", 0, "")
	flag.Int("prefill-share", 0, "")
	flag.Int("cache-reuse", 0, "")
	flag.String("slot-prompt-similarity", "", "")
	flag.Int("parallel", 0, "")
	ctxSize := flag.Int("ctx-size", 0, "")
	failAboveContext := flag.Int("fake-fail-above-ctx", 0, "print an allocation failure and exit 1 when --ctx-size exceeds this")
	flag.String("spec-type", "", "")
	flag.Int("spec-draft-n-max", 0, "")
	flag.String("slot-save-path", "", "")
	flag.CommandLine.Init("fakeengine", flag.ContinueOnError)
	if err := flag.CommandLine.Parse(os.Args[1:]); err != nil {
		os.Exit(2)
	}
	if *failAboveContext > 0 && *ctxSize > *failAboveContext {
		fmt.Fprintln(os.Stderr, "alloc_tensor_range: failed to allocate Vulkan0 buffer of size 9663676416")
		os.Exit(1)
	}
	if *failLine != "" {
		time.Sleep(*failAfter)
		fmt.Fprintln(os.Stderr, *failLine)
		os.Exit(1)
	}
	if *outputLine != "" {
		fmt.Fprintln(os.Stdout, "stdout: "+*outputLine)
		fmt.Fprintln(os.Stderr, "stderr: "+*outputLine)
	}
	if *childMode {
		if err := os.WriteFile(*childPIDFile, []byte(strconv.Itoa(os.Getpid())), 0o600); err != nil {
			os.Exit(2)
		}
		for {
			time.Sleep(time.Hour)
		}
	}
	if *cwdFile != "" {
		cwd, err := os.Getwd()
		if err != nil || os.WriteFile(*cwdFile, []byte(cwd), 0o600) != nil {
			os.Exit(2)
		}
	}
	if *envFile != "" {
		// One line per variable: its name, and its value only for the few
		// variables a clean engine environment holds. No other value is
		// written, so an inherited secret never lands in a test file.
		shown := map[string]bool{"PATH": true, "TEMP": true, "TMP": true, "TMPDIR": true, "SYSTEMROOT": true, "WINDIR": true,
			"SYSTEMDRIVE": true, "USERPROFILE": true, "LOCALAPPDATA": true, "APPDATA": true, "PROGRAMDATA": true,
			"ALLUSERSPROFILE": true, "NUMBER_OF_PROCESSORS": true, "PROCESSOR_ARCHITECTURE": true}
		var lines []string
		for _, item := range os.Environ() {
			name, value, _ := strings.Cut(item, "=")
			if name == "" {
				continue
			}
			if shown[strings.ToUpper(name)] {
				lines = append(lines, name+"\t"+value)
			} else {
				lines = append(lines, name)
			}
		}
		if os.WriteFile(*envFile, []byte(strings.Join(lines, "\n")), 0o600) != nil {
			os.Exit(2)
		}
	}
	if *argsFile != "" {
		if os.WriteFile(*argsFile, []byte(strings.Join(os.Args, "\n")), 0o600) != nil {
			os.Exit(2)
		}
	}
	if *pidFile != "" {
		if os.WriteFile(*pidFile, []byte(strconv.Itoa(os.Getpid())), 0o600) != nil {
			os.Exit(2)
		}
	}
	// llama-server b10825 serves AF_UNIX when --host ends in ".sock" and
	// ignores the port then (llama.cpp/tools/server/server-http.cpp:438-444).
	socket := strings.HasSuffix(*host, ".sock")
	if *model == "" || (*port == 0 && !socket) {
		fmt.Fprintln(os.Stderr, "fakeengine: --model, and --port or a .sock --host, are required")
		os.Exit(2)
	}
	if *loanArgument {
		spelling, named := strings.CutPrefix(*model, "oa-loan:")
		handle, err := strconv.ParseUint(spelling, 10, 63)
		if !named || err != nil || handle == 0 || strconv.FormatUint(handle, 10) != spelling {
			fmt.Fprintln(os.Stderr, "fakeengine: expected one nonzero loan argument")
			os.Exit(2)
		}
	} else if _, err := os.Stat(*model); err != nil {
		fmt.Fprintf(os.Stderr, "fakeengine: %v\n", err)
		os.Exit(2)
	}
	if *mmproj != "" {
		if _, err := os.Stat(*mmproj); err != nil {
			fmt.Fprintf(os.Stderr, "fakeengine: %v\n", err)
			os.Exit(2)
		}
	}
	if *alloc > 0 {
		heldMemory = make([]byte, int(*alloc))
		for i := 0; i < len(heldMemory); i += 4096 {
			heldMemory[i] = 1
		}
	}
	if *childPIDFile != "" {
		child := exec.Command(os.Args[0], "--fake-child-mode", "--fake-child-pid-file", *childPIDFile)
		if err := child.Start(); err != nil {
			fmt.Fprintf(os.Stderr, "fakeengine: spawn child: %v\n", err)
			os.Exit(2)
		}
		if *exitAfterChild {
			deadline := time.Now().Add(5 * time.Second)
			for time.Now().Before(deadline) {
				if _, err := os.Stat(*childPIDFile); err == nil {
					break
				}
				time.Sleep(5 * time.Millisecond)
			}
			os.Exit(13)
		}
	}
	name := *alias
	if name == "" {
		name = filepath.Base(*model)
	}
	var ready atomic.Bool
	if *load <= 0 {
		ready.Store(true)
	} else {
		go func() {
			if *loadPhases {
				for _, line := range []string{"llama_model_loader: loaded meta data with 1 key-value pairs", "load_tensors: loading model tensors, this can take a while...", "llama_context: constructing llama_context", "sched_reserve: graph nodes  = 10"} {
					fmt.Fprintln(os.Stderr, line)
					time.Sleep(*load / 4)
				}
			} else {
				time.Sleep(*load)
			}
			ready.Store(true)
		}()
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		if !ready.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			fmt.Fprint(w, `{"status":"loading model"}`)
			return
		}
		fmt.Fprint(w, `{"status":"ok"}`)
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"object": "list",
			"data": []map[string]any{{"id": name, "object": "model"}}})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model    string `json:"model"`
			Stream   bool   `json:"stream"`
			Messages []struct {
				Content json.RawMessage `json:"content"`
			} `json:"messages"`
			// A request that names reasoning, or whose prompt holds
			// FAKE_THINK, is answered as a thinking llama-server does: no
			// reasoning section when chat_template_kwargs enable_thinking is
			// false; otherwise one "think " token per token of
			// reasoning_budget_tokens, or 5000 at the model's own depth, then
			// any reasoning_budget_message, then the answer "Paris". Thinking
			// that reaches max_tokens ends with finish_reason length and no
			// answer.
			ReasoningEffort    *string        `json:"reasoning_effort"`
			ReasoningBudget    int            `json:"reasoning_budget_tokens"`
			ReasoningMessage   string         `json:"reasoning_budget_message"`
			ChatTemplateKwargs map[string]any `json:"chat_template_kwargs"`
			MaxTokens          int            `json:"max_tokens"`
			// Tools are answered as llama-server b10825 answers them: a
			// tool_choice it reads only as a string ("required" forces a
			// call; an object reads as auto), and parallel_tool_calls true
			// lets it call every offered tool, else only the first.
			Tools []struct {
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			} `json:"tools"`
			ToolChoice json.RawMessage `json:"tool_choice"`
			Parallel   bool            `json:"parallel_tool_calls"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		var promptText strings.Builder
		for _, m := range body.Messages {
			promptText.Write(m.Content)
		}
		// Scripted host failures for a retry test: the marker in the prompt
		// selects the answer.
		switch {
		case strings.Contains(promptText.String(), "FAKE_CHAT_429"):
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusTooManyRequests)
			fmt.Fprint(w, `{"error":{"message":"rate limited"}}`)
			return
		case strings.Contains(promptText.String(), "FAKE_CHAT_503"):
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusServiceUnavailable)
			fmt.Fprint(w, `{"error":{"message":"unavailable"}}`)
			return
		case strings.Contains(promptText.String(), "FAKE_CHAT_STREAM_BREAK"):
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")
			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		text := "hosted by " + name
		// Each image_url data part the engine received is answered with
		// the SHA-256 of its bytes, so a test sees the image arrive.
		for _, m := range body.Messages {
			var parts []struct {
				Type     string `json:"type"`
				ImageURL struct {
					URL string `json:"url"`
				} `json:"image_url"`
			}
			if json.Unmarshal(m.Content, &parts) != nil {
				continue
			}
			for _, part := range parts {
				_, data, ok := strings.Cut(part.ImageURL.URL, ";base64,")
				if part.Type != "image_url" || !ok {
					continue
				}
				if raw, err := base64.StdEncoding.DecodeString(data); err == nil {
					sum := sha256.Sum256(raw)
					text += " image:sha256:" + hex.EncodeToString(sum[:])
				}
			}
		}
		chunk := func(v any) {
			raw, _ := json.Marshal(v)
			fmt.Fprintf(w, "data: %s\n\n", raw)
			if flusher != nil {
				flusher.Flush()
			}
		}
		var choice string
		if json.Unmarshal(body.ToolChoice, &choice) == nil && choice == "required" && len(body.Tools) > 0 {
			calls := body.Tools[:1]
			if body.Parallel {
				calls = body.Tools
			}
			for i, tool := range calls {
				chunk(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"tool_calls": []map[string]any{{
					"index": i, "id": fmt.Sprintf("call_%d", i), "type": "function",
					"function": map[string]any{"name": tool.Function.Name, "arguments": "{}"}}}}}}})
			}
			chunk(map[string]any{"choices": []map[string]any{{"delta": map[string]any{}, "finish_reason": "tool_calls"}},
				"usage": map[string]any{"prompt_tokens": 3, "completion_tokens": len(calls)}})
			fmt.Fprint(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			return
		}
		generated, finish := 3, "stop"
		_, switched := body.ChatTemplateKwargs["enable_thinking"]
		if body.ReasoningEffort != nil || switched || body.ReasoningBudget > 0 || strings.Contains(promptText.String(), "FAKE_THINK") {
			text, generated = "Paris", 1
			if on, set := body.ChatTemplateKwargs["enable_thinking"].(bool); !set || on {
				depth := body.ReasoningBudget
				if depth <= 0 {
					depth = 5000
				}
				if body.MaxTokens > 0 && depth >= body.MaxTokens {
					depth, text, generated, finish = body.MaxTokens, "", 0, "length"
				}
				for range depth {
					chunk(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"reasoning_content": "think "}}}})
				}
				if body.ReasoningMessage != "" && finish == "stop" {
					chunk(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"reasoning_content": body.ReasoningMessage}}}})
				}
				generated += depth
			}
		}
		if text != "" {
			chunk(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"content": text}}}})
		}
		chunk(map[string]any{"choices": []map[string]any{{"delta": map[string]any{}, "finish_reason": finish}},
			"usage": map[string]any{"prompt_tokens": 3, "completion_tokens": generated}})
		fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	})
	// The warm's routes (MODELHOST-W2): a template that joins each message's
	// text content, a tokenizer of one token per byte, and a completion that
	// records how many token ids it was given.
	mux.HandleFunc("/apply-template", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		var prompt strings.Builder
		for _, m := range body.Messages {
			prompt.WriteString("[" + m.Content + "]")
		}
		json.NewEncoder(w).Encode(map[string]string{"prompt": prompt.String()})
	})
	mux.HandleFunc("/tokenize", func(w http.ResponseWriter, r *http.Request) {
		if *tokenizeDelay > 0 {
			timer := time.NewTimer(*tokenizeDelay)
			defer timer.Stop()
			select {
			case <-timer.C:
			case <-r.Context().Done():
				return
			}
		}
		var body struct {
			Content string `json:"content"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		tokens := make([]int, 0, len(body.Content))
		for _, b := range []byte(body.Content) {
			tokens = append(tokens, int(b))
		}
		json.NewEncoder(w).Encode(map[string]any{"tokens": tokens})
	})
	mux.HandleFunc("/completion", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Prompt []int `json:"prompt"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		if *warmFile != "" {
			f, err := os.OpenFile(*warmFile, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
			if err == nil {
				fmt.Fprintln(f, len(body.Prompt))
				f.Close()
			}
		}
		// A gate holds the evaluation open until its file exists, as a long
		// prefix holds a real engine.
		for *completionGate != "" {
			if _, err := os.Stat(*completionGate); err == nil {
				break
			}
			select {
			case <-r.Context().Done():
				return
			case <-time.After(10 * time.Millisecond):
			}
		}
		json.NewEncoder(w).Encode(map[string]any{"content": "", "tokens_evaluated": len(body.Prompt)})
	})
	mux.HandleFunc("/v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
		if !*embeddings {
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"error":{"message":"this engine was not started with embeddings"}}`)
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"object": "list", "model": name,
			"data":  []map[string]any{{"index": 0, "embedding": []float64{0.25, -0.5, 0.75, 1}}},
			"usage": map[string]any{"prompt_tokens": 2}})
	})
	// llama-server with LLAMA_API_KEY answers 401 to every route but its
	// public ones (/health, /models) without "Authorization: Bearer KEY".
	key := os.Getenv("LLAMA_API_KEY")
	var requestMu sync.Mutex
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if *requestFile != "" {
			requestMu.Lock()
			if f, err := os.OpenFile(*requestFile, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600); err == nil {
				//unchecked: a lost line reads as a request the test did not see; the test fails on what it sees
				fmt.Fprintln(f, r.URL.Path)
				f.Close()
			}
			requestMu.Unlock()
		}
		public := r.URL.Path == "/health" || r.URL.Path == "/v1/health" || r.URL.Path == "/models" || r.URL.Path == "/v1/models"
		if key != "" && !public && r.Header.Get("Authorization") != "Bearer "+key {
			w.WriteHeader(http.StatusUnauthorized)
			fmt.Fprint(w, `{"error":{"code":401,"message":"Invalid API Key","type":"authentication_error"}}`)
			return
		}
		mux.ServeHTTP(w, r)
	})
	if *noListen {
		for {
			time.Sleep(time.Hour)
		}
	}
	// The stand-in listens on its socket path or on loopback alone: a
	// listener beyond loopback makes Windows Defender Firewall prompt the
	// person at the machine.
	var listener net.Listener
	var err error
	switch {
	case socket:
		listener, err = net.Listen("unix", *host)
	case *host == "127.0.0.1":
		listener, err = net.Listen("tcp", "127.0.0.1:"+strconv.Itoa(*port))
	default:
		fmt.Fprintf(os.Stderr, "fakeengine listens on a .sock path or 127.0.0.1 only, not %q\n", *host)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "fakeengine: %v\n", err)
		os.Exit(1)
	}
	if err := http.Serve(listener, handler); err != nil {
		fmt.Fprintf(os.Stderr, "fakeengine: %v\n", err)
		os.Exit(1)
	}
}
