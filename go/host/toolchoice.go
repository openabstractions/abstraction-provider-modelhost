package host

import (
	"bytes"
	"encoding/json"
)

// namedToolChoice is a chat completions body with a named tool_choice
// rewritten for llama-server, which reads tool_choice only as a string and
// serves an object as auto (llama.cpp b10825 tools/server/server-common.cpp,
// json_value with a string default). The engine gets tool_choice "required"
// and the named tool alone: a grammar that forces a call to that one tool,
// the requirement a named choice states (architect ruling 2026-11-22
// review, ruling 4, tools_required). Every other body is returned as it is;
// one whose name matches no offered tool also stays as it is.
func namedToolChoice(raw []byte) []byte {
	if !bytes.Contains(raw, []byte(`"tool_choice"`)) {
		return raw
	}
	var body map[string]json.RawMessage
	if json.Unmarshal(raw, &body) != nil {
		return raw
	}
	var named struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if json.Unmarshal(body["tool_choice"], &named) != nil || named.Type != "function" || named.Function.Name == "" {
		return raw
	}
	var tools []json.RawMessage
	if json.Unmarshal(body["tools"], &tools) != nil {
		return raw
	}
	var kept []json.RawMessage
	for _, tool := range tools {
		var t struct {
			Function struct {
				Name string `json:"name"`
			} `json:"function"`
		}
		if json.Unmarshal(tool, &t) == nil && t.Function.Name == named.Function.Name {
			kept = append(kept, tool)
		}
	}
	if len(kept) == 0 {
		return raw
	}
	keptRaw, err := json.Marshal(kept)
	if err != nil {
		return raw
	}
	body["tools"], body["tool_choice"] = keptRaw, json.RawMessage(`"required"`)
	out, err := encodeJSON(body)
	if err != nil {
		return raw
	}
	return out
}
