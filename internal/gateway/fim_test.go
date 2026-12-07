package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
)

func fimCall(t *testing.T, h http.Handler, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	r := httptest.NewRequest("POST", path, strings.NewReader(body))
	r.RemoteAddr, r.Host = "127.0.0.1:50123", "127.0.0.1:3425"
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w
}

func TestFIMNativePassthrough(t *testing.T) {
	fresh(t)
	var mu sync.Mutex
	var gotPaths []string
	var gotBodies []string

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		gotPaths = append(gotPaths, r.URL.Path)
		gotBodies = append(gotBodies, string(b))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"cmpl-up","object":"text_completion","choices":[{"text":"return a + b\n","index":0,"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":4}}`)
	}))
	defer up.Close()

	if err := provider.Save(provider.Provider{
		ID: "fimprov", Name: "FIM", Key: "upstream-secret", Chat: up.URL + "/v1", Models: []string{"coder"},
	}); err != nil {
		t.Fatal(err)
	}
	h := lanGuard(New().Handler())

	// 1. OpenAI POST /v1/completions with explicit prompt + suffix + string stop.
	w := fimCall(t, h, "/v1/completions", `{"model":"fimprov/coder","prompt":"def add(a, b):\n    ","suffix":"\n\n# end","max_tokens":64,"stop":"\n\n"}`)
	if w.Code != 200 {
		t.Fatalf("/v1/completions status=%d body=%s", w.Code, w.Body.String())
	}
	res := gjson.Parse(w.Body.String())
	if res.Get("object").String() != "text_completion" || res.Get("choices.0.text").String() != "return a + b\n" || res.Get("choices.0.finish_reason").String() != "stop" {
		t.Fatalf("unexpected /v1/completions reply: %s", w.Body.String())
	}
	if w.Header().Get("X-Magpie-Provider") != "fimprov" || w.Header().Get("X-Magpie-Model") != "coder" {
		t.Fatalf("missing routing headers: provider=%q model=%q", w.Header().Get("X-Magpie-Provider"), w.Header().Get("X-Magpie-Model"))
	}

	// 2. Codestral / Zed POST /v1/fim/completions.
	w = fimCall(t, h, "/v1/fim/completions", `{"model":"fimprov/coder","prompt":"def add(a, b):\n    ","suffix":"\n\n# end","max_tokens":64}`)
	if w.Code != 200 {
		t.Fatalf("/v1/fim/completions status=%d body=%s", w.Code, w.Body.String())
	}
	res = gjson.Parse(w.Body.String())
	if res.Get("object").String() != "chat.completion" || res.Get("choices.0.message.role").String() != "assistant" || res.Get("choices.0.message.content").String() != "return a + b\n" {
		t.Fatalf("unexpected /v1/fim/completions reply: %s", w.Body.String())
	}

	// 3. Inline FIM token extraction on /v1/completions.
	w = fimCall(t, h, "/v1/completions", `{"model":"fimprov/coder","prompt":"<|fim_prefix|>def sub(a, b):\n    <|fim_suffix|>\n# tail<|fim_middle|>"}`)
	if w.Code != 200 {
		t.Fatalf("inline FIM status=%d body=%s", w.Code, w.Body.String())
	}

	mu.Lock()
	defer mu.Unlock()
	if len(gotPaths) != 3 {
		t.Fatalf("expected 3 upstream requests, got %d (%v)", len(gotPaths), gotPaths)
	}
	for i, p := range gotPaths {
		if p != "/v1/completions" {
			t.Errorf("request %d path = %q, want /v1/completions", i, p)
		}
	}
	b0 := gjson.Parse(gotBodies[0])
	if b0.Get("model").String() != "coder" || b0.Get("prompt").String() != "def add(a, b):\n    " || b0.Get("suffix").String() != "\n\n# end" || b0.Get("stop.0").String() != "\n\n" {
		t.Errorf("upstream body 0 = %s", gotBodies[0])
	}
	b2 := gjson.Parse(gotBodies[2])
	if b2.Get("prompt").String() != "def sub(a, b):\n    " || b2.Get("suffix").String() != "\n# tail" {
		t.Errorf("inline FIM extraction sent %s", gotBodies[2])
	}

	// 4. Native endpoint URL routing for Mistral and DeepSeek.
	uMistral, _ := buildNativeFIMPayload("https://codestral.mistral.ai/v1", "codestral-latest", fimRequest{MaxTokens: 32}, "pre", "pre", "suf", false, nil)
	if uMistral != "https://codestral.mistral.ai/v1/fim/completions" {
		t.Errorf("Mistral FIM URL = %q", uMistral)
	}
	uDeepSeek, _ := buildNativeFIMPayload("https://api.deepseek.com/v1", "deepseek-chat", fimRequest{MaxTokens: 32}, "pre", "pre", "suf", false, nil)
	if uDeepSeek != "https://api.deepseek.com/beta/completions" {
		t.Errorf("DeepSeek FIM URL = %q", uDeepSeek)
	}
}

func TestFIMChatFallbackAndNoFIMCache(t *testing.T) {
	fresh(t)
	var fimHits atomic.Int32
	var chatHits atomic.Int32
	var lastChatBody string

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if r.URL.Path == "/v1/completions" {
			fimHits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusNotFound)
			io.WriteString(w, `{"error":{"message":"unknown endpoint"}}`)
			return
		}
		if r.URL.Path == "/v1/chat/completions" {
			chatHits.Add(1)
			lastChatBody = string(b)
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, "{\"id\":\"chat-1\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"<think>thinking...</think>\\n```python\\nreturn a * b\\n```\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":8}}")
			return
		}
		http.NotFound(w, r)
	}))
	defer up.Close()

	if err := provider.Save(provider.Provider{
		ID: "chatonly", Name: "ChatOnly", Key: "k", Chat: up.URL + "/v1", Models: []string{"m1"},
	}); err != nil {
		t.Fatal(err)
	}
	h := lanGuard(New().Handler())

	// First call tries native /v1/completions (404), falls back to /v1/chat/completions,
	// strips <think> and code fences, and remembers noFIM for chatonly.
	w1 := fimCall(t, h, "/v1/fim/completions", `{"model":"chatonly/m1","prompt":"def mul(a, b):\n    ","suffix":"\n"}`)
	if w1.Code != 200 {
		t.Fatalf("first fallback call failed: %d %s", w1.Code, w1.Body.String())
	}
	if got := gjson.Get(w1.Body.String(), "choices.0.message.content").String(); got != "return a * b" {
		t.Fatalf("cleaned completion = %q, want %q (body: %s)", got, "return a * b", w1.Body.String())
	}
	if !strings.Contains(gjson.Get(lastChatBody, "messages.1.content").String(), "<CURSOR>") {
		t.Fatalf("chat fallback did not include <CURSOR> prompt: %s", lastChatBody)
	}

	// Second call skips /v1/completions because noFIM cached chatonly.
	w2 := fimCall(t, h, "/v1/completions", `{"model":"chatonly/m1","prompt":"def mul2(a, b):\n    ","suffix":"\n"}`)
	if w2.Code != 200 {
		t.Fatalf("second fallback call failed: %d %s", w2.Code, w2.Body.String())
	}
	if got := gjson.Get(w2.Body.String(), "choices.0.text").String(); got != "return a * b" {
		t.Fatalf("second cleaned completion = %q, want %q", got, "return a * b")
	}
	if fimHits.Load() != 1 || chatHits.Load() != 2 {
		t.Fatalf("expected fimHits=1 chatHits=2, got fimHits=%d chatHits=%d", fimHits.Load(), chatHits.Load())
	}
}

func TestFIMStreaming(t *testing.T) {
	fresh(t)
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"cmpl-s","object":"text_completion","choices":[{"text":"pass","index":0,"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1}}`)
	}))
	defer up.Close()

	if err := provider.Save(provider.Provider{
		ID: "sprov", Name: "Stream", Key: "k", Chat: up.URL + "/v1", Models: []string{"coder"},
	}); err != nil {
		t.Fatal(err)
	}
	h := lanGuard(New().Handler())

	for _, tc := range []struct {
		path   string
		object string
		field  string
	}{
		{"/v1/completions", "text_completion", "choices.0.text"},
		{"/v1/fim/completions", "chat.completion.chunk", "choices.0.delta.content"},
	} {
		w := fimCall(t, h, tc.path, `{"model":"sprov/coder","prompt":"def f():\n    ","stream":true}`)
		if w.Code != 200 || !strings.HasPrefix(w.Header().Get("Content-Type"), "text/event-stream") {
			t.Fatalf("%s stream header/status: %d %q %s", tc.path, w.Code, w.Header().Get("Content-Type"), w.Body.String())
		}
		body := w.Body.String()
		if !strings.Contains(body, "data: [DONE]") {
			t.Fatalf("%s missing [DONE]: %s", tc.path, body)
		}
		firstLine, _, _ := strings.Cut(body, "\n")
		payload := strings.TrimPrefix(firstLine, "data: ")
		var obj map[string]any
		if err := json.Unmarshal([]byte(payload), &obj); err != nil {
			t.Fatalf("%s invalid SSE JSON %q: %v", tc.path, payload, err)
		}
		if gjson.Get(payload, "object").String() != tc.object || gjson.Get(payload, tc.field).String() != "pass" {
			t.Fatalf("%s chunk mismatch: %s", tc.path, payload)
		}
	}
}
