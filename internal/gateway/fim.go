package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/usage"
)

const (
	defaultFIMMaxTokens   = 256
	defaultFIMPrefixBytes = 4000
	defaultFIMSuffixBytes = 2000
	fimChatSystemPrompt   = "You are a code completion engine. Return ONLY the exact raw text to insert at <CURSOR>. Never wrap output in markdown code fences, never explain, and never repeat text already before or after <CURSOR>. If nothing should be inserted, return empty text."
	fimCompletionsOp      = "completions"
)

type fimRequest struct {
	Model       string          `json:"model"`
	Prompt      json.RawMessage `json:"prompt"`
	Suffix      string          `json:"suffix"`
	MaxTokens   int             `json:"max_tokens"`
	Temperature *float64        `json:"temperature"`
	TopP        *float64        `json:"top_p"`
	Stop        json.RawMessage `json:"stop"`
	Stream      bool            `json:"stream"`
}

// completions serves POST /v1/completions (OpenAI completions + FIM) and
// POST /v1/fim/completions (Mistral / Codestral FIM, used by Zed).
//
// When the resolved target is a direct HTTP Chat provider with a native FIM
// or completions endpoint (Mistral /v1/fim/completions, DeepSeek
// /beta/completions, or OpenAI-compatible /completions) and has not
// previously rejected the endpoint, magpie sends the FIM request natively.
// Otherwise — including chat-only / plugin-backed providers and providers
// that return 404/405/501 on completions — it transparently fulfills the FIM
// request through the gateway's Chat Completions pipeline.
func (s *Server) completions(codestral bool) http.HandlerFunc {
	chat := s.handle(provider.Chat)
	return func(w http.ResponseWriter, r *http.Request) {
		body, admitted := s.requestBody(w, r, provider.Chat)
		if !admitted {
			return
		}
		start := time.Now()
		var req fimRequest
		if json.Unmarshal(body, &req) != nil {
			writeError(w, provider.Chat, 400, "the body isn't a JSON object")
			return
		}
		req.Model = strings.TrimSpace(req.Model)
		if req.Model == "" {
			writeError(w, provider.Chat, 400, "name the model: \"model\" is a magpie model id, as /v1/models lists them")
			return
		}
		rawPrompt, err := parseFIMPrompt(req.Prompt)
		if err != nil {
			writeError(w, provider.Chat, 400, err.Error())
			return
		}
		if rawPrompt == "" && req.Suffix == "" {
			writeError(w, provider.Chat, 400, "\"prompt\" is required")
			return
		}
		if req.MaxTokens <= 0 {
			req.MaxTokens = defaultFIMMaxTokens
		}
		stops, err := parseFIMStop(req.Stop)
		if err != nil {
			writeError(w, provider.Chat, 400, err.Error())
			return
		}
		prefix, suffix, hadFIM := extractFIMTokens(rawPrompt, req.Suffix)

		if p, model, ok := s.directFIMTarget(r, req.Model); ok {
			if s.tryNativeFIM(w, r, start, req.Model, p, model, req, rawPrompt, prefix, suffix, hadFIM, stops, codestral) {
				return
			}
		}
		s.serveChatFIM(w, r, chat, req, prefix, suffix, stops, codestral)
	}
}

func parseFIMPrompt(raw json.RawMessage) (string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return "", nil
	}
	var s string
	if json.Unmarshal(trimmed, &s) == nil {
		return s, nil
	}
	var arr []string
	if json.Unmarshal(trimmed, &arr) == nil {
		if len(arr) > 1 {
			return "", errors.New("batch prompt arrays are not supported")
		}
		if len(arr) == 1 {
			return arr[0], nil
		}
		return "", nil
	}
	return "", errors.New("\"prompt\" must be a string")
}

func parseFIMStop(raw json.RawMessage) ([]string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil
	}
	var s string
	if json.Unmarshal(trimmed, &s) == nil {
		if s == "" {
			return nil, nil
		}
		return []string{s}, nil
	}
	var arr []string
	if json.Unmarshal(trimmed, &arr) == nil {
		return arr, nil
	}
	return nil, errors.New("\"stop\" must be a string or array of strings")
}

func extractFIMTokens(prompt, suffix string) (string, string, bool) {
	if suffix != "" {
		return prompt, suffix, false
	}
	markers := []struct{ pre, suf, mid string }{
		{"<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"},
		{"<fim_prefix>", "<fim_suffix>", "<fim_middle>"},
		{"<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"},
		{"<PRE>", "<SUF>", "<MID>"},
	}
	for _, m := range markers {
		iPre := strings.Index(prompt, m.pre)
		if iPre < 0 {
			continue
		}
		afterPre := prompt[iPre+len(m.pre):]
		iSuf := strings.Index(afterPre, m.suf)
		if iSuf < 0 {
			continue
		}
		prefix := afterPre[:iSuf]
		afterSuf := afterPre[iSuf+len(m.suf):]
		if iMid := strings.Index(afterSuf, m.mid); iMid >= 0 {
			return prefix, afterSuf[:iMid], true
		}
		return prefix, afterSuf, true
	}
	return prompt, "", false
}

func (s *Server) directFIMTarget(r *http.Request, asked string) (provider.Provider, string, bool) {
	if _, off := idOff(asked); off {
		return provider.Provider{}, "", false
	}
	if _, isGroup := provider.GroupFor(asked); isGroup {
		return provider.Provider{}, "", false
	}
	p, model, ok := provider.Resolve(asked)
	if !ok || !p.On() || p.IsPlugin() || p.Account != nil || p.IsRemoteMagpie() || p.DecideOnly() {
		return provider.Provider{}, "", false
	}
	if strings.TrimRight(p.Base(provider.Chat), "/") == "" {
		return provider.Provider{}, "", false
	}
	if _, off := modelOff(p, model, asked); off {
		return provider.Provider{}, "", false
	}
	if keyWho, held := keyHolds(r); held && !modelAllowed(keyWho, p, model) {
		return provider.Provider{}, "", false
	}
	if _, unsupported := s.noFIM.Load(p.ID); unsupported {
		return provider.Provider{}, "", false
	}
	return p, model, true
}

func (s *Server) tryNativeFIM(
	w http.ResponseWriter,
	r *http.Request,
	start time.Time,
	asked string,
	p provider.Provider,
	model string,
	req fimRequest,
	rawPrompt, prefix, suffix string,
	hadFIM bool,
	stops []string,
	codestral bool,
) bool {
	tries, code, _ := s.onKeys(r, p, model, asked)
	if code != 0 {
		return false
	}
	if keyWho, held := accountHolds(r); held {
		tries = slices.DeleteFunc(tries, func(c candidate) bool { return !accountAllowed(keyWho, c) })
		if len(tries) == 0 {
			return false
		}
	}
	tries = probeOne(tries)
	if len(tries) == 0 {
		return false
	}

	base := strings.TrimRight(p.Base(provider.Chat), "/")
	endpointURL, payload := buildNativeFIMPayload(base, model, req, rawPrompt, prefix, suffix, hadFIM, stops)
	rawBody, err := json.Marshal(payload)
	if err != nil {
		return false
	}

	call := Call{Time: start, From: provider.Chat, To: provider.Chat, Agent: callerOf(r).agent, Via: callerOf(r).via, Model: asked, headers: headerLogOf(r.Context())}
	side := s.beginSide(r, start, asked, tries[0].p.ID, nil)
	went := model

	rw := w
	done := func() {}
	out := rawBody
	if slices.ContainsFunc(tries, func(c candidate) bool { return !c.unmasked() }) {
		var hits maskHits
		var maskErr error
		rw, out, done, hits, maskErr = redactedHits(r.Context(), w, rawBody)
		if maskErr != nil {
			call.Status, call.Error = maskStatus(maskErr), maskErr.Error()
			side.end(tries[0].p, tries[0].model, call.Status, maskErr, Usage{})
			writeError(w, provider.Chat, call.Status, maskErr.Error())
			s.record(call)
			return true
		}
		masked, noted := noteMaskedUntil(r, fimCompletionsOp, hits, string(out), side.id(), tries[0].p.ID, asked)
		noteRulesAlone(r, hits)
		side.masked(masked)
		defer func() { noted(call.Provider, went) }()
	}

	var skipped []string
	for i, c := range tries {
		last := i == len(tries)-1
		call.Provider = c.p.ID
		went = c.model
		tried := side.try(c)

		ctx, cancel := context.WithTimeout(r.Context(), retrieveTimeout)
		ctx = provider.WithModel(ctx, c.p.ID, c.model)
		ctx = provider.WithSentName(ctx, c.p.ID, c.model)
		var heard heardHeaders
		ctx = withReplySink(ctx, c.p.ID, heard.put)

		b, _, code, err := s.retrieveAs(ctx, c.p, provider.Chat, endpointURL, "application/json", out)
		cancel()
		tried(code, err)
		call.Millis = time.Since(start).Milliseconds()

		if err != nil {
			if fimUnsupported(code, b) {
				s.noFIM.Store(p.ID, true)
				side.end(c.p, c.model, code, err, Usage{})
				return false
			}
			if !last && r.Context().Err() == nil {
				skipped = append(skipped, c.label()+": "+err.Error())
				continue
			}
			usage.Saw(agentOf(r))
			call.Status, call.Error = code, err.Error()
			call.Fallback = strings.Join(skipped, "; ")
			providerKeyID, providerKeyName := keyMeta(c.p)
			side.end(c.p, c.model, code, err, Usage{})
			appendUsage(r, usage.Record{
				RouteID: side.id(), Operation: fimCompletionsOp, Time: start,
				Agent: call.Agent, Via: call.Via, Provider: c.p.ID, Host: c.p.Where(),
				Model: c.model, Requested: asked, ProviderKeyID: providerKeyID,
				ProviderKeyName: providerKeyName, ProviderAccount: accountOf(c.p),
				Millis: call.Millis, Status: code, Session: sessionOf(r.Header),
			})
			s.record(call)
			msg := err.Error()
			if len(skipped) > 0 {
				msg += " (tried first: " + call.Fallback + ")"
			}
			heard.into(w.Header())
			writeError(w, provider.Chat, code, msg)
			return true
		}

		usage.Saw(agentOf(r))
		inTok, outTok := retrievedTokens(b), answeredTokens(b)
		call.Status = code
		call.Usage.Input, call.Usage.Output = inTok, outTok
		call.Fallback = strings.Join(skipped, "; ")
		providerKeyID, providerKeyName := keyMeta(c.p)
		side.end(c.p, c.model, code, nil, Usage{Input: inTok, Output: outTok})
		appendUsage(r, usage.Record{
			RouteID: side.id(), Operation: fimCompletionsOp, Time: start,
			Agent: call.Agent, Via: call.Via, Provider: c.p.ID, Host: c.p.Where(),
			Model: c.model, Requested: asked, ProviderKeyID: providerKeyID,
			ProviderKeyName: providerKeyName, ProviderAccount: accountOf(c.p),
			Input: inTok, Output: outTok, Millis: call.Millis, Status: code, Session: sessionOf(r.Header),
		})
		s.record(call)

		heard.into(rw.Header())
		rw.Header().Set("X-Magpie-Provider", c.p.ID)
		rw.Header().Set("X-Magpie-Model", c.model)
		text, finishReason := extractNativeFIMReply(b)
		text = applyFIMStops(text, stops)
		writeFIMAnswer(rw, asked, text, finishReason, inTok, outTok, req.Stream, codestral)
		done()
		return true
	}
	return false
}

func keyMeta(p provider.Provider) (string, string) {
	if p.Account == nil && p.Key != "" {
		return provider.KeyID(p.Key), p.KeyName
	}
	return "", ""
}

func buildNativeFIMPayload(base, model string, req fimRequest, rawPrompt, prefix, suffix string, hadFIM bool, stops []string) (string, map[string]any) {
	host := strings.ToLower(provider.HostOf(base))
	origin := strings.TrimSuffix(base, "/v1")

	body := map[string]any{
		"model":      model,
		"max_tokens": req.MaxTokens,
		"stream":     false,
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		body["top_p"] = *req.TopP
	}
	if len(stops) > 0 {
		body["stop"] = stops
	}

	switch {
	case strings.Contains(host, "mistral.ai"):
		body["prompt"] = prefix
		if suffix != "" {
			body["suffix"] = suffix
		}
		return origin + "/v1/fim/completions", body
	case host == "api.deepseek.com":
		body["prompt"] = prefix
		if suffix != "" {
			body["suffix"] = suffix
		}
		return origin + "/beta/completions", body
	default:
		if suffix != "" || !hadFIM {
			body["prompt"] = prefix
			if suffix != "" {
				body["suffix"] = suffix
			}
		} else {
			body["prompt"] = rawPrompt
		}
		return base + "/completions", body
	}
}

func fimUnsupported(code int, body []byte) bool {
	if code == http.StatusNotFound || code == http.StatusMethodNotAllowed || code == http.StatusNotImplemented {
		return true
	}
	if code == http.StatusBadRequest {
		low := strings.ToLower(string(body))
		return strings.Contains(low, "unknown endpoint") ||
			strings.Contains(low, "unsupported") ||
			strings.Contains(low, "not supported") ||
			strings.Contains(low, "not found") ||
			strings.Contains(low, "suffix")
	}
	return false
}

func extractNativeFIMReply(b []byte) (string, string) {
	ch := gjson.GetBytes(b, "choices.0")
	finish := ch.Get("finish_reason").String()
	if finish == "" {
		finish = "stop"
	}
	if t := ch.Get("text"); t.Exists() {
		return t.String(), finish
	}
	return ch.Get("message.content").String(), finish
}

func (s *Server) serveChatFIM(
	w http.ResponseWriter,
	r *http.Request,
	chat http.HandlerFunc,
	req fimRequest,
	prefix, suffix string,
	stops []string,
	codestral bool,
) {
	cbody, err := buildChatFIMBody(req, prefix, suffix, stops)
	if err != nil {
		writeError(w, provider.Chat, 400, err.Error())
		return
	}
	in := r.Clone(r.Context())
	in.Body, in.ContentLength = io.NopCloser(bytes.NewReader(cbody)), int64(len(cbody))
	in.Header.Set("Content-Type", "application/json")
	in.Header.Del("Content-Encoding")
	in.Header.Del("Content-Length")
	in.Header.Del("Accept-Encoding")

	fw := &fimChatWriter{
		w:         w,
		header:    http.Header{},
		model:     req.Model,
		stream:    req.Stream,
		codestral: codestral,
		stops:     stops,
	}
	chat(fw, in)
	fw.finish()
}

func buildChatFIMBody(req fimRequest, prefix, suffix string, stops []string) ([]byte, error) {
	pre := tailUTF8(prefix, defaultFIMPrefixBytes)
	suf := headUTF8(suffix, defaultFIMSuffixBytes)
	temp := 0.0
	if req.Temperature != nil {
		temp = *req.Temperature
	}
	out := map[string]any{
		"model": req.Model,
		"messages": []map[string]any{
			{"role": "system", "content": fimChatSystemPrompt},
			{"role": "user", "content": pre + "<CURSOR>" + suf},
		},
		"max_tokens":  req.MaxTokens,
		"temperature": temp,
		"stream":      false,
	}
	if req.TopP != nil {
		out["top_p"] = *req.TopP
	}
	if len(stops) > 0 {
		out["stop"] = stops
	}
	return json.Marshal(out)
}

func tailUTF8(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	start := len(s) - maxBytes
	for start < len(s) && !utf8.RuneStart(s[start]) {
		start++
	}
	return s[start:]
}

func headUTF8(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	end := maxBytes
	for end > 0 && !utf8.RuneStart(s[end]) {
		end--
	}
	return s[:end]
}

type fimChatWriter struct {
	w         http.ResponseWriter
	header    http.Header
	model     string
	stream    bool
	codestral bool
	stops     []string

	status int
	buf    []byte
}

func (f *fimChatWriter) Header() http.Header         { return f.header }
func (f *fimChatWriter) Unwrap() http.ResponseWriter { return f.w }

func (f *fimChatWriter) WriteHeader(code int) {
	if f.status != 0 {
		return
	}
	f.status = code
	for k, vs := range f.header {
		if k == "Retry-After" || strings.HasPrefix(k, "X-") {
			f.w.Header()[k] = vs
		}
	}
}

func (f *fimChatWriter) Write(p []byte) (int, error) {
	if f.status == 0 {
		f.WriteHeader(http.StatusOK)
	}
	f.buf = append(f.buf, p...)
	return len(p), nil
}

func (f *fimChatWriter) finish() {
	if f.status == 0 {
		f.status = http.StatusOK
	}
	if f.status >= 300 {
		ctype := f.header.Get("Content-Type")
		if ctype != "" {
			f.w.Header().Set("Content-Type", ctype)
		}
		f.w.WriteHeader(f.status)
		f.w.Write(f.buf)
		return
	}
	text, finishReason, inTok, outTok := extractChatFIMReply(f.buf)
	text = cleanFIMCompletion(text)
	text = applyFIMStops(text, f.stops)
	writeFIMAnswer(f.w, f.model, text, finishReason, inTok, outTok, f.stream, f.codestral)
}

func extractChatFIMReply(b []byte) (text, finish string, inTok, outTok int) {
	// If an upstream streamed SSE even though stream:false was requested,
	// assemble the deltas cleanly.
	if bytes.Contains(b, []byte("data:")) && !json.Valid(bytes.TrimSpace(b)) {
		var sb strings.Builder
		for _, rawLine := range strings.Split(string(b), "\n") {
			line := strings.TrimSpace(strings.TrimRight(rawLine, "\r"))
			data, ok := strings.CutPrefix(line, "data:")
			if !ok {
				continue
			}
			data = strings.TrimSpace(data)
			if data == "" || data == "[DONE]" {
				continue
			}
			res := gjson.Parse(data)
			if u := res.Get("usage"); u.IsObject() {
				inTok = int(u.Get("prompt_tokens").Int())
				outTok = int(u.Get("completion_tokens").Int())
			}
			if ch := res.Get("choices.0"); ch.Exists() {
				if d := ch.Get("delta.content"); d.Exists() {
					sb.WriteString(d.String())
				} else if m := ch.Get("message.content"); m.Exists() {
					sb.WriteString(m.String())
				}
				if fr := ch.Get("finish_reason").String(); fr != "" {
					finish = fr
				}
			}
		}
		if finish == "" {
			finish = "stop"
		}
		return sb.String(), finish, inTok, outTok
	}

	res := gjson.ParseBytes(b)
	ch := res.Get("choices.0")
	text = ch.Get("message.content").String()
	finish = ch.Get("finish_reason").String()
	if finish == "" {
		finish = "stop"
	}
	inTok = int(res.Get("usage.prompt_tokens").Int())
	outTok = int(res.Get("usage.completion_tokens").Int())
	return text, finish, inTok, outTok
}

func cleanFIMCompletion(s string) string {
	// Drop any <think>...</think> reasoning block that a model emitted inline.
	for {
		i := strings.Index(s, "<think>")
		if i < 0 {
			break
		}
		j := strings.Index(s[i+len("<think>"):], "</think>")
		if j < 0 {
			s = s[:i]
			break
		}
		s = s[:i] + s[i+len("<think>")+j+len("</think>"):]
	}
	trimmed := strings.TrimSpace(s)
	if strings.HasPrefix(trimmed, "```") && strings.HasSuffix(trimmed, "```") {
		if nl := strings.IndexByte(trimmed, '\n'); nl >= 0 {
			inner := trimmed[nl+1 : len(trimmed)-3]
			if !strings.Contains(inner, "```") {
				return strings.TrimSuffix(inner, "\n")
			}
		}
	}
	return s
}

func applyFIMStops(s string, stops []string) string {
	cut := len(s)
	for _, st := range stops {
		if st == "" {
			continue
		}
		if i := strings.Index(s, st); i >= 0 && i < cut {
			cut = i
		}
	}
	return s[:cut]
}

func writeFIMAnswer(w http.ResponseWriter, model, text, finishReason string, inTok, outTok int, stream, codestral bool) {
	if finishReason == "" {
		finishReason = "stop"
	}
	id := fmt.Sprintf("cmpl-%d", time.Now().UnixNano())
	created := time.Now().Unix()
	usageMap := map[string]any{
		"prompt_tokens":     inTok,
		"completion_tokens": outTok,
		"total_tokens":      inTok + outTok,
	}

	if stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		var chunk map[string]any
		if codestral {
			chunk = map[string]any{
				"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
				"choices": []map[string]any{{"index": 0, "delta": map[string]any{"role": "assistant", "content": text}, "finish_reason": finishReason}},
				"usage":   usageMap,
			}
		} else {
			chunk = map[string]any{
				"id": id, "object": "text_completion", "created": created, "model": model,
				"choices": []map[string]any{{"text": text, "index": 0, "logprobs": nil, "finish_reason": finishReason}},
				"usage":   usageMap,
			}
		}
		b, _ := json.Marshal(chunk)
		w.Write([]byte("data: "))
		w.Write(b)
		w.Write([]byte("\n\ndata: [DONE]\n\n"))
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		return
	}

	if codestral {
		writeJSON(w, http.StatusOK, map[string]any{
			"id": id, "object": "chat.completion", "created": created, "model": model,
			"choices": []map[string]any{{"index": 0, "message": map[string]any{"role": "assistant", "content": text}, "finish_reason": finishReason}},
			"usage":   usageMap,
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id": id, "object": "text_completion", "created": created, "model": model,
		"choices": []map[string]any{{"text": text, "index": 0, "logprobs": nil, "finish_reason": finishReason}},
		"usage":   usageMap,
	})
}
