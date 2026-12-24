package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/settings"
)

// groundedWithURL is a Google Search grounding reply whose text names a
// URL: the shape of the answer a remote magpie's Gemini searcher gave DSH,
// where a text-only Chat reply would be taken as a search that found no
// page (web_search_tool_result.content []).
const groundedWithURL = `data: {"candidates":[{"content":{"parts":[{"text":"Spain won Euro 2024; see https://www.uefa.com/euro2024/ for details."}],"role":"model"},"finishReason":"STOP","index":0,"groundingMetadata":{"webSearchQueries":["who won euro 2024"],"groundingChunks":[{"web":{"uri":"https://vertexaisearch.cloud.google.com/grounding-api-redirect/aljazeera","title":"aljazeera.com"}},{"web":{"uri":"https://vertexaisearch.cloud.google.com/grounding-api-redirect/uefa","title":"uefa.com"}}]}}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":30,"totalTokenCount":42},"modelVersion":"gemini-2.5-flash"}`

const groundedNoHits = `data: {"candidates":[{"content":{"parts":[{"text":"I found nothing about that."}],"role":"model"},"finishReason":"STOP","index":0,"groundingMetadata":{"webSearchQueries":["who won euro 2024"],"groundingChunks":[]}}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":6,"totalTokenCount":18},"modelVersion":"gemini-2.5-flash"}`

// aiStudioRemote is a magpie serving a Google AI Studio Gemini key whose
// googleSearch grounding is grounded, as the remote magpie in DSH's setup
// serves Gemini 4 Neon/Carbon.
func aiStudioRemote(t *testing.T, grounded string) *Server {
	t.Helper()
	fresh(t)
	if err := provider.Save(provider.Provider{ID: "google", Name: "Google Gemini", Preset: "google",
		Chat: provider.AIStudioChat, Key: "AIza-k", Models: []string{"gemini-2.5-flash"}}); err != nil {
		t.Fatal(err)
	}
	s := New()
	s.client = &http.Client{Transport: countTransport(func(r *http.Request) (*http.Response, error) {
		if strings.HasPrefix(r.URL.Path, "/v1beta/models/") && strings.HasSuffix(r.URL.Path, ":streamGenerateContent") {
			return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}},
				Body: io.NopCloser(strings.NewReader(grounded)), Request: r}, nil
		}
		t.Errorf("asked %s %s", r.Method, r.URL)
		return &http.Response{StatusCode: 404, Header: http.Header{}, Body: io.NopCloser(bytes.NewReader(nil)), Request: r}, nil
	})}
	return s
}

// addRemoteGoogle serves remoteServer through a Remote magpie provider and
// names its Gemini model as this magpie's searcher. The remote's model
// searches natively on Chat (web_search native), so this magpie asks it
// over Chat with web_search_options, as DSH's deployment does.
func addRemoteGoogle(t *testing.T, remoteServer *Server) string {
	t.Helper()
	gw := httptest.NewServer(remoteServer.Handler())
	t.Cleanup(gw.Close)
	if err := provider.Save(provider.Provider{ID: "remote", Name: "Remote", Preset: provider.RemoteMagpiePreset, Key: "k", Chat: gw.URL}); err != nil {
		t.Fatal(err)
	}
	rp, err := provider.Find("remote")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := rp.Fetch(context.Background()); err != nil {
		t.Fatal(err)
	}
	if got := remoteSearch(*rp, "google/gemini-2.5-flash"); got != searchNative {
		t.Fatalf("remote's web_search for gemini-2.5-flash = %q, want %q", got, searchNative)
	}
	if pref := rp.RemotePrefers("google/gemini-2.5-flash"); pref != provider.Chat {
		t.Fatalf("remote prefers %q for gemini-2.5-flash, want chat", pref)
	}
	st := settings.Load()
	st.Searcher = "remote/google/gemini-2.5-flash"
	if err := settings.Save(st); err != nil {
		t.Fatal(err)
	}
	return "remote"
}

// dshMainChat is a Chat-only model that cannot search and calls magpie's
// web_search tool on its first turn, then answers.
func dshMainChat(t *testing.T) string {
	t.Helper()
	var mu sync.Mutex
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/models") {
			io.WriteString(w, `{"data":[{"id":"deep-chat"}]}`)
			return
		}
		mu.Lock()
		calls++
		n := calls
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if n == 1 {
			io.WriteString(w, sse(
				`data: {"id":"c1","object":"chat.completion.chunk","model":"deep-chat","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"web_search","arguments":"{\"query\":\"who won euro 2024\"}"}}]},"finish_reason":null}]}`,
				`data: {"id":"c1","object":"chat.completion.chunk","model":"deep-chat","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":8}}`,
				`data: [DONE]`))
			return
		}
		io.WriteString(w, sse(
			`data: {"id":"c2","object":"chat.completion.chunk","model":"deep-chat","choices":[{"index":0,"delta":{"role":"assistant","content":"Spain won Euro 2024."},"finish_reason":null}]}`,
			`data: {"id":"c2","object":"chat.completion.chunk","model":"deep-chat","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":4}}`,
			`data: [DONE]`))
	}))
	t.Cleanup(srv.Close)
	p := provider.Provider{ID: "main", Name: "Main", Key: "k", Chat: srv.URL + "/v1", Models: []string{"deep-chat"}}
	if err := provider.Save(p); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Fetch(context.Background()); err != nil {
		t.Fatal(err)
	}
	return "main/deep-chat"
}

type dshMessage struct {
	Content []struct {
		Type      string         `json:"type"`
		ID        string         `json:"id"`
		ToolUseID string         `json:"tool_use_id"`
		Name      string         `json:"name"`
		Input     map[string]any `json:"input"`
		Content   []map[string]any
		Text      string `json:"text"`
	} `json:"content"`
}

func postDSHMessage(t *testing.T, model string) dshMessage {
	t.Helper()
	body := `{"model":"` + model + `","max_tokens":1024,"stream":false,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Perform a web search for the query: who won euro 2024"}],"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":5}]}`
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("messages: %d %s", rec.Code, rec.Body.String())
	}
	var out dshMessage
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatalf("reply: %v\n%s", err, rec.Body.String())
	}
	return out
}

// DSH's dsh-web-search-deepseek sends web_search_20250305 to a model that
// delegates the search to a remote magpie's Gemini. The remote's Chat
// reply could not carry the pages Google Search found, so the client got
// web_search_tool_result.content [] and answered "No results found". The
// pages found travel as a magpie_search card between magpies, so the
// Anthropic reply carries the standard web_search_result entries.
func TestDSHWebSearchKeepsRemoteSearchResults(t *testing.T) {
	addRemoteGoogle(t, aiStudioRemote(t, groundedWithURL))
	model := dshMainChat(t)

	out := postDSHMessage(t, model)
	var useID, query string
	var result map[string]any
	for _, b := range out.Content {
		switch b.Type {
		case "server_tool_use":
			useID = b.ID
			query, _ = b.Input["query"].(string)
		case "web_search_tool_result":
			result = map[string]any{"tool_use_id": b.ToolUseID, "content": b.Content}
		}
	}
	if useID == "" || query != "who won euro 2024" || result == nil {
		t.Fatalf("server_tool_use / web_search_tool_result missing: %+v", out.Content)
	}
	if result["tool_use_id"] != useID {
		t.Fatalf("web_search_tool_result tool_use_id = %v, want %s", result["tool_use_id"], useID)
	}
	hits, _ := result["content"].([]map[string]any)
	if len(hits) != 2 {
		t.Fatalf("web_search_tool_result.content = %#v, want the two pages found", result["content"])
	}
	for i, want := range []struct{ title, url string }{
		{"aljazeera.com", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/aljazeera"},
		{"uefa.com", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/uefa"},
	} {
		h := hits[i]
		if h["type"] != "web_search_result" || h["title"] != want.title || h["url"] != want.url {
			t.Errorf("hit %d = %v, want %s %s", i, h, want.title, want.url)
		}
		if h["encrypted_content"] != "" || h["page_age"] != nil {
			t.Errorf("hit %d fields = %v", i, h)
		}
	}
}

// A search that ran and found no page is told as an empty
// web_search_tool_result (content []), not left out: DSH requires the
// block to know its web_search call ran.
func TestDSHWebSearchEmptyResult(t *testing.T) {
	// a remote whose Chat reply carries a search card with no hits, as a
	// remote magpie's Gemini reply does when googleSearch found no page
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			io.WriteString(w, `{"data":[{"id":"google/models/gemini-3.8-flash","web_search":"native","native_endpoints":["/v1/chat/completions"],"magpie_prefers":"/v1/chat/completions"}]}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, sse(
			`data: {"id":"c1","object":"chat.completion.chunk","model":"google/models/gemini-3.8-flash","choices":[],"magpie_search":{"query":"who won euro 2024","hits":[]}}`,
			`data: {"id":"c1","object":"chat.completion.chunk","model":"google/models/gemini-3.8-flash","choices":[{"index":0,"delta":{"role":"assistant","content":"I found nothing about that."},"finish_reason":null}]}`,
			`data: {"id":"c1","object":"chat.completion.chunk","model":"google/models/gemini-3.8-flash","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":6}}`,
			`data: [DONE]`))
	}))
	t.Cleanup(remote.Close)
	fresh(t)
	if err := provider.Save(provider.Provider{ID: "remote", Name: "Remote", Preset: provider.RemoteMagpiePreset, Key: "k", Chat: remote.URL}); err != nil {
		t.Fatal(err)
	}
	rp, _ := provider.Find("remote")
	if _, err := rp.Fetch(context.Background()); err != nil {
		t.Fatal(err)
	}
	st := settings.Load()
	st.Searcher = "remote/google/models/gemini-3.8-flash"
	if err := settings.Save(st); err != nil {
		t.Fatal(err)
	}
	model := dshMainChat(t)

	out := postDSHMessage(t, model)
	found := false
	for _, b := range out.Content {
		if b.Type != "web_search_tool_result" {
			continue
		}
		found = true
		if len(b.Content) != 0 {
			t.Fatalf("empty search content = %v, want []", b.Content)
		}
	}
	if !found {
		t.Fatalf("no web_search_tool_result for a search that found nothing: %+v", out.Content)
	}
}

// The Chat encoder's search card is for another magpie alone: a Chat
// client that is not a magpie still gets the reply without it.
func TestChatEncoderSearchCardsOnlyForMagpie(t *testing.T) {
	for _, cards := range []bool{false, true} {
		rec := httptest.NewRecorder()
		enc := &chatEncoder{w: &sseWriter{w: rec, f: rec}, model: "fake-1", searchCards: cards}
		enc.event(Event{Kind: KStart, MsgID: "c1", Model: "fake-1"})
		enc.event(Event{Kind: KSearch, Text: "q", Hits: []Hit{{Title: "Go", URL: "https://go.dev/", PageAge: "December 2026"}}})
		enc.event(Event{Kind: KText, Text: "Hi"})
		enc.event(Event{Kind: KStop, Stop: "end_turn"})
		enc.finish()
		body := rec.Body.String()
		if got := strings.Contains(body, `"magpie_search"`); got != cards {
			t.Fatalf("searchCards=%v: magpie_search present=%v\n%s", cards, got, body)
		}
		if cards && (!strings.Contains(body, `"url":"https://go.dev/"`) || !strings.Contains(body, `"page_age":"December 2026"`)) {
			t.Fatalf("search card lost its page: %s", body)
		}
	}
}

// Codex's hosted /v1/responses web_search still reaches a Responses client
// as a completed web_search_call with its sources, through the same remote
// Gemini search as DSH's Anthropic request.
func TestCodexResponsesWebSearchUnchanged(t *testing.T) {
	addRemoteGoogle(t, aiStudioRemote(t, groundedWithURL))
	model := dshMainChat(t)

	body := `{"model":"` + model + `","input":"Who won Euro 2024?","stream":false,"tools":[{"type":"function","name":"read","parameters":{"type":"object"}},{"type":"web_search"}],"include":["web_search_call.action.sources"]}`
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("responses: %d %s", rec.Code, rec.Body.String())
	}
	var res struct {
		Output []map[string]any `json:"output"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &res); err != nil {
		t.Fatalf("reply: %v\n%s", err, rec.Body.String())
	}
	var search map[string]any
	for _, item := range res.Output {
		if item["type"] == "web_search_call" {
			search = item
		}
	}
	if search == nil || search["status"] != "completed" {
		t.Fatalf("web_search_call missing: %v", res.Output)
	}
	action, _ := search["action"].(map[string]any)
	sources, _ := action["sources"].([]any)
	if action["query"] != "who won euro 2024" || len(sources) != 2 {
		t.Fatalf("web_search_call = %v, want query and two sources", search)
	}
	urls := []string{}
	for _, s := range sources {
		urls = append(urls, s.(map[string]any)["url"].(string))
	}
	if !strings.Contains(strings.Join(urls, " "), "grounding-api-redirect/aljazeera") || !strings.Contains(strings.Join(urls, " "), "grounding-api-redirect/uefa") {
		t.Fatalf("sources = %v", urls)
	}
}

// Codex's own hosted web_search on a Responses provider that searches by
// itself is still relayed as sent, with no translation through Chat.
func TestCodexNativeHostedWebSearchUnchanged(t *testing.T) {
	fresh(t)
	var mu sync.Mutex
	var got string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		got = string(b)
		mu.Unlock()
		if strings.HasSuffix(r.URL.Path, "/models") {
			io.WriteString(w, `{"data":[{"id":"gpt-native"}]}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"resp_1","object":"response","status":"completed","model":"gpt-native","output":[`+
			`{"id":"ws_1","type":"web_search_call","status":"completed","action":{"type":"search","query":"who won euro 2024","sources":[{"type":"url","url":"https://www.uefa.com/euro2024/"}]}},`+
			`{"id":"msg_1","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Spain won.","annotations":[]}]}],`+
			`"usage":{"input_tokens":10,"output_tokens":5}}`)
	}))
	t.Cleanup(up.Close)
	p := provider.Provider{ID: "native", Name: "Native", Key: "k", Responses: up.URL, Searches: true, Models: []string{"gpt-native"}}
	if err := provider.Save(p); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Fetch(context.Background()); err != nil {
		t.Fatal(err)
	}
	body := `{"model":"native/gpt-native","input":"Who won Euro 2024?","stream":false,"tools":[{"type":"web_search"}],"include":["web_search_call.action.sources"]}`
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body)))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"web_search_call"`) || !strings.Contains(rec.Body.String(), "https://www.uefa.com/euro2024/") {
		t.Fatalf("native responses: %d %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	defer mu.Unlock()
	if !strings.Contains(got, `"web_search"`) || strings.Contains(got, "web_search_options") {
		t.Fatalf("upstream was sent %s", got)
	}
}
