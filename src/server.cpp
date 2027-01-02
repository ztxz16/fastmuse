#include "layout.h"
#include "admission.h"
#include "prefix_cache.h"
#include "cache_config.h"
#include <fastllm_runtime/hub/fastllm_hub_v1.h>
#include "chat.h"
#include "sampling.h"
#include <algorithm>
#include <array>
#include "http_socket.h"
#include <csignal>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace fastmuse::http {
namespace {
using Clock = std::chrono::steady_clock;
volatile sig_atomic_t stopping = 0;
void stop(int) {
    stopping = 1;
}
constexpr View jsonHeaders = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n";
constexpr View streamHeaders = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: "
                               "no-cache\r\nConnection: close\r\n\r\n";
constexpr View eot = "<|eot|>", eom = "<|eom|>", message = "<|message|>";
enum Phase { Reading, Prefill, Decode, Sending };
enum Channel { Recipient, Reasoning, Answer, Tool };
struct Client {
    net::Socket fd = net::invalid;
    int slot = -1;
    uint64_t responseId = 0;
    Phase phase = Reading;
    Channel channel = Recipient;
    Buffer in, out, text, reason, route, tool;
    size_t sent = 0, printed = 0, thought = 0;
    int prompt = 0, offset = 0, cached = 0, feature = 0, limit = 0, generated = 0, last = 0;
    bool visual = false, cacheVisual = false, stream = false, usage = false, active = false;
    Clock::time_point touched{};
    fhv1::Timing timing;
    Sampling sampler;
    void allocate(size_t inputBytes) {
        in.allocate(inputBytes);
        out.allocate(4 * MiB);
        text.allocate(MiB);
        reason.allocate(MiB);
        route.allocate(1024);
        tool.allocate(MiB);
    }
    void reset(net::Socket socket) {
        in.clear();
        out.clear();
        text.clear();
        reason.clear();
        route.clear();
        tool.clear();
        fd = socket;
        responseId = nextResponseId();
        phase = Reading;
        slot = -1;
        active = false;
        feature = 0;
        cached = 0;
        offset = 0;
        generated = 0;
        last = 0;
        printed = 0;
        thought = 0;
        sent = 0;
        visual = cacheVisual = stream = usage = false;
        touched = Clock::now();
        timing = {};
        sampler = {};
    }
    void error(int code, View msg = {}, View errCode = {}, View param = {}) {
        phase = Sending;
        out.clear();
        out.add(code == 503   ? "HTTP/1.1 503 Service Unavailable"
                : code == 404 ? "HTTP/1.1 404 Not Found"
                              : "HTTP/1.1 400 Bad Request");
        out.add("\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{\"error\":{\"message\":");
        if (msg.empty())
            msg = code == 503   ? View("Engine busy: no inference slot available right now; retry after current requests finish")
                  : code == 404 ? View("Not found: unknown endpoint or model")
                                : View("Bad request: malformed HTTP request or invalid request format");
        out.quoted(msg);
        out.add(",\"type\":");
        out.quoted(code == 503 ? View("server_error") : View("invalid_request_error"));
        out.add(",\"param\":");
        if (param.empty())
            out.add("null");
        else
            out.quoted(param);
        out.add(",\"code\":");
        if (errCode.empty())
            errCode = code == 503   ? View("engine_busy")
                      : code == 404 ? View("not_found")
                                    : View("bad_request");
        out.quoted(errCode);
        out.add("}}");
    }
    void usageJson() {
        out.add(",\"usage\":{\"prompt_tokens\":");
        out.num(prompt);
        out.add(",\"completion_tokens\":");
        out.num(generated);
        out.add(",\"total_tokens\":");
        out.num(prompt + generated);
        out.add(",\"prompt_tokens_details\":{\"cached_tokens\":");
        out.num(cached);
        out.add("}}");
    }
    void header(View model) {
        if (stream)
            out.add("data: ");
        out.add("{\"id\":\"chatcmpl-");
        out.num(responseId);
        out.add("\",\"created\":");
        out.num(time(nullptr));
        out.add(",\"model\":");
        out.quoted(model);
        out.add(stream ? ",\"object\":\"chat.completion.chunk\"" : ",\"object\":\"chat.completion\"");
        out.add(",\"choices\":[{\"index\":0,");
        out.add(stream ? "\"delta\":{" : "\"message\":{\"role\":\"assistant\",");
    }
    void event(View model, bool isThought) {
        auto &src = isThought ? reason : text;
        auto &pos = isThought ? thought : printed;
        if (!stream || pos == src.n)
            return;
        View delta = src.view().substr(pos);
        size_t len = delta.size();
        while (len && (uint8_t(delta[len - 1]) & 0xc0) == 0x80)
            --len;
        if (!len)
            return;
        uint8_t lead = delta[len - 1];
        int bytes = lead < 128 ? 1 : lead < 224 ? 2 : lead < 240 ? 3 : 4;
        if (len - 1 + bytes > delta.size())
            --len;
        else
            len = delta.size();
        if (!len)
            return;
        header(model);
        out.add(isThought ? "\"reasoning_content\":" : "\"content\":");
        out.quoted(delta.substr(0, len));
        pos += len;
        out.add("},\"finish_reason\":null}]}\n\n");
    }
    void receive(View piece, View model) {
        if (piece == eom || piece == "<|start|>") {
            channel = Recipient;
            route.clear();
            return;
        }
        if (piece == message) {
            if (route.view().ends_with("to=self"))
                channel = Reasoning;
            else if (route.view().find("to=") != View::npos && !route.view().ends_with("to=user") &&
                     !route.view().ends_with("to=commentary"))
                channel = Tool;
            else
                channel = Answer;
            route.clear();
            return;
        }
        if (channel == Recipient)
            route.add(piece);
        else if (channel == Tool)
            tool.add(piece);
        else if (channel == Reasoning) {
            reason.add(piece);
            event(model, true);
        } else {
            text.add(piece);
            event(model, false);
        }
    }
};
static std::vector<View> splitModelNames(View names) {
    std::vector<View> out;
    while (true) {
        auto comma = names.find(',');
        auto part = comma == View::npos ? names : names.substr(0, comma);
        if (!part.empty())
            out.push_back(part);
        if (comma == View::npos)
            break;
        names.remove_prefix(comma + 1);
    }
    if (out.empty())
        throw std::runtime_error("Empty --model-name");
    return out;
}
struct Server {
    Config c;
    Tokenizer &codec;
    const ChatDefaults defaults = codec.chatDefaults();
    Engine engine;
    Media media;
    std::vector<View> names;
    View model;
    net::Socket listener = net::invalid;
    fhv1::Meter meter;
    fhv1::Sample metrics;
    fhv1::Json snapshot;
    std::vector<Client> clients;
    std::vector<pollfd> events;
    std::vector<int> tokens, incoming;
    int retained[MaxBatch]{};
    // Replaying a shorter prefix never undoes earlier writes to a circular KV.
    // Track the furthest committed row separately from the current token key.
    int ringEnd[MaxBatch]{};
    std::vector<Row> rows;
    // First-token sampling is done on the host from the prefill logits so the
    // cold path (prefill kernels) and a full-prompt cache hit share one exact
    // distribution; cold prefill logits are retained per slot for warm hits.
    std::vector<float> prefillLogits;
    std::vector<float> slotLogits;
    std::vector<Result> sampleWork;
    bool slotLogitsReady[MaxBatch]{};
    int slotLogitsLen[MaxBatch]{};
    int slotExactPrefix[MaxBatch]{};
    uint64_t slotStamp[MaxBatch]{};
    bool slotVisual[MaxBatch]{};
    std::unique_ptr<mediaid::Trail[]> slotMedia;
    uint64_t slotClock = 0;
    std::unique_ptr<char[]> scratch{new char[18 * MiB]};
    Buffer prompt, args, calls;
    Client *slots[MaxBatch]{};
    // Allocate metadata before seal(). KV snapshots, token keys and first-token
    // logits share one bounded pool of pinned memory.
    std::unique_ptr<prefixcache::Entry[]> spillEntries;
    std::unique_ptr<int[]> spillActive, spillPosition, spillFreeList;
    std::unique_ptr<spillpool::Entry[]> spillSorted;
    void *spillPool = nullptr;
    size_t spillBudget = 0;
    prefixcache::PrefixCache cache;
    Server(Config cfg, Tokenizer &t, View name)
        : c(cfg), codec(t), engine(cfg), media(engine, c.media, c.imageTokens), names(splitModelNames(name)),
          model(names.front()), clients(httpClients(c.batch)),
          events(clients.size() + 1), tokens(size_t(c.batch) * c.context), incoming(c.context), rows(std::max(c.chunk, c.batch)) {
        const size_t inputBytes = httpInputBytes(c.context);
        fprintf(stderr, "chat defaults: temperature=%g top_p=%g top_k=%d reasoning_effort=%s\n",
                defaults.sampling.temperature, defaults.sampling.topP, defaults.sampling.topK,
                defaults.glimmer15 ? "xhigh" : "high");
        for (auto &client : clients)
            client.allocate(c.media ? 16 * MiB : inputBytes);
        prompt.allocate(inputBytes + MiB);
        args.allocate(2 * MiB);
        calls.allocate(2 * MiB);
        metrics.capacity = int64_t(c.context) * c.batch;
        metrics.active = metrics.retained = 0;
        metrics.prefillRows = metrics.batchReplays = 0;
        if (c.draft)
            metrics.accepted = metrics.proposed = 0;
        if (!c.prefix)
            return;
        prefillLogits.resize(Vocab);
        slotLogits.resize(size_t(c.batch) * Vocab);
        sampleWork.resize(Vocab);
        slotMedia.reset(new mediaid::Trail[c.batch]);
        if (c.cacheRamMiB > 0) {
            auto bytes = cachecfg::cacheRamBytes(c.cacheRamMiB);
            if (!bytes)
                throw std::runtime_error("cache-ram MiB exceeds the byte-budget arithmetic range");
            spillBudget = *bytes;
            size_t minSnapshot = engine.prefixSnapshotBytes(1);
            size_t minEntry = minSnapshot > SIZE_MAX - sizeof(int) ? 0 : minSnapshot + sizeof(int);
            size_t capacity = spillpool::capacity(spillBudget, minEntry);
            if (minSnapshot == 0 || capacity == 0) {
                fprintf(stderr, "host snapshots disabled: invalid cache-ram capacity\n");
                spillBudget = 0;
            } else if (capacity > size_t(std::numeric_limits<int>::max())) {
                // Structural descriptor limit, not a budget policy: PrefixCache
                // stores entry indices and positions as int. Refuse explicitly
                // rather than truncating or silently disabling a representable
                // byte budget.
                throw std::runtime_error("cache-ram budget exceeds prefix cache int descriptor index range");
            } else {
                // These allocations must happen before seal(): handle() and
                // spillStore() must never allocate after warmup. Allocate the
                // descriptor/scratch arrays before pinning so a failed
                // metadata allocation never leaves a pinned pool behind.
                spillEntries.reset(new prefixcache::Entry[capacity]);
                spillActive.reset(new int[capacity]);
                spillPosition.reset(new int[capacity]);
                spillFreeList.reset(new int[capacity]);
                spillSorted.reset(new spillpool::Entry[capacity]);
                spillPool = engine.pinHost(spillBudget);
                if (!spillPool) {
                    fprintf(stderr, "host snapshots disabled: pinned host allocation failed\n");
                    spillBudget = 0;
                    spillEntries.reset();
                    spillActive.reset();
                    spillPosition.reset();
                    spillFreeList.reset();
                    spillSorted.reset();
                } else {
                    cache.init(static_cast<char *>(spillPool), spillBudget, spillEntries.get(),
                               int(capacity), spillActive.get(), spillPosition.get(),
                               spillFreeList.get(), spillSorted.get());
                }
            }
        }
    }
    admission::SlotInfo slotInfo(int i) const {
        return {slots[i] != nullptr, slotLogitsReady[i], retained[i], slotLogitsLen[i],
                slotExactPrefix[i], slotStamp[i], slotVisual[i]};
    }
    // Copy a slot's reusable prefix (KV rows + token key + first-token logits)
    // into the pinned host pool before the slot is overwritten. Returns false
    // when cache-ram is disabled, the entry exceeds the budget, or a save/copy
    // fails; a failed save never modifies the slot. No allocation happens here:
    // see tests/prefix_alloc_guard.cpp.
    bool spillStore(int index, int exclude) {
        if (!c.prefix || spillBudget == 0 || !cache.enabled() || index < 0 || index >= c.batch ||
            retained[index] <= 0 || slotVisual[index])
            return false;
        int kvRows = std::max(slotLogitsReady[index] ? slotLogitsLen[index] : 0, slotExactPrefix[index]);
        if (kvRows <= 0 || kvRows > c.context || !Layout(c).reusable(ringEnd[index], kvRows))
            return false;
        size_t kvBytes = engine.prefixSnapshotBytes(kvRows);
        if (kvBytes == 0)
            return false;
        prefixcache::StoreRequest req;
        req.tokens = tokens.data() + size_t(index) * c.context;
        req.logits = slotLogitsReady[index] ? slotLogits.data() + size_t(index) * Vocab : nullptr;
        req.tokenCount = kvRows;
        req.kvRows = kvRows;
        req.retained = ringEnd[index];
        req.exactPrefix = slotExactPrefix[index];
        req.logitsLen = slotLogitsLen[index];
        req.logitsReady = slotLogitsReady[index];
        req.exclude = exclude;
        return cache.store(req, kvBytes,
                           [&](int rows, void *dst) { return engine.prefixSnapshotSave(index, rows, dst); });
    }
    int sampleFirst(const float *scores, Sampling &sampler) {
        if (sampler.temperature <= 0.f)
            return int(std::max_element(scores, scores + Vocab) - scores);
        for (int i = 0; i < Vocab; i++)
            sampleWork[i] = {i, scores[i]};
        return sample(sampler, sampleWork.data(), Vocab);
    }
    ~Server() {
        if (spillPool)
            engine.unpinHost(spillPool);
        spillPool = nullptr;
        if (listener != net::invalid)
            net::close(listener);
    }
    void release(Client &x) {
        if (x.active) {
            meter.fail();
            if (c.prefix) {
                auto keep = admission::abortRetained(x.visual, x.phase == Decode, x.prompt, x.generated,
                                                     x.offset, c.chunk, x.cacheVisual);
                retained[x.slot] = keep.tokens;
                ringEnd[x.slot] = std::max(ringEnd[x.slot], keep.tokens);
                slotExactPrefix[x.slot] = keep.exactPrefix;
                slotLogitsReady[x.slot] = keep.logitsReady;
                slotLogitsLen[x.slot] = keep.logitsLen;
            }
            slotStamp[x.slot] = ++slotClock;
            slots[x.slot] = nullptr;
            x.active = false;
        }
        if (x.fd != net::invalid)
            net::close(x.fd);
        x.fd = net::invalid;
    }
    void done(Client &x, bool eos) {
        calls.clear();
        bool called = toolCall(calls, x.tool.view(), args, x.stream);
        if (!x.stream)
            x.out.add(jsonHeaders);
        x.header(model);
        if (!x.stream) {
            x.out.add("\"content\":");
            x.out.quoted(x.text.view());
            if (x.reason.n) {
                x.out.add(",\"reasoning_content\":");
                x.out.quoted(x.reason.view());
            }
        }
        if (called) {
            if (!x.stream)
                x.out.add(",");
            x.out.add("\"tool_calls\":[");
            x.out.add(calls.view());
            x.out.add("]");
        }
        x.out.add("},\"finish_reason\":");
        x.out.quoted(called ? "tool_calls" : eos ? "stop" : "length");
        x.out.add("}]");
        if (!x.stream || x.usage)
            x.usageJson();
        x.out.add("}");
        if (x.stream)
            x.out.add("\n\ndata: [DONE]\n\n");
        if (x.out.bad) {
            release(x);
            return;
        }
        // The final emitted token has not been forwarded. Keep only
        // positions whose target and draft KV are both committed. Visual
        // requests with a recorded media identity populate the same cache as
        // text; only identity-overflow requests are excluded.
        if (c.prefix) {
            retained[x.slot] = (x.visual && !x.cacheVisual) ? 0 : x.prompt + x.generated - 1;
            ringEnd[x.slot] = std::max(ringEnd[x.slot], retained[x.slot]);
        }
        slotStamp[x.slot] = ++slotClock;
        meter.finish(x.prompt, x.cached, x.generated, x.timing.firstUs(), x.timing.decodeUs());
        slots[x.slot] = nullptr;
        x.active = false;
        // A non-streaming prefill can take longer than the socket idle timeout.
        x.touched = Clock::now();
        x.phase = Sending;
    }
    void emit(Client &x, int id) {
        tokens[size_t(x.slot) * c.context + x.prompt + x.generated] = id;
        x.timing.token();
        x.last = id;
        x.generated++;
        bool eos = id == 200001 || id == 200008;
        if (!eos)
            x.receive(codec.piece(id), model);
        if (x.out.bad || x.text.bad || x.reason.bad || x.route.bad || x.tool.bad) {
            release(x);
            return;
        }
        if (eos || x.generated >= x.limit)
            done(x, eos);
    }
    void handle(Client &x, View path, char *body, size_t length) {
        if (path == "GET /health") {
            x.out.add(jsonHeaders);
            x.out.add("{\"status\":\"ok\"}");
        } else if (path == "GET /v1/models") {
            x.out.add(jsonHeaders);
            x.out.add("{\"object\":\"list\",\"data\":[");
            for (size_t i = 0; i < names.size(); ++i) {
                if (i)
                    x.out.add(",");
                x.out.add("{\"object\":\"model\",\"id\":");
                x.out.quoted(names[i]);
                x.out.add("}");
            }
            x.out.add("]}");
        } else if (path == "GET /metrics" || path == "GET /v1/capabilities") {
            metrics.active = metrics.retained = 0;
            for (int n : retained)
                metrics.retained += n;
            for (auto *client : slots)
                if (client)
                    metrics.active += client->offset + std::max(0, client->generated - 1);
            fhv1::Profile profile{"fastmuse", model,    c.context,
                                  c.batch,    c.prefix, false,
                                  false,      false,    c.draft ? "dflash2" : "off", c.media > 0};
            x.out.add(jsonHeaders);
            View rendered = snapshot.render(profile, meter, path != "GET /metrics", metrics);
            char cacheJson[1024];
            const size_t cacheLen = path == "GET /metrics" && c.cacheRamMiB
                                        ? cache.formatStats(cacheJson, sizeof(cacheJson)) : 0;
            if (cacheLen && !rendered.empty() && rendered.back() == '}') {
                x.out.add(rendered.substr(0, rendered.size() - 1));
                x.out.add(",\"cache_ram\":{");
                x.out.add(View(cacheJson, cacheLen));
                x.out.add("}}");
            } else {
                x.out.add(rendered);
            }
        } else if (path == "POST /v1/chat/completions") {
            Arena mem{scratch.get(), 0, 8 * MiB};
            Doc doc(&mem, 1024, &mem);
            if (!parse(doc, body, length) || !doc.IsObject()) {
                x.error(400, "Invalid JSON body: expected a valid JSON object within nesting/item limits", "invalid_json");
                return;
            }
            {
                const View requested = get(doc, "model");
                bool known = false;
                for (View name : names)
                    if (requested == name) {
                        known = true;
                        break;
                    }
                if (!known) {
                    x.error(404, "Model not found: the requested name is not served by this instance; use GET /v1/models",
                            "model_not_found", "model");
                    return;
                }
            }
            auto neutral = [&](const char *key, double value) {
                const auto &v = field(doc, key);
                return v.IsNull() || (v.IsNumber() && v.GetDouble() == value);
            };
            if (!neutral("frequency_penalty", 0)) {
                x.error(400, "Unsupported parameter frequency_penalty: only neutral value 0 is supported; omit it or set 0", "unsupported_parameter", "frequency_penalty");
                return;
            }
            if (!neutral("presence_penalty", 0)) {
                x.error(400, "Unsupported parameter presence_penalty: only neutral value 0 is supported; omit it or set 0", "unsupported_parameter", "presence_penalty");
                return;
            }
            if (!neutral("repetition_penalty", 1)) {
                x.error(400, "Unsupported parameter repetition_penalty: only neutral value 1 is supported; omit it or set 1", "unsupported_parameter", "repetition_penalty");
                return;
            }
            const bool defaultLimit = defaults.glimmer15 && field(doc, "max_tokens").IsNull() &&
                                      field(doc, "max_completion_tokens").IsNull();
            x.limit = integer(doc, "max_tokens", integer(doc, "max_completion_tokens", 256));
            if (!defaultLimit && x.limit <= 0) {
                const bool primary = !field(doc, "max_tokens").IsNull() || field(doc, "max_completion_tokens").IsNull();
                x.error(400, primary ? "Invalid max_tokens: expected an integer >= 1 (reasoning and answer tokens share this budget)"
                                     : "Invalid max_completion_tokens: expected an integer >= 1",
                        "invalid_parameter", primary ? "max_tokens" : "max_completion_tokens");
                return;
            }
            const auto &seed = field(doc, "seed");
            if (!seed.IsNull() && !seed.IsInt64()) {
                x.error(400, "Invalid seed: must be an integer", "invalid_parameter", "seed");
                return;
            }
            uint64_t value =
                seed.IsNull() ? uint64_t(Clock::now().time_since_epoch().count()) : uint64_t(seed.GetInt64());
            x.sampler.state = value + 1;
            if (!x.sampler.state)
                x.sampler.state = ~uint64_t(0);
            // Prefer an empty slot, then a cached visual slot, then the
            // smaller/older text prefix. Text prefixes stay protected in mixed
            // text/image sessions.
            std::array<admission::SlotInfo, MaxBatch> info{};
            for (int i = 0; i < c.batch; i++)
                info[i] = slotInfo(i);
            // With cache-ram enabled an evicted prefix is recoverable, so prefer
            // a cold (or empty) victim over a hot one; without cache-ram keep
            // the frozen length-first capacity policy bit-for-bit.
            int victim = admission::pickVictim(info.data(), c.batch, slotClock,
                                               spillBudget > 0 && c.prefix ? 2 : 0);
            int slot = victim;
            if (slot < 0) {
                meter.begin(c.batch);
                char b[256];
                std::snprintf(b, sizeof(b), "Engine busy: all %d inference slots are occupied by running requests; retry after a slot frees up",
                              int(c.batch));
                x.error(503, b, "engine_busy");
                return;
            }
            media.reset(slot);
            if (!defaultLimit && x.limit >= c.context) {
                char b[256];
                std::snprintf(b, sizeof(b), "max_tokens exceeds model context: output budget %d, context %d; reduce max_tokens",
                              x.limit, c.context);
                x.error(400, b, "context_length_exceeded", "max_tokens");
                return;
            }
            for (const char *key : {"temperature", "top_p"})
                if (!field(doc, key).IsNull() && !field(doc, key).IsNumber()) {
                    x.error(400, "Invalid sampling parameter: expected a number", "invalid_parameter", key);
                    return;
                }
            if (!field(doc, "top_k").IsNull() && !field(doc, "top_k").IsInt()) {
                x.error(400, "Invalid top_k: expected an integer", "invalid_parameter", "top_k");
                return;
            }
            if (!sampling(x.sampler, doc, defaults.sampling)) {
                float temperature = real(doc, "temperature", defaults.sampling.temperature);
                float topP = real(doc, "top_p", defaults.sampling.topP);
                int topK = integer(doc, "top_k", defaults.sampling.topK);
                if (!std::isfinite(temperature) || temperature < 0 || temperature > 2)
                    x.error(400, "Invalid temperature: must be a finite number between 0 and 2", "invalid_parameter", "temperature");
                else if (!std::isfinite(topP) || topP <= 0 || topP > 1)
                    x.error(400, "Invalid top_p: must be a finite number greater than 0 and at most 1", "invalid_parameter", "top_p");
                else {
                    char b[256];
                    std::snprintf(b, sizeof(b), "Invalid top_k: expected an integer between 0 and %d", Vocab);
                    x.error(400, b, "invalid_parameter", "top_k");
                }
                return;
            }
            if (integer(doc, "n", 1) != 1) {
                x.error(400, "Unsupported parameter n: only n=1 is supported (single completion per request)", "unsupported_parameter", "n");
                return;
            }
            const auto &messages = field(doc, "messages");
            if (!messages.IsArray() || messages.Empty()) {
                x.error(400, "Invalid messages: must be a non-empty array of message objects", "invalid_parameter", "messages");
                return;
            }
            if (!field(doc, "tools").IsNull() && !field(doc, "tools").IsArray()) {
                x.error(400, "Invalid tools: must be an array of tool definitions or omitted", "invalid_parameter", "tools");
                return;
            }
            if (resolveEffort(doc, defaults.glimmer15).empty()) {
                x.error(400, "Invalid reasoning_effort: check the value, model support and chat_template_kwargs",
                        "invalid_parameter", "reasoning_effort");
                return;
            }
            if (!chat(prompt, doc, scratch.get() + 8 * MiB, &media, defaults.glimmer15)) {
                x.error(400, "Invalid message, tool or media content: check roles, content types, tool schemas, tool_call arguments, media data and tool_call_id history",
                        "invalid_message_format", "messages");
                return;
            }
            x.timing.start = Clock::now();
            int *dst = incoming.data();
            dst[0] = 200000;
            x.prompt = codec.encode(prompt.view(), dst + 1, c.context - 1, true) + 1;
            // The 1.5 reasoning channel alone can consume the old 256-token limit.
            if (defaultLimit)
                x.limit = std::min(8192, c.context - x.prompt);
            int features = mediaid::countFeatureTokens(dst, x.prompt);
            if (features != media.used) {
                x.error(400, "Media token mismatch: processed image feature count does not match prompt media tokens; retry request",
                        "invalid_media", "messages");
                return;
            }
            if (x.prompt < 2) {
                if (prompt.view().empty()) {
                    x.error(400, "Prompt is empty after chat template tokenization", "invalid_parameter", "messages");
                } else {
                    char b[256];
                    std::snprintf(b, sizeof(b), "Context length exceeded: tokenization exceeds model context limit %d; shorten the input",
                                  c.context);
                    x.error(400, b, "context_length_exceeded", "messages");
                }
                return;
            }
            if (x.prompt >= c.context) {
                char b[256];
                std::snprintf(b, sizeof(b), "Context length exceeded: input prompt has %d tokens, model context limit is %d; shorten the input",
                              x.prompt, c.context);
                x.error(400, b, "context_length_exceeded", "messages");
                return;
            }
            if (x.limit <= 0 || x.prompt + x.limit > c.context) {
                char b[256];
                std::snprintf(b, sizeof(b), "Output budget does not fit remaining context: prompt %d, output %d, context %d; reduce max_tokens or input length",
                              x.prompt, x.limit, c.context);
                x.error(400, b, "context_length_exceeded", "max_tokens");
                return;
            }
            // Count only admitted requests. Invalid input has not started inference.
            if (!meter.begin(c.batch)) {
                x.error(503, "Engine busy: request admission rejected by server meter limit; retry shortly", "engine_busy");
                return;
            }
            x.visual = media.used > 0;
            x.cacheVisual = !x.visual || !media.trail.overflow;
            bool fullHit = false;
            bool skipSnapshot = false;
            if (c.prefix && x.cacheVisual) {
                const Layout layout(c);
                // Prefer an exact full-prompt hit: its cached prefill logits are
                // the exact first-token distribution of the cold path. Visual
                // prompts also require identical per-group pixel/geometry
                // identities for every media group in the prompt.
                for (int i = 0; i < c.batch && !fullHit; i++) {
                    auto candidate = slotInfo(i);
                    if (candidate.busy || candidate.retained < x.prompt || !candidate.logitsReady ||
                        candidate.logitsLen != x.prompt)
                        continue;
                    const int *old = tokens.data() + size_t(i) * c.context;
                    int j = 0;
                    while (j < x.prompt && old[j] == dst[j])
                        ++j;
                    if (mediaid::matchesPrefix(slotMedia[i], media.trail, features) &&
                        admission::fullHit(candidate, x.prompt, j,
                                           layout.reusable(ringEnd[i], x.prompt))) {
                        slot = i;
                        x.cached = x.prompt;
                        fullHit = true;
                    }
                }
                if (!fullHit) {
                    // Partial reuse is limited to complete prefill chunks from a
                    // request whose KV was produced by full-chunk prefill. This
                    // keeps suffix chunking identical to a cold full prefill.
                    // Visual prompts additionally clamp the boundary to tokens
                    // whose media groups match the cached request.
                    for (int i = 0; i < c.batch; i++) {
                        auto candidate = slotInfo(i);
                        if (candidate.busy)
                            continue;
                        int reuse = std::min(x.prompt - 1, candidate.retained);
                        const int *old = tokens.data() + size_t(i) * c.context;
                        int j = 0;
                        while (j < reuse && old[j] == dst[j])
                            ++j;
                        int jj = admission::partialBoundary(candidate, x.prompt, j, c.chunk);
                        if (!layout.reusable(ringEnd[i], jj))
                            jj = 0;
                        if (jj > 0) {
                            int featuresInPrefix = mediaid::countFeatureTokens(dst, jj);
                            int allowed = mediaid::safeFeaturePrefix(slotMedia[i], media.trail,
                                                                     featuresInPrefix);
                            if (allowed < featuresInPrefix) {
                                int pos = mediaid::featureTokenPosition(dst, jj, allowed);
                                jj = std::min(jj, (pos / c.chunk) * c.chunk);
                                if (!layout.reusable(ringEnd[i], jj))
                                    jj = 0;
                            }
                        }
                        if (jj > 0 && admission::preferPartial(candidate, jj, slotInfo(slot), x.cached)) {
                            slot = i;
                            x.cached = jj;
                            skipSnapshot = admission::extendsPrompt(candidate, j);
                        }
                    }
                    // Host-backed entries are consulted only after in-slot
                    // hits/partials; a slot hit never pays a restore copy, and
                    // a host partial only wins when it reuses strictly more.
                    int restoreIdx = -1;
                    int restoreCached = 0;
                    bool restoreFull = false;
                    if (spillBudget > 0 && cache.enabled()) {
                        prefixcache::Match match;
                        if (!x.visual && cache.findFull(dst, x.prompt, layout, match)) {
                            restoreIdx = match.index;
                            restoreCached = match.cached;
                            restoreFull = true;
                        } else if (cache.findPartial(dst, x.prompt, layout, c.chunk, match) &&
                                   match.cached > x.cached &&
                                   (!x.visual || mediaid::countFeatureTokens(dst, match.cached) == 0)) {
                            // Host entries are text-only. A visual request may
                            // still recover the text prefix before its first
                            // media token, then prefill the image and suffix.
                            restoreIdx = match.index;
                            restoreCached = match.cached;
                            restoreFull = false;
                        }
                    }
                    if (restoreIdx >= 0) {
                        // Restore into the idle victim slot. Preserve the
                        // victim's own prefix first (excluding the entry being
                        // restored) so the restore never destroys another hot
                        // prefix when the host budget allows it.
                        if (retained[victim] > 0)
                            spillStore(victim, restoreIdx);
                        // spillStore may compact and move live entries (including
                        // the excluded restore entry) inside the pinned pool, so
                        // re-read its metadata after that call.
                        bool loaded = cache.restore(
                            restoreIdx, victim, restoreFull,
                            [&](int slot, int rows, const void *host) {
                                return engine.prefixSnapshotLoad(slot, rows, host);
                            });
                        if (loaded) {
                            skipSnapshot = true;
                            const auto &restored = cache.at(restoreIdx);
                            ringEnd[victim] = restored.retained;
                            if (restoreFull) {
                                std::memcpy(slotLogits.data() + size_t(victim) * Vocab,
                                            static_cast<const char *>(spillPool) + restored.logitOffset,
                                            size_t(Vocab) * sizeof(float));
                                slotLogitsReady[victim] = true;
                                slotLogitsLen[victim] = restored.logitsLen;
                                slotExactPrefix[victim] = restored.exactPrefix;
                                // Host entries are text-only; clear any stale
                                // visual tier/media identity on the victim.
                                slotVisual[victim] = false;
                                slotMedia[victim].clear();
                                slot = victim;
                                x.cached = x.prompt;
                                fullHit = true;
                            } else {
                                slot = victim;
                                x.cached = restoreCached;
                            }
                        } else {
                            // A failed restore may have partially overwritten
                            // the victim KV: expose no stale prefix from it.
                            retained[victim] = 0;
                            slotLogitsReady[victim] = false;
                            slotLogitsLen[victim] = 0;
                            slotExactPrefix[victim] = 0;
                            slot = victim;
                            x.cached = 0;
                            fullHit = false;
                        }
                    }
                }
            }
            // A host restore already snapshotted its own victim above.
            if (!fullHit && !skipSnapshot && c.prefix && spillBudget > 0 && retained[slot] > 0)
                spillStore(slot, -1);
            if (!x.cached)
                ringEnd[slot] = 0;
            x.slot = slot;
            slots[slot] = &x;
            slotStamp[slot] = ++slotClock;
            x.active = true;
            if (x.cached < 0 || x.cached > x.prompt) {
                release(x);
                return;
            }
            std::copy_n(dst, x.prompt, tokens.data() + size_t(slot) * c.context);
            x.channel = prompt.view().ends_with(message) ? Answer : Recipient;
            x.stream = flag(doc, "stream");
            x.usage = flag(field(doc, "stream_options"), "include_usage");
            if (x.stream)
                x.out.add(streamHeaders);
            if (fullHit) {
                engine.resetHistory(slot);
                retained[slot] = x.prompt;
                x.offset = x.cached;
                x.phase = Decode;
                emit(x, sampleFirst(slotLogits.data() + size_t(slot) * Vocab, x.sampler));
                return;
            }
            x.offset = x.cached;
            retained[slot] = 0;
            slotLogitsReady[slot] = false;
            slotLogitsLen[slot] = 0;
            slotExactPrefix[slot] = 0;
            slotVisual[slot] = x.visual;
            if (c.prefix) {
                if (x.visual)
                    slotMedia[slot] = media.trail;
                else
                    slotMedia[slot].clear();
            }
            // The suffix prefill starts at the cached chunk boundary; feature
            // indices must continue at the global patch/video ordinal. Images
            // were decoded into media.slot (the initial victim), so move the
            // suffix feature rows when the prefix hit another slot.
            x.feature = mediaid::countFeatureTokens(dst, x.cached);
            if (x.visual && slot != media.slot && media.used > x.feature)
                engine.copyMediaFeatures(slot, media.slot, x.feature, media.used - x.feature);
            x.phase = Prefill;
            return;
        } else {
            x.error(404, "Unknown endpoint or method: supported endpoints are GET /health, GET /v1/models, GET /metrics, GET /v1/capabilities and POST /v1/chat/completions",
                    "not_found");
            return;
        }
        x.phase = Sending;
    }
    void read(Client &x) {
        if (x.phase != Reading) {
            char b;
            auto n = recv(x.fd, &b, 1, MSG_PEEK);
            if (n >= 0 || !net::retry())
                release(x);
            return;
        }
        auto &in = x.in;
        auto n = recv(x.fd, in.p.get() + in.n, int(in.cap - in.n), 0);
        if (n < 0 && net::retry())
            return;
        if (n <= 0) {
            release(x);
            return;
        }
        in.n += n;
        in.p[in.n] = 0;
        View req = in.view();
        auto at = req.find("\r\n\r\n");
        if (at == View::npos) {
            if (in.n > 16384)
                x.error(400, "HTTP request header too large: exceeds 16384-byte limit", "request_header_too_large");
            return;
        }
        auto header = req.substr(0, at);
        if (header.size() > 16384) {
            x.error(400, "HTTP request header too large: exceeds 16384-byte limit", "request_header_too_large");
            return;
        }
        auto first = header.find("\r\n");
        auto line = header.substr(0, first);
        size_t version = line.rfind(" HTTP/");
        if (version == View::npos) {
            x.error(400, "Malformed HTTP request line: expected '<METHOD> <PATH> HTTP/<version>'", "http_parse_error");
            return;
        }
        size_t size = 0;
        bool hasLength = false;
        while (first != View::npos) {
            header.remove_prefix(first + 2);
            first = header.find("\r\n");
            auto v = header.substr(0, first);
            if (v.size() >= 18 && net::equal(v.data(), "transfer-encoding:", 18)) {
                x.error(400, "Unsupported Transfer-Encoding header: chunked request bodies are not supported; send Content-Length",
                        "unsupported_transfer_encoding");
                return;
            }
            if (v.size() >= 15 && net::equal(v.data(), "content-length:", 15)) {
                if (hasLength) {
                    x.error(400, "Malformed HTTP headers: duplicate Content-Length header", "http_parse_error");
                    return;
                }
                hasLength = true;
                v.remove_prefix(15);
                while (!v.empty() && (v[0] == ' ' || v[0] == '\t'))
                    v.remove_prefix(1);
                auto r = std::from_chars(v.data(), v.data() + v.size(), size);
                if (r.ec != std::errc{} || r.ptr != v.data() + v.size()) {
                    x.error(400, "Invalid Content-Length header: expected a non-negative integer byte count", "http_parse_error");
                    return;
                }
                if (size > in.cap - at - 4) {
                    x.error(400, "Request body too large: Content-Length exceeds server maximum request buffer size", "request_too_large");
                    return;
                }
            }
        }
        if (in.n < at + 4 + size)
            return;
        if (in.n != at + 4 + size) {
            x.error(400, "HTTP body length mismatch: received more bytes than declared in Content-Length", "http_parse_error");
            return;
        }
        handle(x, line.substr(0, version), in.p.get() + at + 4, size);
    }
    void flush(Client &x, Clock::time_point now) {
        if (x.fd == net::invalid || x.sent >= x.out.n)
            return;
        auto n = send(x.fd, x.out.p.get() + x.sent, int(x.out.n - x.sent), net::sendFlags);
        if (n <= 0) {
            if (n == 0 || !net::retry())
                release(x);
            return;
        }
        x.sent += n;
        x.touched = now;
        if (x.sent == x.out.n) {
            x.sent = 0;
            x.out.clear();
            if (x.phase == Sending)
                release(x);
        }
    }
    bool network(bool busy) {
        events[0] = {listener, POLLIN, 0};
        int i = 1;
        for (auto &x : clients) {
            if (x.fd != net::invalid)
                events[i++] = {x.fd, short(POLLIN | (x.out.n > x.sent ? POLLOUT : 0)), 0};
        }
        int rc = net::poll(events.data(), i, busy ? 0 : 200);
        if (rc < 0)
            return false;
        auto now = Clock::now();
        i = 1;
        for (auto &x : clients) {
            if (x.fd == net::invalid)
                continue;
            auto f = events[i++].revents;
            if ((f & (POLLERR | POLLHUP)) ||
                ((x.phase == Reading || x.phase == Sending) && now - x.touched > std::chrono::seconds(60))) {
                release(x);
                continue;
            }
            if (f & POLLIN) {
                x.touched = now;
                read(x);
            }
            flush(x, now);
        }
        for (auto &x : clients)
            if (x.fd == net::invalid && events[0].revents & POLLIN) {
                auto sock = net::accept(listener);
                if (sock == net::invalid)
                    break;
                net::enable(sock, IPPROTO_TCP, TCP_NODELAY);
                x.reset(sock);
                read(x);
            }
        return rc > 0;
    }
    int appendRows(Client &x, int m) {
        const int *src = tokens.data() + size_t(x.slot) * c.context;
        while (m < c.chunk && x.offset < x.prompt) {
            int pos = x.offset++;
            int feature = mediaid::isFeatureToken(src[pos]) ? x.feature++ : -1;
            rows[m++] = {src[pos], x.slot, pos, feature};
        }
        return m;
    }
    void run() {
        Row anchors[MaxBatch];
        Step steps[MaxBatch];
        Client *active[MaxBatch];
        Sampling *params[MaxBatch];
        while (!stopping) {
            bool busy = false;
            for (auto s : slots)
                if (s) {
                    busy = true;
                    break;
                }
            network(busy);
            // A burst can leave requests queued while the first prompt is
            // tokenized. Drain ready sockets without waiting or delaying
            // active decodes. Stop once a pass admits no additional slots.
            if (!busy && c.batch > 1) {
                int previous = 0;
                for (;;) {
                    int ready = 0;
                    for (auto x : slots)
                        ready += x != nullptr;
                    if (ready <= previous || ready == c.batch || !network(true))
                        break;
                    previous = ready;
                }
            }
            int n = 0;
            for (auto x : slots)
                if (x && x->phase == Decode) {
                    anchors[n] = {x->last, x->slot, x->prompt + x->generated - 1};
                    params[n] = &x->sampler;
                    active[n++] = x;
                }
            if (n) {
                int width = engine.step(anchors, n, steps, params);
                metrics.lastBatch = n;
                if (n > 1 && engine.lastGraphReplay())
                    ++metrics.batchReplays;
                for (int i = 0; i < n; i++) {
                    auto &x = *active[i];
                    auto &g = steps[i];
                    if (width > 1) {
                        metrics.proposed += width - 1;
                        metrics.accepted += g.count - 1;
                    }
                    for (int j = 0; j < g.count && x.active; j++)
                        emit(x, g.ids[j]);
                    // Send completed events before another slot's long prefill.
                    // The next poll drains any remainder after a short write.
                    if (x.stream)
                        flush(x, Clock::now());
                }
            }
            // Prefix entries must be reproducible when replaying the suffix
            // with a different set of active clients. Keep their chunk boundaries
            // independent. Without caching, retain the batched GPU sampling path.
            if (c.prefix) {
                for (auto *owner : slots) {
                    if (!owner || owner->phase != Prefill)
                        continue;
                    int m = appendRows(*owner, 0);
                    const bool finish = owner->offset == owner->prompt;
                    engine.forward(rows.data(), m, finish ? 1 : 0, finish ? prefillLogits.data() : nullptr,
                                   nullptr, true);
                    if (finish) {
                        const int slot = owner->slot;
                        if (owner->cacheVisual) {
                            std::copy_n(prefillLogits.data(), Vocab, slotLogits.data() + size_t(slot) * Vocab);
                            slotLogitsReady[slot] = true;
                            slotLogitsLen[slot] = owner->prompt;
                            slotExactPrefix[slot] = owner->prompt / c.chunk * c.chunk;
                        }
                        owner->phase = Decode;
                        emit(*owner, sampleFirst(prefillLogits.data(), owner->sampler));
                    }
                    break;
                }
                continue;
            }
            int m = 0;
            n = 0;
            bool needsOutput = false;
            for (auto x : slots)
                if (x && x->phase == Prefill && m < c.chunk) {
                    m = appendRows(*x, m);
                    // Incomplete prompts must not advance a request's random stream.
                    bool finished = x->offset == x->prompt;
                    needsOutput |= finished;
                    params[n] = finished ? &x->sampler : nullptr;
                    active[n++] = x;
                }
            if (m) {
                auto *result = engine.forward(rows.data(), m, needsOutput ? n : 0, nullptr, params);
                if (engine.lastGraphReplay())
                    metrics.prefillRows += m;
                for (int i = 0; i < n; i++)
                    if (active[i]->offset == active[i]->prompt) {
                        active[i]->phase = Decode;
                        emit(*active[i], result[i].token);
                    }
            }
        }
    }
};
} // namespace
} // namespace fastmuse::http
namespace fastmuse {
int serve(Config c, Tokenizer &codec, int port, std::string_view model) {
    using namespace http;
    [[maybe_unused]] net::Runtime network;
    Server service(c, codec, model);
    service.listener = net::listener();
    if (service.listener == net::invalid)
        throw std::runtime_error("Cannot create listening socket");
    net::enable(service.listener, SOL_SOCKET, net::addressOption);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(service.listener, (sockaddr *)&addr, sizeof(addr)))
        throw std::runtime_error("Cannot bind loopback port");
    service.engine.warm();
    signal(SIGINT, stop);
    signal(SIGTERM, stop);
    if (listen(service.listener, 128))
        throw std::runtime_error("listen failed");
    fprintf(stderr, "ready on 127.0.0.1:%d slots=%d prefix=%d cache_ram_mib=%zu\n",
            port, c.batch, int(c.prefix), service.spillBudget / MiB);
    seal();
    service.run();
    unseal();
    for (auto &x : service.clients)
        service.release(x);
    return 0;
}
} // namespace fastmuse
