#include "layout.h"
#include <fastllm_runtime/hub/fastllm_hub_v1.h>
#include "chat.h"
#include <algorithm>
#include <array>
#include "http_socket.h"
#include <csignal>
#include <cstdio>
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
    bool visual = false, stream = false, usage = false, active = false;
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
        stream = usage = false;
        touched = Clock::now();
        timing = {};
        sampler = {};
    }
    void error(int code) {
        phase = Sending;
        out.clear();
        out.add(code == 503   ? "HTTP/1.1 503 Service Unavailable"
                : code == 404 ? "HTTP/1.1 404 Not Found"
                              : "HTTP/1.1 400 Bad Request");
        out.add("\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{\"error\":{\"message\":\"");
        out.add(code == 503   ? "Engine busy"
                : code == 404 ? "Unknown model or endpoint"
                              : "Invalid request or unsupported parameter");
        out.add("\"}}");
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
    std::vector<Row> rows;
    std::unique_ptr<char[]> scratch{new char[18 * MiB]};
    Buffer prompt, args, calls;
    Client *slots[MaxBatch]{};
    Server(Config cfg, Tokenizer &t, View name)
        : c(cfg), codec(t), engine(cfg), media(engine, c.media), names(splitModelNames(name)),
          model(names.front()), clients(httpClients(c.batch)),
          events(clients.size() + 1), tokens(size_t(c.batch) * c.context), incoming(c.context), rows(c.chunk) {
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
    }
    ~Server() {
        if (listener != net::invalid)
            net::close(listener);
    }
    void release(Client &x) {
        if (x.active) {
            meter.fail();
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
        // positions whose target and draft KV are both committed.
        if (c.prefix && !x.visual)
            retained[x.slot] = x.prompt + x.generated - 1;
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
            x.out.add(snapshot.render(profile, meter, path != "GET /metrics", metrics));
        } else if (path == "POST /v1/chat/completions") {
            Arena mem{scratch.get(), 0, 8 * MiB};
            Doc doc(&mem, 1024, &mem);
            if (!parse(doc, body, length) || !doc.IsObject()) {
                x.error(400);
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
                    x.error(404);
                    return;
                }
            }
            auto neutral = [&](const char *key, double value) {
                const auto &v = field(doc, key);
                return v.IsNull() || (v.IsNumber() && v.GetDouble() == value);
            };
            if (!neutral("frequency_penalty", 0) || !neutral("presence_penalty", 0) ||
                !neutral("repetition_penalty", 1)) {
                x.error(400);
                return;
            }
            const bool defaultLimit = defaults.glimmer15 && field(doc, "max_tokens").IsNull() &&
                                      field(doc, "max_completion_tokens").IsNull();
            x.limit = integer(doc, "max_tokens", integer(doc, "max_completion_tokens", 256));
            const auto &seed = field(doc, "seed");
            if (!seed.IsNull() && !seed.IsInt64()) {
                x.error(400);
                return;
            }
            uint64_t value =
                seed.IsNull() ? uint64_t(Clock::now().time_since_epoch().count()) : uint64_t(seed.GetInt64());
            x.sampler.state = value + 1;
            if (!x.sampler.state)
                x.sampler.state = ~uint64_t(0);
            int slot = 0;
            while (slot < c.batch && slots[slot])
                slot++;
            if (slot == c.batch) {
                meter.begin(c.batch);
                x.error(503);
                return;
            }
            media.used = 0;
            media.slot = slot;
            if ((!defaultLimit && (x.limit <= 0 || x.limit >= c.context)) ||
                !sampling(x.sampler, doc, defaults.sampling) ||
                integer(doc, "n", 1) != 1 ||
                !chat(prompt, doc, scratch.get() + 8 * MiB, &media, defaults.glimmer15)) {
                x.error(400);
                return;
            }
            x.timing.start = Clock::now();
            int *dst = incoming.data();
            dst[0] = 200000;
            x.prompt = codec.encode(prompt.view(), dst + 1, c.context - 1, true) + 1;
            // The 1.5 reasoning channel alone can consume the old 256-token limit.
            if (defaultLimit)
                x.limit = std::min(8192, c.context - x.prompt);
            int features = 0;
            for (int i = 0; i < x.prompt; i++)
                features += dst[i] == 200092 || dst[i] == 200091;
            if (features != media.used || x.prompt < 2 || x.limit <= 0 || x.prompt + x.limit > c.context) {
                x.error(400);
                return;
            }
            // Count only admitted requests. Invalid input has not started inference.
            if (!meter.begin(c.batch)) {
                x.error(503);
                return;
            }
            x.visual = media.used > 0;
            if (c.prefix && !x.visual) {
                const Layout layout(c);
                int least = retained[slot];
                for (int i = 0; i < c.batch; i++) {
                    if (slots[i])
                        continue;
                    int reuse = std::min(x.prompt - 1, retained[i]);
                    const int *old = tokens.data() + size_t(i) * c.context;
                    int j = 0;
                    while (j < reuse && old[j] == dst[j])
                        ++j;
                    if (!layout.reusable(retained[i], j))
                        j = 0;
                    if (j > x.cached || (j == x.cached && retained[i] < least)) {
                        slot = i;
                        x.cached = j;
                        least = retained[i];
                    }
                }
            }
            x.slot = slot;
            slots[slot] = &x;
            x.active = true;
            if (x.cached < 0 || x.cached >= x.prompt) {
                release(x);
                return;
            }
            x.offset = x.cached;
            retained[slot] = 0;
            std::copy_n(dst, x.prompt, tokens.data() + size_t(slot) * c.context);
            x.channel = prompt.view().ends_with(message) ? Answer : Recipient;
            x.stream = flag(doc, "stream");
            x.usage = flag(field(doc, "stream_options"), "include_usage");
            if (x.stream)
                x.out.add(streamHeaders);
            x.phase = Prefill;
            return;
        } else {
            x.error(404);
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
                x.error(400);
            return;
        }
        auto header = req.substr(0, at);
        if (header.size() > 16384) {
            x.error(400);
            return;
        }
        auto first = header.find("\r\n");
        auto line = header.substr(0, first);
        size_t version = line.rfind(" HTTP/");
        if (version == View::npos) {
            x.error(400);
            return;
        }
        size_t size = 0;
        bool hasLength = false;
        while (first != View::npos) {
            header.remove_prefix(first + 2);
            first = header.find("\r\n");
            auto v = header.substr(0, first);
            if (v.size() >= 18 && net::equal(v.data(), "transfer-encoding:", 18)) {
                x.error(400);
                return;
            }
            if (v.size() >= 15 && net::equal(v.data(), "content-length:", 15)) {
                if (hasLength) {
                    x.error(400);
                    return;
                }
                hasLength = true;
                v.remove_prefix(15);
                while (!v.empty() && (v[0] == ' ' || v[0] == '\t'))
                    v.remove_prefix(1);
                auto r = std::from_chars(v.data(), v.data() + v.size(), size);
                if (r.ec != std::errc{} || r.ptr != v.data() + v.size() || size > in.cap - at - 4) {
                    x.error(400);
                    return;
                }
            }
        }
        if (in.n < at + 4 + size)
            return;
        if (in.n != at + 4 + size) {
            x.error(400);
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
            int m = 0;
            n = 0;
            bool needsOutput = false;
            for (auto x : slots)
                if (x && x->phase == Prefill && m < c.chunk) {
                    int *src = tokens.data() + size_t(x->slot) * c.context;
                    while (m < c.chunk && x->offset < x->prompt) {
                        int pos = x->offset++;
                        int feature = (src[pos] == 200092 || src[pos] == 200091) ? x->feature++ : -1;
                        rows[m++] = {src[pos], x->slot, pos, feature};
                    }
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
    fprintf(stderr, "ready on 127.0.0.1:%d slots=%d\n", port, c.batch);
    seal();
    service.run();
    unseal();
    for (auto &x : service.clients)
        service.release(x);
    return 0;
}
} // namespace fastmuse
