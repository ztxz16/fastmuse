#include "request_log.h"

#include <cassert>
#include <iostream>
#include <string>

int main() {
    using namespace fastmuse::http::request_log;
    const std::string request = "chatcmpl-42";
    char line[1024];

    char firstId[64], secondId[64];
    id(firstId, sizeof(firstId), 42);
    id(secondId, sizeof(secondId), 43);
    assert(std::string(firstId) == request);
    assert(std::string(firstId) != secondId);
    id(firstId, sizeof(firstId), 18446744073709551615ULL);
    assert(std::string(firstId) == "chatcmpl-18446744073709551615");

    admitted(line, sizeof(line), request, 1000, 800, 8192);
    assert(std::string(line).find("[fastmuse] request chatcmpl-42: 1000 prompt tokens, 800 cached, max output 8192") != std::string::npos);

    queued(line, sizeof(line), request, 1000, 800, 0.25);
    assert(std::string(line) == "[fastmuse] queued: prompt 1000 tokens, 800 cached, 0.2 s so far [request chatcmpl-42]");
    prefill(line, sizeof(line), request, 512, 1000, 800, 0.25);
    assert(std::string(line) == "[fastmuse] reading the prompt: 512 of 1000 tokens, 800 cached, 0.2 s so far [request chatcmpl-42]");

    progress(line, sizeof(line), request, "thinking", 101, 8192, 2.0, 2.5);
    assert(std::string(line) == "[fastmuse] thinking: 101 of max 8192 tokens, 50.0 tok/s, 2.5 s [request chatcmpl-42]");
    progress(line, sizeof(line), request, "writing a tool call", 1, 8192, 0.0, 0.1);
    assert(std::string(line).find("writing a tool call: 1 of max 8192 tokens, 0.0 tok/s") != std::string::npos);

    done(line, sizeof(line), request, "stop", false, 1000, 800, 101, 2.8, 0.1, 0.2, 0.5, 0.8, 2.0);
    assert(std::string(line).find("[fastmuse] done: 101 tokens in 2.8 s (50.0 tok/s) (stop, cancel=False)") != std::string::npos);
    assert(std::string(line).find("prompt 1000 tokens, cached 800, prepare 0.10 s, queue 0.20 s, prefill 0.50 s, ttft 0.80 s, decode 2.00 s") != std::string::npos);
    assert(std::string(line).find("[request chatcmpl-42, ") != std::string::npos);

    done(line, sizeof(line), request, "stop", false, 1000, 1000, 1, 0.1, 0.05, 0.0, 0.0, 0.05, -1);
    assert(std::string(line).find("1 tokens in 0.1 s (0.0 tok/s)") != std::string::npos);
    assert(std::string(line).find("queue 0.00 s, prefill 0.00 s, ttft 0.05 s, decode -1.00 s") != std::string::npos);

    done(line, sizeof(line), request, "cancel", true, 1000, 0, 0, 0.5, 0.1, 0.4, -1, -1, -1);
    assert(std::string(line).find("(cancel, cancel=True)") != std::string::npos);
    assert(std::string(line).find("prepare 0.10 s, queue 0.40 s, decode -1.00 s") != std::string::npos);
    assert(std::string(line).find("prefill") == std::string::npos);
    assert(std::string(line).find("ttft") == std::string::npos);
    assert(std::string(line).find("no speed") == std::string::npos);

    error(line, sizeof(line), request, 503, "engine_busy", "");
    assert(std::string(line).find("HTTP 503 engine_busy") != std::string::npos);
    error(line, sizeof(line), request, 400, "invalid_parameter", "max_tokens");
    assert(std::string(line).find("param=max_tokens") != std::string::npos);

    std::cout << "request log format ok\n";
}
