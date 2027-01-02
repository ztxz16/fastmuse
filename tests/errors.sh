#!/usr/bin/env bash
# Run against a CUDA server started with --context 8192.
set -euo pipefail
base=http://127.0.0.1:${1:?server port}
model=${2:-fastmuse}
python3 - "$base" "$model" <<'PY'
import json
import sys
import urllib.error
import urllib.request

base, model = sys.argv[1:]

def call(label, path, body, status, code, param=None):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            payload = json.load(response)
            actual = response.status
    except urllib.error.HTTPError as error:
        payload = json.loads(error.read())
        actual = error.code
    assert actual == status, (label, actual, payload)
    detail = payload["error"]
    assert detail["code"] == code, (label, detail)
    assert detail["param"] == param, (label, detail)
    assert detail["message"] and detail["type"] == ("server_error" if status == 503 else "invalid_request_error")
    print(f"{label}: HTTP {actual} code={code} param={param}")

call("invalid JSON", "/v1/chat/completions", b"{", 400, "invalid_json")
call("unknown model", "/v1/chat/completions", {"model": "missing", "messages": []}, 404, "model_not_found", "model")
for name, neutral in (("frequency_penalty", 0), ("presence_penalty", 0), ("repetition_penalty", 1)):
    call(name, "/v1/chat/completions", {"model": model, "messages": [], name: neutral + 1}, 400, "unsupported_parameter", name)
for name, value in (("max_tokens", 0), ("max_completion_tokens", 0)):
    call(name, "/v1/chat/completions", {"model": model, "messages": [], name: value}, 400, "invalid_parameter", name)
call("temperature", "/v1/chat/completions", {"model": model, "messages": [], "temperature": 3}, 400, "invalid_parameter", "temperature")
call("temperature type", "/v1/chat/completions", {"model": model, "messages": [], "temperature": "0.5"}, 400, "invalid_parameter", "temperature")
call("top_p", "/v1/chat/completions", {"model": model, "messages": [], "top_p": 0}, 400, "invalid_parameter", "top_p")
call("top_k", "/v1/chat/completions", {"model": model, "messages": [], "top_k": -1}, 400, "invalid_parameter", "top_k")
call("n", "/v1/chat/completions", {"model": model, "messages": [], "n": 2}, 400, "unsupported_parameter", "n")
call("seed", "/v1/chat/completions", {"model": model, "messages": [], "seed": "x"}, 400, "invalid_parameter", "seed")
call("reasoning", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "invalid"}, 400, "invalid_parameter", "reasoning_effort")
call("reasoning type", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": 1}, 400, "invalid_parameter", "reasoning_effort")
call("reasoning kwargs", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"reasoning_effort": "invalid"}}, 400, "invalid_parameter", "reasoning_effort")
call("messages", "/v1/chat/completions", {"model": model, "messages": []}, 400, "invalid_parameter", "messages")
call("tools", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}], "tools": {}}, 400, "invalid_parameter", "tools")
call("output context", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8192}, 400, "context_length_exceeded", "max_tokens")
call("input context", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi " * 9000}]}, 400, "context_length_exceeded", "messages")
call("unknown endpoint", "/v1/unknown", {}, 404, "not_found")

body = {"model": model, "messages": [{"role": "user", "content": "17*23="}], "reasoning_effort": "none", "temperature": 0, "max_tokens": 16}
with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"), timeout=120) as response:
    result = json.load(response)
assert "391" in result["choices"][0]["message"]["content"], result
print("normal request after errors: 391")
PY
