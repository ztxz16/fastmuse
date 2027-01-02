#!/usr/bin/env python3
import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def request(url, model, prompt, max_tokens=4, timeout=240):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "none",
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def stream_request(url, model, prompt):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "none",
        "temperature": 0,
        "max_tokens": 4,
        "stream": True,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    ids = set()
    with urllib.request.urlopen(req, timeout=120) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                continue
            ids.add(json.loads(payload)["id"])
    assert len(ids) == 1, ids
    return ids.pop()


def done_line(lines, request_id):
    matches = [line for line in lines if "[fastmuse] done:" in line and f"[request {request_id}," in line]
    assert len(matches) == 1, (request_id, matches)
    return matches[0]


def metric(line, name):
    match = re.search(rf"(?:^|, )({name}) (-?[0-9.]+) s(?:,| \[)", line)
    assert match, (name, line)
    return float(match[2])


def main():
    parser = argparse.ArgumentParser(
        description="Validate FastMuse request logs against real HTTP responses; requires --prefix --batch 2 --chunk 512")
    parser.add_argument("--url", default="http://127.0.0.1:10019")
    parser.add_argument("--model", default="fastmuse")
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--prefill-repeat", type=int, default=15000)
    args = parser.parse_args()
    log_offset = len(args.log.read_text().splitlines())
    marker = str(time.time_ns())

    results = {}

    def run(label, prompt, max_tokens=4):
        results[label] = request(args.url, args.model, prompt, max_tokens)

    threads = [
        threading.Thread(target=run, args=("a", f"Concurrent A {marker} " + "alpha " * args.prefill_repeat)),
        threading.Thread(target=run, args=("b", f"Concurrent B {marker} " + "bravo " * args.prefill_repeat)),
    ]
    for thread in threads:
        thread.start()
    busy = None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with urllib.request.urlopen(args.url + "/metrics", timeout=5) as response:
            metrics = json.load(response)
        if metrics["requests"]["active"] == 2:
            busy = request(args.url, args.model, "Return OK.", 1)
            break
        time.sleep(0.02)
    for thread in threads:
        thread.join()
    assert busy and busy[0] == 503 and busy[1]["error"].get("code") in (None, "engine_busy"), busy
    assert results["a"][0] == results["b"][0] == 200, results

    full_prompt = f"Cache identity {marker}. Return exactly OK."
    warm = request(args.url, args.model, full_prompt, 4)
    full = request(args.url, args.model, full_prompt, 1)
    assert warm[0] == full[0] == 200, (warm, full)

    partial_prompt = f"Partial cache {marker} " + "alpha beta gamma delta " * 1500
    partial_warm = request(args.url, args.model, partial_prompt + "\nReturn OK.", 4)
    partial = request(args.url, args.model, partial_prompt + "\nReturn OK again.", 4)
    assert partial_warm[0] == partial[0] == 200, (partial_warm, partial)

    streaming_id = stream_request(args.url, args.model, f"Streaming identity {marker}. Return OK.")

    cancel_offset = len(args.log.read_text().splitlines())
    try:
        request(args.url, args.model, f"Cancel identity {marker} " + "alpha " * 20000, 64, timeout=.2)
    except (TimeoutError, urllib.error.URLError):
        pass
    cancel_lines = []
    for _ in range(100):
        cancel_lines = [line for line in args.log.read_text().splitlines()[cancel_offset:]
                        if "[fastmuse] done:" in line and "cancel=True" in line]
        if cancel_lines:
            break
        time.sleep(.1)
    assert len(cancel_lines) == 1, cancel_lines
    assert "prefill " in cancel_lines[0] and "queue " in cancel_lines[0], cancel_lines[0]
    assert "ttft" not in cancel_lines[0], cancel_lines[0]

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        lines = args.log.read_text().splitlines()[log_offset:]
        if "[fastmuse] error: HTTP 503 engine_busy" in "\n".join(lines):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Missing 503 log")

    concurrent = {}
    for label in ("a", "b"):
        response = results[label][1]
        request_id = response["id"]
        line = done_line(lines, request_id)
        values = {name: metric(line, name) for name in ("prepare", "queue", "prefill", "ttft", "decode")}
        assert values["prefill"] > 0, line
        assert abs(values["ttft"] - values["prepare"] - values["queue"] - values["prefill"]) <= 0.04, line
        concurrent[label] = values
        assert f"prompt {response['usage']['prompt_tokens']} tokens" in line, line
    assert max(values["queue"] for values in concurrent.values()) > 0.2, concurrent
    request_ids = (results["a"][1]["id"], results["b"][1]["id"])
    if max(values["queue"] for values in concurrent.values()) > 1:
        assert any("[fastmuse] queued:" in line and any(request_id in line for request_id in request_ids)
                   for line in lines), "Missing queued progress"
    done_line(lines, streaming_id)

    full_id = full[1]["id"]
    full_line = done_line(lines, full_id)
    assert full[1]["usage"]["prompt_tokens_details"]["cached_tokens"] == full[1]["usage"]["prompt_tokens"], full
    assert metric(full_line, "queue") == 0 and metric(full_line, "prefill") == 0, full_line
    assert metric(full_line, "ttft") >= metric(full_line, "prepare"), full_line
    assert "(0.0 tok/s)" in full_line and "no speed" not in full_line, full_line
    assert not any("[fastmuse] reading the prompt:" in line and full_id in line for line in lines)

    partial_id = partial[1]["id"]
    partial_line = done_line(lines, partial_id)
    cached = partial[1]["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert 512 <= cached < partial[1]["usage"]["prompt_tokens"], partial
    assert metric(partial_line, "prefill") > 0, partial_line

    errors = [line for line in lines if "[fastmuse] error: HTTP 503 engine_busy" in line]
    assert len(errors) == 1, errors
    error_id = re.search(r"\[request ([^],]+)", errors[0]).group(1)
    assert error_id.startswith("chatcmpl-"), errors[0]
    assert error_id not in {results["a"][1]["id"], results["b"][1]["id"]}, errors[0]
    assert "no speed" not in "\n".join(lines)

    print("CONCURRENT", json.dumps(concurrent, sort_keys=True))
    print("FULL_CACHE", json.dumps({"cached": full[1]["usage"]["prompt_tokens"],
                                    "ttft": metric(full_line, "ttft"), "prefill": 0}))
    print("PARTIAL_CACHE", json.dumps({"cached": cached, "prompt": partial[1]["usage"]["prompt_tokens"],
                                       "prefill": metric(partial_line, "prefill")}))
    print("BUSY", error_id, "HTTP 503 engine_busy")
    print("STREAM", streaming_id)
    print("CANCEL", cancel_lines[0])
    print("REQUEST LOG HTTP PASS")


if __name__ == "__main__":
    main()
