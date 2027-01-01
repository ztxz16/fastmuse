#!/usr/bin/env python3
"""GPU acceptance probe for fastmuse multimodal prefix caching (not run in CPU CI).

Requires a CUDA server with prefix caching and --media ... (and --chunk 2048 for
production alignment). Uses only the Python standard library; images are solid
PNG data URLs generated locally.

Checks:
  * text warm full hit (text path unchanged)
  * visual cold miss -> identical replay full hit: cached_tokens == prompt_tokens,
    output SHA equal, TTFT speedup >= --min-speedup, warm TTFT <= --max-warm-ttft
  * different image, same size and identical prompt tokens: cached_tokens == 0
    (no token-only false hit) and output differs
  * same image multi-turn extension: cached_tokens > 0 (partial chunk reuse) and
    replay is a full hit with identical output; pass --cold-url pointing at a
    fresh identical server to also compare the extension against cold SHA.
"""
import argparse, base64, hashlib, json, struct, sys, time, urllib.request, zlib


def png_bytes(rgb, w, h):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def data_url(rgb, w, h):
    return "data:image/png;base64," + base64.b64encode(png_bytes(rgb, w, h)).decode("ascii")


def post(url, model, messages, max_tokens, stream=True):
    body = json.dumps({
        "model": model, "messages": messages, "temperature": 0, "reasoning_effort": "none", "max_tokens": max_tokens,
        "stream": stream, "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    content = []
    reasoning = []
    usage = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if first is None and obj.get("choices"):
                first = time.monotonic()
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or "")
            if obj.get("usage"):
                usage = obj["usage"]
    end = time.monotonic()
    if first is None:
        first = end
    return {
        "content": "".join(content), "reasoning": "".join(reasoning),
        "sha": hashlib.sha256(("".join(reasoning) + "\n" + "".join(content)).encode()).hexdigest(),
        "usage": usage, "ttft": first - start, "total": end - start,
    }


def cached_of(r):
    return int(r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0))


def prompt_of(r):
    return int(r["usage"].get("prompt_tokens", 0))


def report(name, r):
    print(f"{name}: prompt={prompt_of(r)} cached={cached_of(r)} ttft={r['ttft']:.3f}s "
          f"total={r['total']:.3f}s sha={r['sha'][:16]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--cold-url", default="", help="Fresh identical server for extension cold SHA comparison")
    ap.add_argument("--model", default="fastmuse")
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--filler", default="hi", help="Filler word repeated to build a long prompt")
    ap.add_argument("--filler-count", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--min-speedup", type=float, default=3.0)
    ap.add_argument("--max-warm-ttft", type=float, default=2.0)
    args = ap.parse_args()
    w, h = (int(x) for x in args.size.split("x"))
    filler = (args.filler + " ") * args.filler_count
    question = "Which solid color fills this image? Reply with only the English color name."
    red, blue = data_url((220, 30, 30), w, h), data_url((30, 40, 220), w, h)

    def visual_content(url, text):
        return [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]

    # 1. Text path unchanged: warm replay full hit.
    text_messages = [{"role": "user", "content": filler + "What is 6 times 9?"}]
    t1 = post(args.url, args.model, text_messages, args.max_tokens)
    t2 = post(args.url, args.model, text_messages, args.max_tokens)
    report("text cold", t1); report("text warm", t2)
    assert cached_of(t2) == prompt_of(t2), "text warm replay did not full-hit"
    assert t1["sha"] == t2["sha"], "text cold/warm output mismatch"

    # 2. Visual cold -> identical replay full hit.
    a_messages = [{"role": "user", "content": visual_content(red, filler + question)}]
    a1 = post(args.url, args.model, a_messages, args.max_tokens)
    a2 = post(args.url, args.model, a_messages, args.max_tokens)
    report("visual A cold", a1); report("visual A warm", a2)
    # Text-only prefix reuse before the image is valid; must not full-hit or
    # reuse the image KV.
    assert cached_of(a1) < prompt_of(a1), "cold visual request unexpectedly full-hit"
    assert cached_of(a2) == prompt_of(a2), "visual replay did not full-hit"
    assert a1["sha"] == a2["sha"], "visual cold/warm output mismatch"
    speedup = a1["ttft"] / max(a2["ttft"], 1e-6)
    print(f"visual A TTFT speedup: {speedup:.1f}x")
    assert speedup >= args.min_speedup, f"warm speedup {speedup:.1f}x < {args.min_speedup}x"
    assert a2["ttft"] <= args.max_warm_ttft, f"warm TTFT {a2['ttft']:.3f}s > {args.max_warm_ttft}s"

    # 3. Same image multi-turn extension: partial reuse + replay full hit,
    # while the A image prefix is still cached.
    extended_messages = [
        {"role": "user", "content": visual_content(red, filler + question)},
        {"role": "assistant", "content": a1["content"]},
        {"role": "user", "content": "Repeat the last letter only."},
    ]
    e1 = post(args.url, args.model, extended_messages, args.max_tokens)
    e2 = post(args.url, args.model, extended_messages, args.max_tokens)
    report("visual A extended", e1); report("visual A extended replay", e2)
    assert cached_of(e1) > 0, "extended same-image request got no visual prefix reuse"
    assert cached_of(e2) == prompt_of(e2), "extended replay did not full-hit"
    assert e1["sha"] == e2["sha"], "extended cold/warm output mismatch"
    if args.cold_url:
        cold = post(args.cold_url, args.model, extended_messages, args.max_tokens)
        report("extended fresh-server cold", cold)
        assert cold["sha"] == e1["sha"], "partial visual prefix output differs from cold reference"

    # 4. Different image, same prompt token sequence: must not reuse image KV.
    b_messages = [{"role": "user", "content": visual_content(blue, filler + question)}]
    b = post(args.url, args.model, b_messages, args.max_tokens)
    report("visual B different image", b)
    assert prompt_of(b) == prompt_of(a1), "same-size image changed token count unexpectedly"
    assert cached_of(b) == 0, "different image reused cached tokens (token-only false hit)"
    assert "red" in a1["content"].lower(), a1["content"]
    assert "blue" in b["content"].lower(), b["content"]

    print("visual_prefix_gpu OK")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
