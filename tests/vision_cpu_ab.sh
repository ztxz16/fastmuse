#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 5 ]]; then
    echo "usage: $0 FP32_BUILD BF16_BUILD MODEL_DIR [threads] [cpu-list]" >&2
    exit 2
fi

fp32_build=$1
bf16_build=$2
model=$3
threads=${4:-24}
cpu_list=${5:-}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for kind in fp32 bf16; do
    build_var="${kind}_build"
    build=${!build_var}
    args=("$model" "$threads" bench)
    if [[ -n $cpu_list ]]; then
        args+=("$cpu_list")
    fi
    if ! "$build/test_vision_cpu" "${args[@]}" >"$tmp/$kind.log" 2>&1; then
        cat "$tmp/$kind.log" >&2
        exit 1
    fi
    if ! grep -q "storage=$kind" "$tmp/$kind.log"; then
        echo "$kind build identity mismatch" >&2
        cat "$tmp/$kind.log" >&2
        exit 1
    fi
    grep 'CPU vision loaded' "$tmp/$kind.log" >"$tmp/$kind.load"
    grep '^footprint bytes:' "$tmp/$kind.log" >"$tmp/$kind.footprint"
    grep '^bench ' "$tmp/$kind.log" | sed -E 's/: [0-9.]+ ms digest=/ digest=/' >"$tmp/$kind.digest"
    if [[ $(wc -l <"$tmp/$kind.digest") -ne 12 ]]; then
        echo "$kind produced an incomplete digest set" >&2
        cat "$tmp/$kind.log" >&2
        exit 1
    fi
done

fp32_bytes=$(sed -n 's/^footprint bytes: actual=\([0-9][0-9]*\) expected=.*/\1/p' "$tmp/fp32.log")
bf16_bytes=$(sed -n 's/^footprint bytes: actual=\([0-9][0-9]*\) expected=.*/\1/p' "$tmp/bf16.log")
if [[ -z $fp32_bytes || -z $bf16_bytes || $fp32_bytes == "$bf16_bytes" ]]; then
    echo "FP32/BF16 footprint identities are missing or identical" >&2
    exit 1
fi

if ! diff -u "$tmp/fp32.digest" "$tmp/bf16.digest"; then
    echo "FP32/BF16 outputs differ" >&2
    exit 1
fi

args=("$model" "$threads" reference)
if [[ -n $cpu_list ]]; then
    args+=("$cpu_list")
fi
if ! "$bf16_build/test_vision_cpu" "${args[@]}" >"$tmp/bf16-reference.log" 2>&1; then
    cat "$tmp/bf16-reference.log" >&2
    exit 1
fi
if ! grep -qx 'SELFTEST PASS' "$tmp/bf16-reference.log"; then
    cat "$tmp/bf16-reference.log" >&2
    exit 1
fi

echo "vision_cpu_ab OK: 12 output digests match; bf16 reference SELFTEST PASS"
