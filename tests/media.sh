#!/usr/bin/env bash
# Run against a local server started with --media 320 --prefix --chunk 128.
# Use a short chunk to exercise feature insertion across prefill boundaries.
set -euo pipefail
url=http://127.0.0.1:${1:?usage: bash tests/media.sh PORT [MODEL_NAME]}/v1/chat/completions
model=${2:-fastmuse}
image() {
    local png
    png=$(ffmpeg -v error -f lavfi -i "color=c=$1:s=224x224" -frames:v 1 -f image2pipe -vcodec png - | base64 -w0)
    printf '{"type":"image_url","image_url":{"url":"data:image/png;base64,%s"}}' "$png"
}
check() {
    local response
    response=$(curl -fsS --max-time 60 "$url" -H 'Content-Type: application/json' --data-binary @- <<EOF
{"model":"$model","temperature":0,"reasoning_effort":"none","max_tokens":18,"messages":[{"role":"user","content":[$1,{"type":"text","text":"$2"}]}]}
EOF
    )
    if ! grep -Eiq '"content" *: *"[^"]*'"$3" <<<"$response"; then
        echo "Expected $3 in assistant content, got $response" >&2
        return 1
    fi
}
red=$(image red)
blue=$(image blue)
prompt='Which solid color fills this entire image? Answer only the English name of the color.'
# Identical text and image dimensions must not reuse the previous image.
check "$red" "$prompt" red
check "$blue" "$prompt" blue
check "$red,$blue" 'List the color of the first image then the second image. Answer with just the two color names.' 'red[^"]*blue'
echo "Single and paired image checks passed."
