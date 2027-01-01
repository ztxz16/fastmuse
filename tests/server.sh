#!/usr/bin/env bash
# Run against a freshly started server with --prefix --context 8192 --batch 4.
set -euo pipefail
base=http://127.0.0.1:$1
request() {
    curl -fsS --max-time 45 "$base/v1/chat/completions" -H 'Content-Type: application/json' \
        --data-binary "{\"model\":\"fastmuse\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"reasoning_effort\":\"none\",\"temperature\":0,\"max_tokens\":$2,\"stream\":$3}"
}
check_replay() {
    local result count cached first second
    result=$(request "$1" 6 false)
    count=$(sed -n 's/.*"prompt_tokens":\([0-9]*\).*/\1/p' <<<"$result")
    first=$(sed -n 's/.*"content":"\([^"]*\)".*/\1/p' <<<"$result")
    result=$(request "$1" 6 false)
    cached=$(sed -n 's/.*"cached_tokens":\([0-9]*\).*/\1/p' <<<"$result")
    second=$(sed -n 's/.*"content":"\([^"]*\)".*/\1/p' <<<"$result")
    [[ -n $count && -n $cached && $cached -eq $count && -n $first && $first = "$second" ]]
    echo "reused $cached of $count tokens; answer '$first'"
}
short='Compute 6 * 9. Give just the number.'
printf -v pad ' hi%.0s' {1..3850}
check_replay "$short"
check_replay "$pad $short"
check_replay "$short"
stream() {
    local response
    response=$(request "Count in order from $1 to 500." 64 true)
    grep -qF 'data: [DONE]' <<<"$response"
}
pids=()
for i in 1 2 3 4; do
    stream "$i" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
curl -fsS --max-time 5 "$base/metrics"
echo
