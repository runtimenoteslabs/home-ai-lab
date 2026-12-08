#!/usr/bin/env bash
# Main benchmark run, under nohup with no LLM in the loop. Needs run-qwen4-adapters.sh up on 127.0.0.1:8001.
#   1. interleaved block: stock and rdsm-rl at high and low effort x 12 jobs x 10 reps,
#      plus harness-hub at xhigh x 12 jobs x 5 reps (futility stop after rep 2)
#   2. validity from the server's own log; invalid runs are redone (up to 2 passes)
#   3. first-turn probe on impl-rate-limiter: 200 requests per arm, harness-hub capped at 1800 s
#   4. analysis -> $OUT/report.md
set -uo pipefail
cd "$(dirname "$0")"
export VLLM_API_KEY
VLLM_API_KEY=$(grep '^VLLM_API_KEY=' "$HOME/ailab/vllm/env" | cut -d= -f2-)
OUT="$PWD/results/run"
BASE="http://127.0.0.1:8001/v1"
ARMS="stock-high:qwen4-35b-a3b:high:10,rdsm-rl-low:rdsm-rl:low:10,rdsm-rl-high:rdsm-rl:high:10,harness-hub-xhigh:harness-hub:xhigh:5"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
dump_and_analyze() {
  docker logs -t vllm-qwen4-r > "$OUT/server.log" 2>&1
  rm -f "$OUT/invalid.json"
  python3 -I qh2.py --analyze "$OUT" --stock stock-high --server-log "$OUT/server.log" > /dev/null
}
mkdir -p "$OUT"
log "BENCH start (qh2 $(sha256sum qh2.py | cut -c1-12), hermes $(sha256sum hermes_prompt.json | cut -c1-12))"
python3 -I qh2.py --block --base-url "$BASE" --hermes hermes_prompt.json --arms "$ARMS" --out "$OUT" \
  --futility harness-hub-xhigh:stock-high:2
dump_and_analyze
for pass in 1 2; do
  if [[ -s "$OUT/invalid.json" ]]; then
    log "redo pass $pass: $(cat "$OUT/invalid.json")"
    python3 -I qh2.py --block --base-url "$BASE" --hermes hermes_prompt.json --arms "$ARMS" --out "$OUT" \
      --redo "$OUT/invalid.json"
    dump_and_analyze
  fi
done
log "PROBE start"
python3 -I qh2.py --probe 200 --probe-job impl-rate-limiter --base-url "$BASE" --hermes hermes_prompt.json \
  --arms "$ARMS" --out "$OUT" --probe-caps harness-hub-xhigh:1800
dump_and_analyze
log "BENCH COMPLETE"
