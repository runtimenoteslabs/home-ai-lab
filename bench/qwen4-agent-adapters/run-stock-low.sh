#!/usr/bin/env bash
# Control run: stock Qwen4 at low effort, 10 reps x 12 jobs, on the same server config as run-bench.sh.
# One nohup chain with no LLM in the loop: stop production, start the test server, run, analyse, restore.
set -uo pipefail
cd "$(dirname "$0")"
KEY=$(grep '^VLLM_API_KEY=' "$HOME/ailab/vllm/env" | cut -d= -f2-)
export VLLM_API_KEY="$KEY"
OUT="$PWD/results/stock-low"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
wait_ready() {  # url timeout_s
  local t0; t0=$(date +%s)
  until curl -sf -H "Authorization: Bearer $KEY" "$1/v1/models" >/dev/null; do
    sleep 10
    if [ $(( $(date +%s) - t0 )) -gt "$2" ]; then return 1; fi
  done
}
restore() {
  log "restore: stopping test server"
  docker stop vllm-qwen4-r >/dev/null 2>&1 || true
  PROFILE=mtp ../../vllm/qwen4-35b-a3b.sh 2>&1 | tail -1
  if wait_ready http://TAILSCALE_IP:8001 1500; then log "production qwen4 ready"; else log "ERROR production qwen4 not ready"; fi
  docker start vllm-qwen38-27b >/dev/null
  if wait_ready http://TAILSCALE_IP:8000 1500; then log "27B ready"; else log "ERROR 27B not ready"; fi
  docker ps --format '{{.Names}} {{.Status}}'
  log "RESTORE DONE"
}
log "STOCK-LOW start (qh2 $(sha256sum qh2.py | cut -c1-12), hermes $(sha256sum hermes_prompt.json | cut -c1-12))"
docker stop vllm-qwen4 vllm-qwen38-27b
sleep 3
SPEC=mtp ./run-qwen4-adapters.sh 2>&1 | tail -1
if ! wait_ready http://127.0.0.1:8001 1500; then log "ERROR test server not ready"; restore; exit 1; fi
log "test server ready"
mkdir -p "$OUT"
python3 -I qh2.py --block --base-url http://127.0.0.1:8001/v1 --hermes hermes_prompt.json \
  --arms stock-low:qwen4-35b-a3b:low:10 --out "$OUT"
docker logs -t vllm-qwen4-r > "$OUT/server.log" 2>&1
python3 -I qh2.py --analyze "$OUT" --stock stock-low --server-log "$OUT/server.log" > /dev/null
if [[ -s "$OUT/invalid.json" ]]; then
  log "redo: $(cat "$OUT/invalid.json")"
  python3 -I qh2.py --block --base-url http://127.0.0.1:8001/v1 --hermes hermes_prompt.json \
    --arms stock-low:qwen4-35b-a3b:low:10 --out "$OUT" --redo "$OUT/invalid.json"
  docker logs -t vllm-qwen4-r > "$OUT/server.log" 2>&1
  rm -f "$OUT/invalid.json"
  python3 -I qh2.py --analyze "$OUT" --stock stock-low --server-log "$OUT/server.log" > /dev/null
fi
log "STOCK-LOW runs done"
restore
log "STOCK-LOW COMPLETE"
