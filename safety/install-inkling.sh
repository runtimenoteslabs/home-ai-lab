#!/usr/bin/env bash
# Swaps the second model: Inkling 2 Mini on port 8001 (share 0.36, 131k, FP8 KV cache, DSpark,
# reasoning effort medium by default) in place of Qwen3.6-35B-A3B. Qwen3.8-27B on port 8000 is unchanged.
# Run install-two-models.sh first; this replaces the model it added.
#   install:  sudo bash ~/ailab/safety/install-inkling.sh
#   undo:     sudo bash ~/ailab/safety/install-inkling.sh --undo   (back to Qwen3.6 on port 8001)
# Safe to re-run. Does not restart the 27B: its start check only changes which unit it waits for.
# Does not touch ssh, tailscaled or the other fail-safes. Qwen3.6's unit stays installed, disabled.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
U=YOUR_USER
H=/home/$U
S=$H/ailab/safety
V=$H/ailab/vllm
SD=/etc/systemd/system
ok() { printf '  [ok] %s\n' "$*"; }
stop_container() { docker ps --format '{{.Names}}' | grep -qx "$1" && docker stop -t 30 "$1" >/dev/null && ok "stopped container $1" || true; }
# The 27B's start check waits for whichever second model is loading; point it at one of them.
wait_for() {
  for f in "$S/ailab-vllm.service" "$SD/ailab-vllm.service"; do
    if [ -f "$f" ]; then sed -i -E "s#ailab-vllm-(qwen36|inkling):8001#ailab-vllm-$1:8001#" "$f"; fi
  done
  chown $U:$U "$S/ailab-vllm.service"
  systemctl daemon-reload
}

if [ "${1:-}" = "--undo" ]; then
  echo "Undo: Inkling off, Qwen3.6 back on port 8001"
  systemctl disable --now ailab-vllm-inkling.service >/dev/null 2>&1 || true
  stop_container vllm-inkling
  wait_for qwen36
  systemctl enable ailab-vllm-qwen36.service >/dev/null 2>&1
  systemctl start --no-block ailab-vllm-qwen36.service
  ok "ailab-vllm-qwen36 starting (~4 min)"
  exit 0
fi

echo "1. Back up the current units and scripts"
B=$S/backup-$(date +%Y%m%d-%H%M%S)
mkdir -p "$B"
for f in ailab-vllm.service ailab-vllm-qwen36.service ailab-vllm-inkling.service ailab-memwatch.service; do [ -f "$SD/$f" ] && cp -a "$SD/$f" "$B/"; done
cp -a "$V/qwen36-35b.sh" "$V/inkling-2-mini.sh" "$B/" 2>/dev/null || true
chown -R $U:$U "$B"
ok "$B"

echo "2. Check the files this needs"
grep -q 'ailab-vllm-inkling.service' "$S/ailab-memwatch.service" || { echo "  $S/ailab-memwatch.service doesn't list ailab-vllm-inkling.service; update the repo first"; exit 1; }
[ -f "$SD/ailab-vllm.service" ] || { echo "  ailab-vllm.service isn't installed; run install.sh first"; exit 1; }
[ -f "$S/ailab-vllm-inkling.service" ] && [ -f "$V/inkling-2-mini.sh" ] || { echo "  missing ailab-vllm-inkling.service or inkling-2-mini.sh"; exit 1; }
[ -f "$H/models/Inkling-2-Mini/model-00001-of-00001.safetensors" ] || { echo "  missing ~/models/Inkling-2-Mini"; exit 1; }
ok "files present"

echo "3. Stop Qwen3.6 (unit and any container started outside systemd) and any manual Inkling container"
systemctl disable --now ailab-vllm-qwen36.service >/dev/null 2>&1 || true
stop_container vllm-qwen36
stop_container vllm-inkling
ok "ailab-vllm-qwen36 $(systemctl is-active ailab-vllm-qwen36 2>/dev/null || true) / $(systemctl is-enabled ailab-vllm-qwen36 2>/dev/null || true)"

echo "4. Install the units (memwatch stops the 27B and either second model in an emergency)"
chmod 0755 "$S/vllm-precheck.sh" "$V/inkling-2-mini.sh"
for f in ailab-memwatch.service ailab-vllm-inkling.service; do
  install -m 0644 -o root -g root "$S/$f" "$SD/$f"
done
wait_for inkling
systemctl restart ailab-memwatch.service
sleep 2
ok "ailab-memwatch $(systemctl is-active ailab-memwatch), stops: $(systemctl show ailab-memwatch -p Environment --value)"
ok "ailab-vllm waits for: $(grep -o 'ailab-vllm-[a-z0-9]*:8001' "$SD/ailab-vllm.service")"

echo "5. Enable and start Inkling on port 8001 (waits for the 27B if it's loading; ~4-5 min to load)"
systemctl enable ailab-vllm-inkling.service >/dev/null 2>&1
systemctl start --no-block ailab-vllm-inkling.service
ok "ailab-vllm-inkling starting / $(systemctl is-enabled ailab-vllm-inkling)"

echo
echo "Check with:"
echo "  systemctl status ailab-vllm ailab-vllm-inkling"
echo "  journalctl -u ailab-vllm-inkling -f"
echo "  ailab-status"
