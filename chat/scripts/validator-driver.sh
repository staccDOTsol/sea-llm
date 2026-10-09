#!/usr/bin/env bash
# Run the sponsored chat driver on the custom-chain validator host, next to its
# RPC. Usage: [SEA_BLOCKS=1] chat/scripts/validator-driver.sh [packed|unpacked]
# SEA_BLOCKS=1 requires the v2 program (block accounts) to be deployed;
# SEA_BATCH=1 (with SEA_BLOCKS=1) requires the batch program (ops 20-26).
# Requires /opt/node (Node 24.21) and /root/sea-chat/driver-sponsor.json on the
# host. Running sessions resume from on-chain state after the restart.
set -euo pipefail
HOST=root@188.214.129.187
GENESIS=3E5sqjXQ2FKbGGEqmwbrhYwynrjUGwhNJUvQcU5t5q6P
PACKED=$([ "${1:-packed}" = packed ] && echo 1 || echo 0)
cd "$(dirname "$0")/.."
rsync -az --delete --exclude node_modules --exclude dist --exclude '*keypair*' --exclude '.env*' ./ "$HOST:/root/sea-chat/chat/"
ssh "$HOST" "set -e
systemctl stop sea-chat-driver 2>/dev/null || true
systemctl reset-failed sea-chat-driver 2>/dev/null || true
systemd-run --unit sea-chat-driver --working-directory=/root/sea-chat/chat \
  -E PATH=/opt/node/bin:/usr/bin:/bin -E NODE_ENV=production -E HOST=127.0.0.1 -E PORT=8788 \
  -E SEA_RPC_URL=http://127.0.0.1:8899 -E SEA_PUBLIC_RPC_URL=https://rpc-model.staccpad.fun \
  -E SEA_EXPECTED_GENESIS=$GENESIS -E SEA_RPC_RACE_URLS= -E SEA_INDEPENDENT_SLICES=1 \
  -E SEA_SESSION_DIRECTORY=/root/sea-chat/sessions -E SEA_SPONSOR_KEYPAIR=/root/sea-chat/driver-sponsor.json \
  -E SEA_STEP_COMMITMENT=processed -E SEA_LOCAL_POLL_MS=5 -E SEA_PACKED=$PACKED -E SEA_BLOCKS=${SEA_BLOCKS:-0} -E SEA_BATCH=${SEA_BATCH:-0} -E SEA_MAX_ACTIVE=${SEA_MAX_ACTIVE:-3} -E SEA_MAX_QUEUE=${SEA_MAX_QUEUE:-12} \
  /opt/node/bin/node --import tsx server.ts
sleep 8
curl -sS http://127.0.0.1:8788/api/health
journalctl -u sea-chat-driver --no-pager -n 5"
