#!/bin/bash
# Idempotent Lium pod bootstrap script invoked over SSH by liumctl.py.
# Lives at /opt/spark/bin/lium-bootstrap.sh so /workspace mounts never shadow it.
set -euo pipefail

export PATH="/opt/spark/bin:/usr/local/cuda/bin:${PATH}"

STATE_DIR="/workspace/.spark-router-serving"
mkdir -p /workspace/models /workspace/engines "$STATE_DIR" \
  /workspace/.hf_home /workspace/.vllm_cache /workspace/.tailscale \
  /workspace/.cache/torchinductor /workspace/.cache/triton /workspace/.cache/huggingface \
  /var/run/tailscale

# Sync control-plane files from /opt/spark/serving into /workspace/.spark-router-serving
if [ -d /opt/spark/serving ]; then
  for f in /opt/spark/serving/*; do
    [ -f "$f" ] || continue
    cp -f "$f" "$STATE_DIR/$(basename "$f")"
  done
fi
[ -f "$STATE_DIR/start" ] && chmod 700 "$STATE_DIR/start"
[ -f "$STATE_DIR/spark-watchdog.sh" ] && chmod 700 "$STATE_DIR/spark-watchdog.sh"
[ -f "$STATE_DIR/evict.py" ] && ln -sfn "$STATE_DIR/evict.py" /workspace/evict.py

# Link pre-baked engines into /workspace/engines without clobbering existing dirs
if [ -d /opt/spark/engines ]; then
  for d in /opt/spark/engines/*; do
    [ -e "$d" ] || continue
    base="$(basename "$d")"
    [ -e "/workspace/engines/$base" ] || ln -sfn "$d" "/workspace/engines/$base"
  done
fi

# Ensure Bearer API key exists with 0600 permissions
if [ -n "${SPARK_API_KEY:-}" ]; then
  (
    umask 077
    printf '%s\n' "$SPARK_API_KEY" > /workspace/.vllm_api_key
  )
elif [ ! -s /workspace/.vllm_api_key ]; then
  (
    umask 077
    python3 -c 'import secrets; print("sk-" + secrets.token_hex(24))' > /workspace/.vllm_api_key
  )
fi
chmod 600 /workspace/.vllm_api_key

# Ensure /workspace/.env exists (0600) and upsert non-secret defaults only if absent
(
  umask 077
  touch /workspace/.env
  if [ -s /workspace/.env ] && [ -n "$(tail -c 1 /workspace/.env)" ]; then
    printf '\n' >> /workspace/.env
  fi
  for kv in \
    "HF_HOME=/workspace/.hf_home" \
    "HF_XET_HIGH_PERFORMANCE=1" \
    "HF_HUB_ENABLE_HF_TRANSFER=1" \
    "VLLM_CACHE_ROOT=/workspace/.vllm_cache" \
    "TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor" \
    "TRITON_CACHE_DIR=/workspace/.cache/triton" \
    "SPARK_PROCESS_MANAGER=direct" \
    "SPARK_BIND_HOST=0.0.0.0"
  do
    k="${kv%%=*}"
    if ! grep -qE "^(export[[:space:]]+)?${k}=" /workspace/.env; then
      printf '%s\n' "$kv" >> /workspace/.env
    fi
  done
)
chmod 600 /workspace/.env

set -a
source /workspace/.env
set +a

sysctl -w vm.swappiness=1 >/dev/null 2>&1 || true

# Start tailscaled cleanly (kernel TUN when available, else userspace networking)
if command -v tailscaled >/dev/null 2>&1; then
  TS_MODE="$(tr -d ' \t\r\n' < /workspace/.tailscale/mode 2>/dev/null || echo "")"
  if ! pgrep -x tailscaled >/dev/null 2>&1; then
    rm -f /var/run/tailscale/tailscaled.sock
    if [ -c /dev/net/tun ] && python3 -c "import os; fd=os.open('/dev/net/tun', os.O_RDWR); os.close(fd)" 2>/dev/null; then
      TS_MODE="kernel"
      setsid nohup tailscaled \
        --state=/workspace/.tailscale/tailscaled.state \
        --socket=/var/run/tailscale/tailscaled.sock \
        > /workspace/.tailscale/tailscaled.log 2>&1 < /dev/null &
      for _ in $(seq 1 6); do
        if [ -S /var/run/tailscale/tailscaled.sock ] && pgrep -x tailscaled >/dev/null 2>&1; then
          break
        fi
        pgrep -x tailscaled >/dev/null 2>&1 || break
        sleep 0.5
      done
      if ! pgrep -x tailscaled >/dev/null 2>&1 || [ ! -S /var/run/tailscale/tailscaled.sock ]; then
        pkill -x tailscaled 2>/dev/null || true
        rm -f /var/run/tailscale/tailscaled.sock
        TS_MODE="userspace"
        setsid nohup tailscaled \
          --tun=userspace-networking \
          --state=/workspace/.tailscale/tailscaled.state \
          --socket=/var/run/tailscale/tailscaled.sock \
          >> /workspace/.tailscale/tailscaled.log 2>&1 < /dev/null &
      fi
    else
      TS_MODE="userspace"
      setsid nohup tailscaled \
        --tun=userspace-networking \
        --state=/workspace/.tailscale/tailscaled.state \
        --socket=/var/run/tailscale/tailscaled.sock \
        > /workspace/.tailscale/tailscaled.log 2>&1 < /dev/null &
    fi
    printf '%s\n' "$TS_MODE" > /workspace/.tailscale/mode
    for _ in $(seq 1 16); do
      [ -S /var/run/tailscale/tailscaled.sock ] && break
      sleep 0.5
    done
  elif [ -z "$TS_MODE" ]; then
    if ps -eo args= | grep -q 'tailscaled.*userspace-networking'; then
      TS_MODE="userspace"
    else
      TS_MODE="kernel"
    fi
    printf '%s\n' "$TS_MODE" > /workspace/.tailscale/mode
  fi

  if [ -n "${TAILSCALE_AUTHKEY:-}" ]; then
    timeout 45 tailscale --socket=/var/run/tailscale/tailscaled.sock up \
      --authkey="$TAILSCALE_AUTHKEY" \
      --hostname="${SPARK_TS_HOSTNAME:-lium-spark}" \
      --accept-dns=false || echo "WARN: tailscale up failed" >&2
    if [ "$TS_MODE" = "userspace" ]; then
      tailscale --socket=/var/run/tailscale/tailscaled.sock serve --bg --tcp=18000 tcp://127.0.0.1:18000 || true
      tailscale --socket=/var/run/tailscale/tailscaled.sock serve --bg --tcp=18010 tcp://127.0.0.1:18010 || true
    fi
  fi
fi

# Determine Python binary for control plane
PY_BIN=""
for cand in /opt/spark/venvs/vllm/bin/python /venv/main/bin/python; do
  if [ -x "$cand" ]; then
    PY_BIN="$cand"
    break
  fi
done
if [ -z "$PY_BIN" ]; then
  PY_BIN="$(command -v python3)"
fi

if [ ! -f "$STATE_DIR/model" ]; then
  echo "none" > "$STATE_DIR/model"
fi

# Ensure spark-swapd.py is running and healthy
KEY="$(tr -d ' \t\r\n' < /workspace/.vllm_api_key)"
if ! curl -sf -m 3 -H "Authorization: Bearer $KEY" http://127.0.0.1:18010/health >/dev/null 2>&1; then
  if [ -f "$STATE_DIR/swapd.pid" ]; then
    OLD_PID="$(tr -d ' \t\r\n' < "$STATE_DIR/swapd.pid" || true)"
    if [ -n "$OLD_PID" ]; then
      kill "$OLD_PID" 2>/dev/null || true
      sleep 0.5
      kill -9 "$OLD_PID" 2>/dev/null || true
    fi
    rm -f "$STATE_DIR/swapd.pid"
  fi
  pkill -f '/workspace/.spark-router-serving/spark-swapd\.py' 2>/dev/null || true
  for _ in $(seq 1 10); do
    pgrep -f '/workspace/.spark-router-serving/spark-swapd\.py' >/dev/null 2>&1 || break
    sleep 0.3
  done

  (
    cd "$STATE_DIR"
    exec setsid nohup "$PY_BIN" "$STATE_DIR/spark-swapd.py" > "$STATE_DIR/swapd.log" 2>&1 < /dev/null
  ) &
  echo "$!" > "$STATE_DIR/swapd.pid"
fi

READY=0
for _ in $(seq 1 15); do
  if curl -sf -m 3 -H "Authorization: Bearer $KEY" http://127.0.0.1:18010/health >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [ "$READY" != "1" ]; then
  echo "ERROR: spark-swapd failed to become healthy within 15s" >&2
  tail -n 50 "$STATE_DIR/swapd.log" >&2 || true
  exit 1
fi
