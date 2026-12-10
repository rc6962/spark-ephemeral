#!/bin/bash
# Idempotent Vast.ai DGX Spark container bootstrap script.
# Lives at /opt/spark/bin/bootstrap.sh so /workspace volume mounts never shadow it.
set -euo pipefail

mkdir -p /run
exec 9>/run/spark-bootstrap.lock
flock -n 9 || exit 0
if [ -f /run/spark-bootstrap.done ]; then
  exit 0
fi

STATE_DIR="/workspace/.spark-router-serving"
mkdir -p /workspace/models /workspace/engines "$STATE_DIR" \
  /workspace/.hf_home /workspace/.vllm_cache \
  /workspace/.cache/torchinductor /workspace/.cache/triton /workspace/.cache/huggingface

# Keep Vast's caddy, instance_portal, and tunnel_manager untouched; quiet noisy stock services.
if command -v supervisorctl >/dev/null 2>&1; then
  supervisorctl stop ray model-ui jupyter pyworker syncthing vllm >/dev/null 2>&1 || true
fi
for conf in ray model-ui jupyter pyworker syncthing vllm; do
  if [ -f "/etc/supervisor/conf.d/${conf}.conf" ]; then
    sed -i 's/^autostart=.*/autostart=false/' "/etc/supervisor/conf.d/${conf}.conf" 2>/dev/null || true
  fi
done

# Persist Bearer API key (from SPARK_API_KEY env var or generated on first boot)
if [ -n "${SPARK_API_KEY:-}" ]; then
  umask 077
  printf '%s\n' "$SPARK_API_KEY" > /workspace/.vllm_api_key
elif [ ! -s /workspace/.vllm_api_key ]; then
  umask 077
  python3 -c 'import secrets; print("sk-" + secrets.token_hex(24))' > /workspace/.vllm_api_key
fi
chmod 600 /workspace/.vllm_api_key

# Sync control-plane files from /opt/spark/serving into /workspace/.spark-router-serving
for f in models.json model_catalog.py evict.py pull_model.py spark-swapd.py spark-proxy.py start spark-watchdog.sh; do
  if [ -f "/opt/spark/serving/$f" ]; then
    cp -f "/opt/spark/serving/$f" "$STATE_DIR/$f"
  fi
done
chmod 700 "$STATE_DIR/start" "$STATE_DIR/spark-watchdog.sh"
ln -sfn "$STATE_DIR/evict.py" /workspace/evict.py

# Link pre-baked engines/recipes into /workspace without clobbering existing dirs
if [ -d /opt/spark/engines ]; then
  for d in /opt/spark/engines/*; do
    [ -e "$d" ] || continue
    base="$(basename "$d")"
    [ -e "/workspace/engines/$base" ] || ln -sfn "$d" "/workspace/engines/$base"
  done
fi
if [ -d /opt/spark/recipes ] && [ ! -e /workspace/recipes ]; then
  ln -sfn /opt/spark/recipes /workspace/recipes
fi

# Persist non-secret environment defaults for child processes
touch /workspace/.env
for kv in \
  "HF_HOME=/workspace/.hf_home" \
  "HF_HUB_ENABLE_HF_TRANSFER=1" \
  "VLLM_CACHE_ROOT=/workspace/.vllm_cache" \
  "TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor" \
  "TRITON_CACHE_DIR=/workspace/.cache/triton" \
  "VLLM_SERVER_DEV_MODE=1"
do
  k="${kv%%=*}"
  if grep -q "^${k}=" /workspace/.env; then
    sed -i "s|^${k}=.*|${kv}|" /workspace/.env
  else
    echo "$kv" >> /workspace/.env
  fi
done
if [ -n "${HF_TOKEN:-}" ]; then
  if grep -q "^HF_TOKEN=" /workspace/.env; then
    sed -i "s|^HF_TOKEN=.*|HF_TOKEN=${HF_TOKEN}|" /workspace/.env
  else
    echo "HF_TOKEN=${HF_TOKEN}" >> /workspace/.env
  fi
fi
chmod 600 /workspace/.env

sysctl -w vm.swappiness=1 >/dev/null 2>&1 || true

# Start drained until SPARK_BOOT_MODEL or /swap triggers a load
if [ ! -f "$STATE_DIR/model" ]; then
  echo "none" > "$STATE_DIR/model"
fi
date +%s > "$STATE_DIR/drained"

if [ -n "${SPARK_RPC_PEERS:-}" ]; then
  printf '%s' "$SPARK_RPC_PEERS" > "$STATE_DIR/rpc_peers"
fi

# Install supervisor definitions & bring up control plane
cp -f /opt/spark/supervisor/spark-control.conf /etc/supervisor/conf.d/spark-control.conf
if command -v supervisorctl >/dev/null 2>&1; then
  supervisorctl reread >/dev/null 2>&1 || true
  supervisorctl update >/dev/null 2>&1 || true
  supervisorctl restart spark-swapd spark-watchdog >/dev/null 2>&1 || \
    supervisorctl start spark-swapd spark-watchdog >/dev/null 2>&1 || true
fi

# Worker mode for 2x Spark RPC clusters
if [ "${SPARK_RPC_ROLE:-}" = "worker" ]; then
  echo "rpc-worker" > "$STATE_DIR/model"
  rm -f "$STATE_DIR/drained"
  supervisorctl start spark-rpc-worker >/dev/null 2>&1 || true
  touch /run/spark-bootstrap.done
  exit 0
fi

# Optional auto-boot model pull + start via spark-swapd
if [ -n "${SPARK_BOOT_MODEL:-}" ]; then
  KEY="$(cat /workspace/.vllm_api_key)"
  for _ in $(seq 1 20); do
    if curl -sf -H "Authorization: Bearer $KEY" http://127.0.0.1:18010/health >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  PAYLOAD="$(python3 -c 'import json, os; print(json.dumps({"model": os.environ["SPARK_BOOT_MODEL"], "auto_pull": True, "timeout_s": int(os.environ.get("SPARK_BOOT_TIMEOUT", "1200")), "rpc_peers": os.environ.get("SPARK_RPC_PEERS", "") or None}))')"
  setsid nohup curl -sS -m 1250 -X POST \
    -H "Authorization: Bearer $KEY" \
    -H "Content-Type: application/json" \
    -d "$PAYLOAD" \
    http://127.0.0.1:18010/swap > "$STATE_DIR/autoboot.log" 2>&1 < /dev/null &
fi

touch /run/spark-bootstrap.done
