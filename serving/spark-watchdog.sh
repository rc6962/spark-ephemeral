#!/bin/bash
# spark-watchdog: keeps the model serving; respects drained/swapping/pulling/build guards.
set -uo pipefail
STATE_DIR="${SPARK_STATE_DIR:-/workspace/.spark-router-serving}"
KEY="$(cat /workspace/.vllm_api_key)"
ALERT="$STATE_DIR/alerts.log"
SWAPPING="$STATE_DIR/swapping"
DRAINED="$STATE_DIR/drained"
PULL_STATUS="$STATE_DIR/pull_status.json"
LAST_ALERT_TS=0
LAST_ALERT_MSG=""

PY_BIN="/venv/main/bin/python"
[ -x "$PY_BIN" ] || PY_BIN="python3"

floor_for() {
  case "$1" in
    qwen27) echo 35 ;;
    qwen4|qwen4-gguf) echo 40 ;;
    fnext) echo 65 ;;
    nemo) echo 80 ;;
    hy4) echo 60 ;;
    glm) echo 100 ;;
    mimo) echo 100 ;;
    mimo-batch2) echo 102 ;;
    ds1017-staccs) echo 105 ;;
    glm53-full|ds1017-abiray|ds1017-atomic) echo 95 ;;
    co:qwen27+fnext) echo 90 ;;
    *) echo 45 ;;
  esac
}

swapping_active() {
  [ -f "$SWAPPING" ] || return 1
  "$PY_BIN" - "$SWAPPING" <<'PY' 2>/dev/null
import json, os, sys, time
try:
    d = json.load(open(sys.argv[1]))
    pid = int(d.get("pid", 0))
    age = time.time() - float(d.get("ts", 0))
    os.kill(pid, 0)
    sys.exit(0 if age < 1200 else 1)
except Exception:
    sys.exit(1)
PY
}

pulling_active() {
  [ -f "$PULL_STATUS" ] || return 1
  "$PY_BIN" - "$PULL_STATUS" <<'PY' 2>/dev/null
import json, sys, time
try:
    d = json.load(open(sys.argv[1]))
    if d.get("state") == "pulling":
        age = time.time() - float(d.get("started_at", 0))
        sys.exit(0 if age < 1800 else 1)
    sys.exit(1)
except Exception:
    sys.exit(1)
PY
}

while sleep 60; do
  [ -f "$DRAINED" ] && continue
  swapping_active && continue
  pulling_active && continue

  MODE="$(tr -d ' \n\r' < "$STATE_DIR/model" 2>/dev/null || echo "")"
  [ -z "$MODE" ] && continue
  [ "$MODE" = "rpc-worker" ] && continue

  SUP="$(supervisorctl status spark-router-model 2>/dev/null || true)"
  NOW="$(date -Is)"

  if echo "$SUP" | grep -q RUNNING; then
    H="$(curl -s -m 6 -H "Authorization: Bearer $KEY" http://127.0.0.1:18000/v1/models | head -c 100 || true)"
    if echo "$H" | grep -q '"data"'; then
      touch "$STATE_DIR/.healthy"
      LAST_ALERT_MSG=""
      continue
    fi
    continue
  fi

  if pgrep -x nvcc >/dev/null || pgrep -x ninja >/dev/null || pgrep -x cc1plus >/dev/null || pgrep -x cicc >/dev/null; then
    echo "$NOW build active; not restarting model (guard)" >> "$ALERT"
    continue
  fi

  [ -f /workspace/evict.py ] && "$PY_BIN" /workspace/evict.py /workspace/models >/dev/null 2>&1 || true

  FREE="$("$PY_BIN" - <<'PY' 2>/dev/null || echo -1
import ctypes
c = ctypes.CDLL('libcuda.so.1')
c.cuInit(0)
dev = ctypes.c_int(); c.cuDeviceGet(ctypes.byref(dev), 0)
ctx = ctypes.c_void_p()
c.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
free = ctypes.c_size_t(); total = ctypes.c_size_t()
c.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
print(f"{free.value / 2**30:.2f}")
PY
  )"
  NEED="$(floor_for "$MODE")"
  OK="$("$PY_BIN" -c "f=float('$FREE'); n=float('$NEED'); print(1 if f >= n else 0)" 2>/dev/null || echo 0)"

  if [ "$OK" != "1" ]; then
    NOW_EPOCH="$(date +%s)"
    MSG="engine down AND cuda_free=${FREE}GB < ${NEED}GB ($MODE) - LEAK/PRESSURE"
    if [ "$MSG" != "$LAST_ALERT_MSG" ] || [ $((NOW_EPOCH - LAST_ALERT_TS)) -ge 900 ]; then
      echo "$NOW $MSG" >> "$ALERT"
      LAST_ALERT_MSG="$MSG"
      LAST_ALERT_TS=$NOW_EPOCH
    fi
    continue
  fi

  echo "$NOW engine down (cuda_free=${FREE}GB >= ${NEED}GB), restarting $MODE" >> "$ALERT"
  if [[ "$MODE" == co:* ]]; then
    supervisorctl start spark-router-model spark-router-model-2 spark-router-proxy >/dev/null 2>&1 || true
  else
    supervisorctl start spark-router-model >/dev/null 2>&1 || true
  fi
done
