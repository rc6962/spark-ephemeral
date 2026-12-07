#!/bin/bash
# Option 2 helper: Harvest pre-compiled sm_121 engines from Vast instance 64190494
# once Vast.ai billing is topped up, then build & push the harvested GHCR image.
set -euo pipefail

INSTANCE_ID="${SPARK_INSTANCE_ID:-64190494}"
BASE_IMAGE="${BASE_IMAGE:-ghcr.io/rc6962/spark-ephemeral:base}"
OUT_IMAGE="${OUT_IMAGE:-ghcr.io/rc6962/spark-ephemeral:latest}"
DO_BENCH="${DO_BENCH:-0}"

echo "=== 1. Checking Vast.ai billing status ==="
CAN_PAY="$(vastai show user --raw | python3 -c "import sys,json; u=json.load(sys.stdin); print('1' if u.get('can_pay') else '0')")"
if [ "$CAN_PAY" != "1" ]; then
  echo "ERROR: Vast.ai account can_pay is false. Top up credit before running harvest." >&2
  exit 1
fi

echo "=== 2. Waking instance $INSTANCE_ID ==="
python3 ~/sparkctl.py --instance "$INSTANCE_ID" wake --model qwen27 --timeout 900

CONN_JSON="$(python3 ~/sparkctl.py --instance "$INSTANCE_ID" status)"
IP="$(printf '%s' "$CONN_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin)['vast']['public_ip'])")"
SSH_PORT="$(printf '%s' "$CONN_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin)['vast']['ssh_port'])")"
echo "Connected: root@${IP}:${SSH_PORT}"

echo "=== 3. Applying mimo TORCH_EXTENSIONS_DIR fix on $INSTANCE_ID ==="
ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${IP}" bash -s <<'REMOTE_PATCH'
set -euo pipefail
START_FILE="/workspace/.spark-router-serving/start"
cp -a "$START_FILE" "${START_FILE}.bak-harvest"
if ! grep -q "TORCH_EXTENSIONS_DIR=/workspace/engines/kyojin-main/.torch_extensions" "$START_FILE"; then
  python3 - "$START_FILE" <<'PY'
import sys
p = sys.argv[1]
txt = open(p).read()
needle = '  mimo|mimo-batch2)\n'
insert = (
    '  mimo|mimo-batch2)\n'
    '    export TORCH_EXTENSIONS_DIR=/workspace/engines/kyojin-main/.torch_extensions\n'
    '    export CPATH="/workspace/engines/kyojin-main/venv/lib/python3.12/site-packages/nvidia/cu13/include:${CPATH:-}"\n'
)
assert needle in txt, "mimo branch not found"
open(p, "w").write(txt.replace(needle, insert, 1))
PY
fi
REMOTE_PATCH

if [ "$DO_BENCH" = "1" ]; then
  echo "=== 4. Running mimo swap + benchmark + 2048-token probe ==="
  python3 ~/sparkctl.py --instance "$INSTANCE_ID" swap --model mimo --timeout 900
  ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${IP}" \
    "python3 /workspace/.spark-router-serving/bench.py --concurrencies 1,2,4,8 && python3 /workspace/.spark-router-serving/ablit_probe.py --max-tokens 2048 --tag mimo-2048 --concurrency 2"
fi

echo "=== 5. Packaging clean engine archive on $INSTANCE_ID (excluding keys/weights) ==="
ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${IP}" bash -s <<'REMOTE_TAR'
set -euo pipefail
mkdir -p /workspace/.harvest
tar -czf /workspace/.harvest/engines-64190494.tar.gz \
  --exclude='*.vllm_api_key' \
  --exclude='.env' \
  --exclude='*.key' \
  --exclude='*/__pycache__/*' \
  --exclude='*.incomplete' \
  -C /workspace \
  engines/qwen4exp-tabby \
  engines/kyojin-main \
  engines/maya \
  engines/tabbyAPI \
  recipes \
  llama
ls -lh /workspace/.harvest/engines-64190494.tar.gz
REMOTE_TAR

echo "=== 6. Checking if Docker buildx is available on $INSTANCE_ID ==="
HAS_DOCKER="$(ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${IP}" "command -v docker >/dev/null 2>&1 && echo 1 || echo 0")"
if [ "$HAS_DOCKER" = "1" ]; then
  scp -o StrictHostKeyChecking=no -P "$SSH_PORT" \
    "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/Dockerfile.harvest" \
    "root@${IP}:/workspace/.harvest/Dockerfile.harvest"
  echo "Ready to build & push on $INSTANCE_ID:"
  echo "  ssh -p $SSH_PORT root@$IP 'cd /workspace/.harvest && docker build -f Dockerfile.harvest --build-arg BASE_IMAGE=$BASE_IMAGE -t $OUT_IMAGE . && docker push $OUT_IMAGE'"
else
  echo "Docker daemon not present inside Vast container $INSTANCE_ID."
  echo "Archive is staged at /workspace/.harvest/engines-64190494.tar.gz on $IP:$SSH_PORT."
  echo "Copy it to a build host (or release asset) and run:"
  echo "  docker build -f Dockerfile.harvest --build-arg BASE_IMAGE=$BASE_IMAGE -t $OUT_IMAGE ."
fi
