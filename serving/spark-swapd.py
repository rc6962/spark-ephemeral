"""spark-swapd v4: hardened model pull, swap, co-residency, RPC & lifecycle API for DGX Spark."""
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from model_catalog import CO_PROFILES, FLOOR_GB, MODELS, SINGLE_VALID, VALID_MODELS, active_models_for
from pull_model import is_model_complete, pull_model

STATE_DIR = os.environ.get("SPARK_STATE_DIR", "/workspace/.spark-router-serving")
KEY_FILE = os.environ.get("SPARK_KEY_FILE", "/workspace/.vllm_api_key")
PORT = int(os.environ.get("SPARK_SWAPD_PORT", "18010"))
HEALTH_URL = "http://127.0.0.1:18000/v1/models"
SWAPPING_FILE = os.path.join(STATE_DIR, "swapping")
DRAINED_FILE = os.path.join(STATE_DIR, "drained")
MODEL_FILE = os.path.join(STATE_DIR, "model")
PULL_STATUS_FILE = os.path.join(STATE_DIR, "pull_status.json")
LAST_ACTIVITY_FILE = os.path.join(STATE_DIR, "last_activity")
RPC_PEERS_FILE = os.path.join(STATE_DIR, "rpc_peers")

OP_LOCK = threading.Lock()
SWAP_TARGET = None
PULL_THREAD = None
PULL_TARGET = None


def read_key():
    if os.path.exists(KEY_FILE):
        return open(KEY_FILE, "r", encoding="utf-8").read().strip()
    return os.environ.get("SPARK_API_KEY", "").strip()


KEY = read_key()


def sh(cmd, timeout=90):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def python_bin():
    for cand in ("/venv/main/bin/python", "/opt/sys-venv/bin/python", "python3"):
        if cand == "python3" or os.path.exists(cand):
            return cand
    return "python3"


PY_BIN = python_bin()


def evict_all():
    evict_script = "/workspace/evict.py" if os.path.exists("/workspace/evict.py") else "/opt/spark/serving/evict.py"
    sh(f"{PY_BIN} {evict_script} /workspace/models >/dev/null 2>&1 || true", timeout=120)


def touch_activity():
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = LAST_ACTIVITY_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(str(time.time()))
    os.replace(tmp, LAST_ACTIVITY_FILE)


def get_last_activity_ts():
    try:
        return float(open(LAST_ACTIVITY_FILE, "r", encoding="utf-8").read().strip())
    except Exception:
        return None


def get_rpc_peers():
    try:
        v = open(RPC_PEERS_FILE, "r", encoding="utf-8").read().strip()
        if v:
            return v
    except Exception:
        pass
    return os.environ.get("SPARK_RPC_PEERS", "").strip()


def set_rpc_peers(peers):
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = RPC_PEERS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write((peers or "").strip())
    os.replace(tmp, RPC_PEERS_FILE)


def read_pull_status():
    try:
        return json.load(open(PULL_STATUS_FILE, "r", encoding="utf-8"))
    except Exception:
        return None


def cuda_free_gb():
    _, out, _ = sh(
        f"{PY_BIN} - <<'EOF'\n"
        "try:\n"
        "    import ctypes\n"
        "    c = ctypes.CDLL('libcuda.so.1')\n"
        "    free = ctypes.c_size_t(); total = ctypes.c_size_t()\n"
        "    c.cuInit(0)\n"
        "    dev = ctypes.c_int()\n"
        "    c.cuDeviceGet(ctypes.byref(dev), 0)\n"
        "    ctx = ctypes.c_void_p()\n"
        "    c.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)\n"
        "    c.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))\n"
        "    print(round(free.value / 2**30, 2))\n"
        "except Exception:\n"
        "    print(-1)\n"
        "EOF",
        timeout=30,
    )
    try:
        return float(out.splitlines()[-1])
    except Exception:
        return -1.0


def mem_info():
    _, out, _ = sh("free -g | sed -n 2p")
    parts = out.split()
    if len(parts) < 7:
        return {}
    return {
        "total_gb": int(parts[1]),
        "used_gb": int(parts[2]),
        "free_gb": int(parts[3]),
        "avail_gb": int(parts[6]),
    }


def build_running():
    _, out, _ = sh("pgrep -x 'nvcc|cc1plus|cicc|ninja' | wc -l")
    try:
        return int(out.splitlines()[0] or 0) > 0
    except Exception:
        return False


def probe_url(url):
    _, out, _ = sh(f"curl -s -m 4 -H 'Authorization: Bearer {KEY}' {url} | head -c 160")
    return '"data"' in out or '"id"' in out


def current_model():
    try:
        return open(MODEL_FILE, "r", encoding="utf-8").read().strip()
    except Exception:
        return "?"


def supervisor_map():
    _, out, _ = sh(
        "supervisorctl status spark-router-model spark-router-model-2 spark-router-proxy spark-rpc-worker 2>/dev/null || true"
    )
    res = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            res[parts[0]] = parts[1]
    return res


def is_serving(m):
    if m in CO_PROFILES:
        return (
            probe_url(HEALTH_URL)
            and probe_url("http://127.0.0.1:18001/v1/models")
            and probe_url("http://127.0.0.1:18002/v1/models")
        )
    if m == "rpc-worker":
        return supervisor_map().get("spark-rpc-worker") == "RUNNING"
    return probe_url(HEALTH_URL)


def stop_inference():
    sh("supervisorctl stop spark-router-model spark-router-model-2 spark-router-proxy 2>/dev/null || true", timeout=100)
    sh(
        "pkill -9 -f 'vllm serve|VLLM::EngineCore|VLLM::Worker|llama-server|tabbyAPI|serve\\.server|maya-hy4f|sglang|ds4|spark-proxy\\.py' 2>/dev/null || true",
        timeout=15,
    )
    sh("/venv/main/bin/ray stop --force 2>/dev/null || true", timeout=20)
    for _ in range(10):
        _, out, _ = sh(
            "pgrep -f 'vllm serve|VLLM::EngineCore|VLLM::Worker|llama-server|tabbyAPI|serve\\.server|maya-hy4f|sglang|ds4' || true"
        )
        if not out:
            break
        time.sleep(1)
    evict_all()


def drain():
    if not OP_LOCK.acquire(blocking=False):
        return 409, {"error": "swap_in_progress", "target": SWAP_TARGET}
    try:
        os.makedirs(STATE_DIR, exist_ok=True)
        with open(DRAINED_FILE, "w", encoding="utf-8") as f:
            f.write(str(int(time.time())))
        stop_inference()
        sh("sync || true")
        return 200, {
            "status": "drained",
            "drained": True,
            "mem": mem_info(),
            "cuda_free_gb": cuda_free_gb(),
        }
    finally:
        OP_LOCK.release()


def write_swapping(target):
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = SWAPPING_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"target": target, "pid": os.getpid(), "ts": time.time()}, f)
    os.replace(tmp, SWAPPING_FILE)


def clear_swapping():
    try:
        os.remove(SWAPPING_FILE)
    except FileNotFoundError:
        pass


def start_background_pull(model):
    global PULL_THREAD, PULL_TARGET
    if model not in VALID_MODELS:
        return 400, {"error": "invalid model", "valid": sorted(VALID_MODELS)}
    if PULL_THREAD and PULL_THREAD.is_alive():
        return 409, {"error": "pull_in_progress", "target": PULL_TARGET}

    PULL_TARGET = model

    def _runner():
        global PULL_TARGET
        try:
            pull_model(model, force=False)
        finally:
            PULL_TARGET = None

    PULL_THREAD = threading.Thread(target=_runner, daemon=True)
    PULL_THREAD.start()
    return 202, {"status": "pulling", "model": model}


def do_swap(model, timeout_s=600, auto_pull=True, rpc_peers=None):
    global SWAP_TARGET
    if model not in VALID_MODELS:
        return 400, {"error": "invalid model", "valid": sorted(VALID_MODELS)}
    if build_running():
        return 503, {
            "error": "build in progress (nvcc/ninja active); swap refused to avoid OOM",
            "hint": "wait for build to finish or POST /drain after build",
        }
    if not OP_LOCK.acquire(blocking=False):
        return 409, {"error": "swap_in_progress", "target": SWAP_TARGET}

    SWAP_TARGET = model
    write_swapping(model)
    try:
        try:
            os.remove(DRAINED_FILE)
        except FileNotFoundError:
            pass

        if rpc_peers is not None:
            set_rpc_peers(rpc_peers)

        stop_inference()

        pull_result = None
        if not is_model_complete(model):
            if not auto_pull:
                return 412, {
                    "error": "model weights incomplete or missing on disk",
                    "model": model,
                    "hint": "pass auto_pull=true or POST /pull first",
                }
            pull_result = pull_model(model, force=False)
            evict_all()

        free_gb = cuda_free_gb()
        need = FLOOR_GB.get(model, 60)
        if free_gb >= 0 and free_gb < need:
            return 507, {
                "error": "insufficient CUDA memory for load",
                "cuda_free_gb": free_gb,
                "needed_gb": need,
                "mem": mem_info(),
                "hint": "leaked GPU memory? reboot or recreate instance",
            }

        tmp = MODEL_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(model + "\n")
        os.replace(tmp, MODEL_FILE)

        if model in CO_PROFILES:
            rc, out, err = sh("supervisorctl start spark-router-model spark-router-model-2 spark-router-proxy")
            progs = ("spark-router-model", "spark-router-model-2", "spark-router-proxy")
        else:
            rc, out, err = sh("supervisorctl start spark-router-model")
            progs = ("spark-router-model",)

        if rc != 0:
            return 500, {"error": "supervisor start failed", "detail": err or out, "model": model}

        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if is_serving(model):
                touch_activity()
                return 200, {
                    "model": model,
                    "active_models": active_models_for(model),
                    "served_name": MODELS[model].get("served_name"),
                    "status": "healthy",
                    "swap_seconds": round(time.time() - t0, 1),
                    "pulled": pull_result,
                    "cuda_free_gb": cuda_free_gb(),
                    "mem": mem_info(),
                }
            if time.time() - t0 > 15:
                smap = supervisor_map()
                dead = [p for p in progs if smap.get(p) not in ("RUNNING", "STARTING")]
                if dead:
                    _, tail1, _ = sh(f"tail -c 1200 {STATE_DIR}/startup.log 2>/dev/null || true")
                    _, tail2, _ = sh(f"tail -c 500 {STATE_DIR}/startup2.log 2>/dev/null || true")
                    return 500, {
                        "model": model,
                        "status": "server-exited",
                        "dead_programs": dead,
                        "supervisor": smap,
                        "log_tail": tail1[-900:],
                        "log2_tail": tail2[-400:],
                    }
            time.sleep(2)
        return 504, {"model": model, "status": "down", "error": f"health timeout after {timeout_s}s"}
    finally:
        clear_swapping()
        SWAP_TARGET = None
        OP_LOCK.release()


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code, obj):
        body = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _authed(self):
        return bool(KEY) and self.headers.get("Authorization") == "Bearer " + KEY

    def do_GET(self):
        if not self._authed():
            return self._reply(401, {"error": "unauthorized"})
        m = current_model()
        pstat = read_pull_status()
        pull_active = bool(PULL_THREAD and PULL_THREAD.is_alive()) or (
            isinstance(pstat, dict) and pstat.get("state") == "pulling"
        )
        if self.path == "/health":
            return self._reply(200, {
                "model": m,
                "active_models": active_models_for(m),
                "serving": is_serving(m),
                "drained": os.path.exists(DRAINED_FILE),
                "swap_in_progress": OP_LOCK.locked() or os.path.exists(SWAPPING_FILE),
                "swap_target": SWAP_TARGET,
                "pull_in_progress": pull_active,
                "pull_status": pstat,
                "cuda_free_gb": cuda_free_gb(),
                "mem": mem_info(),
                "build_running": build_running(),
                "supervisor": supervisor_map(),
                "endpoint": "http://127.0.0.1:18000/v1",
                "last_activity_ts": get_last_activity_ts(),
                "rpc_peers": get_rpc_peers(),
            })
        return self._reply(200, {"model": m, "supervisor": supervisor_map()})

    def do_POST(self):
        if not self._authed():
            return self._reply(401, {"error": "unauthorized"})
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode())
        except Exception:
            return self._reply(400, {"error": "invalid json"})

        if self.path == "/drain":
            code, obj = drain()
            return self._reply(code, obj)
        if self.path == "/activity":
            touch_activity()
            return self._reply(200, {"status": "ok", "last_activity_ts": get_last_activity_ts()})
        if self.path == "/pull":
            model = body.get("model", "")
            if body.get("sync"):
                if model not in VALID_MODELS:
                    return self._reply(400, {"error": "invalid model", "valid": sorted(VALID_MODELS)})
                res = pull_model(model, force=bool(body.get("force", False)))
                return self._reply(200, res)
            code, obj = start_background_pull(model)
            return self._reply(code, obj)
        if self.path == "/swap":
            code, obj = do_swap(
                body.get("model", ""),
                int(body.get("timeout_s", 600)),
                auto_pull=bool(body.get("auto_pull", True)),
                rpc_peers=body.get("rpc_peers"),
            )
            return self._reply(code, obj)
        return self._reply(404, {"error": "not found"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    clear_swapping()
    touch_activity()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
