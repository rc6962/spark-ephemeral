"""spark-swapd v5: hardened model pull, swap, co-residency, RPC, direct/supervisor & cache API."""
import json
import os
import shutil
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE_DIR = os.environ.get("SPARK_STATE_DIR", "/workspace/.spark-router-serving")
KEY_FILE = os.environ.get("SPARK_KEY_FILE", "/workspace/.vllm_api_key")
ENV_FILE = os.environ.get("SPARK_ENV_FILE", "/workspace/.env")
PORT = int(os.environ.get("SPARK_SWAPD_PORT", "18010"))
SWAPD_HOST = os.environ.get("SPARK_SWAPD_HOST", "127.0.0.1")
HEALTH_URL = "http://127.0.0.1:18000/v1/models"
SWAPPING_FILE = os.path.join(STATE_DIR, "swapping")
DRAINED_FILE = os.path.join(STATE_DIR, "drained")
MODEL_FILE = os.path.join(STATE_DIR, "model")
PULL_STATUS_FILE = os.path.join(STATE_DIR, "pull_status.json")
LAST_ACTIVITY_FILE = os.path.join(STATE_DIR, "last_activity")
RPC_PEERS_FILE = os.path.join(STATE_DIR, "rpc_peers")

PID_FILES = {
    "spark-router-model": os.path.join(STATE_DIR, "model.pid"),
    "spark-router-model-2": os.path.join(STATE_DIR, "model2.pid"),
    "spark-router-proxy": os.path.join(STATE_DIR, "proxy.pid"),
    "spark-rpc-worker": os.path.join(STATE_DIR, "rpc-worker.pid"),
}


def load_dot_env(path=ENV_FILE):
    """Load key=value pairs from /workspace/.env without overriding existing process env."""
    if not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
                    v = v[1:-1]
                if k:
                    os.environ.setdefault(k, v)
    except OSError:
        pass


load_dot_env()

from model_catalog import CO_PROFILES, FLOOR_GB, MODELS, SINGLE_VALID, VALID_MODELS, active_models_for  # noqa: E402
from pfetch import PreloadCancelled  # noqa: E402
from pull_model import is_model_complete, pull_model  # noqa: E402

OP_LOCK = threading.Lock()
DIRECT_LOCK = threading.Lock()
DIRECT_PROCS = {}
SWAP_TARGET = None
PULL_THREAD = None
PULL_TARGET = None
PRELOAD_LOCK = threading.Lock()
PRELOAD_THREAD = None
PRELOAD_CANCEL = threading.Event()
PRELOAD_STATE = {
    "active": False,
    "queue": [],
    "current": None,
    "completed": [],
    "skipped": [],
    "errors": {},
    "cancelled": False,
}


def read_key():
    if os.path.exists(KEY_FILE):
        return open(KEY_FILE, "r", encoding="utf-8").read().strip()
    return os.environ.get("SPARK_API_KEY", "").strip()


KEY = read_key()


def sh(cmd, timeout=90):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def python_bin():
    for cand in ("/venv/main/bin/python", "/opt/spark/venvs/vllm/bin/python", "/opt/sys-venv/bin/python", "python3"):
        if cand == "python3" or os.path.exists(cand):
            return cand
    return "python3"


PY_BIN = python_bin()


def _here_dir():
    return os.path.dirname(os.path.abspath(__file__))


def _start_script_path():
    for cand in (
        os.path.join(STATE_DIR, "start"),
        "/workspace/.spark-router-serving/start",
        os.path.join(_here_dir(), "start"),
        "/opt/spark/serving/start",
    ):
        if os.path.exists(cand):
            return cand
    return "/workspace/.spark-router-serving/start"


def _proxy_script_path():
    for cand in (
        os.path.join(STATE_DIR, "spark-proxy.py"),
        "/workspace/.spark-router-serving/spark-proxy.py",
        os.path.join(_here_dir(), "spark-proxy.py"),
        "/opt/spark/serving/spark-proxy.py",
    ):
        if os.path.exists(cand):
            return cand
    return "/workspace/.spark-router-serving/spark-proxy.py"


def get_process_manager():
    pm = os.environ.get("SPARK_PROCESS_MANAGER", "").strip().lower()
    if pm in ("supervisor", "supervisord"):
        return "supervisor"
    if pm == "direct":
        return "direct"
    try:
        r = subprocess.run(
            ["supervisorctl", "status", "spark-router-model"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        combined = f"{r.stdout}\n{r.stderr}".lower()
        if any(
            err in combined
            for err in (
                "no such process",
                "refused connection",
                "no such file",
                "cannot connect",
                "error:",
                "not found",
            )
        ):
            return "direct"
        if any(
            st in r.stdout
            for st in ("RUNNING", "STOPPED", "STARTING", "EXITED", "BACKOFF", "FATAL")
        ):
            return "supervisor"
    except Exception:
        pass
    return "direct"


def evict_all():
    evict_script = (
        "/workspace/evict.py"
        if os.path.exists("/workspace/evict.py")
        else os.path.join(_here_dir(), "evict.py")
    )
    if not os.path.exists(evict_script):
        evict_script = "/opt/spark/serving/evict.py"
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
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            vals = []
            for line in r.stdout.splitlines():
                s = line.strip()
                if s:
                    vals.append(float(s))
            if vals:
                return round(sum(vals) / 1024.0, 2)
    except Exception:
        pass

    _, out, _ = sh(
        f"{PY_BIN} - <<'EOF'\n"
        "try:\n"
        "    import ctypes\n"
        "    c = ctypes.CDLL('libcuda.so.1')\n"
        "    if c.cuInit(0) != 0:\n"
        "        raise RuntimeError('cuInit failed')\n"
        "    count = ctypes.c_int(0)\n"
        "    if c.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value <= 0:\n"
        "        raise RuntimeError('no devices')\n"
        "    total_free = 0\n"
        "    for idx in range(count.value):\n"
        "        dev = ctypes.c_int()\n"
        "        if c.cuDeviceGet(ctypes.byref(dev), idx) != 0:\n"
        "            continue\n"
        "        ctx = ctypes.c_void_p()\n"
        "        if c.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) != 0:\n"
        "            continue\n"
        "        free = ctypes.c_size_t(); total = ctypes.c_size_t()\n"
        "        if c.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) == 0:\n"
        "            total_free += free.value\n"
        "        c.cuCtxDestroy_v2(ctx)\n"
        "    print(round(total_free / 2**30, 2))\n"
        "except Exception:\n"
        "    print(-1)\n"
        "EOF",
        timeout=30,
    )
    try:
        return float(out.splitlines()[-1])
    except Exception:
        return -1.0


def gpu_inventory():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return []
        gpus = []
        for line in r.stdout.splitlines():
            s = line.strip()
            if not s or "," not in s:
                continue
            idx_str, rest = s.split(",", 1)
            name, mem_tot, mem_free = rest.rsplit(",", 2)

            def _num_mb(val):
                try:
                    return int(float(val.strip()))
                except Exception:
                    return None

            gpus.append({
                "index": int(idx_str.strip()),
                "name": name.strip(),
                "memory_total_mb": _num_mb(mem_tot),
                "memory_free_mb": _num_mb(mem_free),
            })
        return gpus
    except Exception:
        return []


def disk_free_gb():
    target = "/workspace" if os.path.exists("/workspace") else "/"
    try:
        return round(shutil.disk_usage(target).free / (1024 ** 3), 2)
    except OSError:
        return -1.0


def mem_info():
    _, out, _ = sh("free -g | sed -n 2p")
    parts = out.split()
    if len(parts) >= 7:
        try:
            return {
                "total_gb": int(parts[1]),
                "used_gb": int(parts[2]),
                "free_gb": int(parts[3]),
                "avail_gb": int(parts[6]),
            }
        except ValueError:
            pass
    try:
        kv = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) >= 2 and p[0].endswith(":"):
                    kv[p[0][:-1]] = int(p[1])
        total_kb = kv.get("MemTotal", 0)
        free_kb = kv.get("MemFree", 0)
        avail_kb = kv.get("MemAvailable", free_kb)
        if total_kb:
            return {
                "total_gb": int(total_kb // (1024 * 1024)),
                "used_gb": int(max(0, total_kb - avail_kb) // (1024 * 1024)),
                "free_gb": int(free_kb // (1024 * 1024)),
                "avail_gb": int(avail_kb // (1024 * 1024)),
            }
    except Exception:
        pass
    return {}


def tailscale_info():
    try:
        r = subprocess.run(
            ["tailscale", "--socket=/var/run/tailscale/tailscaled.sock", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return None
        data = json.loads(r.stdout)
        if not isinstance(data, dict):
            return None
        self_node = data.get("Self") or {}
        ips = self_node.get("TailscaleIPs") or data.get("TailscaleIPs") or []
        ip = next((str(x) for x in ips if "." in str(x)), str(ips[0]) if ips else None)
        hostname = self_node.get("HostName") or (self_node.get("DNSName") or "").rstrip(".") or None
        backend_state = data.get("BackendState")

        mode = os.environ.get("TAILSCALE_MODE", "").strip() or None
        if not mode:
            _, ts_ps, _ = sh("pgrep -fa tailscaled 2>/dev/null || true", timeout=2)
            if "userspace-networking" in ts_ps:
                mode = "userspace"
            elif ts_ps:
                mode = "kernel" if os.path.exists("/dev/net/tun") else "userspace"
            elif isinstance(data.get("TUN"), bool):
                mode = "kernel" if data.get("TUN") else "userspace"
            else:
                mode = "kernel" if os.path.exists("/dev/net/tun") else "userspace"

        return {
            "ip": ip,
            "hostname": hostname,
            "backend_state": backend_state,
            "mode": mode,
        }
    except Exception:
        return None


def build_running():
    _, out, _ = sh("pgrep -x 'nvcc|cc1plus|cicc|ninja' | wc -l")
    try:
        return int(out.splitlines()[0] or 0) > 0
    except Exception:
        return False


def probe_url(url):
    req = urllib.request.Request(url, method="GET")
    if KEY:
        req.add_header("Authorization", "Bearer " + KEY)
    try:
        with urllib.request.urlopen(req, timeout=4) as r:
            if r.status != 200:
                return False
            data = json.loads(r.read(65536).decode("utf-8", "replace"))
        return isinstance(data, dict) and bool(data.get("data") or data.get("models"))
    except Exception:
        return False


def current_model():
    try:
        return open(MODEL_FILE, "r", encoding="utf-8").read().strip()
    except Exception:
        return "?"


def _pid_alive(pid):
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat_path = f"/proc/{pid}/stat"
    if os.path.exists(stat_path):
        try:
            content = open(stat_path, "r", encoding="utf-8").read()
            rparen = content.rfind(")")
            if rparen != -1:
                state = content[rparen + 2:rparen + 3]
                if state == "Z":
                    return False
        except OSError:
            pass
    return True


def _read_pid_file(path):
    try:
        return int(open(path, "r", encoding="utf-8").read().strip())
    except Exception:
        return None


def _write_pid_file(path, pid):
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{pid}\n")
    os.replace(tmp, path)


def direct_status_map():
    res = {}
    with DIRECT_LOCK:
        procs_snap = dict(DIRECT_PROCS)
    for prog, pid_path in PID_FILES.items():
        proc = procs_snap.get(prog)
        if proc is not None:
            res[prog] = "RUNNING" if proc.poll() is None else "EXITED"
            continue
        pid = _read_pid_file(pid_path)
        if pid is not None:
            res[prog] = "RUNNING" if _pid_alive(pid) else "EXITED"
        else:
            res[prog] = "STOPPED"
    return res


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


def process_status_map():
    if get_process_manager() == "direct":
        return direct_status_map()
    return supervisor_map()


def _launch_direct(prog_name, cmd, env, log_path, cwd):
    os.makedirs(STATE_DIR, exist_ok=True)
    if os.path.exists(log_path) and os.path.getsize(log_path) > 8 * 1024 * 1024:
        try:
            os.replace(log_path, log_path + ".1")
        except OSError:
            pass
    with open(log_path, "ab") as log_f:
        header = f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] launching {prog_name} ===\n".encode("utf-8")
        log_f.write(header)
        log_f.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    with DIRECT_LOCK:
        DIRECT_PROCS[prog_name] = proc
    if prog_name in PID_FILES:
        _write_pid_file(PID_FILES[prog_name], proc.pid)
    return proc


def is_serving(m):
    if m in CO_PROFILES:
        return (
            probe_url(HEALTH_URL)
            and probe_url("http://127.0.0.1:18001/v1/models")
            and probe_url("http://127.0.0.1:18002/v1/models")
        )
    if m == "rpc-worker":
        return process_status_map().get("spark-rpc-worker") == "RUNNING"
    return probe_url(HEALTH_URL)


def stop_inference():
    if get_process_manager() == "supervisor":
        sh(
            "supervisorctl stop spark-router-model spark-router-model-2 spark-router-proxy 2>/dev/null || true",
            timeout=100,
        )

    targets = []
    stop_progs = ("spark-router-model", "spark-router-model-2", "spark-router-proxy")
    with DIRECT_LOCK:
        for prog in stop_progs:
            proc = DIRECT_PROCS.pop(prog, None)
            pid = proc.pid if proc is not None else _read_pid_file(PID_FILES[prog])
            if pid:
                targets.append((prog, proc, pid))

    for _, _, pid in targets:
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    if targets:
        deadline = time.time() + 10.0
        while time.time() < deadline:
            still_alive = False
            for _, proc, pid in targets:
                if proc is not None:
                    if proc.poll() is None:
                        still_alive = True
                        break
                elif _pid_alive(pid):
                    still_alive = True
                    break
            if not still_alive:
                break
            time.sleep(0.25)

        for _, proc, pid in targets:
            alive = (proc.poll() is None) if proc is not None else _pid_alive(pid)
            if alive:
                try:
                    pgid = os.getpgid(pid)
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
            if proc is not None:
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass

    for prog in stop_progs:
        try:
            os.remove(PID_FILES[prog])
        except FileNotFoundError:
            pass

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


def get_preload_status():
    with PRELOAD_LOCK:
        snap = dict(PRELOAD_STATE)
        snap["queue"] = list(PRELOAD_STATE["queue"])
        snap["completed"] = list(PRELOAD_STATE["completed"])
        snap["skipped"] = list(PRELOAD_STATE["skipped"])
        snap["errors"] = dict(PRELOAD_STATE["errors"])
        return snap


def stop_preload(wait_s=8.0):
    PRELOAD_CANCEL.set()
    t = PRELOAD_THREAD
    if t and t.is_alive():
        t.join(timeout=wait_s)
    with PRELOAD_LOCK:
        if not (PRELOAD_THREAD and PRELOAD_THREAD.is_alive()):
            PRELOAD_STATE["active"] = False
            PRELOAD_STATE["current"] = None
            PRELOAD_STATE["cancelled"] = True
    return get_preload_status()


def start_preload(models_list, min_free_gb=60.0):
    global PRELOAD_THREAD
    if not isinstance(models_list, list) or not models_list:
        return 400, {"error": "models must be a non-empty list"}

    expanded = []
    seen = set()
    for m in models_list:
        if m not in VALID_MODELS:
            return 400, {"error": f"invalid model '{m}'", "valid": sorted(VALID_MODELS)}
        for sub in active_models_for(m):
            if sub not in seen:
                seen.add(sub)
                expanded.append(sub)

    if PRELOAD_THREAD and PRELOAD_THREAD.is_alive():
        return 409, {"error": "preload_in_progress", "preload_status": get_preload_status()}

    load_dot_env()
    PRELOAD_CANCEL.clear()
    bg_workers = int(os.environ.get("PFETCH_BG_WORKERS", "20"))
    with PRELOAD_LOCK:
        PRELOAD_STATE.update({
            "active": True,
            "queue": list(expanded),
            "current": None,
            "completed": [],
            "skipped": [],
            "errors": {},
            "cancelled": False,
        })

    def _preload_runner():
        try:
            for m in expanded:
                if PRELOAD_CANCEL.is_set():
                    with PRELOAD_LOCK:
                        PRELOAD_STATE["cancelled"] = True
                    break
                while OP_LOCK.locked():
                    if PRELOAD_CANCEL.is_set():
                        break
                    time.sleep(1.0)
                if PRELOAD_CANCEL.is_set():
                    with PRELOAD_LOCK:
                        PRELOAD_STATE["cancelled"] = True
                    break

                if is_model_complete(m):
                    with PRELOAD_LOCK:
                        PRELOAD_STATE["completed"].append(m)
                    continue

                need_disk = float((MODELS.get(m) or {}).get("size_gb", 40)) + float(min_free_gb)
                free_disk = disk_free_gb()
                if free_disk is not None and free_disk < need_disk:
                    with PRELOAD_LOCK:
                        PRELOAD_STATE["skipped"].append({
                            "model": m,
                            "reason": f"insufficient_disk ({free_disk:.1f}GB free < {need_disk:.1f}GB required)",
                        })
                    continue

                with PRELOAD_LOCK:
                    PRELOAD_STATE["current"] = m
                try:
                    pull_model(m, force=False, cancel_event=PRELOAD_CANCEL, workers=bg_workers)
                    with PRELOAD_LOCK:
                        PRELOAD_STATE["completed"].append(m)
                except PreloadCancelled:
                    with PRELOAD_LOCK:
                        PRELOAD_STATE["cancelled"] = True
                    break
                except Exception as exc:
                    with PRELOAD_LOCK:
                        PRELOAD_STATE["errors"][m] = str(exc)
                finally:
                    with PRELOAD_LOCK:
                        PRELOAD_STATE["current"] = None
        finally:
            with PRELOAD_LOCK:
                PRELOAD_STATE["active"] = False
                PRELOAD_STATE["current"] = None

    PRELOAD_THREAD = threading.Thread(target=_preload_runner, daemon=True)
    PRELOAD_THREAD.start()
    return 202, {"status": "preloading", "preload_status": get_preload_status()}


def start_background_pull(model):
    global PULL_THREAD, PULL_TARGET
    if model not in VALID_MODELS:
        return 400, {"error": "invalid model", "valid": sorted(VALID_MODELS)}
    stop_preload(wait_s=8.0)
    if PULL_THREAD and PULL_THREAD.is_alive():
        return 409, {"error": "pull_in_progress", "target": PULL_TARGET}

    load_dot_env()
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


def supports_ram_offload(model):
    return (
        model.startswith("ds1017-")
        or model.startswith("glm")
        or model in ("hy4", "hy4-gguf", "fnext-gguf", "mimo-gguf", "nemo-gguf", "qwen4-gguf")
    )


def evict_cached_model(model):
    if model not in VALID_MODELS:
        return 400, {"error": "invalid model", "valid": sorted(VALID_MODELS)}
    entry = MODELS.get(model) or {}
    mdir = entry.get("dir")
    if not mdir:
        return 400, {"error": f"model '{model}' has no cache directory"}
    if not OP_LOCK.acquire(blocking=False):
        return 409, {"error": "swap_in_progress", "target": SWAP_TARGET}
    try:
        if PULL_THREAD and PULL_THREAD.is_alive() and PULL_TARGET == model:
            return 409, {"error": "pull_in_progress", "target": PULL_TARGET}
        cur = current_model()
        cur_dir = (MODELS.get(cur) or {}).get("dir")
        if (model == cur or model in active_models_for(cur) or cur_dir == mdir) and is_serving(cur):
            return 409, {"error": "model_currently_serving", "model": model}
        if os.path.exists(mdir):
            shutil.rmtree(mdir, ignore_errors=False)
        return 200, {"status": "evicted", "model": model, "disk_free_gb": disk_free_gb()}
    except OSError as e:
        return 500, {"error": str(e), "model": model}
    finally:
        OP_LOCK.release()


def do_swap(model, timeout_s=600, auto_pull=True, rpc_peers=None):
    global SWAP_TARGET
    if model not in VALID_MODELS:
        return 400, {"error": "invalid model", "valid": sorted(VALID_MODELS)}
    if build_running():
        return 503, {
            "error": "build in progress (nvcc/ninja active); swap refused to avoid OOM",
            "hint": "wait for build to finish or POST /drain after build",
        }
    stop_preload(wait_s=8.0)
    if not OP_LOCK.acquire(blocking=False):
        return 409, {"error": "swap_in_progress", "target": SWAP_TARGET}

    load_dot_env()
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
        mem = mem_info()
        if free_gb >= 0 and free_gb < need:
            avail_ram = float(mem.get("avail_gb", 0))
            if supports_ram_offload(model) and (free_gb + avail_ram) >= need:
                pass
            else:
                return 507, {
                    "error": "insufficient CUDA memory for load",
                    "cuda_free_gb": free_gb,
                    "needed_gb": need,
                    "mem": mem,
                    "hint": "leaked GPU memory? reboot or recreate instance",
                }

        tmp = MODEL_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(model + "\n")
        os.replace(tmp, MODEL_FILE)

        pm = get_process_manager()
        if pm == "direct":
            start_script = _start_script_path()
            work_dir = "/workspace" if os.path.isdir("/workspace") else _here_dir()
            base_env = os.environ.copy()
            try:
                if model in CO_PROFILES:
                    env1 = dict(base_env, SPARK_ROLE="primary", SPARK_PORT="18001")
                    env2 = dict(base_env, SPARK_ROLE="secondary", SPARK_PORT="18002")
                    envp = dict(
                        base_env,
                        SPARK_PROXY_PORT="18000",
                        SPARK_BACKENDS="http://127.0.0.1:18001,http://127.0.0.1:18002",
                    )
                    _launch_direct("spark-router-model", [start_script], env1, os.path.join(STATE_DIR, "startup.log"), work_dir)
                    _launch_direct("spark-router-model-2", [start_script], env2, os.path.join(STATE_DIR, "startup2.log"), work_dir)
                    _launch_direct("spark-router-proxy", [PY_BIN, _proxy_script_path()], envp, os.path.join(STATE_DIR, "proxy.log"), STATE_DIR)
                    progs = ("spark-router-model", "spark-router-model-2", "spark-router-proxy")
                elif model == "rpc-worker":
                    envw = dict(base_env, SPARK_MODEL="rpc-worker", SPARK_ROLE="worker")
                    _launch_direct("spark-rpc-worker", [start_script], envw, os.path.join(STATE_DIR, "rpc-worker.log"), work_dir)
                    progs = ("spark-rpc-worker",)
                else:
                    env1 = dict(base_env, SPARK_ROLE="primary", SPARK_PORT="18000")
                    _launch_direct("spark-router-model", [start_script], env1, os.path.join(STATE_DIR, "startup.log"), work_dir)
                    progs = ("spark-router-model",)
            except Exception as e:
                return 500, {"error": "direct process start failed", "detail": str(e), "model": model}
        else:
            if model in CO_PROFILES:
                rc, out, err = sh("supervisorctl start spark-router-model spark-router-model-2 spark-router-proxy")
                progs = ("spark-router-model", "spark-router-model-2", "spark-router-proxy")
            else:
                rc, out, err = sh("supervisorctl start spark-router-model")
                progs = ("spark-router-model",)

            if rc != 0:
                return 500, {"error": "supervisor start failed", "detail": err or out, "model": model}

        dead_grace = 5 if pm == "direct" else 15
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
            if time.time() - t0 > dead_grace:
                smap = process_status_map()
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
        path = self.path.split("?", 1)[0]
        if path == "/health":
            return self._reply(200, {
                "model": m,
                "active_models": active_models_for(m),
                "serving": is_serving(m),
                "drained": os.path.exists(DRAINED_FILE),
                "swap_in_progress": OP_LOCK.locked() or os.path.exists(SWAPPING_FILE),
                "swap_target": SWAP_TARGET,
                "pull_in_progress": pull_active,
                "pull_status": pstat,
                "preload_status": get_preload_status(),
                "cuda_free_gb": cuda_free_gb(),
                "mem": mem_info(),
                "build_running": build_running(),
                "supervisor": process_status_map(),
                "process_manager": get_process_manager(),
                "cached_models": [mk for mk in sorted(SINGLE_VALID) if is_model_complete(mk)],
                "disk_free_gb": disk_free_gb(),
                "gpus": gpu_inventory(),
                "tailscale": tailscale_info(),
                "endpoint": "http://127.0.0.1:18000/v1",
                "last_activity_ts": get_last_activity_ts(),
                "rpc_peers": get_rpc_peers(),
            })
        return self._reply(200, {"model": m, "supervisor": process_status_map(), "process_manager": get_process_manager()})

    def do_POST(self):
        if not self._authed():
            return self._reply(401, {"error": "unauthorized"})
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode())
        except Exception:
            return self._reply(400, {"error": "invalid json"})

        path = self.path.split("?", 1)[0]
        if path == "/drain":
            code, obj = drain()
            return self._reply(code, obj)
        if path == "/activity":
            touch_activity()
            return self._reply(200, {"status": "ok", "last_activity_ts": get_last_activity_ts()})
        if path == "/pull":
            model = body.get("model", "")
            if body.get("sync"):
                if model not in VALID_MODELS:
                    return self._reply(400, {"error": "invalid model", "valid": sorted(VALID_MODELS)})
                stop_preload(wait_s=8.0)
                load_dot_env()
                res = pull_model(model, force=bool(body.get("force", False)))
                return self._reply(200, res)
            code, obj = start_background_pull(model)
            return self._reply(code, obj)
        if path == "/preload":
            code, obj = start_preload(
                body.get("models") or [],
                min_free_gb=float(body.get("min_free_gb", 60.0)),
            )
            return self._reply(code, obj)
        if path == "/preload/stop":
            st = stop_preload(wait_s=8.0)
            return self._reply(200, {"status": "stopped", "preload_status": st})
        if path == "/evict":
            code, obj = evict_cached_model(body.get("model", ""))
            return self._reply(code, obj)
        if path == "/swap":
            code, obj = do_swap(
                body.get("model", ""),
                int(body.get("timeout_s", 600)),
                auto_pull=bool(body.get("auto_pull", True)),
                rpc_peers=body.get("rpc_peers"),
            )
            return self._reply(code, obj)
        return self._reply(404, {"error": "not found"})

    def do_DELETE(self):
        if not self._authed():
            return self._reply(401, {"error": "unauthorized"})
        path = self.path.split("?", 1)[0]
        if path.startswith("/cache/"):
            model = urllib.parse.unquote(path[len("/cache/"):]).strip("/")
            code, obj = evict_cached_model(model)
            return self._reply(code, obj)
        return self._reply(404, {"error": "not found"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    clear_swapping()
    touch_activity()
    ThreadingHTTPServer((SWAPD_HOST, PORT), Handler).serve_forever()
