#!/usr/bin/env python3
"""Lium GPU lifecycle, model catalog, offer ranking & spark-swapd controller."""
import argparse
import json
import math
import os
import pathlib
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

LIUM_API_BASE = os.environ.get("LIUM_API_BASE", "https://lium.io/api").rstrip("/")
USER_AGENT = "curl/8.0"
DEFAULT_IMAGE = os.environ.get("LIUM_SPARK_IMAGE", "ghcr.io/rc6962/spark-ephemeral")
DEFAULT_TAG = os.environ.get("LIUM_SPARK_TAG", "amd64")
DEFAULT_TEMPLATE_NAME = "spark-ephemeral-amd64"
STATE_FILE = pathlib.Path("~/.lium_ephemeral_state.json").expanduser()
SPARK_API_KEY_FILE = pathlib.Path("~/.spark_api_key").expanduser()
SWAPD_PORT = 18010
VLLM_PORT = 18000

_EMBEDDED_MODELS = {
    "qwen27": {
        "repo": "sakamakismile/Huihui-Qwen3.8-27B-abliterated-NVFP4",
        "size_gb": 20,
        "backbone_gb": 20,
        "disk_min_gb": 100,
        "engine": "vllm",
        "served_name": "qwen3.8-27b-ablit",
    },
    "nemo": {
        "repo": "armin1/Nemotron-3.5-Super-VL-120B-A12B-NVFP4-abliterated",
        "size_gb": 75,
        "backbone_gb": 75,
        "disk_min_gb": 150,
        "engine": "vllm",
        "served_name": "nemotron-3.5-super-vl",
    },
    "fnext-gguf": {
        "repo": "joesphan/Qwen3.8-Flash-Next-IQ3E-Q8D-MTP-GGUF-ABLITERATED",
        "size_gb": 86,
        "backbone_gb": 86,
        "disk_min_gb": 150,
        "engine": "llama.cpp",
        "served_name": "qwen3.8-flash-next-ablit",
    },
    "qwen4-gguf": {
        "repo": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        "size_gb": 37,
        "backbone_gb": 37,
        "disk_min_gb": 100,
        "engine": "llama.cpp",
        "served_name": "qwen4-35b-a3b-ablit",
    },
    "glm": {
        "repo": "huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF",
        "size_gb": 102,
        "backbone_gb": 102,
        "disk_min_gb": 180,
        "engine": "llama.cpp",
        "served_name": "glm-5.3-flash-unc",
    },
    "hy4": {
        "repo": "alesha-pro/Hy4-flash-Uncensored-GGUF",
        "size_gb": 108,
        "backbone_gb": 115,
        "disk_min_gb": 190,
        "engine": "maya",
        "served_name": "hy4-flash-unc",
    },
    "glm53-full": {
        "repo": "huihui-ai/Huihui-GLM-5.3-abliterated-GGUF",
        "size_gb": 217,
        "backbone_gb": 217,
        "disk_min_gb": 300,
        "engine": "llama.cpp-rpc",
        "served_name": "glm-5.3-full-ablit",
    },
    "ds1017-coder": {
        "repo": "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF",
        "size_gb": 184,
        "backbone_gb": 72,
        "disk_min_gb": 260,
        "engine": "llama.cpp",
        "served_name": "deepseek-v4.1-1017-coder",
    },
    "ds1017-abiray": {
        "repo": "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF",
        "size_gb": 250,
        "backbone_gb": 139,
        "disk_min_gb": 340,
        "engine": "llama.cpp-rpc",
        "served_name": "deepseek-v4.1-1017-abiray",
    },
    "ds1017-atomic": {
        "repo": "AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GGUF",
        "size_gb": 335,
        "backbone_gb": 200,
        "disk_min_gb": 420,
        "engine": "llama.cpp-rpc",
        "served_name": "deepseek-v4.1-1017-atomic",
    },
    "ds1017-orca": {
        "repo": "ktobik/deepseek-v41-flash-1017-abliterated-gguf-public",
        "size_gb": 347,
        "backbone_gb": 236,
        "disk_min_gb": 430,
        "engine": "llama.cpp",
        "served_name": "deepseek-v4.1-1017-orca",
    },
    "mimo-gguf": {
        "repo": "AliceThirty/MiMo-V2.6-Flash-RL-UNCENSORED-gguf",
        "size_gb": 169,
        "backbone_gb": 72,
        "disk_min_gb": 250,
        "engine": "llama.cpp",
        "served_name": "mimo-v2.6-flash-ablit",
    },
    "hy4-gguf": {
        "repo": "mrfakename/Hy4-flash-abliterated-GGUF",
        "size_gb": 123,
        "backbone_gb": 87,
        "disk_min_gb": 200,
        "engine": "llama.cpp",
        "served_name": "hy4-flash-ablit",
    },
    "nemo-gguf": {
        "repo": "spiritfather/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-heretic-ara-i1-GGUF",
        "size_gb": 67,
        "backbone_gb": 67,
        "disk_min_gb": 140,
        "engine": "llama.cpp",
        "served_name": "nemotron-3.5-super-ablit",
    },
    "nemo-ultra": {
        "repo": "OpenYourMind/OpenYourMind-NVIDIA-Nemotron-3-Ultra-550B-A55B-abliterated-uncensored-NVFP4",
        "size_gb": 353,
        "backbone_gb": 353,
        "disk_min_gb": 450,
        "engine": "vllm",
        "served_name": "nemotron-3-ultra-550b-ablit",
    },
}

_REMOTE_HTTP_PY = """import json, os, sys, urllib.error, urllib.request
spec = json.loads(sys.stdin.read())
kp = '/workspace/.vllm_api_key'
key = open(kp, 'r', encoding='utf-8').read().strip() if os.path.exists(kp) else ''
hdrs = {'Authorization': 'Bearer ' + key} if key else {}
body = spec.get('payload')
data = json.dumps(body).encode('utf-8') if body is not None else None
if data is not None:
    hdrs['Content-Type'] = 'application/json'
req = urllib.request.Request(spec['url'], data=data, headers=hdrs, method=spec.get('method', 'GET'))
try:
    resp = urllib.request.urlopen(req, timeout=spec.get('timeout', 20))
    print(json.dumps({'http_code': resp.status, 'raw': resp.read().decode('utf-8', 'replace')}))
except urllib.error.HTTPError as e:
    print(json.dumps({'http_code': e.code, 'raw': e.read().decode('utf-8', 'replace')}))
except Exception as e:
    print(json.dumps({'http_code': 0, 'error': str(e)}))
"""


def load_models():
    """Load model catalog from serving/models.json if present, else fallback."""
    candidates = [
        pathlib.Path(__file__).resolve().parent / "serving" / "models.json",
        pathlib.Path("~/spark-ephemeral/serving/models.json").expanduser(),
    ]
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data:
                    return data
            except Exception:
                pass
    return dict(_EMBEDDED_MODELS)


MODELS = load_models()


def _model_backbone_gb(model_key, entry):
    val = entry.get("backbone_gb")
    if val is not None:
        return float(val)
    emb = _EMBEDDED_MODELS.get(model_key) or {}
    if emb.get("backbone_gb") is not None:
        return float(emb["backbone_gb"])
    return float(entry.get("size_gb") or 0.0)


def _model_engine(model_key, entry):
    eng = entry.get("engine")
    if eng:
        return str(eng)
    return str((_EMBEDDED_MODELS.get(model_key) or {}).get("engine") or "unknown")


def _model_served_name(model_key, entry):
    sn = entry.get("served_name")
    if sn:
        return str(sn)
    return str((_EMBEDDED_MODELS.get(model_key) or {}).get("served_name") or model_key)


# ---------------------------------------------------------------------------
# Secret & SSH Key Resolution (Never log or echo raw secrets)
# ---------------------------------------------------------------------------

def _read_first_nonempty(paths):
    for p in paths:
        path = pathlib.Path(p).expanduser()
        if path.is_file():
            try:
                val = path.read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                pass
    return ""


def get_lium_api_key():
    """Resolve LIUM_API_KEY from env or ~/.hermes/.lium_key."""
    val = os.environ.get("LIUM_API_KEY", "").strip()
    if val:
        return val
    val = _read_first_nonempty(["~/.hermes/.lium_key"])
    if val:
        return val
    raise RuntimeError("LIUM_API_KEY not found in environment or ~/.hermes/.lium_key")


def get_hf_token():
    """Resolve HF_TOKEN from env or local HuggingFace caches."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return _read_first_nonempty(["~/.hermes/.hf_token", "~/.cache/huggingface/token"])


def get_tailscale_authkey():
    """Resolve optional TAILSCALE_AUTHKEY from env or local files."""
    val = os.environ.get("TAILSCALE_AUTHKEY", "").strip()
    if val:
        return val
    return _read_first_nonempty(["~/.hermes/.ts_authkey", "~/.config/spark-router/ts_authkey"])


def get_or_create_spark_api_key():
    """Resolve SPARK_API_KEY or generate and persist to ~/.spark_api_key (0600)."""
    val = os.environ.get("SPARK_API_KEY", "").strip()
    if val:
        return val
    val = _read_first_nonempty([SPARK_API_KEY_FILE, "~/.config/spark-router/api-key"])
    if len(val) >= 16:
        return val
    key = "sk-" + secrets.token_hex(24)
    SPARK_API_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SPARK_API_KEY_FILE.with_suffix(".tmp")
    tmp.write_text(key + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, SPARK_API_KEY_FILE)
    return key


def resolve_ssh_keys():
    """Resolve (public_key_text, primary_privkey_path, fallback_privkey_paths)."""
    env_pub = os.environ.get("LIUM_SSH_PUBKEY", "").strip()
    env_priv = os.environ.get("LIUM_SSH_KEY", "").strip()

    pubkey = ""
    primary_priv = ""
    candidates = [
        (pathlib.Path("~/.ssh/id_ed25519.pub").expanduser(), pathlib.Path("~/.ssh/id_ed25519").expanduser()),
        (pathlib.Path("~/.ssh/spark_mesh.pub").expanduser(), pathlib.Path("~/.ssh/spark_mesh").expanduser()),
    ]

    if env_pub:
        p = pathlib.Path(env_pub).expanduser()
        if p.is_file():
            pubkey = p.read_text(encoding="utf-8").strip()
            guess_priv = p.with_suffix("")
            if guess_priv.is_file():
                primary_priv = str(guess_priv)
        else:
            pubkey = env_pub

    if not pubkey:
        for pub_p, priv_p in candidates:
            if pub_p.is_file() and priv_p.is_file():
                pubkey = pub_p.read_text(encoding="utf-8").strip()
                primary_priv = str(priv_p)
                break

    if env_priv:
        ep = pathlib.Path(env_priv).expanduser()
        if ep.is_file():
            primary_priv = str(ep)

    if not primary_priv:
        for _, priv_p in candidates:
            if priv_p.is_file():
                primary_priv = str(priv_p)
                break

    fallbacks = []
    for _, priv_p in candidates:
        sp = str(priv_p)
        if priv_p.is_file() and sp != primary_priv:
            fallbacks.append(sp)

    return pubkey, primary_priv, fallbacks


def _known_secrets():
    """Return currently configured sensitive strings for defensive redaction."""
    secs = []
    for fn in (get_hf_token, get_tailscale_authkey):
        try:
            v = fn()
            if v:
                secs.append(v)
        except Exception:
            pass
    try:
        secs.append(get_lium_api_key())
    except Exception:
        pass
    for p in (SPARK_API_KEY_FILE, pathlib.Path("~/.config/spark-router/api-key").expanduser()):
        if p.is_file():
            try:
                v = p.read_text(encoding="utf-8").strip()
                if v:
                    secs.append(v)
            except OSError:
                pass
    env_sk = os.environ.get("SPARK_API_KEY", "").strip()
    if env_sk:
        secs.append(env_sk)
    return [s for s in secs if s]


def redact_text(text, extra_secrets=None):
    """Mask any known secret values from text before displaying or raising."""
    out = str(text or "")
    secrets_list = _known_secrets() + list(extra_secrets or [])
    for sec in secrets_list:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "<REDACTED>")
    return out


# ---------------------------------------------------------------------------
# Ephemeral State Persistence (~/.lium_ephemeral_state.json, 0600)
# ---------------------------------------------------------------------------

def load_state():
    if not STATE_FILE.is_file():
        return {"pods": {}}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("pods"), dict):
            return data
    except Exception:
        pass
    return {"pods": {}}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, STATE_FILE)


def record_pod_state(pod_id, entry):
    state = load_state()
    existing = state["pods"].get(str(pod_id), {})
    merged = {**existing, **entry, "pod_id": str(pod_id), "updated_at": time.time()}
    state["pods"][str(pod_id)] = merged
    save_state(state)


def remove_pod_state(pod_id):
    state = load_state()
    if str(pod_id) in state["pods"]:
        state["pods"].pop(str(pod_id), None)
        save_state(state)


# ---------------------------------------------------------------------------
# Lium REST API Client
# ---------------------------------------------------------------------------

def lium_request(method, path, payload=None, timeout=30):
    """Execute authenticated request against Lium REST API."""
    api_key = get_lium_api_key()
    url = f"{LIUM_API_BASE}{path}"
    headers = {
        "X-API-Key": api_key,
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace").strip()
            if not raw:
                return {"status_code": resp.status}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"raw": raw}
    except urllib.error.HTTPError as e:
        err_raw = e.read().decode("utf-8", "replace").strip()
        err_safe = redact_text(err_raw, [api_key])
        raise RuntimeError(f"Lium API {method.upper()} {path} failed (HTTP {e.code}): {err_safe}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Lium API {method.upper()} {path} connection error: {redact_text(e, [api_key])}") from None


# ---------------------------------------------------------------------------
# SSH Helpers
# ---------------------------------------------------------------------------

def parse_ssh_connect(ssh_info):
    """Parse Lium ssh_connect_cmd string or pod dict into {user, host, port}."""
    if isinstance(ssh_info, dict):
        if ssh_info.get("host") and ssh_info.get("user"):
            return {
                "user": str(ssh_info["user"]),
                "host": str(ssh_info["host"]),
                "port": str(ssh_info.get("port") or "22"),
            }
        cmd_str = ssh_info.get("ssh_connect_cmd") or ssh_info.get("starting_ssh_connect_cmd") or ""
    else:
        cmd_str = str(ssh_info or "")

    cmd_str = cmd_str.strip()
    if not cmd_str:
        raise ValueError("Missing ssh_connect_cmd")

    tokens = shlex.split(cmd_str)
    port = "22"
    user = "root"
    host = ""
    skip_next = False
    value_flags = {"-p", "-i", "-l", "-o", "-F", "-J", "-b", "-c", "-D", "-L", "-R", "-W"}

    for idx, tok in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue
        if idx == 0 and os.path.basename(tok) == "ssh":
            continue
        if tok in ("-p", "--port") and idx + 1 < len(tokens):
            port = tokens[idx + 1]
            skip_next = True
            continue
        if tok.startswith("-p") and len(tok) > 2 and tok[2:].isdigit():
            port = tok[2:]
            continue
        if tok == "-l" and idx + 1 < len(tokens):
            user = tokens[idx + 1]
            skip_next = True
            continue
        if tok in value_flags and idx + 1 < len(tokens):
            skip_next = True
            continue
        if tok.startswith("-"):
            continue
        m = re.match(r"^([^@\s]+)@([^\s]+)$", tok)
        if m:
            user, host = m.group(1), m.group(2)
        elif not host:
            host = tok

    if not host:
        raise ValueError(f"Could not parse SSH host from: {cmd_str!r}")
    return {"user": user, "host": host, "port": str(port)}


def _build_ssh_cmd(ssh_info, remote_cmd, batch=True):
    parsed = parse_ssh_connect(ssh_info)
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        raise RuntimeError("ssh client not found in PATH")
    _, primary_priv, fallbacks = resolve_ssh_keys()
    if not primary_priv:
        raise RuntimeError("No SSH private key found (checked LIUM_SSH_KEY, ~/.ssh/id_ed25519, ~/.ssh/spark_mesh)")

    cmd = [ssh_bin]
    for key_path in [primary_priv] + fallbacks:
        cmd.extend(["-i", key_path])
    cmd.extend([
        "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
    ])
    if batch:
        cmd.append("-o")
        cmd.append("BatchMode=yes")
    cmd.extend(["-p", parsed["port"], f"{parsed['user']}@{parsed['host']}", remote_cmd])
    return cmd, parsed


def ssh_exec(ssh_info, remote_cmd, stdin_data=None, timeout=30):
    """Run a command over SSH, optionally delivering sensitive files via stdin."""
    cmd, _ = _build_ssh_cmd(ssh_info, remote_cmd, batch=True)
    return subprocess.run(
        cmd,
        input=stdin_data,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def ssh_exec_stream(ssh_info, remote_cmd, timeout=300):
    """Run an SSH command and stream stdout/stderr lines immediately."""
    cmd, _ = _build_ssh_cmd(ssh_info, remote_cmd, batch=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    deadline = time.time() + timeout
    lines = []
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            clean = redact_text(line.rstrip("\r\n"))
            lines.append(clean)
            print(clean, flush=True)
            if time.time() > deadline:
                proc.kill()
                raise TimeoutError(f"Timed out streaming SSH command after {timeout}s")
        rc = proc.wait(timeout=max(1, int(deadline - time.time())))
        return rc, "\n".join(lines)
    finally:
        if proc.poll() is None:
            proc.kill()


def remote_http(ssh_info, url, method="GET", payload=None, timeout=25):
    """Call localhost HTTP endpoint on pod without exposing keys in process args."""
    spec = {
        "url": url,
        "method": method,
        "payload": payload,
        "timeout": max(5, int(timeout) - 4),
    }
    remote_cmd = f"PY=$(command -v python3 || echo /venv/main/bin/python); exec \"$PY\" -c {shlex.quote(_REMOTE_HTTP_PY)}"
    r = ssh_exec(ssh_info, remote_cmd, stdin_data=json.dumps(spec), timeout=timeout)
    if r.returncode != 0 or not r.stdout.strip():
        return None, {"ssh_rc": r.returncode, "stderr": redact_text(r.stderr.strip())}
    try:
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return None, {"raw": redact_text(r.stdout.strip())}
    code = res.get("http_code")
    if not code:
        return None, {"error": redact_text(res.get("error", "request_failed"))}
    raw_body = res.get("raw", "")
    try:
        parsed_body = json.loads(raw_body) if raw_body else {}
    except Exception:
        parsed_body = {"raw": redact_text(raw_body)}
    return int(code), parsed_body


def swapd_get(ssh_info, path="/health", timeout=20):
    return remote_http(ssh_info, f"http://127.0.0.1:{SWAPD_PORT}{path}", method="GET", timeout=timeout)


def swapd_post(ssh_info, path, payload=None, timeout=30):
    return remote_http(ssh_info, f"http://127.0.0.1:{SWAPD_PORT}{path}", method="POST", payload=payload or {}, timeout=timeout)


def vllm_models(ssh_info, timeout=15):
    return remote_http(ssh_info, f"http://127.0.0.1:{VLLM_PORT}/v1/models", method="GET", timeout=timeout)


# ---------------------------------------------------------------------------
# Pod Resolution & Port Extraction
# ---------------------------------------------------------------------------

def parse_ports_mapping(ports_mapping):
    if isinstance(ports_mapping, str):
        s = ports_mapping.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return ports_mapping if isinstance(ports_mapping, dict) else {}


def extract_mapped_port(ports_mapping, internal_port=18000):
    pm = parse_ports_mapping(ports_mapping)
    target_keys = (str(internal_port), f"{internal_port}/tcp", int(internal_port))
    for key in target_keys:
        if key not in pm:
            continue
        val = pm[key]
        if isinstance(val, int):
            return val
        if isinstance(val, str):
            if ":" in val:
                tail = val.rsplit(":", 1)[-1]
                if tail.isdigit():
                    return int(tail)
            if val.isdigit():
                return int(val)
        if isinstance(val, dict):
            for fld in ("host_port", "HostPort", "external_port", "port"):
                pv = val.get(fld)
                if pv is not None and str(pv).isdigit():
                    return int(pv)
        if isinstance(val, list) and val and isinstance(val[0], dict):
            for fld in ("host_port", "HostPort", "external_port", "port"):
                pv = val[0].get(fld)
                if pv is not None and str(pv).isdigit():
                    return int(pv)
    return None


def compute_endpoints(pod, health=None):
    ssh_cmd = pod.get("ssh_connect_cmd") or ""
    host = None
    port = None
    user = "root"
    ssh_tunnel_cmd = None
    if ssh_cmd:
        try:
            parsed = parse_ssh_connect(ssh_cmd)
            user, host, port = parsed["user"], parsed["host"], parsed["port"]
            _, priv, _ = resolve_ssh_keys()
            key_opt = f"-i {shlex.quote(priv)} " if priv else ""
            ssh_tunnel_cmd = f"ssh -N -L {VLLM_PORT}:127.0.0.1:{VLLM_PORT} {key_opt}-p {port} {user}@{host}"
        except Exception:
            pass

    ext_port = extract_mapped_port(pod.get("ports_mapping"), VLLM_PORT)
    external_v1_url = f"http://{host}:{ext_port}/v1" if (host and ext_port) else None

    tailnet_ip = None
    if isinstance(health, dict):
        ts = health.get("tailscale")
        if isinstance(ts, dict):
            tailnet_ip = ts.get("ip") or ts.get("ipv4")
        elif isinstance(health.get("tailscale_ip"), str):
            tailnet_ip = health.get("tailscale_ip")
    tailnet_v1_url = f"http://{tailnet_ip}:{VLLM_PORT}/v1" if tailnet_ip else None

    return {
        "external_v1_url": external_v1_url,
        "tailnet_ip": tailnet_ip,
        "tailnet_v1_url": tailnet_v1_url,
        "ssh_tunnel_cmd": ssh_tunnel_cmd,
    }


def resolve_pod(pod_arg=None, allow_none=False):
    """Resolve a single pod detail dict from --pod (exact or prefix), active pods, or state file."""
    pods = lium_request("GET", "/pods")
    if not isinstance(pods, list):
        pods = pods.get("pods") or pods.get("data") or []

    state = load_state()
    if pod_arg:
        q = str(pod_arg).strip()
        for p in pods:
            if p.get("id") == q or p.get("pod_name") == q:
                return lium_request("GET", f"/pods/{p['id']}")
        matches = [p for p in pods if str(p.get("id", "")).startswith(q) or str(p.get("pod_name", "")).startswith(q)]
        if len(matches) == 1:
            return lium_request("GET", f"/pods/{matches[0]['id']}")
        if len(matches) > 1:
            choices = [f"{p.get('id')} ({p.get('pod_name')})" for p in matches]
            raise RuntimeError(f"Ambiguous pod selector {q!r}; matches: {', '.join(choices)}")

        state_matches = [pid for pid in state["pods"] if pid == q or pid.startswith(q)]
        if len(state_matches) == 1:
            return lium_request("GET", f"/pods/{state_matches[0]}")
        raise RuntimeError(f"Pod {q!r} not found")

    active = [p for p in pods if str(p.get("status", "")).upper() not in ("TERMINATED", "DELETED")]
    if len(active) == 1:
        return lium_request("GET", f"/pods/{active[0]['id']}")
    if len(active) > 1:
        desc = [f"{p.get('id')} ({p.get('pod_name')}, {p.get('status')})" for p in active]
        raise RuntimeError(f"Multiple active pods exist; specify --pod: {', '.join(desc)}")

    tracked = list(state["pods"].keys())
    if len(tracked) == 1:
        try:
            return lium_request("GET", f"/pods/{tracked[0]}")
        except Exception:
            if allow_none:
                return None
            raise

    if allow_none:
        return None
    raise RuntimeError("No active Lium pods found (pass --pod <id> or run spawn first)")


def _pod_price_hr(pod):
    if pod.get("price") is not None:
        return float(pod["price"])
    ex = pod.get("executor") or {}
    if ex.get("price_per_gpu") is not None:
        try:
            return float(ex["price_per_gpu"]) * float(pod.get("gpu_count") or 1)
        except Exception:
            pass
    return 0.0


# ---------------------------------------------------------------------------
# Offer Discovery & Ranking
# ---------------------------------------------------------------------------

def _parse_executor_specs(ex):
    specs = ex.get("specs") or {}
    gpu_block = specs.get("gpu") or {}
    details = gpu_block.get("details") or []
    cap_mib = float(details[0].get("capacity") or 0.0) if details else 0.0
    vram_each = cap_mib / 1024.0

    ram_raw = float((specs.get("ram") or {}).get("total") or 0.0)
    ram_gb = (ram_raw / 1e6) if ram_raw > 10000 else ram_raw

    disk_raw = float((specs.get("hard_disk") or {}).get("free") or 0.0)
    disk_gb = (disk_raw / 1e6) if disk_raw > 10000 else disk_raw

    net = specs.get("network") or {}
    dl_mbps = ex.get("effective_download_speed_mbps")
    if dl_mbps is None:
        dl_mbps = net.get("download_speed")
    if dl_mbps is None:
        dl_mbps = net.get("ema_verifyx_download_speed")
    dl_mbps = float(dl_mbps or 0.0)

    rel = ex.get("node_reliability_pct")
    if rel is None:
        rel = ex.get("reliability_score")
    rel_val = float(rel) if rel is not None else 0.0

    loc = ex.get("location") or {}
    loc_parts = [p for p in (loc.get("city"), loc.get("country_code") or loc.get("country")) if p]
    location_str = ", ".join(loc_parts) if loc_parts else "unknown"

    avail_gpu = int(ex.get("available_gpu_count") or 0)
    raw_min_gpu = ex.get("min_gpu_count_for_rental")
    if raw_min_gpu is not None:
        min_gpu = max(1, int(raw_min_gpu))
    elif avail_gpu > 1 and specs.get("split_disk") is None:
        # Whole-host-only nodes omit min_gpu_count_for_rental and split_disk
        min_gpu = avail_gpu
    else:
        min_gpu = 1

    return {
        "vram_each_gb": vram_each,
        "ram_gb": ram_gb,
        "disk_gb": disk_gb,
        "dl_mbps": dl_mbps,
        "reliability_pct": rel_val,
        "tier": str(ex.get("tier") or "unknown"),
        "min_gpu_count": min_gpu,
        "avail_gpu_count": avail_gpu,
        "price_per_gpu": float(ex.get("price_per_gpu") or 0.0),
        "machine_name": str(ex.get("machine_name") or "unknown"),
        "location": location_str,
    }


def _score_candidate(ex, parsed, model_key, model_entry, n):
    size_gb = float(model_entry["size_gb"])
    backbone_gb = _model_backbone_gb(model_key, model_entry)
    hr = round(n * parsed["price_per_gpu"], 4)
    total_vram = round(n * parsed["vram_each_gb"], 1)
    backbone_fits_vram = total_vram >= (backbone_gb + 4.0)
    pull_est_min = round((size_gb * 8000.0) / max(1.0, parsed["dl_mbps"] * 0.85) / 60.0, 1)
    pull_cost_est = round((pull_est_min / 60.0) * hr, 4)
    cost_2h = round(2.0 * hr, 4)
    rel = parsed["reliability_pct"]
    return {
        "executor_id": ex.get("id"),
        "id8": str(ex.get("id") or "")[:8],
        "machine_name": parsed["machine_name"],
        "gpu_count": n,
        "vram_each_gb": round(parsed["vram_each_gb"], 1),
        "total_vram_gb": total_vram,
        "ram_gb": round(parsed["ram_gb"], 1),
        "disk_gb": round(parsed["disk_gb"], 1),
        "price_per_gpu": round(parsed["price_per_gpu"], 4),
        "hr": hr,
        "dl_mbps": round(parsed["dl_mbps"], 0),
        "tier": parsed["tier"],
        "reliability_pct": round(rel, 2),
        "reliability_warning": rel <= 0.0,
        "location": parsed["location"],
        "backbone_gb": backbone_gb,
        "backbone_fits_vram": backbone_fits_vram,
        "pull_est_min": pull_est_min,
        "pull_cost_estimate": pull_cost_est,
        "cost_2h": cost_2h,
    }


def rank_offers(executors, model_key, max_hr=1.25, min_dl=300.0, tier="secure", gpu_count=None):
    entry = MODELS[model_key]
    size_gb = float(entry["size_gb"])
    disk_min_gb = float(entry.get("disk_min_gb") or (size_gb + 80.0))
    engine = _model_engine(model_key, entry).lower()
    is_vllm = (engine == "vllm") or (model_key in ("qwen27", "nemo", "nemo-ultra"))

    candidates = []
    warnings = []
    tier_want = str(tier or "any").lower()

    for ex in executors:
        if ex.get("active") is False or ex.get("is_responsive") is False:
            continue
        parsed = _parse_executor_specs(ex)
        if parsed["avail_gpu_count"] <= 0 or parsed["price_per_gpu"] <= 0.0:
            continue
        if tier_want != "any" and parsed["tier"].lower() != tier_want:
            continue
        if parsed["disk_gb"] < disk_min_gb:
            continue
        if parsed["dl_mbps"] < min_dl:
            continue
        if parsed["reliability_pct"] > 0.0 and parsed["reliability_pct"] < 90.0:
            continue

        min_g = parsed["min_gpu_count"]
        avail = parsed["avail_gpu_count"]
        if gpu_count is not None:
            if gpu_count < min_g or gpu_count > avail:
                continue
            counts = [int(gpu_count)]
        else:
            counts = list(range(min_g, avail + 1))

        for n in counts:
            hr = n * parsed["price_per_gpu"]
            if hr > max_hr:
                continue
            total_vram = n * parsed["vram_each_gb"]
            if total_vram + parsed["ram_gb"] < size_gb + 24.0:
                continue
            if is_vllm and total_vram < size_gb * 0.95:
                continue
            cand = _score_candidate(ex, parsed, model_key, entry, n)
            candidates.append(cand)

    candidates.sort(
        key=lambda c: (
            not c["backbone_fits_vram"],
            c["reliability_warning"],
            2.0 * c["hr"] + c["pull_cost_estimate"],
            -c["dl_mbps"],
            -c["reliability_pct"],
        )
    )
    if any(c["reliability_warning"] for c in candidates):
        warnings.append("Some ranked offers report reliability_pct=0/unrated and are downranked.")
    return candidates, warnings


def find_executor_by_id(executors, selector):
    q = str(selector).strip()
    for ex in executors:
        if ex.get("id") == q:
            return ex
    matches = [ex for ex in executors if str(ex.get("id", "")).startswith(q)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        ids = [ex.get("id") for ex in matches[:5]]
        raise RuntimeError(f"Ambiguous --executor-id prefix {q!r}; matches: {', '.join(ids)}")
    raise RuntimeError(f"Executor {q!r} not found in Lium /executors")


# ---------------------------------------------------------------------------
# Template Management
# ---------------------------------------------------------------------------

def ensure_template(image=DEFAULT_IMAGE, tag=DEFAULT_TAG, name=DEFAULT_TEMPLATE_NAME, recreate=False, dry_run=False):
    templates = lium_request("GET", "/templates")
    if not isinstance(templates, list):
        templates = templates.get("templates") or templates.get("data") or []

    matches = [
        t for t in templates
        if t.get("docker_image") == image
        and t.get("docker_image_tag") == tag
        and t.get("status") == "CREATED"
        and not t.get("is_temporary")
        and not t.get("one_time_template")
    ]
    # Prefer user-owned templates over public system templates if both match
    zero_uid = "00000000-0000-0000-0000-000000000000"
    matches.sort(key=lambda t: (t.get("user_id") in (None, "", zero_uid), str(t.get("created_at") or "")))

    if matches and not recreate:
        return matches[0], False

    if dry_run:
        return {
            "id": "<will-create-template>",
            "name": name,
            "docker_image": image,
            "docker_image_tag": tag,
            "status": "DRY_RUN",
        }, True

    payload = {
        "name": name,
        "docker_image": image,
        "docker_image_tag": tag,
        "category": "PYTORCH",
        "volumes": ["/workspace"],
        "internal_ports": [22, 18000, 18010],
        "is_private": True,
        "one_time_template": False,
        "container_start_immediately": True,
        "supports_docker": True,
    }
    try:
        created = lium_request("POST", "/templates", payload=payload, timeout=30)
        return created, True
    except RuntimeError as e:
        if "HTTP 400" in str(e) or "HTTP 409" in str(e):
            payload["name"] = f"{name}-{int(time.time()) % 10000}"
            created = lium_request("POST", "/templates", payload=payload, timeout=30)
            return created, True
        raise


# ---------------------------------------------------------------------------
# Pull & Swap Helpers (timeout-immune async pull + swap)
# ---------------------------------------------------------------------------

def _format_pull_progress(pstat, prev_bytes, prev_ts, fallback_expected_gb):
    now = time.time()
    b_disk = float(pstat.get("bytes_downloaded") if pstat.get("bytes_downloaded") is not None else (pstat.get("bytes_on_disk") or 0.0))
    exp_gb = float(pstat.get("expected_gb") or fallback_expected_gb or 1.0)
    total_b = float(pstat.get("total_bytes") or (exp_gb * (1024 ** 3)))
    pct = pstat.get("pct")
    if pct is None:
        pct = min(100.0, (b_disk / max(1.0, total_b)) * 100.0)
    speed = pstat.get("mb_per_s")
    if speed is None:
        speed = pstat.get("speed_mb_s")
    if speed is None and prev_bytes is not None and prev_ts is not None and (now - prev_ts) > 0.5:
        speed = max(0.0, (b_disk - prev_bytes) / (now - prev_ts) / (1024 ** 2))
    elif speed is None and pstat.get("started_at") and (now - float(pstat["started_at"])) > 1.0:
        speed = b_disk / (now - float(pstat["started_at"])) / (1024 ** 2)
    gb_done = b_disk / (1024 ** 3)
    gb_tot = total_b / (1024 ** 3)
    speed_str = f"{float(speed):.1f} MB/s" if speed is not None else "? MB/s"
    eta_s = pstat.get("eta_s")
    eta_str = f" eta={float(eta_s):.0f}s" if eta_s is not None else ""
    return f"{float(pct):.1f}% ({gb_done:.2f}/{gb_tot:.1f} GB) @ {speed_str}{eta_str}", b_disk, now


def _is_cached_in_health(health, model_key):
    cached = health.get("cached_models")
    if isinstance(cached, list):
        return model_key in cached
    if isinstance(cached, dict):
        return bool(cached.get(model_key))
    return False


def pull_with_progress(ssh_info, model_key, timeout_s=1800):
    """Ensure model weights are cached via async /pull + /health progress polling."""
    code, health = swapd_get(ssh_info, "/health", timeout=20)
    if code == 200 and isinstance(health, dict) and _is_cached_in_health(health, model_key):
        return True, health

    pcode, presp = swapd_post(ssh_info, "/pull", {"model": model_key}, timeout=30)
    if pcode == 200 and isinstance(presp, dict) and presp.get("status") in ("complete", "already_complete"):
        _, health = swapd_get(ssh_info, "/health", timeout=20)
        return True, health
    if pcode == 409:
        target = (presp or {}).get("target")
        if target and target != model_key:
            raise RuntimeError(f"Another pull is already in progress on pod: {target}")
    elif pcode not in (200, 202):
        raise RuntimeError(f"POST /pull failed (HTTP {pcode}): {presp}")

    t0 = time.time()
    prev_bytes = None
    prev_ts = None
    fallback_gb = float(MODELS[model_key].get("size_gb") or 20.0)
    while time.time() - t0 < timeout_s:
        hcode, health = swapd_get(ssh_info, "/health", timeout=20)
        if hcode == 200 and isinstance(health, dict):
            pstat = health.get("pull_status") or {}
            state = pstat.get("state")
            pull_active = bool(health.get("pull_in_progress"))
            if state == "error":
                raise RuntimeError(f"Model pull failed for {model_key}: {pstat.get('error')}")
            if not pull_active:
                if _is_cached_in_health(health, model_key) or state in ("complete", "already_complete"):
                    print(f"[pull] {model_key}: complete", file=sys.stderr, flush=True)
                    return (state == "already_complete"), health
                if time.time() - t0 > 15 and pstat.get("model") == model_key and state not in ("pulling", None):
                    return False, health
            if pstat:
                msg, prev_bytes, prev_ts = _format_pull_progress(pstat, prev_bytes, prev_ts, fallback_gb)
                print(f"[pull] {model_key}: {msg}", file=sys.stderr, flush=True)
        time.sleep(5)
    raise TimeoutError(f"Timed out pulling {model_key} after {timeout_s}s")


def swap_and_gate(ssh_info, model_key, timeout_s=600, auto_pull=False):
    """Trigger /swap, recover via /health polling if HTTP times out, and gate on /v1/models."""
    t0 = time.time()
    scode, sresp = swapd_post(
        ssh_info,
        "/swap",
        {"model": model_key, "auto_pull": auto_pull, "timeout_s": timeout_s},
        timeout=min(timeout_s + 25, 625),
    )
    if scode in (400, 412, 500, 503, 507):
        raise RuntimeError(f"POST /swap failed (HTTP {scode}): {sresp}")

    if scode != 200:
        # Poll /health until swap completes
        while time.time() - t0 < timeout_s:
            hcode, health = swapd_get(ssh_info, "/health", timeout=20)
            if hcode == 200 and isinstance(health, dict) and not health.get("swap_in_progress"):
                if health.get("serving") and health.get("model") == model_key:
                    sresp = health
                    break
                if time.time() - t0 > 20 and health.get("model") == model_key and not health.get("drained"):
                    raise RuntimeError(f"Swap failed for {model_key}: {health}")
            time.sleep(5)
        else:
            raise TimeoutError(f"Timed out waiting for {model_key} to serve after {timeout_s}s")

    # Gate on OpenAI /v1/models returning non-empty model data
    gate_deadline = max(time.time() + 30, t0 + timeout_s)
    last_models = None
    while time.time() < gate_deadline:
        mcode, mbody = vllm_models(ssh_info, timeout=15)
        if mcode == 200 and isinstance(mbody, dict) and mbody.get("data"):
            last_models = mbody["data"]
            break
        time.sleep(2)
    if not last_models:
        raise RuntimeError(f"/v1/models gate failed after swapping to {model_key}")

    elapsed = round(time.time() - t0, 1)
    _, final_health = swapd_get(ssh_info, "/health", timeout=15)
    return sresp, final_health, last_models, elapsed


def _upload_pod_secrets_and_bootstrap(ssh_info, api_key, hf_tok, ts_key, hostname):
    """Upload /workspace/.vllm_api_key and /workspace/.env via stdin, then bootstrap."""
    r1 = ssh_exec(
        ssh_info,
        "mkdir -p /workspace && umask 077 && cat > /workspace/.vllm_api_key && chmod 600 /workspace/.vllm_api_key",
        stdin_data=api_key.strip() + "\n",
        timeout=30,
    )
    if r1.returncode != 0:
        raise RuntimeError(f"Failed uploading /workspace/.vllm_api_key: {redact_text(r1.stderr)}")

    env_lines = [
        "HF_HOME=/workspace/.hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER=1",
        "VLLM_CACHE_ROOT=/workspace/.vllm_cache",
        "TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor",
        "TRITON_CACHE_DIR=/workspace/.cache/triton",
        "VLLM_SERVER_DEV_MODE=1",
        f"SPARK_TS_HOSTNAME={hostname.strip()}",
    ]
    if hf_tok:
        env_lines.append(f"HF_TOKEN={hf_tok.strip()}")
    if ts_key:
        env_lines.append(f"TAILSCALE_AUTHKEY={ts_key.strip()}")

    r2 = ssh_exec(
        ssh_info,
        "mkdir -p /workspace && umask 077 && cat > /workspace/.env && chmod 600 /workspace/.env",
        stdin_data="\n".join(env_lines) + "\n",
        timeout=30,
    )
    if r2.returncode != 0:
        raise RuntimeError(f"Failed uploading /workspace/.env: {redact_text(r2.stderr)}")

    r3 = ssh_exec(
        ssh_info,
        "if [ -x /opt/spark/bin/lium-bootstrap.sh ]; then /opt/spark/bin/lium-bootstrap.sh; else /opt/spark/bin/bootstrap.sh; fi",
        timeout=180,
    )
    if r3.returncode != 0:
        raise RuntimeError(
            f"Bootstrap failed (rc={r3.returncode}): {redact_text((r3.stderr or r3.stdout)[-1000:])}"
        )


def _wait_for_pod_running(pod_id, timeout_s=600):
    t0 = time.time()
    last_stage = None
    fail_states = {"CREATION_FAILED", "FAILED", "TERMINATED", "ERROR", "DELETED"}
    while time.time() - t0 < timeout_s:
        pod = lium_request("GET", f"/pods/{pod_id}")
        status = str(pod.get("status") or "").upper()
        cp = pod.get("create_progress") or {}
        stage = cp.get("stage") or pod.get("phase") or status
        if stage != last_stage:
            msg = cp.get("message") or ""
            suffix = f" ({msg[:120]})" if msg else ""
            print(f"[pod {pod_id[:8]}] status={status} stage={stage}{suffix}", file=sys.stderr, flush=True)
            last_stage = stage
        if status == "RUNNING":
            return pod
        if status in fail_states:
            try:
                lium_request("DELETE", f"/pods/{pod_id}", timeout=20)
            except Exception:
                pass
            remove_pod_state(pod_id)
            raise RuntimeError(f"Pod {pod_id} entered failure state {status} (cleaned up via DELETE)")
        time.sleep(4)
    raise TimeoutError(f"Timed out waiting for pod {pod_id} to reach RUNNING after {timeout_s}s")


def _wait_for_ssh_ready(pod, timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = ssh_exec(pod, "echo ok", timeout=15)
            if r.returncode == 0 and "ok" in r.stdout:
                return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"Timed out waiting for SSH on pod {pod.get('id')}")


def _wait_for_swapd_ready(pod, timeout_s=90):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        code, health = swapd_get(pod, "/health", timeout=15)
        if code == 200 and isinstance(health, dict):
            return health
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for spark-swapd /health on pod {pod.get('id')}")


def _destroy_pod_by_id(pod_id, dry_run=False):
    if dry_run:
        return {"pod_id": str(pod_id), "status": "dry_run_would_destroy"}
    try:
        pod = lium_request("GET", f"/pods/{pod_id}")
        if str(pod.get("status") or "").upper() == "RUNNING" and pod.get("ssh_connect_cmd"):
            swapd_post(pod, "/drain", {}, timeout=25)
    except Exception:
        pass

    try:
        lium_request("DELETE", f"/pods/{pod_id}", timeout=30)
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            raise

    # Verify removal
    verified = False
    for _ in range(8):
        pods = lium_request("GET", "/pods")
        if not isinstance(pods, list):
            pods = pods.get("pods") or pods.get("data") or []
        matching = [p for p in pods if str(p.get("id")) == str(pod_id)]
        if not matching or str(matching[0].get("status", "")).upper() in ("TERMINATED", "DELETED"):
            verified = True
            break
        time.sleep(2)

    remove_pod_state(pod_id)
    return {"pod_id": str(pod_id), "status": "destroyed", "verified_removed": verified}


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_balance(args):
    me = lium_request("GET", "/users/me")
    pods = lium_request("GET", "/pods")
    if not isinstance(pods, list):
        pods = pods.get("pods") or pods.get("data") or []

    active_pods = []
    for p in pods:
        active_pods.append({
            "id": p.get("id"),
            "name": p.get("pod_name"),
            "status": p.get("status"),
            "gpu": f"{p.get('gpu_count')}x {p.get('gpu_name')}",
            "hourly_price": _pod_price_hr(p),
            "spend_to_date": p.get("spend_to_date", 0.0),
            "removal_scheduled_at": p.get("removal_scheduled_at"),
            "ssh_connect_cmd": p.get("ssh_connect_cmd"),
            "ports_mapping": parse_ports_mapping(p.get("ports_mapping")),
        })

    out = {
        "balance": me.get("balance"),
        "estimated_balance": me.get("estimated_balance"),
        "burn_per_hour": me.get("burn_per_hour"),
        "active_pods": active_pods,
    }
    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"Balance:           ${float(out['balance'] or 0):.4f}")
    print(f"Estimated Balance: ${float(out['estimated_balance'] or 0):.4f}")
    print(f"Burn Per Hour:     ${float(out['burn_per_hour'] or 0):.4f}/hr")
    print(f"Active Pods:       {len(active_pods)}")
    for p in active_pods:
        print(
            f"  - {p['id']} | {p['name']} | {p['status']} | {p['gpu']} | "
            f"${p['hourly_price']:.3f}/hr | spent=${float(p['spend_to_date'] or 0):.4f} | "
            f"removal={p['removal_scheduled_at'] or 'none'}"
        )
        print(f"    ssh:   {p['ssh_connect_cmd']}")
        print(f"    ports: {json.dumps(p['ports_mapping'])}")


def cmd_models(args):
    health = None
    pod = None
    try:
        pod = resolve_pod(args.pod, allow_none=not bool(args.pod))
        if pod and str(pod.get("status") or "").upper() == "RUNNING":
            code, h = swapd_get(pod, "/health", timeout=15)
            if code == 200 and isinstance(h, dict):
                health = h
    except Exception as e:
        if args.pod:
            raise
        print(f"WARN: could not query pod health: {redact_text(e)}", file=sys.stderr)

    # Fallback check if swapd /health does not report cached_models
    cached_set = set()
    if isinstance(health, dict):
        cm = health.get("cached_models")
        if isinstance(cm, list):
            cached_set = set(cm)
        elif isinstance(cm, dict):
            cached_set = {k for k, v in cm.items() if v}
        elif pod:
            r = ssh_exec(pod, "ls -1 /workspace/models/*/.complete 2>/dev/null || true", timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                dirs_done = {str(pathlib.Path(line.strip()).parent) for line in r.stdout.splitlines() if line.strip()}
                for k, v in MODELS.items():
                    mdir = v.get("dir")
                    if mdir and str(pathlib.Path(mdir)) in dirs_done:
                        cached_set.add(k)

    serving_models = set()
    if isinstance(health, dict) and health.get("serving"):
        if health.get("model"):
            serving_models.add(health["model"])
        for am in (health.get("active_models") or []):
            serving_models.add(am)

    rows = []
    for k in sorted(MODELS.keys()):
        v = MODELS[k]
        row = {
            "key": k,
            "size_gb": v.get("size_gb"),
            "backbone_gb": _model_backbone_gb(k, v),
            "disk_min_gb": v.get("disk_min_gb"),
            "engine": _model_engine(k, v),
            "served_name": _model_served_name(k, v),
            "cached": (k in cached_set) if health else None,
            "serving": (k in serving_models) if health else False,
        }
        rows.append(row)

    if args.json:
        print(json.dumps({"pod_id": pod.get("id") if pod else None, "models": rows}, indent=2))
        return

    header = f"Catalog ({len(rows)} models)" + (f" [pod {pod['id'][:8]}]" if pod else "")
    print(header)
    for r in rows:
        tags = []
        if health is not None:
            tags.append("[CACHED]" if r["cached"] else "[PULL NEEDED]")
            if r["serving"]:
                tags.append("[SERVING]")
        tag_str = (" " + " ".join(tags)) if tags else ""
        print(
            f"  {r['key']:<16} size={r['size_gb']}GB  backbone={r['backbone_gb']:.0f}GB  "
            f"disk>={r['disk_min_gb']}GB  engine={r['engine']:<12} served={r['served_name']}{tag_str}"
        )


def cmd_offers(args):
    executors = lium_request("GET", "/executors")
    if not isinstance(executors, list):
        executors = executors.get("executors") or executors.get("data") or []
    if args.min_dl is None:
        min_dl, dl_total_gb, ready_min = auto_min_dl([args.model], args.ready_min)
    else:
        min_dl = float(args.min_dl)
        _, dl_total_gb, ready_min = auto_min_dl([args.model], args.ready_min)
    ranked, warnings = rank_offers(
        executors,
        model_key=args.model,
        max_hr=args.max_hr,
        min_dl=min_dl,
        tier=args.tier,
        gpu_count=args.gpu_count,
    )
    top = ranked[:args.limit]
    entry = MODELS[args.model]
    payload = {
        "model": args.model,
        "size_gb": entry["size_gb"],
        "backbone_gb": _model_backbone_gb(args.model, entry),
        "disk_min_gb": entry.get("disk_min_gb"),
        "engine": _model_engine(args.model, entry),
        "filters": {
            "max_hr": args.max_hr,
            "min_dl": min_dl,
            "tier": args.tier,
            "gpu_count": args.gpu_count,
        },
        "total_matching": len(ranked),
        "warnings": warnings,
        "offers": top,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print(
        f"Lium Offers for '{args.model}' (size={entry['size_gb']}GB, backbone={_model_backbone_gb(args.model, entry):.0f}GB, "
        f"disk>={entry.get('disk_min_gb')}GB, hr<=${args.max_hr:.2f}, dl>={min_dl:.0f}Mbps, tier={args.tier}): "
        f"{len(ranked)} match"
    )
    for w in warnings:
        print(f"  WARN: {w}")
    if not top:
        print("  (none matched; try raising --max-hr, lowering --min-dl, or passing --tier any)")
        return
    for i, o in enumerate(top, 1):
        fit_tag = "VRAM-fit" if o["backbone_fits_vram"] else "VRAM<backbone"
        rel_str = f"{o['reliability_pct']:.1f}%" if not o["reliability_warning"] else "0%(unrated)"
        print(
            f"  {i}. {o['id8']} | {o['gpu_count']}x {o['machine_name']} ({o['total_vram_gb']}GB VRAM, "
            f"{o['ram_gb']}GB RAM, {o['disk_gb']}GB free) | ${o['hr']:.3f}/hr | "
            f"dl={o['dl_mbps']:.0f}Mbps | {o['tier']} | rel={rel_str} | "
            f"{fit_tag} | pull~{o['pull_est_min']:.1f}m | 2h=${o['cost_2h']:.2f} | {o['location']}"
        )


def cmd_ensure_template(args):
    tmpl, created = ensure_template(
        image=args.image,
        tag=args.tag,
        name=args.name,
        recreate=args.recreate,
        dry_run=False,
    )
    print(json.dumps({"created": created, "template": tmpl}, indent=2))


DEFAULT_STARTER_MODEL = "qwen4-gguf"
DEFAULT_PRELOAD_QUEUE = ["qwen27", "fnext-gguf", "ds1017-coder"]
READY_TARGET_MIN = 10.0      # the whole download set must be on disk within this many minutes
DL_EFFICIENCY = 0.85         # fraction of a node's listed line speed a pull is assumed to sustain


def auto_min_dl(model_keys, ready_min=None):
    """Listed download speed (Mbps) needed for every model in `model_keys` to land within `ready_min`.

    Returns (min_dl_mbps, total_gb, minutes). Used instead of a fixed floor so a spawn's starter
    model plus its background preload queue are all on disk inside the target window.
    """
    keys = []
    for k in model_keys or []:
        if k in MODELS and k not in keys:
            keys.append(k)
    total_gb = sum(float(MODELS[k].get("size_gb") or 0.0) for k in keys)
    minutes = READY_TARGET_MIN if ready_min is None else float(ready_min)
    if total_gb <= 0 or minutes <= 0:
        return 0.0, total_gb, minutes
    return round(total_gb * 8000.0 / (minutes * 60.0) / DL_EFFICIENCY, 1), total_gb, minutes


def _resolve_preload_models(preload_arg, primary_model, final_health=None, selected_offer=None):
    if not preload_arg or str(preload_arg).strip().lower() == "none":
        return []
    raw_arg = str(preload_arg).strip()
    if raw_arg.lower() == "auto":
        cands = [m for m in DEFAULT_PRELOAD_QUEUE if m != primary_model and m in MODELS]
    else:
        cands = [m.strip() for m in raw_arg.split(",") if m.strip()]
        for m in cands:
            if m not in MODELS:
                raise ValueError(f"Unknown preload model '{m}'; valid: {', '.join(sorted(MODELS.keys()))}")
        cands = [m for m in cands if m != primary_model]

    if raw_arg.lower() != "auto":
        return cands

    # Filter auto preload queue to models that fit remaining pod disk and total VRAM+RAM
    disk_free = None
    if isinstance(final_health, dict) and final_health.get("disk_free_gb") is not None:
        disk_free = float(final_health["disk_free_gb"])
    elif selected_offer and selected_offer.get("disk_gb") is not None:
        disk_free = max(0.0, float(selected_offer["disk_gb"]) - float(MODELS[primary_model].get("size_gb", 0)))

    total_vram = None
    avail_ram = None
    if isinstance(final_health, dict):
        gpus = final_health.get("gpus") or []
        if gpus:
            total_vram = sum(float(g.get("total_gb") or 0) for g in gpus)
        mem = final_health.get("mem") or {}
        if mem.get("total_gb") is not None:
            avail_ram = float(mem["total_gb"])
    if total_vram is None and selected_offer:
        total_vram = float(selected_offer.get("total_vram_gb") or 0)
    if avail_ram is None and selected_offer:
        avail_ram = float(selected_offer.get("ram_gb") or 0)

    filtered = []
    remaining_disk = disk_free
    for m in cands:
        ent = MODELS[m]
        sz = float(ent.get("size_gb") or 40.0)
        if remaining_disk is not None and (remaining_disk - sz) < 60.0:
            continue
        if total_vram is not None and avail_ram is not None:
            if _model_engine(m, ent) == "vllm":
                if total_vram < sz * 0.95:
                    continue
            elif (total_vram + avail_ram) < (sz + 24.0):
                continue
        filtered.append(m)
        if remaining_disk is not None:
            remaining_disk -= sz
    return filtered


def cmd_spawn(args):
    t_start = time.time()
    explicit_model = args.model is not None
    model_key = args.model or DEFAULT_STARTER_MODEL
    preload_arg = args.preload if args.preload is not None else ("none" if explicit_model else "auto")
    if preload_arg and preload_arg.strip().lower() not in ("auto", "none"):
        _resolve_preload_models(preload_arg, model_key)
    dl_keys = [model_key] + _resolve_preload_models(preload_arg, model_key)
    needed_dl, dl_total_gb, dl_ready_min = auto_min_dl(dl_keys, args.ready_min)
    if args.min_dl is not None:
        min_dl = float(args.min_dl)
        dl_floor_source = "explicit"
    else:
        min_dl = needed_dl
        dl_floor_source = "auto"
    download_plan = {
        "models": dl_keys,
        "total_gb": dl_total_gb,
        "ready_target_min": dl_ready_min,
        "needed_mbps": needed_dl,
        "min_dl_mbps": min_dl,
        "floor_source": dl_floor_source,
    }

    me = lium_request("GET", "/users/me")
    balance = float(me.get("balance") or 0.0)

    executors = lium_request("GET", "/executors")
    if not isinstance(executors, list):
        executors = executors.get("executors") or executors.get("data") or []

    entry = MODELS[model_key]
    if args.executor_id:
        ex = find_executor_by_id(executors, args.executor_id)
        parsed = _parse_executor_specs(ex)
        if args.gpu_count is not None:
            n = int(args.gpu_count)
            if n < parsed["min_gpu_count"] or n > parsed["avail_gpu_count"]:
                raise RuntimeError(
                    f"Executor {ex['id']} supports {parsed['min_gpu_count']}..{parsed['avail_gpu_count']} GPUs, got {n}"
                )
            selected = _score_candidate(ex, parsed, model_key, entry, n)
        else:
            ranked_one, _ = rank_offers(
                [ex],
                model_key=model_key,
                max_hr=max(args.max_hr, parsed["avail_gpu_count"] * parsed["price_per_gpu"]),
                min_dl=0.0,
                tier="any",
                gpu_count=None,
            )
            if ranked_one:
                selected = ranked_one[0]
            else:
                selected = _score_candidate(ex, parsed, model_key, entry, parsed["min_gpu_count"])
    else:
        offer_model = "ds1017-coder" if (preload_arg.strip().lower() == "auto" and "ds1017-coder" in MODELS) else model_key
        ranked, _ = rank_offers(
            executors,
            model_key=offer_model,
            max_hr=args.max_hr,
            min_dl=min_dl,
            tier=args.tier,
            gpu_count=args.gpu_count,
        )
        if preload_arg.strip().lower() == "auto":
            ranked = [r for r in ranked if r["disk_gb"] >= 380.0]
        if not ranked and offer_model != model_key:
            ranked, _ = rank_offers(
                executors,
                model_key=model_key,
                max_hr=args.max_hr,
                min_dl=min_dl,
                tier=args.tier,
                gpu_count=args.gpu_count,
            )
        if not ranked and dl_floor_source == "auto":
            # Strict ready target met nothing: name the closest qualifying node and its real time.
            closest, _ = rank_offers(
                executors, model_key=offer_model, max_hr=args.max_hr, min_dl=0.0,
                tier=args.tier, gpu_count=args.gpu_count,
            )
            if preload_arg.strip().lower() == "auto":
                closest = [r for r in closest if r["disk_gb"] >= 380.0]
            if closest:
                c = closest[0]
                c_min = dl_total_gb * 8000.0 / max(1.0, float(c.get("dl_mbps") or 0.0) * DL_EFFICIENCY) / 60.0
                raise RuntimeError(
                    f"No executor can download {dl_total_gb:.0f} GB within {dl_ready_min:.0f} min "
                    f"(needs {needed_dl:.0f} Mbps; max_hr={args.max_hr}, tier={args.tier}). "
                    f"Closest qualifying node: {c['id8']} ({c['machine_name']} x{c['gpu_count']}, "
                    f"${c['hr']}/hr, {c['dl_mbps']:.0f} Mbps) -> about {c_min:.1f} min. "
                    f"Re-run with --ready-min {math.ceil(c_min)} to accept it."
                )
        if not ranked:
            raise RuntimeError(
                f"No executor matched filters for {model_key!r} "
                f"(max_hr={args.max_hr}, min_dl={min_dl}, tier={args.tier}, gpu_count={args.gpu_count})"
            )
        selected = ranked[0]

    node_dl = float(selected.get("dl_mbps") or 0.0)
    download_plan["node_dl_mbps"] = node_dl
    download_plan["est_ready_min"] = round(dl_total_gb * 8000.0 / max(1.0, node_dl * DL_EFFICIENCY) / 60.0, 1)
    download_plan["meets_ready_target"] = bool(node_dl >= needed_dl)

    hr = float(selected["hr"])
    min_required = round(0.25 * hr, 4)
    if not args.dry_run and balance < min_required:
        raise RuntimeError(
            f"Insufficient Lium balance ${balance:.4f}; need at least 15-min minimum ${min_required:.4f} "
            f"(0.25 * ${hr:.3f}/hr)"
        )

    pubkey, primary_priv, _ = resolve_ssh_keys()
    if not pubkey:
        raise RuntimeError("No SSH public key found (checked LIUM_SSH_PUBKEY, ~/.ssh/id_ed25519.pub, ~/.ssh/spark_mesh.pub)")

    spark_key = get_or_create_spark_api_key()
    hf_tok = get_hf_token()
    ts_key = get_tailscale_authkey()

    tmpl, tmpl_will_create = ensure_template(
        image=args.image,
        tag=args.tag,
        name=DEFAULT_TEMPLATE_NAME,
        recreate=False,
        dry_run=args.dry_run,
    )
    template_id = tmpl.get("id") or (tmpl.get("template") or {}).get("id")
    pod_name = f"spark-{model_key[:10]}-{int(time.time()) % 10000}"

    rent_payload = {
        "pod_name": pod_name,
        "template_id": template_id,
        "gpu_count": selected["gpu_count"],
        "user_public_key": pubkey,
        "termination_hours": int(args.hours),
        "initial_port_count": 3,
        "expected_price_per_gpu_hour": selected["price_per_gpu"],
    }

    if args.dry_run:
        planned_preload = _resolve_preload_models(preload_arg, model_key, selected_offer=selected)
        print(json.dumps({
            "dry_run": True,
            "model": model_key,
            "preload_queue": planned_preload,
            "download_plan": download_plan,
            "balance": round(balance, 4),
            "min_balance_required": min_required,
            "balance_sufficient": balance >= min_required,
            "selected_offer": selected,
            "estimated_pull_min": selected["pull_est_min"],
            "estimated_hours_cost": round(args.hours * hr, 4),
            "template": {
                "image": f"{args.image}:{args.tag}",
                "template_id": template_id,
                "would_create": tmpl_will_create,
            },
            "rent_payload": {**rent_payload, "user_public_key": pubkey[:32] + "..."},
            "tailscale_autojoin_configured": bool(ts_key),
            "hf_token_configured": bool(hf_tok),
            "api_key_file": str(SPARK_API_KEY_FILE),
        }, indent=2))
        return

    rent_resp = lium_request("POST", f"/executors/{selected['executor_id']}/rent", payload=rent_payload, timeout=45)
    pod_id = rent_resp.get("id") or rent_resp.get("pod_id") or (rent_resp.get("pod") or {}).get("id")
    if not pod_id:
        pods = lium_request("GET", "/pods")
        for p in (pods if isinstance(pods, list) else []):
            if p.get("pod_name") == pod_name:
                pod_id = p.get("id")
                break
    if not pod_id:
        raise RuntimeError(f"POST /executors/{selected['executor_id']}/rent did not return pod id: {redact_text(rent_resp)}")

    record_pod_state(pod_id, {
        "pod_name": pod_name,
        "executor_id": selected["executor_id"],
        "model": model_key,
        "gpu_name": selected["machine_name"],
        "gpu_count": selected["gpu_count"],
        "price_per_hour": hr,
        "tier": selected["tier"],
        "ssh_key": primary_priv,
        "created_at": time.time(),
    })

    try:
        pod = _wait_for_pod_running(pod_id, timeout_s=min(args.timeout, 900))
        ssh_ready_s = _wait_for_ssh_ready(pod, timeout_s=180)
        _upload_pod_secrets_and_bootstrap(pod, spark_key, hf_tok, ts_key, args.hostname)
        _wait_for_swapd_ready(pod, timeout_s=90)

        cached_hit, _ = pull_with_progress(pod, model_key, timeout_s=args.timeout)
        swap_resp, final_health, models_data, swap_s = swap_and_gate(
            pod, model_key, timeout_s=min(args.timeout, 900), auto_pull=False
        )

        preload_queue = _resolve_preload_models(
            preload_arg, model_key, final_health=final_health, selected_offer=selected
        )
        preload_resp = None
        if preload_queue:
            _, preload_resp = swapd_post(
                pod, "/preload", {"models": preload_queue, "min_free_gb": 60}, timeout=20
            )
            _, final_health = swapd_get(pod, "/health", timeout=15)

        pod = lium_request("GET", f"/pods/{pod_id}")
        endpoints = compute_endpoints(pod, final_health)
    except Exception as exc:
        msg = redact_text(exc)
        if "cleaned up via DELETE" in msg:
            raise
        raise RuntimeError(
            f"{msg} [pod_id={pod_id}; if still running, run: liumctl.py destroy --pod {pod_id}]"
        ) from None

    record_pod_state(pod_id, {
        "pod_name": pod.get("pod_name") or pod_name,
        "model": model_key,
        "served_name": _model_served_name(model_key, entry),
        "ssh_connect_cmd": pod.get("ssh_connect_cmd"),
        "ports_mapping": parse_ports_mapping(pod.get("ports_mapping")),
        "api_key_file": str(SPARK_API_KEY_FILE),
        **endpoints,
    })

    result = {
        "status": "healthy",
        "pod_id": pod_id,
        "pod_name": pod.get("pod_name") or pod_name,
        "model": model_key,
        "served_name": _model_served_name(model_key, entry),
        "cached_hit": cached_hit,
        "download_plan": download_plan,
        "preload": preload_resp,
        "offer": selected,
        "ssh_ready_s": ssh_ready_s,
        "swap_s": swap_s,
        "total_s": round(time.time() - t_start, 1),
        "ssh_connect_cmd": pod.get("ssh_connect_cmd"),
        "ports_mapping": parse_ports_mapping(pod.get("ports_mapping")),
        "api_key_file": str(SPARK_API_KEY_FILE),
        "v1_models": [m.get("id") for m in models_data],
        **endpoints,
        "health": final_health,
    }
    print(json.dumps(result, indent=2))


def cmd_status(args):
    pod = resolve_pod(args.pod)
    health = None
    models_data = None
    health_error = None
    if str(pod.get("status") or "").upper() == "RUNNING" and pod.get("ssh_connect_cmd"):
        code, h = swapd_get(pod, "/health", timeout=20)
        if code == 200 and isinstance(h, dict):
            health = h
            mcode, mbody = vllm_models(pod, timeout=10)
            if mcode == 200 and isinstance(mbody, dict):
                models_data = [m.get("id") for m in (mbody.get("data") or [])]
        else:
            health_error = h
    endpoints = compute_endpoints(pod, health)
    out = {
        "pod_id": pod.get("id"),
        "pod_name": pod.get("pod_name"),
        "status": pod.get("status"),
        "gpu": f"{pod.get('gpu_count')}x {pod.get('gpu_name')}",
        "hourly_price": _pod_price_hr(pod),
        "spend_to_date": pod.get("spend_to_date"),
        "removal_scheduled_at": pod.get("removal_scheduled_at"),
        "ssh_connect_cmd": pod.get("ssh_connect_cmd"),
        "ports_mapping": parse_ports_mapping(pod.get("ports_mapping")),
        "api_key_file": str(SPARK_API_KEY_FILE),
        **endpoints,
        "v1_models": models_data,
        "health": health,
    }
    if health_error is not None:
        out["health_error"] = health_error
    print(json.dumps(out, indent=2))


def cmd_pull(args):
    pod = resolve_pod(args.pod)
    if str(pod.get("status") or "").upper() != "RUNNING":
        raise RuntimeError(f"Pod {pod.get('id')} is {pod.get('status')}; must be RUNNING")
    if args.sync:
        cached_hit, health = pull_with_progress(pod, args.model, timeout_s=1800)
        print(json.dumps({
            "pod_id": pod.get("id"),
            "model": args.model,
            "sync": True,
            "already_cached": cached_hit,
            "health": health,
        }, indent=2))
        return

    code, resp = swapd_post(pod, "/pull", {"model": args.model, "sync": False}, timeout=30)
    print(json.dumps({"pod_id": pod.get("id"), "http_code": code, "pull": resp}, indent=2))
    if code not in (200, 202):
        sys.exit(1)


def cmd_swap(args):
    t0 = time.time()
    pod = resolve_pod(args.pod)
    if str(pod.get("status") or "").upper() != "RUNNING":
        raise RuntimeError(f"Pod {pod.get('id')} is {pod.get('status')}; must be RUNNING")

    cached_hit, _ = pull_with_progress(pod, args.model, timeout_s=args.timeout)
    _, final_health, models_data, swap_s = swap_and_gate(
        pod, args.model, timeout_s=min(args.timeout, 900), auto_pull=False
    )
    endpoints = compute_endpoints(pod, final_health)
    record_pod_state(pod["id"], {
        "model": args.model,
        "served_name": _model_served_name(args.model, MODELS[args.model]),
        **endpoints,
    })
    print(json.dumps({
        "status": "healthy",
        "pod_id": pod.get("id"),
        "model": args.model,
        "served_name": _model_served_name(args.model, MODELS[args.model]),
        "cached_hit": cached_hit,
        "swap_seconds": swap_s,
        "total_seconds": round(time.time() - t0, 1),
        "v1_models": [m.get("id") for m in models_data],
        **endpoints,
        "health": final_health,
    }, indent=2))


def cmd_preload(args):
    pod = resolve_pod(args.pod)
    if str(pod.get("status") or "").upper() != "RUNNING":
        raise RuntimeError(f"Pod {pod.get('id')} is {pod.get('status')}; must be RUNNING")
    if args.stop:
        code, resp = swapd_post(pod, "/preload/stop", {}, timeout=25)
        print(json.dumps({"pod_id": pod.get("id"), "http_code": code, "preload": resp}, indent=2))
        if code != 200:
            sys.exit(1)
        return
    raw_models = (args.models or "").strip()
    if not raw_models:
        raise RuntimeError("Pass --models m1,m2 or --stop")
    models_list = [m.strip() for m in raw_models.split(",") if m.strip()]
    for m in models_list:
        if m not in MODELS:
            raise ValueError(f"Unknown model '{m}'; valid: {', '.join(sorted(MODELS.keys()))}")
    code, resp = swapd_post(
        pod,
        "/preload",
        {"models": models_list, "min_free_gb": float(args.min_free_gb)},
        timeout=25,
    )
    print(json.dumps({"pod_id": pod.get("id"), "http_code": code, "preload": resp}, indent=2))
    if code not in (200, 202):
        sys.exit(1)


def cmd_evict(args):
    pod = resolve_pod(args.pod)
    if str(pod.get("status") or "").upper() != "RUNNING":
        raise RuntimeError(f"Pod {pod.get('id')} is {pod.get('status')}; must be RUNNING")
    code, resp = swapd_post(pod, "/evict", {"model": args.model}, timeout=60)
    print(json.dumps({"pod_id": pod.get("id"), "http_code": code, "evict": resp}, indent=2))
    if code != 200:
        sys.exit(1)


def cmd_tailscale_join(args):
    pod = resolve_pod(args.pod)
    if str(pod.get("status") or "").upper() != "RUNNING":
        raise RuntimeError(f"Pod {pod.get('id')} is {pod.get('status')}; must be RUNNING")

    sock = "/var/run/tailscale/tailscaled.sock"
    cmd_up = (
        f"tailscale --socket={sock} up "
        f"--hostname={shlex.quote(args.hostname)} --accept-dns=false"
    )
    rc, _ = ssh_exec_stream(pod, cmd_up, timeout=300)
    if rc != 0:
        raise RuntimeError(f"tailscale up failed with exit code {rc}")

    mode_res = ssh_exec(pod, "cat /workspace/.tailscale/mode 2>/dev/null || echo kernel", timeout=15)
    mode = (mode_res.stdout or "kernel").strip()
    if "userspace" in mode.lower():
        for p in (VLLM_PORT, SWAPD_PORT):
            sr = ssh_exec(
                pod,
                f"tailscale --socket={sock} serve --bg --tcp={p} tcp://127.0.0.1:{p}",
                timeout=20,
            )
            if sr.returncode != 0:
                print(f"WARN: tailscale serve --tcp={p} failed: {redact_text(sr.stderr)}", file=sys.stderr)

    ip_res = ssh_exec(pod, f"tailscale --socket={sock} ip -4 | head -n 1", timeout=15)
    ts_ip = (ip_res.stdout or "").strip()
    if not ts_ip:
        raise RuntimeError("tailscale joined, but could not obtain IPv4 address")

    tailnet_v1 = f"http://{ts_ip}:{VLLM_PORT}/v1"
    record_pod_state(pod["id"], {
        "tailnet_ip": ts_ip,
        "tailnet_v1_url": tailnet_v1,
        "tailscale_mode": mode,
    })
    print(json.dumps({
        "status": "joined",
        "pod_id": pod.get("id"),
        "hostname": args.hostname,
        "mode": mode,
        "tailnet_ip": ts_ip,
        "tailnet_v1_url": tailnet_v1,
    }, indent=2))


def cmd_destroy(args):
    pods = lium_request("GET", "/pods")
    if not isinstance(pods, list):
        pods = pods.get("pods") or pods.get("data") or []
    state = load_state()

    targets = []
    if args.all:
        seen = set()
        for p in pods:
            if p.get("id") and p["id"] not in seen:
                targets.append(p["id"])
                seen.add(p["id"])
        for pid in state["pods"]:
            if pid not in seen:
                targets.append(pid)
                seen.add(pid)
    elif args.pod:
        pod = resolve_pod(args.pod)
        targets = [pod["id"]]
    else:
        active = [p for p in pods if str(p.get("status", "")).upper() not in ("TERMINATED", "DELETED")]
        if len(active) == 1:
            targets = [active[0]["id"]]
        elif len(active) == 0 and len(state["pods"]) == 1:
            targets = list(state["pods"].keys())
        elif len(active) == 0 and not state["pods"]:
            print(json.dumps({"destroyed": []}, indent=2))
            return
        else:
            desc = [f"{p.get('id')} ({p.get('pod_name')})" for p in active]
            raise RuntimeError(f"Multiple pods exist; specify --pod <id> or --all: {', '.join(desc)}")

    results = [_destroy_pod_by_id(tid, dry_run=args.dry_run) for tid in targets]
    print(json.dumps({"destroyed": results}, indent=2))


def cmd_idle_reaper(args):
    state = load_state()
    now = time.time()
    idle_sec = float(args.idle_min) * 60.0
    report = []

    for pid, entry in list(state["pods"].items()):
        item = {"pod_id": pid, "pod_name": entry.get("pod_name"), "model": entry.get("model"), "action": "keep"}
        try:
            try:
                pod = lium_request("GET", f"/pods/{pid}")
            except RuntimeError as e:
                if "HTTP 404" in str(e):
                    remove_pod_state(pid)
                    item["action"] = "cleaned_missing"
                    report.append(item)
                    continue
                raise

            status = str(pod.get("status") or "").upper()
            if status != "RUNNING":
                age = now - float(entry.get("created_at") or now)
                item["pod_status"] = status
                item["age_s"] = round(age, 1)
                if status in ("CREATION_FAILED", "FAILED", "TERMINATED", "DELETED") or age >= idle_sec:
                    if args.check_only:
                        item["action"] = "would_destroy_not_running"
                    else:
                        item["action"] = _destroy_pod_by_id(pid)["status"]
                report.append(item)
                continue

            code, health = swapd_get(pod, "/health", timeout=15)
            if code != 200 or not isinstance(health, dict):
                item["reason"] = f"swapd_unreachable (http={code})"
                report.append(item)
                continue

            if health.get("swap_in_progress") or health.get("pull_in_progress"):
                item["reason"] = "swap_or_pull_active"
                report.append(item)
                continue

            last_act = health.get("last_activity_ts") or entry.get("created_at") or now
            idle_for = now - float(last_act)
            item["idle_s"] = round(idle_for, 1)
            if idle_for >= idle_sec:
                if args.check_only:
                    item["action"] = "would_destroy_idle"
                else:
                    item["action"] = _destroy_pod_by_id(pid)["status"]
            report.append(item)
        except Exception as e:
            item["error"] = redact_text(e)
            report.append(item)

    print(json.dumps({"idle_min": args.idle_min, "check_only": args.check_only, "pods": report}, indent=2))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description="Lium GPU ephemeral lifecycle, offer ranking & spark-swapd CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    model_choices = sorted(MODELS.keys())

    pb = sub.add_parser("balance", help="Show Lium account balance, burn rate, and active pods")
    pb.add_argument("--json", action="store_true")

    pm = sub.add_parser("models", help="List catalog models and active pod cache/serving state")
    pm.add_argument("--pod", default=None, help="Pod ID or prefix")
    pm.add_argument("--json", action="store_true")

    po = sub.add_parser("offers", help="Rank live Lium executors for a model")
    po.add_argument("--model", required=True, choices=model_choices)
    po.add_argument("--max-hr", type=float, default=1.25)
    po.add_argument("--min-dl", type=float, default=None,
                    help="Min listed download speed (Mbps). Default: derived so this model lands within --ready-min")
    po.add_argument("--ready-min", type=float, default=READY_TARGET_MIN,
                    help="Minutes the model download must finish within (default %(default)s)")
    po.add_argument("--tier", default="secure", help="Executor tier (secure, spot, flex, or any)")
    po.add_argument("--gpu-count", type=int, default=None)
    po.add_argument("--limit", type=int, default=10)
    po.add_argument("--json", action="store_true")

    pt = sub.add_parser("ensure-template", help="Find or create Lium template for spark-ephemeral")
    pt.add_argument("--image", default=DEFAULT_IMAGE)
    pt.add_argument("--tag", default=DEFAULT_TAG)
    pt.add_argument("--name", default=DEFAULT_TEMPLATE_NAME)
    pt.add_argument("--recreate", action="store_true")

    psp = sub.add_parser("spawn", help="Rent a Lium pod, upload secrets via stdin, bootstrap, pull, and serve")
    psp.add_argument("--model", default=None, choices=model_choices, help=f"Initial model to boot (default: {DEFAULT_STARTER_MODEL})")
    psp.add_argument("--preload", default=None, help="Background preload queue after serving: 'auto', 'none', or comma-separated keys")
    psp.add_argument("--executor-id", default=None, help="Full UUID or unambiguous prefix")
    psp.add_argument("--gpu-count", type=int, default=None)
    psp.add_argument("--hours", type=int, default=2)
    psp.add_argument("--max-hr", type=float, default=1.0)
    psp.add_argument("--min-dl", type=float, default=None,
                    help="Min listed download speed (Mbps). Default: derived so starter + preload queue land within --ready-min")
    psp.add_argument("--ready-min", type=float, default=READY_TARGET_MIN,
                    help="Minutes for the whole download set to be on disk (default %(default)s)")
    psp.add_argument("--tier", default="secure")
    psp.add_argument("--hostname", default="lium-spark")
    psp.add_argument("--image", default=DEFAULT_IMAGE)
    psp.add_argument("--tag", default=DEFAULT_TAG)
    psp.add_argument("--dry-run", action="store_true")
    psp.add_argument("--timeout", type=int, default=1800)

    pst = sub.add_parser("status", help="Show Lium pod detail and spark-swapd /health")
    pst.add_argument("--pod", default=None)

    ppl = sub.add_parser("pull", help="Pull model weights onto a running pod (async by default)")
    ppl.add_argument("--model", required=True, choices=model_choices)
    ppl.add_argument("--pod", default=None)
    ppl.add_argument("--sync", action="store_true")

    psw = sub.add_parser("swap", help="Pull if needed, swap serving model, and gate on /v1/models")
    psw.add_argument("--model", required=True, choices=model_choices)
    psw.add_argument("--pod", default=None)
    psw.add_argument("--timeout", type=int, default=1800)

    ppr = sub.add_parser("preload", help="Queue or stop background model preloading while active model serves")
    ppr.add_argument("--models", default="", help="Comma-separated model keys to preload sequentially")
    ppr.add_argument("--min-free-gb", type=float, default=60.0)
    ppr.add_argument("--stop", action="store_true")
    ppr.add_argument("--pod", default=None)

    pev = sub.add_parser("evict", help="Evict cached model weights from pod disk")
    pev.add_argument("--model", required=True, choices=model_choices)
    pev.add_argument("--pod", default=None)

    pts = sub.add_parser("tailscale-join", help="Interactively join pod to Tailscale and expose :18000/:18010")
    pts.add_argument("--pod", default=None)
    pts.add_argument("--hostname", default="lium-spark")

    pd = sub.add_parser("destroy", help="Drain and delete Lium pod(s)")
    pd.add_argument("--pod", default=None)
    pd.add_argument("--all", action="store_true")
    pd.add_argument("--dry-run", action="store_true")

    pir = sub.add_parser("idle-reaper", help="Check or delete idle tracked pods")
    pir.add_argument("--idle-min", type=float, default=15.0)
    pir.add_argument("--check-only", action="store_true")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    dispatch = {
        "balance": cmd_balance,
        "models": cmd_models,
        "offers": cmd_offers,
        "ensure-template": cmd_ensure_template,
        "spawn": cmd_spawn,
        "status": cmd_status,
        "pull": cmd_pull,
        "preload": cmd_preload,
        "swap": cmd_swap,
        "evict": cmd_evict,
        "tailscale-join": cmd_tailscale_join,
        "destroy": cmd_destroy,
        "idle-reaper": cmd_idle_reaper,
    }
    try:
        dispatch[args.cmd](args)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        print(f"ERROR: {redact_text(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
