#!/usr/bin/env python3
"""Local Vast.ai DGX Spark lifecycle, ephemeral burst & model-swap controller."""
import argparse
import json
import os
import secrets
import shlex
import subprocess
import sys
import time

DEFAULT_INSTANCE_ID = os.environ.get("SPARK_INSTANCE_ID", "64190494")
DEFAULT_IMAGE = os.environ.get("SPARK_IMAGE", "ghcr.io/rc6962/spark-ephemeral:latest")
KEY_CACHE_FILE = os.path.expanduser("~/.spark_api_key")
HF_TOKEN_FILE = os.path.expanduser("~/.cache/huggingface/token")
HERMES_HF_TOKEN_FILE = os.path.expanduser("~/.hermes/.hf_token")
EPHEMERAL_STATE_FILE = os.path.expanduser("~/.spark_ephemeral_state.json")

_EMBEDDED_MODELS = {
    "qwen27": {"size_gb": 20, "disk_min_gb": 100, "floor_gb": 35, "nodes": 1},
    "nemo": {"size_gb": 70, "disk_min_gb": 150, "floor_gb": 80, "nodes": 1},
    "fnext": {"size_gb": 68, "disk_min_gb": 150, "floor_gb": 65, "nodes": 1},
    "mimo": {"size_gb": 99, "disk_min_gb": 180, "floor_gb": 100, "nodes": 1},
    "mimo-batch2": {"size_gb": 99, "disk_min_gb": 180, "floor_gb": 102, "nodes": 1},
    "hy4": {"size_gb": 108, "disk_min_gb": 190, "floor_gb": 60, "nodes": 1},
    "glm": {"size_gb": 102, "disk_min_gb": 180, "floor_gb": 100, "nodes": 1},
    "qwen4-gguf": {"size_gb": 25, "disk_min_gb": 100, "floor_gb": 40, "nodes": 1},
    "ds1017-staccs": {"size_gb": 310, "disk_min_gb": 400, "floor_gb": 105, "nodes": 1},
    "co:qwen27+fnext": {"size_gb": 88, "disk_min_gb": 170, "floor_gb": 90, "nodes": 1},
    "glm53-full": {"size_gb": 217, "disk_min_gb": 300, "floor_gb": 95, "nodes": 2},
    "ds1017-abiray": {"size_gb": 250, "disk_min_gb": 340, "floor_gb": 95, "nodes": 2},
    "ds1017-atomic": {"size_gb": 335, "disk_min_gb": 420, "floor_gb": 95, "nodes": 2},
}


def load_models():
    """Load model catalog from ~/spark-ephemeral/serving/models.json if present, else fallback."""
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "serving", "models.json"),
        os.path.expanduser("~/spark-ephemeral/serving/models.json"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
    return dict(_EMBEDDED_MODELS)


MODELS = load_models()


def run(cmd, timeout=30, check=True):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check)


def vast_show(instance_id):
    r = run(["vastai", "show", "instance", str(instance_id), "--raw"], timeout=20)
    return json.loads(r.stdout)


def parse_conn(info):
    ports = info.get("ports") or {}
    ip = info.get("public_ipaddr")
    ssh_entries = ports.get("22/tcp") or []
    ssh_port = ssh_entries[0].get("HostPort") if ssh_entries else None
    vllm_entries = ports.get("8000/tcp") or []
    vllm_port = vllm_entries[0].get("HostPort") if vllm_entries else None
    rpc_entries = ports.get("50052/tcp") or []
    rpc_port = rpc_entries[0].get("HostPort") if rpc_entries else None
    if not ip or not ssh_port:
        ip = info.get("ssh_host")
        ssh_port = info.get("ssh_port")
    return {
        "actual_status": info.get("actual_status"),
        "intended_status": info.get("intended_status"),
        "ip": ip,
        "ssh_port": str(ssh_port) if ssh_port else None,
        "vllm_port": str(vllm_port) if vllm_port else None,
        "rpc_port": str(rpc_port) if rpc_port else None,
        "public_ip": info.get("public_ipaddr"),
    }


def ssh_exec(conn, remote_cmd, timeout=30):
    return run(
        [
            "ssh",
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=8",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
            "-p", conn["ssh_port"],
            f"root@{conn['ip']}",
            remote_cmd,
        ],
        timeout=timeout,
        check=False,
    )


def get_api_key(conn=None):
    env_k = os.environ.get("SPARK_API_KEY", "").strip()
    if env_k:
        return env_k
    if os.path.exists(KEY_CACHE_FILE):
        k = open(KEY_CACHE_FILE, "r", encoding="utf-8").read().strip()
        if len(k) >= 16:
            return k
    if conn and conn.get("ip") and conn.get("ssh_port"):
        r = ssh_exec(conn, "cat /workspace/.vllm_api_key", timeout=15)
        if r.returncode == 0 and len(r.stdout.strip()) >= 16:
            k = r.stdout.strip()
            with open(KEY_CACHE_FILE, "w", encoding="utf-8") as f:
                f.write(k + "\n")
            os.chmod(KEY_CACHE_FILE, 0o600)
            return k
    raise RuntimeError("Could not obtain SPARK_API_KEY from env, cache, or remote instance")


def get_hf_token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if tok.strip():
        return tok.strip()
    for path in (HF_TOKEN_FILE, HERMES_HF_TOKEN_FILE):
        if os.path.exists(path):
            val = open(path, "r", encoding="utf-8").read().strip()
            if val:
                return val
    return ""


def swapd_get(conn, key, path="/health", timeout=20):
    cmd = f"curl -s -m {max(5, timeout - 3)} -w '\\n%{{http_code}}' -H 'Authorization: Bearer {key}' http://127.0.0.1:18010{path}"
    r = ssh_exec(conn, cmd, timeout=timeout)
    if r.returncode != 0 or not r.stdout.strip():
        return None, None
    lines = r.stdout.strip().splitlines()
    try:
        code = int(lines[-1])
        body = json.loads("\n".join(lines[:-1]))
        return code, body
    except Exception:
        return None, {"raw": r.stdout.strip()}


def swapd_post(conn, key, path, payload=None, timeout=620):
    body_json = json.dumps(payload or {})
    cmd = (
        f"curl -s -m {max(10, timeout - 5)} -w '\\n%{{http_code}}' -X POST "
        f"-H 'Authorization: Bearer {key}' -H 'Content-Type: application/json' "
        f"-d {shlex.quote(body_json)} http://127.0.0.1:18010{path}"
    )
    r = ssh_exec(conn, cmd, timeout=timeout)
    if r.returncode != 0 or not r.stdout.strip():
        return None, None
    lines = r.stdout.strip().splitlines()
    try:
        code = int(lines[-1])
        body = json.loads("\n".join(lines[:-1]))
        return code, body
    except Exception:
        return None, {"raw": r.stdout.strip()}


def wait_ssh_and_swapd(instance_id, timeout_s=180):
    t0 = time.time()
    conn = None
    while time.time() - t0 < timeout_s:
        info = vast_show(instance_id)
        conn = parse_conn(info)
        if conn["actual_status"] == "running" and conn["ip"] and conn["ssh_port"]:
            r = ssh_exec(conn, "echo ok", timeout=10)
            if r.returncode == 0:
                ssh_s = round(time.time() - t0, 1)
                key = get_api_key(conn)
                while time.time() - t0 < timeout_s:
                    code, health = swapd_get(conn, key, "/health", timeout=15)
                    if code == 200 and isinstance(health, dict):
                        return conn, key, health, ssh_s
                    time.sleep(2)
        time.sleep(3)
    raise TimeoutError(f"Timed out waiting for SSH/spark-swapd on {instance_id}; last conn={conn}")


def wait_for_swap_completion(conn, key, target_model, timeout_s=600):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        code, health = swapd_get(conn, key, "/health", timeout=20)
        if code == 200 and isinstance(health, dict):
            if not health.get("swap_in_progress") and not health.get("pull_in_progress"):
                if health.get("serving") and health.get("model") == target_model:
                    return 200, health
                # Wait briefly during initial autoboot before assuming failure
                if time.time() - t0 > 30:
                    pstat = health.get("pull_status") or {}
                    if pstat.get("state") == "error":
                        return 500, health
                    if health.get("model") == target_model and not health.get("drained"):
                        return 500, health
        time.sleep(5)
    return 504, {"error": f"health poll timeout after {timeout_s}s waiting for {target_model}"}


def do_swap_with_recovery(conn, key, target_model, timeout_s=600):
    t0 = time.time()
    code, resp = swapd_post(conn, key, "/swap", {"model": target_model, "timeout_s": timeout_s}, timeout=timeout_s + 20)
    if code == 200:
        return 200, resp, round(time.time() - t0, 1)
    if code in (400, 412, 500, 503, 507):
        return code, resp, round(time.time() - t0, 1)
    poll_code, health = wait_for_swap_completion(conn, key, target_model, timeout_s=timeout_s)
    return poll_code, health, round(time.time() - t0, 1)


# ---------------------------------------------------------------------------
# Ephemeral State Helpers
# ---------------------------------------------------------------------------

def load_ephemeral_state():
    if not os.path.exists(EPHEMERAL_STATE_FILE):
        return {"instances": {}}
    try:
        with open(EPHEMERAL_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("instances"), dict):
            return data
    except Exception:
        pass
    return {"instances": {}}


def save_ephemeral_state(state):
    tmp = EPHEMERAL_STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, EPHEMERAL_STATE_FILE)


def record_ephemeral_instance(entry):
    state = load_ephemeral_state()
    state["instances"][str(entry["instance_id"])] = entry
    save_ephemeral_state(state)


def remove_ephemeral_instance(instance_id):
    state = load_ephemeral_state()
    state["instances"].pop(str(instance_id), None)
    save_ephemeral_state(state)


# ---------------------------------------------------------------------------
# Offer Discovery & Scoring
# ---------------------------------------------------------------------------

def model_disk_gb(model_key, disk_override="auto"):
    if disk_override and str(disk_override).lower() != "auto":
        return int(disk_override)
    entry = MODELS[model_key]
    return max(int(entry.get("disk_min_gb", 120)), int(entry.get("size_gb", 40)) + 80)


def fetch_gb10_offers(verified_only=False):
    ver_clause = "verified=true" if verified_only else "verified=any"
    query = f"gpu_name=GB10 rentable=true rented=false {ver_clause}"
    r = run(["vastai", "search", "offers", query, "--raw"], timeout=30)
    return json.loads(r.stdout)


def fetch_offer_by_id(offer_id):
    r = run(["vastai", "search", "offers", f"id={offer_id} rentable=any rented=any verified=any", "--raw"], timeout=20)
    rows = json.loads(r.stdout)
    if rows:
        return rows[0]
    return {
        "id": int(offer_id),
        "host_id": None,
        "geolocation": "unknown",
        "dph_base": 0.0,
        "inet_down": 0.0,
        "inet_down_cost": 0.0,
        "disk_bw": 0.0,
        "disk_space": 1000.0,
        "storage_cost": 0.2,
        "reliability2": 0.0,
        "verification": "unknown",
    }


def score_offer(o, model_gb, disk_gb):
    dph = float(o.get("dph_base") or 0.0)
    inet_down = float(o.get("inet_down") or 0.0)
    inet_cost_tb = float(o.get("inet_down_cost") or 0.0) * 1000.0
    disk_bw = float(o.get("disk_bw") or 0.0)
    storage_cost = float(o.get("storage_cost") or 0.0)
    disk_space = float(o.get("disk_space") or 0.0)
    rel = float(o.get("reliability2") or 0.0)

    pull_est_s = round((model_gb * 8000.0) / max(1.0, inet_down * 0.85), 1)
    pull_bw_cost = round((model_gb / 1000.0) * inet_cost_tb, 4)
    disk_hr_cost = (disk_gb * storage_cost) / 730.0
    total_hr = dph + disk_hr_cost
    burst_2h_cost = round(2.0 * total_hr + pull_bw_cost, 4)

    return {
        "id": o.get("id"),
        "host_id": o.get("host_id"),
        "geo": o.get("geolocation"),
        "verified": o.get("verification") or ("verified" if o.get("verified") else "unverified"),
        "reliability_pct": round(rel * 100.0, 1),
        "dph_base": round(dph, 3),
        "total_hr": round(total_hr, 4),
        "inet_down_mbps": round(inet_down, 0),
        "inet_cost_per_tb": round(inet_cost_tb, 2),
        "disk_bw_mbs": round(disk_bw, 0),
        "disk_space_gb": round(disk_space, 0),
        "storage_cost": round(storage_cost, 3),
        "pull_est_s": pull_est_s,
        "pull_bw_cost": pull_bw_cost,
        "burst_2h_cost": burst_2h_cost,
    }


def filter_and_rank_offers(offers, model_key, min_down, max_inet_cost, min_disk_bw, max_dph, disk_gb, pair=False):
    model_gb = float(MODELS[model_key]["size_gb"])
    eligible = []
    warnings = []

    for o in offers:
        inet_down = float(o.get("inet_down") or 0.0)
        inet_cost_tb = float(o.get("inet_down_cost") or 0.0) * 1000.0
        disk_bw = float(o.get("disk_bw") or 0.0)
        disk_space = float(o.get("disk_space") or 0.0)
        dph = float(o.get("dph_base") or 0.0)

        if inet_down >= 5000 and inet_cost_tb > max_inet_cost:
            warnings.append(
                f"Excluded high-speed offer {o.get('id')} ({o.get('geolocation')}, {inet_down:.0f} Mbps) "
                f"because bandwidth costs ${inet_cost_tb:.2f}/TB (> ${max_inet_cost:.2f}/TB)"
            )

        # In --pair mode, node 2 only needs 60 GB disk while node 1 needs disk_gb.
        min_req_space = 60 if pair else disk_gb
        if disk_space < min_req_space:
            continue
        if inet_down < min_down:
            continue
        if inet_cost_tb > max_inet_cost:
            continue
        if disk_bw < min_disk_bw:
            continue
        if dph > max_dph:
            continue
        eligible.append(score_offer(o, model_gb, disk_gb))

    eligible.sort(key=lambda s: (s["burst_2h_cost"], -s["inet_down_mbps"], -s["reliability_pct"]))

    if not pair:
        return eligible, warnings

    by_host = {}
    for s in eligible:
        hid = s.get("host_id")
        if hid is not None:
            by_host.setdefault(hid, []).append(s)

    pairs = []
    for hid, nodes in by_host.items():
        if len(nodes) < 2:
            continue
        head_cands = [n for n in nodes if n["disk_space_gb"] >= disk_gb]
        if not head_cands:
            continue
        head = max(head_cands, key=lambda n: (n["disk_space_gb"], n["disk_bw_mbs"], -n["dph_base"]))
        workers = [n for n in nodes if n["id"] != head["id"] and n["disk_space_gb"] >= 60]
        if not workers:
            continue
        worker = min(workers, key=lambda n: (n["dph_base"], -n["reliability_pct"]))
        worker_disk_hr = (60.0 * worker["storage_cost"]) / 730.0
        combined_hr = round(head["total_hr"] + worker["dph_base"] + worker_disk_hr, 4)
        burst_2h_pair = round(2.0 * combined_hr + head["pull_bw_cost"], 4)
        pairs.append({
            "host_id": hid,
            "geo": head["geo"],
            "head": head,
            "worker": worker,
            "combined_hr": combined_hr,
            "pull_est_s": head["pull_est_s"],
            "pull_bw_cost": head["pull_bw_cost"],
            "burst_2h_cost": burst_2h_pair,
        })

    pairs.sort(key=lambda p: (p["burst_2h_cost"], -p["head"]["inet_down_mbps"]))
    return pairs, warnings


# ---------------------------------------------------------------------------
# Vast Create Command Builders (with Secret Redaction for Dry Runs)
# ---------------------------------------------------------------------------

def build_create_cmd(offer_id, image, disk_gb, env_str, onstart_cmd="/opt/spark/bin/bootstrap.sh"):
    return [
        "vastai", "create", "instance", str(offer_id),
        "--image", image,
        "--disk", str(disk_gb),
        "--ssh", "--direct",
        "--env", env_str,
        "--onstart-cmd", onstart_cmd,
        "--raw",
    ]


def redact_cmd(cmd, secrets_to_mask):
    out = []
    for part in cmd:
        masked = part
        for sec in secrets_to_mask:
            if sec:
                masked = masked.replace(sec, "<REDACTED>")
        out.append(masked)
    return out


def resolve_spawn_secrets():
    try:
        api_key = get_api_key(None)
    except Exception:
        api_key = "sk-ephemeral-" + secrets.token_hex(16)
    hf_tok = get_hf_token()
    jupyter_tok = secrets.token_hex(32)
    return api_key, jupyter_tok, hf_tok


# ---------------------------------------------------------------------------
# Legacy Commands (64190494 Persistent Lifecycle)
# ---------------------------------------------------------------------------

def cmd_status(args):
    instance_id = args.instance or DEFAULT_INSTANCE_ID
    info = vast_show(instance_id)
    conn = parse_conn(info)
    out = {"instance": instance_id, "vast": conn, "health": None}
    if conn["actual_status"] == "running" and conn["ip"] and conn["ssh_port"]:
        try:
            key = get_api_key(conn)
            code, health = swapd_get(conn, key, "/health", timeout=20)
            out["swapd_http"] = code
            out["health"] = health
        except Exception as e:
            out["health_error"] = str(e)
    print(json.dumps(out, indent=2))


def cmd_wake(args):
    instance_id = args.instance or DEFAULT_INSTANCE_ID
    t_start = time.time()
    info = vast_show(instance_id)
    conn = parse_conn(info)
    vast_boot_s = 0.0
    if conn["actual_status"] in ("stopped", "exited", None):
        t_boot = time.time()
        run(["vastai", "start", "instance", str(instance_id)], timeout=30)
        conn, key, health, ssh_ready_s = wait_ssh_and_swapd(instance_id, timeout_s=240)
        vast_boot_s = round(time.time() - t_boot, 1)
    else:
        conn, key, health, ssh_ready_s = wait_ssh_and_swapd(instance_id, timeout_s=120)

    if health.get("serving") and health.get("model") == args.model and not health.get("swap_in_progress"):
        result = {
            "status": "warm_hit",
            "instance": instance_id,
            "model": args.model,
            "vast_boot_s": vast_boot_s,
            "ssh_ready_s": ssh_ready_s,
            "swap_s": 0.0,
            "total_s": round(time.time() - t_start, 1),
            "external_vllm": f"http://{conn['public_ip']}:{conn['vllm_port']}/v1" if conn.get("vllm_port") else None,
            "health": health,
        }
        print(json.dumps(result, indent=2))
        return

    code, resp, swap_s = do_swap_with_recovery(conn, key, args.model, timeout_s=args.timeout)
    result = {
        "status": "healthy" if code == 200 else "error",
        "http_code": code,
        "instance": instance_id,
        "model": args.model,
        "vast_boot_s": vast_boot_s,
        "ssh_ready_s": ssh_ready_s,
        "swap_s": swap_s,
        "total_s": round(time.time() - t_start, 1),
        "external_vllm": f"http://{conn['public_ip']}:{conn['vllm_port']}/v1" if conn.get("vllm_port") else None,
        "detail": resp,
    }
    print(json.dumps(result, indent=2))
    if code != 200:
        sys.exit(1)


def cmd_swap(args):
    instance_id = args.instance or DEFAULT_INSTANCE_ID
    t0 = time.time()
    info = vast_show(instance_id)
    conn = parse_conn(info)
    if conn["actual_status"] != "running":
        raise RuntimeError(f"Instance {instance_id} is {conn['actual_status']}; use 'wake' instead")
    key = get_api_key(conn)
    code, resp, swap_s = do_swap_with_recovery(conn, key, args.model, timeout_s=args.timeout)
    result = {
        "status": "healthy" if code == 200 else "error",
        "http_code": code,
        "instance": instance_id,
        "model": args.model,
        "swap_s": swap_s,
        "total_s": round(time.time() - t0, 1),
        "external_vllm": f"http://{conn['public_ip']}:{conn['vllm_port']}/v1" if conn.get("vllm_port") else None,
        "detail": resp,
    }
    print(json.dumps(result, indent=2))
    if code != 200:
        sys.exit(1)


def cmd_sleep(args):
    instance_id = args.instance or DEFAULT_INSTANCE_ID
    t0 = time.time()
    info = vast_show(instance_id)
    conn = parse_conn(info)
    drain_resp = None
    drain_s = 0.0
    if conn["actual_status"] == "running" and conn["ip"] and conn["ssh_port"]:
        try:
            key = get_api_key(conn)
            td = time.time()
            _, drain_resp = swapd_post(conn, key, "/drain", {}, timeout=130)
            drain_s = round(time.time() - td, 1)
        except Exception as e:
            drain_resp = {"warning": str(e)}
    run(["vastai", "stop", "instance", str(instance_id)], timeout=30)
    while time.time() - t0 < 180:
        st = vast_show(instance_id).get("actual_status")
        if st in ("stopped", "exited"):
            print(json.dumps({
                "status": "sleeping",
                "actual_status": st,
                "instance": instance_id,
                "drain_s": drain_s,
                "sleep_s": round(time.time() - t0, 1),
                "drain": drain_resp,
            }, indent=2))
            return
        time.sleep(3)
    raise TimeoutError(f"Timed out waiting for instance {instance_id} to stop")


# ---------------------------------------------------------------------------
# Ephemeral Burst Subcommands
# ---------------------------------------------------------------------------

def _resolve_offer_filters(args, default_min_down=5000):
    min_down = args.min_down
    max_inet_cost = args.max_inet_cost
    if args.free_bw:
        if min_down is None:
            min_down = 0
        max_inet_cost = 0.01
    elif min_down is None:
        min_down = default_min_down
    return min_down, max_inet_cost


def cmd_offers(args):
    disk_gb = model_disk_gb(args.model, "auto")
    min_down, max_inet_cost = _resolve_offer_filters(args, default_min_down=5000)
    raw = fetch_gb10_offers(verified_only=args.verified_only)
    ranked, warnings = filter_and_rank_offers(
        raw,
        model_key=args.model,
        min_down=min_down,
        max_inet_cost=max_inet_cost,
        min_disk_bw=args.min_disk_bw,
        max_dph=args.max_dph,
        disk_gb=disk_gb,
        pair=args.pair,
    )
    top = ranked[:args.limit]
    payload = {
        "model": args.model,
        "model_size_gb": MODELS[args.model]["size_gb"],
        "required_disk_gb": disk_gb,
        "pair_mode": args.pair,
        "filters": {
            "min_down_mbps": min_down,
            "max_inet_cost_per_tb": max_inet_cost,
            "min_disk_bw_mbs": args.min_disk_bw,
            "max_dph": args.max_dph,
            "verified_only": args.verified_only,
        },
        "total_matching": len(ranked),
        "warnings": warnings,
        "offers": top,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print(
        f"GB10 {'2x Pairs' if args.pair else 'Offers'} for '{args.model}' "
        f"(weights={MODELS[args.model]['size_gb']}GB, disk>={disk_gb}GB, "
        f"down>={min_down}Mbps, bw<=${max_inet_cost:.2f}/TB, dph<=${args.max_dph:.2f}): {len(ranked)} match"
    )
    for w in warnings:
        print(f"  WARN: {w}")
    if not top:
        print("  (none matched; try lowering --min-down or passing --free-bw)")
        return
    if args.pair:
        for i, p in enumerate(top, 1):
            h, w = p["head"], p["worker"]
            print(
                f"  {i}. host={p['host_id']} ({p['geo']}) | head={h['id']} worker={w['id']} | "
                f"${p['combined_hr']:.3f}/hr | down={h['inet_down_mbps']:.0f}Mbps (${h['inet_cost_per_tb']:.2f}/TB) | "
                f"pull~{p['pull_est_s']:.0f}s (${p['pull_bw_cost']:.2f}) | 2h=${p['burst_2h_cost']:.2f}"
            )
    else:
        for i, o in enumerate(top, 1):
            print(
                f"  {i}. id={o['id']} host={o['host_id']} ({o['geo']}, {o['verified']}, {o['reliability_pct']}%) | "
                f"${o['dph_base']:.3f}/hr (${o['total_hr']:.3f} w/disk) | "
                f"down={o['inet_down_mbps']:.0f}Mbps (${o['inet_cost_per_tb']:.2f}/TB) | "
                f"nvme={o['disk_bw_mbs']:.0f}MB/s | pull~{o['pull_est_s']:.0f}s (${o['pull_bw_cost']:.2f}) | 2h=${o['burst_2h_cost']:.2f}"
            )


def _create_vast_instance(cmd):
    r = run(cmd, timeout=45)
    resp = json.loads(r.stdout)
    new_id = resp.get("new_contract")
    if not new_id:
        raise RuntimeError(f"Vast create instance returned no new_contract: {resp}")
    return str(new_id), resp


def cmd_spawn(args):
    t_start = time.time()
    disk_gb = model_disk_gb(args.model, args.disk_gb)
    min_down, max_inet_cost = _resolve_offer_filters(args, default_min_down=5000)

    warnings = []
    if args.offer_id:
        raw_offer = fetch_offer_by_id(args.offer_id)
        chosen = score_offer(raw_offer, float(MODELS[args.model]["size_gb"]), disk_gb)
    else:
        raw = fetch_gb10_offers(verified_only=args.verified_only)
        ranked, warnings = filter_and_rank_offers(
            raw,
            model_key=args.model,
            min_down=min_down,
            max_inet_cost=max_inet_cost,
            min_disk_bw=args.min_disk_bw,
            max_dph=args.max_dph,
            disk_gb=disk_gb,
            pair=False,
        )
        if not ranked:
            raise RuntimeError(
                f"No GB10 offer matched filters for '{args.model}' "
                f"(min_down={min_down}, max_inet_cost={max_inet_cost}, disk>={disk_gb})"
            )
        chosen = ranked[0]

    api_key, jupyter_tok, hf_tok = resolve_spawn_secrets()
    env_parts = [
        "-p 8000:8000",
        "-e OPEN_BUTTON_TOKEN=1",
        f"-e JUPYTER_TOKEN={jupyter_tok}",
        f"-e SPARK_API_KEY={api_key}",
        f"-e SPARK_BOOT_MODEL={args.model}",
        f"-e SPARK_BOOT_TIMEOUT={args.timeout}",
    ]
    if hf_tok:
        env_parts.append(f"-e HF_TOKEN={hf_tok}")
    env_str = " ".join(env_parts)
    cmd = build_create_cmd(chosen["id"], args.image, disk_gb, env_str)

    if args.dry_run:
        redacted = redact_cmd(cmd, [api_key, jupyter_tok, hf_tok])
        print(json.dumps({
            "dry_run": True,
            "model": args.model,
            "disk_gb": disk_gb,
            "selected_offer": chosen,
            "warnings": warnings,
            "command": redacted,
            "command_shell": shlex.join(redacted),
        }, indent=2))
        return

    new_id, create_resp = _create_vast_instance(cmd)
    record_ephemeral_instance({
        "instance_id": new_id,
        "role": "single",
        "model": args.model,
        "offer_id": chosen["id"],
        "created_at": time.time(),
        "caddy_token": jupyter_tok,
    })

    conn, key, health, ssh_ready_s = wait_ssh_and_swapd(new_id, timeout_s=300)
    code, final_health = wait_for_swap_completion(conn, key, args.model, timeout_s=args.timeout)
    ext_url = f"http://{conn['public_ip']}:{conn['vllm_port']}/v1" if conn.get("vllm_port") else None
    record_ephemeral_instance({
        "instance_id": new_id,
        "role": "single",
        "model": args.model,
        "offer_id": chosen["id"],
        "created_at": time.time(),
        "external_vllm": ext_url,
        "caddy_token": jupyter_tok,
    })

    result = {
        "status": "healthy" if code == 200 else "error",
        "http_code": code,
        "instance_id": new_id,
        "offer": chosen,
        "model": args.model,
        "ssh_ready_s": ssh_ready_s,
        "total_s": round(time.time() - t_start, 1),
        "external_vllm": ext_url,
        "caddy_token": jupyter_tok,
        "create": create_resp,
        "health": final_health,
    }
    print(json.dumps(result, indent=2))
    if code != 200:
        sys.exit(1)


def cmd_spawn_cluster(args):
    t_start = time.time()
    disk_gb = model_disk_gb(args.model, args.disk_gb)
    min_down, max_inet_cost = _resolve_offer_filters(args, default_min_down=500)

    warnings = []
    if args.offer_ids:
        parts = [p.strip() for p in args.offer_ids.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError("--offer-ids requires exactly two comma-separated offer IDs: head_id,worker_id")
        head = score_offer(fetch_offer_by_id(parts[0]), float(MODELS[args.model]["size_gb"]), disk_gb)
        worker = score_offer(fetch_offer_by_id(parts[1]), 0.0, 60)
        pair = {"host_id": head.get("host_id"), "geo": head.get("geo"), "head": head, "worker": worker}
    else:
        raw = fetch_gb10_offers(verified_only=args.verified_only)
        pairs, warnings = filter_and_rank_offers(
            raw,
            model_key=args.model,
            min_down=min_down,
            max_inet_cost=max_inet_cost,
            min_disk_bw=args.min_disk_bw,
            max_dph=args.max_dph,
            disk_gb=disk_gb,
            pair=True,
        )
        if not pairs:
            raise RuntimeError(
                f"No same-host 2x GB10 pair matched filters for '{args.model}' "
                f"(min_down={min_down}, max_inet_cost={max_inet_cost}, disk>={disk_gb})"
            )
        pair = pairs[0]

    head = pair["head"]
    worker = pair["worker"]
    api_key, jupyter_tok, hf_tok = resolve_spawn_secrets()

    worker_env = " ".join([
        "-p 50052:50052",
        "-e OPEN_BUTTON_TOKEN=1",
        f"-e JUPYTER_TOKEN={jupyter_tok}",
        f"-e SPARK_API_KEY={api_key}",
        "-e SPARK_RPC_ROLE=worker",
        "-e SPARK_RPC_PORT=50052",
    ])
    worker_cmd = build_create_cmd(worker["id"], args.image, 60, worker_env)

    if args.dry_run:
        head_env_parts = [
            "-p 8000:8000",
            "-e OPEN_BUTTON_TOKEN=1",
            f"-e JUPYTER_TOKEN={jupyter_tok}",
            f"-e SPARK_API_KEY={api_key}",
            f"-e SPARK_BOOT_MODEL={args.model}",
            f"-e SPARK_BOOT_TIMEOUT={args.timeout}",
            "-e SPARK_RPC_PEERS=<node2_ip>:<node2_rpc_port>",
        ]
        if hf_tok:
            head_env_parts.append(f"-e HF_TOKEN={hf_tok}")
        head_cmd = build_create_cmd(head["id"], args.image, disk_gb, " ".join(head_env_parts))
        red_worker = redact_cmd(worker_cmd, [api_key, jupyter_tok, hf_tok])
        red_head = redact_cmd(head_cmd, [api_key, jupyter_tok, hf_tok])
        print(json.dumps({
            "dry_run": True,
            "model": args.model,
            "head_disk_gb": disk_gb,
            "worker_disk_gb": 60,
            "selected_pair": pair,
            "warnings": warnings,
            "worker_command": red_worker,
            "worker_command_shell": shlex.join(red_worker),
            "head_command": red_head,
            "head_command_shell": shlex.join(red_head),
        }, indent=2))
        return

    worker_id, _ = _create_vast_instance(worker_cmd)
    record_ephemeral_instance({
        "instance_id": worker_id,
        "role": "rpc-worker",
        "model": args.model,
        "offer_id": worker["id"],
        "created_at": time.time(),
        "caddy_token": jupyter_tok,
    })

    w_conn, _, _, w_ssh_s = wait_ssh_and_swapd(worker_id, timeout_s=300)
    if not w_conn.get("public_ip") or not w_conn.get("rpc_port"):
        raise RuntimeError(f"Worker {worker_id} missing public_ip or 50052/tcp mapped port: {w_conn}")
    rpc_peer = f"{w_conn['public_ip']}:{w_conn['rpc_port']}"

    head_env_parts = [
        "-p 8000:8000",
        "-e OPEN_BUTTON_TOKEN=1",
        f"-e JUPYTER_TOKEN={jupyter_tok}",
        f"-e SPARK_API_KEY={api_key}",
        f"-e SPARK_BOOT_MODEL={args.model}",
        f"-e SPARK_BOOT_TIMEOUT={args.timeout}",
        f"-e SPARK_RPC_PEERS={rpc_peer}",
    ]
    if hf_tok:
        head_env_parts.append(f"-e HF_TOKEN={hf_tok}")
    head_cmd = build_create_cmd(head["id"], args.image, disk_gb, " ".join(head_env_parts))
    head_id, _ = _create_vast_instance(head_cmd)

    record_ephemeral_instance({
        "instance_id": head_id,
        "role": "cluster-head",
        "model": args.model,
        "offer_id": head["id"],
        "created_at": time.time(),
        "caddy_token": jupyter_tok,
        "cluster_peers": [worker_id, rpc_peer],
    })

    h_conn, h_key, _, h_ssh_s = wait_ssh_and_swapd(head_id, timeout_s=300)
    code, final_health = wait_for_swap_completion(h_conn, h_key, args.model, timeout_s=args.timeout)
    ext_url = f"http://{h_conn['public_ip']}:{h_conn['vllm_port']}/v1" if h_conn.get("vllm_port") else None

    result = {
        "status": "healthy" if code == 200 else "error",
        "http_code": code,
        "head_instance_id": head_id,
        "worker_instance_id": worker_id,
        "rpc_peer": rpc_peer,
        "model": args.model,
        "worker_ssh_ready_s": w_ssh_s,
        "head_ssh_ready_s": h_ssh_s,
        "total_s": round(time.time() - t_start, 1),
        "external_vllm": ext_url,
        "caddy_token": jupyter_tok,
        "health": final_health,
    }
    print(json.dumps(result, indent=2))
    if code != 200:
        sys.exit(1)


def _destroy_one(instance_id, force=False, dry_run=False):
    if str(instance_id) == str(DEFAULT_INSTANCE_ID) and not force:
        raise RuntimeError(
            f"Refusing to destroy persistent instance {DEFAULT_INSTANCE_ID} without --force"
        )
    if dry_run:
        return {"instance_id": str(instance_id), "status": "dry_run_would_destroy"}
    try:
        conn = parse_conn(vast_show(instance_id))
        if conn["actual_status"] == "running" and conn["ip"] and conn["ssh_port"]:
            key = get_api_key(conn)
            swapd_post(conn, key, "/drain", {}, timeout=30)
    except Exception:
        pass
    run(["vastai", "destroy", "instance", str(instance_id)], timeout=30)
    remove_ephemeral_instance(instance_id)
    return {"instance_id": str(instance_id), "status": "destroyed"}


def cmd_destroy(args):
    targets = []
    state = load_ephemeral_state()
    tracked = list(state["instances"].keys())

    if args.all_ephemeral:
        targets = tracked
    elif args.ephemeral:
        if len(tracked) == 1:
            targets = tracked
        elif len(tracked) > 1:
            raise RuntimeError(f"Multiple ephemeral instances tracked {tracked}; pass --instance <id> or --all-ephemeral")
    elif args.instance:
        targets = [str(args.instance)]
    else:
        raise RuntimeError("Specify --instance <id>, --ephemeral, or --all-ephemeral")

    results = [_destroy_one(tid, force=args.force, dry_run=args.dry_run) for tid in targets]
    print(json.dumps({"destroyed": results}, indent=2))


def cmd_idle_reaper(args):
    state = load_ephemeral_state()
    now = time.time()
    idle_sec = float(args.idle_min) * 60.0
    report = []

    for iid, entry in list(state["instances"].items()):
        if str(iid) == str(DEFAULT_INSTANCE_ID):
            continue
        item = {"instance_id": iid, "role": entry.get("role"), "model": entry.get("model"), "action": "keep"}
        try:
            info = vast_show(iid)
            conn = parse_conn(info)
            if conn["actual_status"] != "running":
                age = now - float(entry.get("created_at", now))
                item["vast_status"] = conn["actual_status"]
                item["age_s"] = round(age, 1)
                if age > idle_sec and not args.check_only:
                    item["action"] = _destroy_one(iid)["status"]
                elif age > idle_sec:
                    item["action"] = "would_destroy_not_running"
                report.append(item)
                continue

            key = get_api_key(conn)
            code, health = swapd_get(conn, key, "/health", timeout=15)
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
                    item["action"] = _destroy_one(iid)["status"]
            report.append(item)
        except Exception as e:
            item["error"] = str(e)
            report.append(item)

    print(json.dumps({"idle_min": args.idle_min, "check_only": args.check_only, "instances": report}, indent=2))


def main():
    p = argparse.ArgumentParser(description="Vast.ai DGX Spark lifecycle, ephemeral burst & swap CLI")
    p.add_argument("--instance", default=None, help=f"Vast instance ID (defaults to {DEFAULT_INSTANCE_ID} for status/wake/swap/sleep)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show Vast status and live spark-swapd /health")

    pw = sub.add_parser("wake", help="Start persistent instance if stopped, wait for SSH/swapd, and load target model")
    pw.add_argument("--model", required=True, help=f"Target model id ({', '.join(sorted(MODELS.keys()))})")
    pw.add_argument("--timeout", type=int, default=600)

    ps = sub.add_parser("swap", help="Hot-swap to target model on running instance")
    ps.add_argument("--model", required=True)
    ps.add_argument("--timeout", type=int, default=600)

    sub.add_parser("sleep", help="Drain inference, mark drained sentinel, and vastai stop instance")

    po = sub.add_parser("offers", help="Rank live Vast.ai GB10 offers for ephemeral bursts")
    po.add_argument("--model", default="qwen27", choices=sorted(MODELS.keys()))
    po.add_argument("--min-down", type=float, default=None, help="Minimum download Mbps (default 5000, or 0 with --free-bw)")
    po.add_argument("--max-inet-cost", type=float, default=5.0, help="Max bandwidth cost $/TB (default 5.0)")
    po.add_argument("--min-disk-bw", type=float, default=1000.0, help="Min NVMe bandwidth MB/s (default 1000)")
    po.add_argument("--max-dph", type=float, default=0.65, help="Max GPU $/hr (default 0.65)")
    po.add_argument("--free-bw", action="store_true", help="Filter for $0/TB free-bandwidth hosts")
    po.add_argument("--pair", action="store_true", help="Find same-host 2x Spark pairs")
    po.add_argument("--verified-only", action="store_true", help="Only verified Vast hosts")
    po.add_argument("--limit", type=int, default=10)
    po.add_argument("--json", action="store_true")

    psp = sub.add_parser("spawn", help="Spawn an ephemeral 1x Spark instance, pull model, and wait until serving")
    psp.add_argument("--model", required=True, choices=sorted(MODELS.keys()))
    psp.add_argument("--image", default=DEFAULT_IMAGE)
    psp.add_argument("--disk-gb", default="auto")
    psp.add_argument("--offer-id", default=None)
    psp.add_argument("--min-down", type=float, default=None)
    psp.add_argument("--max-inet-cost", type=float, default=5.0)
    psp.add_argument("--min-disk-bw", type=float, default=1000.0)
    psp.add_argument("--max-dph", type=float, default=0.65)
    psp.add_argument("--free-bw", action="store_true")
    psp.add_argument("--verified-only", action="store_true")
    psp.add_argument("--timeout", type=int, default=900)
    psp.add_argument("--dry-run", action="store_true")

    psc = sub.add_parser("spawn-cluster", help="Spawn a same-host 2x Spark llama.cpp --rpc cluster")
    psc.add_argument("--model", required=True, choices=sorted(MODELS.keys()))
    psc.add_argument("--image", default=DEFAULT_IMAGE)
    psc.add_argument("--disk-gb", default="auto")
    psc.add_argument("--offer-ids", default=None, help="Explicit head_id,worker_id")
    psc.add_argument("--min-down", type=float, default=None)
    psc.add_argument("--max-inet-cost", type=float, default=5.0)
    psc.add_argument("--min-disk-bw", type=float, default=1000.0)
    psc.add_argument("--max-dph", type=float, default=0.65)
    psc.add_argument("--free-bw", action="store_true")
    psc.add_argument("--verified-only", action="store_true")
    psc.add_argument("--timeout", type=int, default=1200)
    psc.add_argument("--dry-run", action="store_true")

    pd = sub.add_parser("destroy", help="Drain and destroy ephemeral Vast instance(s)")
    pd.add_argument("--ephemeral", action="store_true", help="Destroy sole tracked ephemeral instance")
    pd.add_argument("--all-ephemeral", action="store_true", help="Destroy all tracked ephemeral instances")
    pd.add_argument("--force", action="store_true", help="Required to destroy persistent instance 64190494")
    pd.add_argument("--dry-run", action="store_true")

    pr = sub.add_parser("idle-reaper", help="Check or destroy idle tracked ephemeral instances")
    pr.add_argument("--idle-min", type=float, default=15.0)
    pr.add_argument("--check-only", action="store_true")

    args = p.parse_args()
    {
        "status": cmd_status,
        "wake": cmd_wake,
        "swap": cmd_swap,
        "sleep": cmd_sleep,
        "offers": cmd_offers,
        "spawn": cmd_spawn,
        "spawn-cluster": cmd_spawn_cluster,
        "destroy": cmd_destroy,
        "idle-reaper": cmd_idle_reaper,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
