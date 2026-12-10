# Hermes Gateway Handoff — Ephemeral Lium GPU Serving (`spark-ephemeral`)

Operational guide for running on-demand GPU inference on **Lium** (`lium.io`) using `liumctl.py` and the pre-baked `ghcr.io/rc6962/spark-ephemeral:amd64` container image, with `$0/hr` idle cost when destroyed.

---

## 1. Architecture Overview

```text
Hermes Gateway / Termux (~/liumctl.py)
  │
  ├── Lium REST API (https://lium.io/api, X-API-Key)
  │     └── Rent / poll / inspect / delete ephemeral GPU pods
  │
  ├── SSH Control Channel (secrets delivered strictly via stdin, umask 077)
  │     ├── Uploads /workspace/.vllm_api_key + /workspace/.env
  │     ├── Runs /opt/spark/bin/lium-bootstrap.sh
  │     └── Calls spark-swapd (127.0.0.1:18010): /health, /pull, /swap, /evict, /drain
  │
  └── Inference Data Plane (OpenAI-compatible /v1 on port 18000)
        ├── Tailscale Mesh (recommended): http://<tailnet_ip>:18000/v1 (or http://lium-spark:18000/v1)
        ├── Lium Mapped Port (fallback):  http://<pod_host>:<mapped_18000>/v1
        └── SSH Tunnel (fallback):        ssh -N -L 18000:127.0.0.1:18000 ... -> http://127.0.0.1:18000/v1
```

### Container Stack (`ghcr.io/rc6962/spark-ephemeral:amd64`)
- **Base & Inference Engines:** x86_64 CUDA 13.0 image pre-baked with `vLLM` (NVFP4 dense/MoE VRAM-resident models) and `llama.cpp` (`llama-server` with multi-GPU CUDA + `--fit on` automatic VRAM/RAM offload for large MoE GGUFs).
- **Fast Weight Transfer:** `pfetch` (pure-stdlib parallel ranged downloader with `hf_transfer` / `huggingface_hub` fallback), automatic Engram shard-6 symlink handling for DS 4.1 1017 repos, plus `evict.py` (`posix_fadvise` page-cache eviction) to prevent Linux page cache OOMs during large MoE swaps.
- **Control Plane (`spark-swapd` v5 on `127.0.0.1:18010`):** Direct/supervisor process manager exposing authenticated `/health` (including `cached_models`, `gpus`, `disk_free_gb`, `tailscale`, `pull_status`), async `/pull` (pull a second model in the background while the active model keeps serving), `/swap`, `/evict` (and `DELETE /cache/<model>`), `/drain`, and `/activity`.
- **OpenAI Endpoint (`:18000`):** Bound via `SPARK_BIND_HOST=0.0.0.0` (set by `lium-bootstrap.sh`), exposing `/v1/models` and `/v1/chat/completions` behind `Authorization: Bearer <SPARK_API_KEY>`, updating `last_activity_ts` on inference requests for `idle-reaper`.
- **Networking (`tailscaled`):** Bundled Tailscale daemon supporting both kernel TUN mode and unprivileged container `userspace` mode (`tailscale serve --bg --tcp=18000 tcp://127.0.0.1:18000`).

### Security & Secret Handling
- No keys or tokens are baked into the Docker image or repo.
- `LIUM_API_KEY`, `HF_TOKEN`, and `TAILSCALE_AUTHKEY` are **never** printed to stdout/stderr or passed in SSH/remote shell command-line arguments (`argv`/`ps`).
- `liumctl.py` writes `/workspace/.vllm_api_key` and `/workspace/.env` via `ssh ... "umask 077 && cat > ..."` over `stdin`, and reads localhost HTTP endpoints on the pod using an inline Python `stdin` payload that reads `/workspace/.vllm_api_key` locally on disk.

---

## 2. Credential & Key Resolution

`liumctl.py` resolves credentials automatically in the following order:

| Credential | Resolution Order | Notes |
|---|---|---|
| `LIUM_API_KEY` | `$LIUM_API_KEY` → `~/.hermes/.lium_key` | Required for all Lium API calls |
| `HF_TOKEN` | `$HF_TOKEN` → `$HUGGING_FACE_HUB_TOKEN` → `~/.hermes/.hf_token` → `~/.cache/huggingface/token` | Needed for gated HF repos; accelerates HF downloads |
| `TAILSCALE_AUTHKEY` | `$TAILSCALE_AUTHKEY` → `~/.hermes/.ts_authkey` → `~/.config/spark-router/ts_authkey` | Optional; enables zero-click Tailnet join |
| `SPARK_API_KEY` | `$SPARK_API_KEY` → `~/.spark_api_key` → `~/.config/spark-router/api-key` | Auto-generates `sk-...` to `~/.spark_api_key` (`0600`) if missing |
| SSH Keypair | `$LIUM_SSH_PUBKEY` / `$LIUM_SSH_KEY` → `~/.ssh/id_ed25519(.pub)` → `~/.ssh/spark_mesh(.pub)` | Public key sent at rent; private key used for SSH |
| State File | `~/.lium_ephemeral_state.json` (`0600`) | Tracks active Lium pods, endpoints, and cached metadata |

---

## 3. Zero-Click Tailscale Setup & Connectivity Fallbacks

### Option A: Zero-Click Tailscale (Recommended)
1. In the Tailscale Admin Console (**Settings → Keys → Generate auth key**), create a key with **both** **Reusable** and **Ephemeral** checked.
2. Save it locally with strict permissions:
   ```bash
   umask 077
   cat > ~/.hermes/.ts_authkey
   # paste tskey-auth-... then Ctrl-D
   chmod 600 ~/.hermes/.ts_authkey
   ```
3. When you run `liumctl.py spawn`, `/workspace/.env` receives `TAILSCALE_AUTHKEY` and `SPARK_TS_HOSTNAME` (default `lium-spark`).
4. `/opt/spark/bin/lium-bootstrap.sh` starts `tailscaled`, joins your tailnet automatically, and—when `/workspace/.tailscale/mode` is `userspace`—publishes TCP forwards for `:18000` and `:18010`.
5. `spawn` prints `tailnet_ip` and `tailnet_v1_url` (`http://<tailnet_ip>:18000/v1`). Because the auth key is **Ephemeral**, Tailscale automatically removes the node shortly after `liumctl.py destroy`.

### Option B: Interactive `tailscale-join` (No Auth Key Stored)
If `~/.hermes/.ts_authkey` is not set, `spawn` still succeeds, and you can join manually anytime:
```bash
python3 ~/liumctl.py tailscale-join --hostname lium-spark
```
- Streams `tailscale up` line-by-line so the `https://login.tailscale.com/a/...` approval URL appears immediately.
- Once authenticated, checks `/workspace/.tailscale/mode` and runs `tailscale serve --bg --tcp=18000 tcp://127.0.0.1:18000` (and `18010`) if in `userspace` mode.
- Prints the Tailnet IPv4 and `http://<tailnet_ip>:18000/v1`.

### Option C: Mapped Port or SSH Tunnel Fallbacks
- **Lium Mapped Port:** `spawn` requests `initial_port_count: 3`. If the template's internal port `18000` is mapped in `ports_mapping`, `spawn` and `status` print `external_v1_url` (`http://<host>:<mapped_port>/v1`).
- **SSH Tunnel:** `spawn` and `status` always print a ready-to-run `ssh_tunnel_cmd`:
  ```bash
  ssh -N -L 18000:127.0.0.1:18000 -i ~/.ssh/id_ed25519 -p <ssh_port> root@<host>
  ```
  Then point Hermes at `http://127.0.0.1:18000/v1`.

---

## 4. `liumctl.py` Command Reference

> `liumctl.py` lives in `~/spark-ephemeral/liumctl.py` and is copied to `~/liumctl.py`. It loads the model catalog dynamically from `~/spark-ephemeral/serving/models.json`.

### Check Balance & Active Pods
```bash
python3 ~/liumctl.py balance
python3 ~/liumctl.py balance --json
```
Prints Lium account `balance`, `estimated_balance`, `burn_per_hour`, and all active pods (`id`, `name`, `status`, `gpu`, `hourly_price`, `spend_to_date`, `removal_scheduled_at`, `ssh_connect_cmd`, `ports_mapping`).

### List Catalog Models & Pod Cache State
```bash
python3 ~/liumctl.py models
python3 ~/liumctl.py models --pod <pod_id_or_prefix>
```
Lists `size_gb`, `backbone_gb`, `disk_min_gb`, `engine`, and `served_name`. When a pod is active (or `--pod` is passed), queries `/health` and tags `[CACHED]` vs `[PULL NEEDED]` plus `[SERVING]`.

### Rank Lium Offers
```bash
# Default: secure tier, <= $1.25/hr, >= 300 Mbps download
python3 ~/liumctl.py offers --model qwen4-gguf

# Large MoE GGUF (ranks backbone_fits_vram=True first, checks VRAM+RAM >= size_gb+24)
python3 ~/liumctl.py offers --model ds1017-coder --max-hr 1.25 --min-dl 300 --limit 10

# Include spot/flex tiers or force exact GPU count
python3 ~/liumctl.py offers --model nemo --tier any --gpu-count 2 --max-hr 1.50 --json
```
Filtering & ranking rules:
- `disk_gb >= model.disk_min_gb`
- `n * vram_each + ram_gb >= model.size_gb + 24`
- For `vllm` models (`qwen27`, `nemo`), enforces `n * vram_each >= model.size_gb * 0.95` (no CPU offload)
- `reliability >= 90%` when reported (`reliability == 0`/unrated is warned and downranked)
- Ranks `backbone_fits_vram=True` first (`n * vram_each >= backbone_gb + 4`), then `(2 * hr + pull_cost_estimate, -dl_mbps, -reliability)`

### Ensure Container Template
```bash
python3 ~/liumctl.py ensure-template
# Recreate if image tag changed:
python3 ~/liumctl.py ensure-template --image ghcr.io/rc6962/spark-ephemeral --tag amd64 --recreate
```

### Spawn Ephemeral Pod
```bash
# Dry-run preview (no spend)
python3 ~/liumctl.py spawn --model qwen4-gguf --dry-run

# Live spawn (checks >= 15-min balance, ensures template, rents, bootstraps, pulls with live progress, swaps, gates /v1/models)
python3 ~/liumctl.py spawn --model qwen4-gguf --hours 2 --max-hr 1.0 --min-dl 500 --hostname lium-spark

# Target a specific executor UUID or 8-char prefix
python3 ~/liumctl.py spawn --model ds1017-coder --executor-id 1cad0c8e --gpu-count 2 --hours 4 --timeout 2400
```

### Inspect Pod Status
```bash
python3 ~/liumctl.py status
python3 ~/liumctl.py status --pod <pod_id_or_prefix>
```

### Background Pull, Hot-Swap, & Evict
```bash
# Pull a second model in the background while the active model keeps serving
python3 ~/liumctl.py pull --model qwen27

# Pull synchronously (blocks until complete)
python3 ~/liumctl.py pull --model qwen27 --sync

# Swap serving model (auto-pulls if missing, swaps, gates on /v1/models, prints swap_seconds & cached_hit)
python3 ~/liumctl.py swap --model qwen27

# Evict cached weights from pod disk to free space before pulling another large model
python3 ~/liumctl.py evict --model ds1017-coder
```

### Destroy & Idle Reaper (`$0/hr` Cleanup)
```bash
# Dry-run destroy
python3 ~/liumctl.py destroy --dry-run

# Drain & delete active pod (or specific pod / all pods)
python3 ~/liumctl.py destroy
python3 ~/liumctl.py destroy --pod <pod_id_or_prefix>
python3 ~/liumctl.py destroy --all

# Check or reap pods idle >= 15 minutes (skips pods currently pulling or swapping)
python3 ~/liumctl.py idle-reaper --idle-min 15 --check-only
python3 ~/liumctl.py idle-reaper --idle-min 15
```

---

## 5. OpenAI `/v1` Auth & Hermes `config.yaml` / `cliproxy` Wiring

### Auth Token
The Bearer token protecting `:18000` (and `:18010`) lives in `~/.spark_api_key` (or `~/.config/spark-router/api-key`). Add it to `~/.hermes/.env` so `config.yaml` references only the environment variable name:
```bash
# In ~/.hermes/.env (chmod 600)
SPARK_API_KEY=<contents_of_~/.spark_api_key>
```
Quick `curl` verification against an active pod:
```bash
curl -sS -H "Authorization: Bearer $(cat ~/.spark_api_key)" http://<tailnet_ip>:18000/v1/models | jq .
```

### Hermes `config.yaml` Wiring Rules
1. **Clean Up Stale Dead-Pod Blocks First:**
   Remove stale dead-pod references in `~/.hermes/config.yaml` before adding the new ephemeral Lium provider:
   - Remove the stale `providers.spark` block pointing to dead IP `http://23.230.253.236:8317/v1` (with `key_env: HERMES_LIUM_PROXY_KEY` / `ds1017-abl`).
   - Remove stale `lium/ds1017-abl` and `lium/qwen3.8-flash-next-uncensored` model entries under the stale `lium` category/provider list.
2. **Use Slash-Free Model Keys:**
   Hermes splits `provider/model` prefixes on `/`. Keep provider model keys **slash-free** (e.g., `ds1017-coder`, `qwen4-gguf`, `qwen27`, or the exact `served_name` returned by `GET /v1/models` such as `qwen4-35b-a3b-ablit` / `qwen3.8-27b-ablit`).
   - Note: `liumctl.py` commands take the **catalog key** (`qwen27`), whereas OpenAI `/v1/chat/completions` requests must send a `"model"` value that `/v1/models` advertises (`served_name`, or a matching alias configured in `spark-proxy` / `llama-server --alias`). Check `v1_models` in `liumctl.py spawn` / `status` output.
3. **Set `reasoning_effort: low`:**
   For reasoning-capable models (`ds1017-*`, `qwen27`, `qwen4-gguf`, `glm`), set `reasoning_effort: low` to keep tool-use latency snappy and prevent runaway thinking-token loops.

#### Example Hermes Provider Block (`~/.hermes/config.yaml`)
```yaml
providers:
  lium-ephemeral:
    name: Lium Ephemeral GPU
    api: http://lium-spark:18000/v1   # or http://<tailnet_ip>:18000/v1 or http://127.0.0.1:18000/v1 via tunnel
    key_env: SPARK_API_KEY
    api_mode: chat_completions
    reasoning_effort: low
    discover_models: true
    models:
      qwen3.8-27b-ablit:
        name: Qwen 3.8 27B Abliterated (NVFP4)
        reasoning_effort: low
      qwen4-35b-a3b-ablit:
        name: Qwen4 35B-A3B Abliterated (GGUF)
        reasoning_effort: low
      deepseek-v4.1-1017-coder:
        name: DeepSeek V4.1 1017 Coder (GGUF)
        reasoning_effort: low
```
*(Or use `custom_providers` with `base_url: http://<tailnet_ip>:18000/v1`, `key_env: SPARK_API_KEY`, `discover_models: true`, keeping model IDs slash-free.)*

#### Optional `cliproxy` (`cliproxyapi`) Wiring
If routing through a local `cliproxyapi` instance, point an `openai-compatibility` provider entry at the active Tailnet (or SSH-tunnel) URL using the token from `~/.spark_api_key`, keeping `name` / `models[].name` slash-free and setting `timeout` >= `300s` for CPU-offloaded MoE prefill:
```yaml
openai-compatibility:
  - name: lium-ephemeral
    base-url: http://<tailnet_ip>:18000/v1
    api-key-entries:
      - api-key: "<contents_of_~/.spark_api_key>"
```

---

## 6. Model Catalog & Self-Hosted vs. `7api.st` Comparison

> Authoritative values loaded dynamically from `~/spark-ephemeral/serving/models.json` (`python3 ~/liumctl.py models`).

| Catalog Key | Served Name | Engine | Weights (`size_gb`) | Backbone (`backbone_gb`) | Min Disk | Typical Lium Hardware Fit |
|---|---|---|---:|---:|---:|---|
| `qwen27` | `qwen3.8-27b-ablit` | `vllm` | 20 GB | 20 GB | 100 GB | 1× 24–48 GB GPU (`~$0.16–$0.42/hr`, e.g. RTX 3090 / L40 / A6000) |
| `qwen4-gguf` | `qwen4-35b-a3b-ablit` | `llama.cpp` | 37 GB | 37 GB | 100 GB | 1× L40 / A6000 45–48 GB (`~$0.33–$0.42/hr`) |
| `fnext-gguf` | `qwen3.8-flash-next-ablit` | `llama.cpp` | 86 GB | 86 GB | 150 GB | 2× L40 / A6000 (`~$0.66–$0.84/hr`) or 1× RTX PRO 6000 96 GB (`~$1.19–$1.25/hr`) |
| `nemo` | `nemotron-3.5-super-vl` | `vllm` | 70 GB | 70 GB | 150 GB | 1× A100 80 GB (`~$0.81/hr`) or 2× L40 / A6000 (`~$0.66–$0.84/hr`) |
| `glm` | `glm-5.3-flash-unc` | `llama.cpp` | 102 GB | 102 GB | 180 GB | 3× RTX 4090 48 GB / 2× A6000 (`~$0.84–$1.29/hr`) or 1× 48 GB + RAM offload |
| `hy4` | `hy4-flash-unc` | `maya` / `llama.cpp` | 108 GB | 115 GB | 190 GB | 3× RTX 4090 48 GB / 2× L40S (`~$0.90–$1.29/hr`) or 1× 48 GB + RAM offload |
| `glm53-full` | `glm-5.3-full-ablit` | `llama.cpp-rpc` | 217 GB | 217 GB | 300 GB | Multi-GPU (`>=256 GB` VRAM+RAM; e.g. 1–2× L40S/A6000 + >=256 GB host RAM) |
| `ds1017-coder` | `deepseek-v4.1-1017-coder` | `llama.cpp` | 184 GB | 72 GB | 260 GB | **2× L40 / A6000 (`90–96 GB` VRAM, fits 72 GB backbone!) + >=128 GB RAM (`~$0.66–$0.84/hr`)** |
| `ds1017-abiray` | `deepseek-v4.1-1017-abiray` | `llama.cpp-rpc` | 250 GB | 139 GB | 340 GB | 3× 48 GB GPU (144 GB VRAM) or 1–2× 48 GB GPU + >=256 GB RAM (`~$0.42–$1.29/hr`) |
| `ds1017-atomic` | `deepseek-v4.1-1017-atomic` | `llama.cpp-rpc` | 335 GB | 200 GB | 420 GB | High-RAM L40S / A6000 / multi-GPU node (`VRAM + RAM >= 359 GB`, `~$0.45–$1.25/hr`) |
| `ds1017-orca` | `deepseek-v4.1-1017-orca` | `llama.cpp` | 347 GB | 236 GB | 430 GB | High-RAM L40S / A6000 / multi-GPU node (`VRAM + RAM >= 371 GB`, e.g. L40S 2 TB RAM `~$0.45–$0.90/hr`) |

### Honest Trade-Off: `7api.st` vs. Self-Hosted DS 4.1 1017 GGUFs on Lium
Hermes already has `providers.orders-7api` configured (`https://7api.st/v1`, `deepseek-v4.1-flash-1017-abliterated`). Be realistic about when to use each:

- **`7api.st` Advantages:**
  - **Zero spin-up & zero weight pull:** Instant first token vs. pulling 184–347 GB of GGUF shards (which takes ~8–20 minutes even on a 2–3.8 Gbps Lium host, and 45+ minutes on a 500 Mbps host).
  - **Higher throughput & precision:** Served from full multi-GPU clusters rather than Q2/IQ2 GGUF quantization with MoE experts offloaded to DDR4/DDR5 system RAM over PCIe.
  - **No 15-minute minimum rental floor:** Short 2-minute tasks don't pay for download + boot overhead.
- **Self-Hosted Lium DS 4.1 1017 GGUFs Advantages:**
  - **Complete privacy & single-tenant isolation:** Prompts/code stay strictly on your ephemeral container over your Tailnet with zero third-party API logging or rate limits.
  - **Exact quant & variant control:** Run specific community uncensored/coding quants (`ds1017-coder`, `ds1017-abiray`, `ds1017-atomic`, `ds1017-orca`) not exposed by hosted APIs (`serving/start` defaults to `--reasoning-effort low` for `ds1017-*`).
  - **Predictable hourly cap:** `ds1017-coder` (184 GB total, 72 GB backbone) fits its entire dense/attention backbone inside a 2× L40 / 2× A6000 (`~$0.66–$0.84/hr`) or 1× RTX PRO 6000 (`96 GB`), offloading only MoE experts to RAM, while larger variants (`ds1017-abiray`/`atomic`/`orca`) run on high-RAM L40S/A6000 nodes (`~$0.45–$1.25/hr`) regardless of token volume.
- **Practical Rule of Thumb:** Use `7api.st` (or fast VRAM-resident `qwen27` / `qwen4-gguf`) for quick ad-hoc sessions under ~20 minutes. Spawn a self-hosted DS 4.1 1017 pod on Lium (preferring `ds1017-coder` on `>= 2 Gbps` hosts via `--min-dl 2000`) when doing long, private, high-volume coding/agent sessions.

---

## 7. Live Verification & Benchmarks (Pending Phase 3)

Run and record results in Phase 3 against a live Lium pod before signing off production Hermes routing:

### Phase 3 Verification Checklist
- [ ] `python3 ~/liumctl.py balance` returns account balance and `$0.00/hr` idle when no pods are running.
- [ ] `python3 ~/liumctl.py offers --model qwen4-gguf` and `--model ds1017-coder` rank valid executors accurately.
- [ ] `python3 ~/liumctl.py ensure-template` creates/finds `spark-ephemeral-amd64` (`ghcr.io/rc6962/spark-ephemeral:amd64`).
- [ ] `python3 ~/liumctl.py spawn --model qwen27 --dry-run` verifies redacted payload and balance check.
- [ ] Live `spawn` reaches `RUNNING`, uploads `.vllm_api_key` + `.env` via stdin, completes `lium-bootstrap.sh`, pulls with live progress, swaps, and passes `/v1/models` gate.
- [ ] Tailscale connectivity verified (zero-click `~/.hermes/.ts_authkey` or `tailscale-join`) and `/v1/chat/completions` succeeds with `Authorization: Bearer $(cat ~/.spark_api_key)`.
- [ ] Hot-swap verified (`pull` background while serving + `swap` with `cached_hit=true` + `evict`).
- [ ] `idle-reaper --check-only` and `destroy` verified (`DELETE /pods/{id}` confirmed removed and `~/.lium_ephemeral_state.json` cleaned).

### Benchmark Log (Fill During Phase 3)
| Model | Executor / GPU | DL Speed | Boot + Bootstrap (s) | Pull Time (s / MB/s) | Swap Time (s) | Decode Speed (tok/s) | Cost / hr | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `qwen27` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | |
| `qwen4-gguf` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | |
| `ds1017-coder` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | |
