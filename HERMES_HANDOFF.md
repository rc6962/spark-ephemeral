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
  │     └── Calls spark-swapd (127.0.0.1:18010): /health, /pull, /preload, /swap, /evict, /drain
  │
  └── Inference Data Plane (OpenAI-compatible /v1 on port 18000)
        ├── Tailscale Mesh (recommended): http://<tailnet_ip>:18000/v1 (or http://lium-spark:18000/v1)
        ├── Lium Mapped Port (fallback):  http://<pod_host>:<mapped_18000>/v1
        └── SSH Tunnel (fallback):        ssh -N -L 18000:127.0.0.1:18000 ... -> http://127.0.0.1:18000/v1
```

### Container Stack (`ghcr.io/rc6962/spark-ephemeral:amd64`)
- **Base & Inference Engines:** x86_64 CUDA 13.0 image pre-baked with `vLLM` (NVFP4 dense/MoE VRAM-resident models) and `llama.cpp` `b13132` (`llama-server` with multi-GPU CUDA, `--fit on -fitc 131072`, and `-lm none --lazy-mode off` when RAM permits so Lium's `gocryptfs`-encrypted `/workspace` never thrashes FUSE reads during token generation).
- **Fast Weight Transfer:** `pfetch` (pure-stdlib parallel ranged downloader with `hf_transfer` / `huggingface_hub` fallback), automatic Engram shard-6 symlink handling for DS 4.1 1017 repos, plus `evict.py` (`posix_fadvise` page-cache eviction) to prevent Linux page cache OOMs during large MoE swaps.
- **Control Plane (`spark-swapd` v5 on `127.0.0.1:18010`):** Direct/supervisor process manager exposing authenticated `/health` (including `cached_models`, `gpus`, `disk_free_gb`, `tailscale`, `pull_status`, `preload_status`), async `/pull`, sequential background `/preload` + `/preload/stop` (auto-yields on `/swap`), `/swap`, `/evict` (and `DELETE /cache/<model>`), `/drain`, and `/activity`.
- **OpenAI Endpoint (`:18000`):** Bound via `SPARK_BIND_HOST=0.0.0.0` (set by `lium-bootstrap.sh`), exposing `/v1/models` and `/v1/chat/completions` behind `Authorization: Bearer <SPARK_API_KEY>`, updating `last_activity_ts` on inference requests for `idle-reaper`.
- **Networking (`tailscaled`):** Bundled Tailscale daemon supporting both kernel TUN mode and unprivileged container `userspace` mode (`tailscale serve --bg --tcp=18000 tcp://127.0.0.1:18000`).

### Hard Operational Rules (Read Before Running Pods)
- **Never use Lium Volumes / `s3fs` for model weights:** Lium Volumes live on AWS S3 while pods are outside AWS, so reading weights triggers ~`$0.09/GB` egress (~`$16.50` per `184 GB` read) and `s3fs` routinely hangs in `D`-state on `100+ GB` models. Always pull directly via `liumctl.py` / `pfetch` from HuggingFace (`$0` storage, `$0` egress, measured `417–454 MB/s`).
- **No stop/pause state on Lium:** Pods bill every second until destroyed. Always keep `--hours N` set on `spawn`, and run `python3 ~/liumctl.py destroy --all` + confirm `Active Pods: 0` / `$0.0000/hr` via `balance` as soon as a session ends.
- **Minimum 128K context floor (`>= 131072`):** Every single model defaults to at least **128K (`131072`) or native 256K (`262144`) per slot** (`SPARK_SLOTS=1`, `--fit on -fitc 131072` on `llama.cpp`, `--max-model-len` >= `131072` on `vLLM`). Do not drop below `131072`.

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

### Option A: Zero-Click Tailscale (Already Configured & Active)
> `~/.hermes/.ts_authkey` is installed locally (`0600`). Every `liumctl.py spawn` automatically injects `TAILSCALE_AUTHKEY` via stdin into `/workspace/.env` and brings the pod onto your Tailnet as `http://lium-spark:18000/v1` (zero interactive login required).

To rotate or regenerate the key later:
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

### Spawn Ephemeral Pod (Fast Starter + Background Preload Queue)
```bash
# Dry-run preview (defaults to fast starter qwen4-gguf + background preload queue)
python3 ~/liumctl.py spawn --dry-run

# Default smart boot: boots fast qwen4-gguf first (replies in ~2-3 min), then preloads qwen27/fnext-gguf/ds1017-coder in background
python3 ~/liumctl.py spawn --hours 2 --max-hr 1.0 --min-dl 500 --hostname lium-spark

# Boot a specific model directly without background preloading
python3 ~/liumctl.py spawn --model qwen27 --hours 2

# Override background preload queue explicitly
python3 ~/liumctl.py spawn --model qwen4-gguf --preload qwen27,ds1017-coder --hours 2

# Target a specific executor UUID or 8-char prefix
python3 ~/liumctl.py spawn --model ds1017-coder --executor-id 9dd463fa --gpu-count 1 --hours 4 --timeout 2400
```
- When `--model` is omitted, `spawn` defaults to `qwen4-gguf` with `--preload auto` (sizing the pod for `ds1017-coder` `>=80 GB` VRAM + `>=380 GB` disk when available, so preloaded models fit cleanly without renting undersized boxes).

### Ready-Time Target (default speed rule)
`spawn` and `offers` no longer use a fixed download-speed floor. Unless `--min-dl` is given, the floor is computed so the **whole download set lands within `--ready-min` minutes (default 10)**: starter model plus its preload queue for `spawn`, the single model for `offers` (formula: total GB x 8000 / (minutes x 60) / 0.85). `spawn` output carries a `download_plan` block (`needed_mbps`, `node_dl_mbps`, `est_ready_min`, `meets_ready_target`). If nothing on the market meets the target, `spawn` still runs from one command: it picks the qualifying node that downloads the set fastest and sets `download_plan.below_target_note` (check `est_ready_min` for the real time).

### Inspect Pod Status
```bash
python3 ~/liumctl.py status
python3 ~/liumctl.py status --pod <pod_id_or_prefix>
```

### Background Pull, Preload Queue, Hot-Swap, & Evict
```bash
# Pull a second model in the background while the active model keeps serving
python3 ~/liumctl.py pull --model qwen27

# Queue multiple models to preload sequentially in the background (auto-cancels cleanly if you /swap early)
python3 ~/liumctl.py preload --models qwen27,fnext-gguf,ds1017-coder
python3 ~/liumctl.py preload --stop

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
      qwen4-35b-a3b-ablit:
        name: Qwen4 35B-A3B Abliterated (GGUF, 256K ctx)
        reasoning_effort: low
      qwen3.8-27b-ablit:
        name: Qwen 3.8 27B Abliterated (NVFP4, 256K/128K ctx)
        reasoning_effort: low
      qwen3.8-flash-next-ablit:
        name: Qwen 3.8 Flash-Next Abliterated (GGUF, 128K ctx)
        reasoning_effort: low
      deepseek-v4.1-1017-coder:
        name: DeepSeek V4.1 1017 Coder (GGUF, 128K ctx)
        reasoning_effort: low
      mimo-v2.6-flash-ablit:
        name: MiMo V2.6 Flash Abliterated (MXFP4 GGUF, 128K ctx)
        reasoning_effort: low
      hy4-flash-ablit:
        name: HY4 Flash Abliterated (IQ4_XS-E4 GGUF, 128K ctx)
        reasoning_effort: low
      nemotron-3.5-super-ablit:
        name: Nemotron 3.5 Super 120B Abliterated (i1-IQ4_XS GGUF, 128K ctx)
        reasoning_effort: low
      nemotron-3.5-super-vl:
        name: Nemotron 3.5 Super VL 120B Abliterated (NVFP4 vLLM, 128K ctx)
        reasoning_effort: low
      nemotron-3-ultra-550b-ablit:
        name: Nemotron 3 Ultra 550B Abliterated (NVFP4 vLLM, 256K ctx)
        reasoning_effort: low
      glm-5.3-flash-unc:
        name: GLM 5.3 Flash Uncensored (IQ2_XXS GGUF, 128K ctx)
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

| Catalog Key | Served Name | Engine | Default Context | Weights (`size_gb`) | Backbone (`backbone_gb`) | Min Disk | Typical Lium Hardware Fit |
|---|---|---|---:|---:|---:|---:|---|
| `qwen27` | `qwen3.8-27b-ablit` | `vllm` | `256K` (`>=48GB` VRAM) / `128K` | 20 GB | 20 GB | 100 GB | 1× 24–48 GB GPU (`~$0.16–$0.42/hr`, e.g. RTX 3090 / L40 / A6000) |
| `qwen4-gguf` | `qwen4-35b-a3b-ablit` | `llama.cpp` | `256K` (1 slot) | 37 GB | 37 GB | 100 GB | 1× L40 / A6000 45–48 GB (`~$0.33–$0.42/hr`) |
| `nemo-gguf` | `nemotron-3.5-super-ablit` | `llama.cpp` | `128K` | 67 GB | 67 GB | 140 GB | **1× A100 80GB PCIe (`~$0.80/hr`, full VRAM fit, no JIT delay)** or 48 GB + RAM |
| `nemo` | `nemotron-3.5-super-vl` | `vllm` | `128K` | 75 GB | 75 GB | 150 GB | 1× RTX PRO 6000 96 GB or A100 80 GB (`~$0.80–$1.20/hr`, FP4/Marlin) |
| `nemo-ultra` | `nemotron-3-ultra-550b-ablit` | `vllm` | `256K` | 353 GB | 353 GB | 450 GB | Multi-GPU Blackwell/Hopper `>=384 GB` VRAM (e.g. 8× H100 / 4–6× PRO 6000) |
| `fnext-gguf` | `qwen3.8-flash-next-ablit` | `llama.cpp` | `128K` | 86 GB | 86 GB | 150 GB | 1× RTX PRO 6000 96 GB / 2× A6000 / 1× A100 + RAM (`~$0.80–$1.25/hr`) |
| `glm` | `glm-5.3-flash-unc` | `llama.cpp` | `128K` | 102 GB | 102 GB | 180 GB | 3× RTX 4090 48 GB / 2× A6000 (`~$0.84–$1.29/hr`) or 1× 48 GB + RAM offload |
| `hy4-gguf` | `hy4-flash-ablit` | `llama.cpp` | `128K` | 123 GB | 87 GB | 200 GB | **1× PRO 6000 96 GB or 1× A100 80 GB + RAM (`~$0.80–$1.25/hr`; `IQ4_XS-E4` avoids `llama.cpp` `F8_E4M3` bug)** |
| `hy4` | `hy4-flash-unc` | `maya` / `llama.cpp` | `128K` | 108 GB | 115 GB | 190 GB | Vast/Project Maya Spark (`alesha-pro` repo; use `hy4-gguf` on Lium) |
| `mimo-gguf` | `mimo-v2.6-flash-ablit` | `llama.cpp` | `128K` | 169 GB | 72 GB | 250 GB | **1× A100 80GB (`~$0.80/hr`) + >=128 GB RAM** (`MXFP4` GGUF of `dealignai` 99.69% compliance build) |
| `glm53-full` | `glm-5.3-full-ablit` | `llama.cpp-rpc` | `128K` | 217 GB | 217 GB | 300 GB | Multi-GPU (`>=256 GB` VRAM+RAM; e.g. 1–2× L40S/A6000 + >=256 GB host RAM) |
| `ds1017-coder` | `deepseek-v4.1-1017-coder` | `llama.cpp` | `128K` | 184 GB | 72 GB | 260 GB | **1× A100 80GB PCIe (`~$0.80–$0.81/hr`, `4+ Gbps` DL) + >=128 GB RAM (verified live)** |
| `ds1017-abiray` | `deepseek-v4.1-1017-abiray` | `llama.cpp-rpc` | `128K` | 250 GB | 139 GB | 340 GB | 3× 48 GB GPU (144 GB VRAM) or 1–2× 48 GB GPU + >=256 GB RAM (`~$0.42–$1.29/hr`) |
| `ds1017-atomic` | `deepseek-v4.1-1017-atomic` | `llama.cpp-rpc` | `128K` | 335 GB | 200 GB | 420 GB | High-RAM L40S / A6000 / multi-GPU node (`VRAM + RAM >= 359 GB`, `~$0.45–$1.25/hr`) |
| `ds1017-orca` | `deepseek-v4.1-1017-orca` | `llama.cpp` | `128K` | 347 GB | 236 GB | 430 GB | High-RAM L40S / A6000 / multi-GPU node (`VRAM + RAM >= 371 GB`, e.g. L40S 2 TB RAM `~$0.45–$0.90/hr`) |

*(Note: `hy4` (`alesha-pro`) targets Project Maya on Vast, so `hy4-gguf` (`mrfakename/Hy4-flash-abliterated-GGUF`, `IQ4_XS-E4` with `IQ4_NL` Engram — avoiding `llama.cpp`'s upstream `F8_E4M3` scale assertion) is the standard Lium `Hy4-flash` target. Similarly `nemo` / `nemo-gguf` serve the 120B abliterated Super build for `1× A100 80GB` (`~$0.80/hr`), while `nemo-ultra` serves the 550B `OpenYourMind` NVFP4 build requiring `>=384 GB` multi-GPU VRAM.)*

### Honest Trade-Off: `7api.st` vs. Self-Hosted DS 4.1 1017 GGUFs on Lium
Hermes already has `providers.orders-7api` configured (`https://7api.st/v1`, `deepseek-v4.1-flash-1017-abliterated`). Be realistic about when to use each:

- **`7api.st` Advantages:**
  - **Zero spin-up & zero weight pull:** Instant first token vs. pulling 184–347 GB of GGUF shards (which takes ~7 min on a `4+ Gbps` A100 node and 45+ minutes on a 500 Mbps host).
  - **Higher throughput & precision:** Served from full multi-GPU clusters rather than Q2/IQ2 GGUF quantization with MoE experts offloaded to DDR4/DDR5 system RAM over PCIe.
  - **No minimum warmup/pull overhead:** Short 2-minute tasks don't pay for download + boot overhead.
- **Self-Hosted Lium DS 4.1 1017 GGUFs Advantages:**
  - **Complete privacy & single-tenant isolation:** Prompts/code stay strictly on your ephemeral container over your Tailnet with zero third-party API logging or rate limits.
  - **Exact quant & variant control:** Run specific community uncensored/coding quants (`ds1017-coder`, `ds1017-abiray`, `ds1017-atomic`, `ds1017-orca`) not exposed by hosted APIs (`serving/start` defaults to `--reasoning-effort low` for `ds1017-*` and `128K` context floor `-fitc 131072`).
  - **Predictable hourly cap:** `ds1017-coder` (184 GB total, 72 GB backbone) fits its entire dense/attention backbone inside a **1× A100 80GB PCIe (`~$0.80–$0.81/hr`)** + >=128 GB host RAM (measured **51.8–51.9 tok/s** decode), while larger variants (`ds1017-abiray`/`atomic`/`orca`) run on high-RAM L40S/A6000 nodes (`~$0.45–$1.25/hr`) regardless of token volume.
- **Practical Rule of Thumb:** Use `7api.st` (or fast VRAM-resident `qwen27` / `qwen4-gguf`) for quick ad-hoc sessions under ~20 minutes. Spawn a self-hosted pod on Lium (preferring `1x A100 80GB PCIe` via `--min-dl 2000`) when doing long, private, high-volume coding/agent sessions.

---

## 7. Live End-to-End Lium Test & Measured Benchmarks (Verified 2026-12-10)

Executed end-to-end on Lium pod `548f3950` (`9dd463fa`, `1x NVIDIA A100 80GB PCIe`, `216 GiB RAM`, `691 GB` free node disk / `396 GB` container `/workspace`, `4180 Mbps` listed DL, San Antonio US, `tier=secure`, `rel=99.8%`, `$0.810/hr`) using `ghcr.io/rc6962/spark-ephemeral:amd64`.

### Verification Checklist
- [x] `python3 ~/liumctl.py balance` returned live balance (`$5.6448`) and `$0.0000/hr` idle before & after (`$5.1075` remaining, total live test spend **`$0.5373`**).
- [x] `python3 ~/liumctl.py offers` + `_parse_executor_specs()` fixed after live testing so whole-host-only nodes (`840ca476`, `270ca725`) are not offered in illegal partial GPU splits (`gpu_split_not_allowed`).
- [x] `python3 ~/liumctl.py ensure-template` registered `spark-ephemeral-amd64` (`ghcr.io/rc6962/spark-ephemeral:amd64`) and Lium pulled/started the container in ~4m09s.
- [x] Live secrets uploaded via `stdin` (`0600`), `lium-bootstrap.sh` started `tailscaled 1.106.4` (`userspace` mode) and `spark-swapd` v5 (`process_manager=direct`).
- [x] Auth verified on both `127.0.0.1:18000` and Lium's mapped external port `20.225.161.248:20044`: HTTP `401` unauthenticated, HTTP `200` with `Bearer $(cat ~/.spark_api_key)`.
- [x] Background preload verified (`qwen27` pulled `20.59 GB` in **44.7s** / ~460 MB/s while `qwen4-gguf` actively served at 109–111 tok/s).
- [x] Multi-engine hot-swaps verified (`llama.cpp` `qwen4-gguf` ↔ `vLLM` `qwen27` ↔ `llama.cpp` `ds1017-coder`), with `--lazy-mode off` fixing Lium `gocryptfs` FUSE mmap slowdowns and `probe_url` JSON parsing fixed in `spark-swapd.py`.
- [x] Shard-6 Engram symlink verified on `ds1017-coder` (`...-00006-of-00006.gguf -> DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`, `110.6 GB`), `69,584 MiB / 81,920 MiB` VRAM + `111 GiB / 216 GiB` host RAM resident.
- [x] `python3 ~/liumctl.py destroy --all` verified pod removal (`Active Pods: 0`, `Burn Per Hour: $0.0000/hr`).

### Measured Benchmark Log (`1x NVIDIA A100 80GB PCIe`, `$0.810/hr`)
| Model | Engine | Pull Time / Speed (`pfetch`) | Cold / Warm Swap Time | Prefill Speed | Decode Speed | Notes |
|---|---|---:|---:|---:|---:|---|
| `qwen4-gguf` (`qwen4-35b-a3b-ablit`) | `llama.cpp` `b13132` (`-lm none --lazy-mode off`) | **76.4s** @ **454.3 MB/s** (`33.8 GB` payload) | **47.8s** (cached) / **47.1s** (from `qwen27`) / **94.0s** (from `ds1017-coder`) | **65.6–232.8 tok/s** | **109.4–111.2 tok/s** | `24,740 MiB` VRAM; fixing `--lazy-mode off` lifted speed from `2.9` -> `111 tok/s` |
| `qwen27` (`qwen3.8-27b-ablit`) | `vLLM` `0.35.0` (`MarlinNvFp4`) | **44.7s** @ **~460 MB/s** (`20.59 GB`, background preload) | **324.9s** cold (incl. ~250s one-time FlashInfer JIT compile) | — | **54.9–55.7 tok/s** | `67,232 MiB` VRAM; preloaded with zero downtime on `qwen4-gguf` |
| `ds1017-coder` (`deepseek-v4.1-1017-coder`) | `llama.cpp` `b13132` (`-lm none --lazy-mode off`) | **420.7s** (7m 01s) @ **417.5 MB/s** (`171.1 GiB` counted) | **384.7s** load (`814.7s` cold pull+load) | **2.38 tok/s** cold / **144.9 tok/s** warm | **51.8–51.9 tok/s** | `69,584 MiB` VRAM + `111 GiB` RAM (Engram resident); non-refusal creative prompt passed |

---

## 8. Project Status & Open Items (handoff snapshot, 2026-12-10)

### State
- Repo `rc6962/spark-ephemeral`, branch `main`, commit `8bb8913`; CI run `48549075127` succeeded (amd64 + arm64). Image `ghcr.io/rc6962/spark-ephemeral:amd64` is anonymously pullable.
- `~/liumctl.py` is synced from the repo. No pods running (`Active Pods: 0`, `$0.0000/hr`, balance `$4.8480` at last check).
- Pod choice is automatic: `liumctl.py offers` / `spawn` ranks Lium offers by price, download speed and reliability, filtered by disk and VRAM+RAM needed for the model.

### Naming note
`spark-*` names (`spark-swapd`, `SPARK_API_KEY`, repo name) are leftovers from the original DGX Spark project. They are internal names only. Spark/Vast-only catalog entries, not for Lium: `fnext`, `mimo`, `mimo-batch2`, `hy4`, `ds1017-staccs`, `co:qwen27+fnext`. Use the `-gguf` variants on Lium.

### Verified vs. untested
- Live-tested on a 1x A100 80GB Lium pod: `qwen4-gguf`, `qwen27`, `ds1017-coder` (see Section 7). Only `ds1017-coder` got a non-refusal prompt.
- Config/offers/dry-run only, never started live: `mimo-gguf`, `hy4-gguf`, `nemo-gguf`, `nemo`, `nemo-ultra`, `fnext-gguf`, `glm`, `glm53-full`, `ds1017-abiray/atomic/orca`.
- "Abliterated/uncensored" status is per the HF repo descriptions, not tested by us. `nemo-gguf` is a "heretic" build.

### Default contexts (from serving/start)
256K: `qwen4-gguf`, `nemo-ultra`, `qwen27` (GPU >= 45 GB VRAM). 128K: everything else (`qwen27` on smaller GPUs, `fnext-gguf`, `ds1017-*`, `glm*`, `hy4-gguf`, `mimo-gguf`, `nemo-gguf`, `nemo`). `nemo` drops to 32K only in co-resident mode.

### Open decisions
1. Use native context via `llama.cpp` `-c 0` with `--fit on -fitc 131072`. Needs a small fix first: `populate_llama_fit_args` would set the floor to 0 if `SPARK_CTX=0`. vLLM models cannot auto-shrink and keep fixed values.
2. `ds1017-*` currently pass `--reasoning-effort low`; remove for DeepSeek's untouched default if wanted.
3. Optional: rename `spark-*` to something Lium-neutral (touches pod code; low priority).
4. Test the untested models live on a cheap pod, one at a time, and destroy after.

### Rules
Never use Lium Volumes for weights. No stop state: always `destroy` and confirm `Active Pods: 0`. Never print or commit keys.
