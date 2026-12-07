# spark-ephemeral

Pre-baked ARM64 (`sm_121`) Docker image and ephemeral Vast.ai lifecycle CLI (`sparkctl.py`) for running NVIDIA DGX Spark (GB10, 122 GiB unified memory) inference bursts with `$0/hr` idle cost.

## Architecture

- **Pre-baked Image (`ghcr.io/rc6962/spark-ephemeral:latest`):** Built on `vastai/vllm:v0.32.0-cuda-13.0` with `hf_transfer`, `hf_xet`, `llama.cpp` (`-DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES="121"`), `spark-swapd` (v4), `spark-proxy`, `spark-watchdog`, and `bootstrap.sh`.
- **Preserves Vast Caddy Dual-Auth:** Never disables `OPEN_BUTTON_TOKEN=1` or `AUTH_EXCLUDE`. External access on `:8000` requires both `?token=<JUPYTER_TOKEN>` and `Authorization: Bearer <SPARK_API_KEY>`.
- **Zero-Idle Ephemeral Lifecycle (`sparkctl.py`):**
  - `offers`: Ranks live GB10 offers (default `>= 5 Gbps`, `<= $5/TB` bandwidth, `>= 1000 MB/s` NVMe), or `--free-bw` for `$0/TB` hosts, or `--pair` for same-host 2× Spark clusters.
  - `spawn`: Creates an ephemeral 1× Spark, injects secrets via runtime env, pulls weights via `hf_transfer`, evicts page cache (`posix_fadvise`), and waits until `/health` reports `serving: true`.
  - `spawn-cluster`: Spawns a same-host 2× Spark pair (Node 2 running `rpc-server` on `:50052`, Node 1 running `llama-server --rpc ...` for `glm53-full`, `ds1017-abiray`, `ds1017-atomic`).
  - `destroy` & `idle-reaper`: Drains and destroys ephemeral instances when a burst ends (`64190494` is protected unless `--force` is passed).

## Quick Examples

```bash
# Find fastest/cheapest single GB10 offers for qwen27
python3 ~/sparkctl.py offers --model qwen27

# Find $0/TB free-bandwidth GB10 offers
python3 ~/sparkctl.py offers --model qwen27 --free-bw

# Preview an ephemeral spawn without spending Vast.ai credit
python3 ~/sparkctl.py spawn --model qwen27 --dry-run

# Preview a 2x Spark same-host RPC cluster spawn
python3 ~/sparkctl.py spawn-cluster --model glm53-full --min-down 500 --dry-run
```

## Security

No API keys, HuggingFace tokens, or Vast credentials are stored in the repository or Docker image. All secrets (`SPARK_API_KEY`, `JUPYTER_TOKEN`, `HF_TOKEN`) are injected at container creation time via environment variables.
