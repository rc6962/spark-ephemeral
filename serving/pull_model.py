"""Fast HuggingFace model puller with hf_transfer, completion check, and page-cache eviction."""
import argparse
import glob
import json
import os
import sys
import time

from evict import evict_paths
from model_catalog import CO_PROFILES, MODELS

STATE_DIR = os.environ.get("SPARK_STATE_DIR", "/workspace/.spark-router-serving")
PULL_STATUS_FILE = os.path.join(STATE_DIR, "pull_status.json")
WEIGHT_EXTS = (".safetensors", ".gguf", ".bin", ".exl2", ".exl3", ".pt")


def write_status(payload):
    """Atomically write pull_status.json for spark-swapd / spark-watchdog visibility."""
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = PULL_STATUS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, PULL_STATUS_FILE)


def dir_bytes(path):
    """Compute total non-incomplete bytes currently present in path."""
    total = 0
    if not os.path.isdir(path):
        return 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            if fn.endswith(".incomplete"):
                continue
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total


def has_incomplete(path):
    """Return True if any *.incomplete HuggingFace download files remain under path."""
    if not os.path.isdir(path):
        return False
    for dp, _, fns in os.walk(path):
        for fn in fns:
            if fn.endswith(".incomplete"):
                return True
    return False


def has_weights(path):
    """Return True if at least one weight shard file exists under path."""
    if not os.path.isdir(path):
        return False
    for dp, _, fns in os.walk(path):
        for fn in fns:
            if fn.endswith(WEIGHT_EXTS) and not fn.endswith(".incomplete"):
                return True
    return False


def is_model_complete(model_key):
    """Return True if model (or all co-resident components) is complete on disk."""
    if model_key in CO_PROFILES:
        return all(is_model_complete(c) for c in CO_PROFILES[model_key])
    entry = MODELS[model_key]
    mdir = entry["dir"]
    marker = os.path.join(mdir, ".complete")
    if not os.path.isdir(mdir):
        return False
    if has_incomplete(mdir):
        return False
    if os.path.exists(marker) and has_weights(mdir):
        return True
    # Also accept pre-populated directories (e.g. persistent disks) with >=75% expected size
    if has_weights(mdir):
        expected_bytes = int(entry.get("size_gb", 1) * 0.75 * (1024 ** 3))
        if dir_bytes(mdir) >= expected_bytes:
            return True
    return False


def _enable_fast_transfer():
    try:
        import hf_transfer  # noqa: F401
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    except ImportError:
        pass


def pull_single(model_key, force=False):
    """Pull a single model key via snapshot_download, verify completeness, and evict cache."""
    if model_key not in MODELS or "repo" not in MODELS[model_key]:
        raise ValueError(f"Model '{model_key}' has no HuggingFace repo definition")

    entry = MODELS[model_key]
    mdir = entry["dir"]
    marker = os.path.join(mdir, ".complete")
    if not force and is_model_complete(model_key):
        return {
            "model": model_key,
            "status": "already_complete",
            "dir": mdir,
            "bytes_on_disk": dir_bytes(mdir),
        }

    os.makedirs(mdir, exist_ok=True)
    if force and os.path.exists(marker):
        os.remove(marker)

    _enable_fast_transfer()
    # Ensure offline env flags do not block snapshot_download inside this process
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    from huggingface_hub import snapshot_download

    started_at = time.time()
    write_status({
        "model": model_key,
        "repo": entry["repo"],
        "state": "pulling",
        "started_at": started_at,
        "dir": mdir,
        "bytes_on_disk": dir_bytes(mdir),
        "expected_gb": entry["size_gb"],
    })

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    allow_patterns = entry.get("allow_patterns")

    try:
        snapshot_download(
            repo_id=entry["repo"],
            local_dir=mdir,
            allow_patterns=allow_patterns,
            max_workers=int(os.environ.get("HF_MAX_WORKERS", "16")),
            token=token,
        )
        if has_incomplete(mdir):
            raise RuntimeError(f"Download finished with remaining .incomplete files in {mdir}")
        if not has_weights(mdir):
            raise RuntimeError(f"No weight files found in {mdir} after snapshot_download")

        evict_paths([mdir])
        with open(marker, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "model": model_key,
                "repo": entry["repo"],
                "completed_at": time.time(),
                "bytes": dir_bytes(mdir),
            }) + "\n")

        result = {
            "model": model_key,
            "repo": entry["repo"],
            "state": "complete",
            "started_at": started_at,
            "finished_at": time.time(),
            "elapsed_s": round(time.time() - started_at, 1),
            "dir": mdir,
            "bytes_on_disk": dir_bytes(mdir),
            "expected_gb": entry["size_gb"],
        }
        write_status(result)
        return result
    except Exception as e:
        write_status({
            "model": model_key,
            "repo": entry["repo"],
            "state": "error",
            "error": str(e),
            "started_at": started_at,
            "finished_at": time.time(),
            "dir": mdir,
            "bytes_on_disk": dir_bytes(mdir),
            "expected_gb": entry["size_gb"],
        })
        raise


def pull_model(model_key, force=False):
    """Pull a single model or all components of a co:* profile."""
    if model_key in CO_PROFILES:
        results = []
        for comp in CO_PROFILES[model_key]:
            results.append(pull_single(comp, force=force))
        return {"model": model_key, "state": "complete", "components": results}
    return pull_single(model_key, force=force)


def main():
    p = argparse.ArgumentParser(description="Pull and verify DGX Spark model weights")
    p.add_argument("--model", required=True, choices=sorted(MODELS.keys()))
    p.add_argument("--force", action="store_true", help="Re-verify/re-pull even if .complete exists")
    p.add_argument("--check-only", action="store_true", help="Only check completeness on disk")
    args = p.parse_args()

    if args.check_only:
        complete = is_model_complete(args.model)
        if args.model in CO_PROFILES:
            b = sum(dir_bytes(MODELS[c]["dir"]) for c in CO_PROFILES[args.model])
        else:
            b = dir_bytes(MODELS[args.model]["dir"])
        print(json.dumps({"model": args.model, "complete": complete, "bytes_on_disk": b}, indent=2))
        sys.exit(0 if complete else 2)

    res = pull_model(args.model, force=args.force)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
