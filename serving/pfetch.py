"""Pure-stdlib parallel ranged HuggingFace model fetcher."""
import argparse
import concurrent.futures
import fnmatch
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HF_AUTH_HOSTS = ("huggingface.co", "hf.co")
MIN_TMPFS_MEM_AVAIL_KB = 4096 * 1024
READ_BLOCK_BYTES = 1024 * 1024
USER_AGENT = "spark-pfetch/1.0"


class PreloadCancelled(Exception):
    """Raised when a background preload is cancelled in favor of /swap or stop."""
    pass


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization headers when redirecting off HuggingFace primary hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            host = (urllib.parse.urlparse(new_req.full_url).hostname or "").lower()
            if host not in HF_AUTH_HOSTS:
                for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                    for k in list(hdr_map.keys()):
                        if k.lower() == "authorization":
                            del hdr_map[k]
        return new_req


_THREAD_LOCAL = threading.local()


def _get_opener():
    opener = getattr(_THREAD_LOCAL, "opener", None)
    if opener is None:
        opener = urllib.request.build_opener(_SafeRedirectHandler())
        _THREAD_LOCAL.opener = opener
    return opener


def _make_request(url, token=None, headers=None):
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if token and host in HF_AUTH_HOSTS:
        req_headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=req_headers, method="GET")


def _mem_available_kb():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1])
    except OSError:
        pass
    return None


def _is_tmpfs_path(path):
    abs_path = os.path.abspath(path)
    real_path = os.path.realpath(path)
    for cand in (abs_path, real_path):
        for prefix in ("/mnt/ram", "/dev/shm"):
            if cand == prefix or cand.startswith(prefix + "/"):
                return True
    try:
        best_mp = ""
        best_fs = ""
        with open("/proc/mounts", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1].replace("\\040", " ")
                fs = parts[2]
                if real_path == mp or real_path.startswith(mp.rstrip("/") + "/") or mp == "/":
                    if len(mp) > len(best_mp):
                        best_mp = mp
                        best_fs = fs
        return best_fs == "tmpfs"
    except OSError:
        return False


def _check_tmpfs_guard(local_dir):
    avail_kb = _mem_available_kb()
    if avail_kb is not None and avail_kb < MIN_TMPFS_MEM_AVAIL_KB:
        raise MemoryError(
            f"Low MemAvailable for tmpfs destination {local_dir}: "
            f"{avail_kb // 1024} MiB < {MIN_TMPFS_MEM_AVAIL_KB // 1024} MiB"
        )


def verify_file(path, expected_size, rfilename=None):
    """Verify exact byte size and magic header / non-null bytes for a downloaded file."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) != expected_size:
            return False
        if expected_size <= 0:
            return False
        with open(path, "rb") as f:
            head = f.read(min(expected_size, 4096))
    except OSError:
        return False

    if not head:
        return False

    ext = os.path.splitext(rfilename or path)[1].lower()
    if ext == ".gguf":
        return len(head) >= 4 and head[:4] == b"GGUF"
    if ext == ".safetensors":
        if expected_size < 10 or len(head) < 10:
            return False
        hdr_len = struct.unpack("<Q", head[:8])[0]
        if not (0 < hdr_len < expected_size):
            return False
        return head[8:].lstrip(b" \t\r\n").startswith(b"{")
    if ext in (".json", ".jinja", ".txt", ".md"):
        return any(b != 0 for b in head)
    return any(b != 0 for b in head)


def _fetch_repo_files(repo_id, token=None, allow_patterns=None):
    if isinstance(allow_patterns, str):
        patterns = [allow_patterns]
    elif allow_patterns:
        patterns = list(allow_patterns)
    else:
        patterns = None

    api_url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    req = _make_request(api_url, token=token)
    try:
        with _get_opener().open(req, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise PermissionError(
                f"HF repo {repo_id} returned HTTP {e.code} (gated or invalid HF_TOKEN)"
            ) from e
        raise

    files = []
    for entry in meta.get("siblings") or []:
        rfilename = entry.get("rfilename") or ""
        if not rfilename or rfilename == ".gitattributes" or rfilename.endswith("/.gitattributes"):
            continue
        if os.path.isabs(rfilename) or ".." in rfilename.replace("\\", "/").split("/"):
            continue
        size = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
        if size <= 0:
            continue
        if patterns and not any(fnmatch.fnmatch(rfilename, pat) for pat in patterns):
            continue
        files.append((rfilename, size))
    return files


def _resolve_cdn_url(repo_id, rfilename, token=None):
    quoted = urllib.parse.quote(rfilename, safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{quoted}"
    req = _make_request(url, token=token, headers={"Range": "bytes=0-0"})
    try:
        with _get_opener().open(req, timeout=30) as resp:
            final_url = resp.geturl()
            resp.read(1)
            return final_url
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise PermissionError(
                f"HF repo {repo_id} returned HTTP {e.code} (gated or invalid HF_TOKEN)"
            ) from e
        raise


class _FileState:
    def __init__(self, rfilename, size, dest, part_path, total_chunks):
        self.rfilename = rfilename
        self.size = size
        self.dest = dest
        self.part_path = part_path
        self.total_chunks = total_chunks
        self.completed_chunks = 0
        self.cdn_url = None
        self.fd = None
        self.lock = threading.Lock()
        self.done = False


def fetch_repo(
    repo_id,
    local_dir,
    allow_patterns=None,
    token=None,
    workers=None,
    chunk_mb=None,
    status_cb=None,
    check_tmpfs_ram=True,
    cancel_event=None,
):
    """Download matching files from a HuggingFace repo using parallel HTTP Range requests."""
    workers = int(workers if workers is not None else os.environ.get("PFETCH_WORKERS", "48"))
    chunk_mb = int(chunk_mb if chunk_mb is not None else os.environ.get("PFETCH_CHUNK_MB", "32"))
    workers = max(1, workers)
    chunk_bytes = max(1, chunk_mb) * 1024 * 1024

    os.makedirs(local_dir, exist_ok=True)
    real_root = os.path.realpath(local_dir)
    is_tmpfs = bool(check_tmpfs_ram and _is_tmpfs_path(local_dir))
    if is_tmpfs:
        _check_tmpfs_guard(local_dir)

    repo_files = _fetch_repo_files(repo_id, token=token, allow_patterns=allow_patterns)
    if not repo_files:
        raise RuntimeError(
            f"No matching files found in HF repo {repo_id} (allow_patterns={allow_patterns})"
        )

    files_total = len(repo_files)
    total_bytes = sum(sz for _, sz in repo_files)
    pre_existing_bytes = 0
    files_done = 0
    files_skipped = 0
    file_states = []

    for rfilename, size in repo_files:
        dest = os.path.join(local_dir, rfilename)
        real_dest = os.path.realpath(dest)
        if real_dest != real_root and not real_dest.startswith(real_root + os.sep):
            continue
        part_path = dest + ".part"
        if verify_file(dest, size, rfilename=rfilename):
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass
            pre_existing_bytes += size
            files_done += 1
            files_skipped += 1
            continue
        total_chunks = (size + chunk_bytes - 1) // chunk_bytes
        file_states.append(_FileState(rfilename, size, dest, part_path, total_chunks))

    t0 = time.time()
    progress_lock = threading.Lock()
    cb_lock = threading.Lock()
    session_bytes = 0
    current_file = file_states[0].rfilename if file_states else repo_files[-1][0]
    tmpfs_lock = threading.Lock()
    last_tmpfs_check = [0.0]

    def _emit_status():
        if not status_cb:
            return
        with progress_lock:
            done_bytes = min(total_bytes, pre_existing_bytes + session_bytes)
            sb = session_bytes
            cur_f = current_file
            fdone = files_done
        elapsed = max(time.time() - t0, 1e-6)
        mb_per_s = round((sb / (1024 * 1024)) / elapsed, 2)
        rate_bps = sb / elapsed
        rem_bytes = max(0, total_bytes - done_bytes)
        eta_s = round(rem_bytes / rate_bps, 1) if rate_bps > 1.0 else (0.0 if rem_bytes == 0 else None)
        pct = round(100.0 * done_bytes / total_bytes, 2) if total_bytes > 0 else 100.0
        with cb_lock:
            status_cb({
                "bytes_downloaded": done_bytes,
                "total_bytes": total_bytes,
                "pct": pct,
                "mb_per_s": mb_per_s,
                "eta_s": eta_s,
                "current_file": cur_f,
                "files_done": fdone,
                "files_total": files_total,
            })

    if not file_states:
        _emit_status()
        return {
            "repo_id": repo_id,
            "local_dir": local_dir,
            "files_total": files_total,
            "files_downloaded": 0,
            "files_skipped": files_skipped,
            "total_bytes": total_bytes,
            "bytes_downloaded": 0,
            "elapsed_s": round(time.time() - t0, 2),
            "mb_per_s": 0.0,
        }

    def _task_iter():
        for fs in file_states:
            for idx in range(fs.total_chunks):
                start = idx * chunk_bytes
                end = min(fs.size - 1, start + chunk_bytes - 1)
                yield (fs, start, end)

    tasks = _task_iter()
    task_lock = threading.Lock()
    stop_event = threading.Event()
    done_event = threading.Event()
    err_lock = threading.Lock()
    first_err = [None]

    def _record_error(exc):
        with err_lock:
            if first_err[0] is None:
                first_err[0] = exc
        stop_event.set()

    def _ensure_file_ready(fs, force_re_resolve=False):
        with fs.lock:
            if fs.fd is None:
                os.makedirs(os.path.dirname(fs.part_path), exist_ok=True)
                fd = os.open(fs.part_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
                try:
                    os.ftruncate(fd, fs.size)
                except Exception:
                    os.close(fd)
                    raise
                fs.fd = fd
            if force_re_resolve or fs.cdn_url is None:
                fs.cdn_url = _resolve_cdn_url(repo_id, fs.rfilename, token=token)
            return fs.fd, fs.cdn_url

    def _download_chunk(fs, start, end):
        nonlocal session_bytes, files_done, current_file
        expected_len = end - start + 1
        max_retries = 4
        force_re_resolve = False

        for attempt in range(max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise PreloadCancelled("Preload cancelled")
            if stop_event.is_set():
                return
            if is_tmpfs:
                now = time.time()
                if now - last_tmpfs_check[0] >= 1.0:
                    with tmpfs_lock:
                        if time.time() - last_tmpfs_check[0] >= 1.0:
                            last_tmpfs_check[0] = time.time()
                            _check_tmpfs_guard(local_dir)

            fd, cdn_url = _ensure_file_ready(fs, force_re_resolve=force_re_resolve)
            force_re_resolve = False

            with progress_lock:
                current_file = fs.rfilename

            attempt_bytes = 0
            try:
                req = _make_request(
                    cdn_url,
                    token=token,
                    headers={"Range": f"bytes={start}-{end}"},
                )
                with _get_opener().open(req, timeout=60) as resp:
                    status = getattr(resp, "status", resp.getcode())
                    if status == 200 and not (start == 0 and end == fs.size - 1):
                        raise RuntimeError(
                            f"Server ignored Range header for {fs.rfilename} bytes={start}-{end}"
                        )
                    if status not in (200, 206):
                        raise RuntimeError(f"Unexpected HTTP status {status} for {fs.rfilename}")

                    offset = start
                    while attempt_bytes < expected_len:
                        if cancel_event is not None and cancel_event.is_set():
                            raise PreloadCancelled("Preload cancelled")
                        if stop_event.is_set():
                            return
                        to_read = min(READ_BLOCK_BYTES, expected_len - attempt_bytes)
                        piece = resp.read(to_read)
                        if not piece:
                            raise EOFError(
                                f"Truncated chunk {start}-{end} for {fs.rfilename} "
                                f"({attempt_bytes}/{expected_len} bytes)"
                            )
                        os.pwrite(fd, piece, offset)
                        n = len(piece)
                        offset += n
                        attempt_bytes += n
                        with progress_lock:
                            session_bytes += n

                if attempt_bytes != expected_len:
                    raise EOFError(
                        f"Incomplete chunk {start}-{end} for {fs.rfilename}: {attempt_bytes}/{expected_len}"
                    )

                with fs.lock:
                    fs.completed_chunks += 1
                    if fs.completed_chunks == fs.total_chunks and not fs.done:
                        if fs.fd is not None:
                            os.close(fs.fd)
                            fs.fd = None
                        if not verify_file(fs.part_path, fs.size, rfilename=fs.rfilename):
                            raise RuntimeError(
                                f"Downloaded file {fs.part_path} failed size/magic header check"
                            )
                        os.replace(fs.part_path, fs.dest)
                        fs.done = True
                        with progress_lock:
                            files_done += 1
                return
            except (PermissionError, PreloadCancelled):
                raise
            except urllib.error.HTTPError as e:
                if attempt_bytes:
                    with progress_lock:
                        session_bytes = max(0, session_bytes - attempt_bytes)
                if e.code in (401, 403, 404, 410):
                    force_re_resolve = True
                if attempt >= max_retries:
                    raise
                time.sleep(min(16.0, 0.5 * (2 ** attempt)))
            except Exception:
                if attempt_bytes:
                    with progress_lock:
                        session_bytes = max(0, session_bytes - attempt_bytes)
                if attempt >= max_retries:
                    raise
                time.sleep(min(16.0, 0.5 * (2 ** attempt)))

    def _worker_loop():
        try:
            while not stop_event.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    raise PreloadCancelled("Preload cancelled")
                with task_lock:
                    try:
                        fs, start, end = next(tasks)
                    except StopIteration:
                        return
                _download_chunk(fs, start, end)
        except Exception as exc:
            _record_error(exc)

    def _monitor_loop():
        while not done_event.wait(timeout=2.5):
            if cancel_event is not None and cancel_event.is_set():
                _record_error(PreloadCancelled("Preload cancelled"))
                return
            if stop_event.is_set():
                return
            if is_tmpfs:
                try:
                    _check_tmpfs_guard(local_dir)
                except Exception as exc:
                    _record_error(exc)
                    return
            _emit_status()

    mon_thread = threading.Thread(target=_monitor_loop, daemon=True)
    mon_thread.start()
    try:
        pool_size = min(workers, sum(fs.total_chunks for fs in file_states))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, pool_size)) as ex:
            futures = [ex.submit(_worker_loop) for _ in range(max(1, pool_size))]
            for fut in futures:
                fut.result()
    finally:
        done_event.set()
        mon_thread.join(timeout=2.0)
        for fs in file_states:
            with fs.lock:
                if fs.fd is not None:
                    try:
                        os.close(fs.fd)
                    except OSError:
                        pass
                    fs.fd = None
                if (cancel_event is not None and cancel_event.is_set()) or isinstance(first_err[0], PreloadCancelled):
                    if not fs.done and os.path.exists(fs.part_path):
                        try:
                            os.remove(fs.part_path)
                        except OSError:
                            pass

    if first_err[0] is not None:
        raise first_err[0]

    _emit_status()
    elapsed = max(time.time() - t0, 1e-6)
    return {
        "repo_id": repo_id,
        "local_dir": local_dir,
        "files_total": files_total,
        "files_downloaded": len(file_states),
        "files_skipped": files_skipped,
        "total_bytes": total_bytes,
        "bytes_downloaded": session_bytes,
        "elapsed_s": round(elapsed, 2),
        "mb_per_s": round((session_bytes / (1024 * 1024)) / elapsed, 2),
    }


def main():
    p = argparse.ArgumentParser(description="Fast pure-stdlib parallel ranged HuggingFace fetcher")
    p.add_argument("--repo", required=True, help="HuggingFace model repo_id (org/name)")
    p.add_argument("--dir", required=True, help="Destination local directory")
    p.add_argument("--patterns", nargs="*", default=None, help="Optional fnmatch allow_patterns")
    p.add_argument("--token", default=None, help="HF token (defaults to HF_TOKEN env var)")
    p.add_argument("--workers", type=int, default=None, help="Parallel range workers")
    p.add_argument("--chunk-mb", type=int, default=None, help="Chunk size in MiB")
    p.add_argument("--no-tmpfs-check", action="store_true", help="Disable tmpfs MemAvailable guard")
    args = p.parse_args()

    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    def _cli_cb(st):
        sys.stderr.write(
            f"\r[{st['pct']:5.1f}%] {st['files_done']}/{st['files_total']} files | "
            f"{st['mb_per_s']:.1f} MB/s | eta={st['eta_s']}s | {st['current_file']}"
        )
        sys.stderr.flush()

    res = fetch_repo(
        repo_id=args.repo,
        local_dir=args.dir,
        allow_patterns=args.patterns,
        token=token,
        workers=args.workers,
        chunk_mb=args.chunk_mb,
        status_cb=_cli_cb,
        check_tmpfs_ram=not args.no_tmpfs_check,
    )
    sys.stderr.write("\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
