"""Lightweight multi-model router proxy on 127.0.0.1:18000 for co-residency."""
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE_DIR = os.environ.get("SPARK_STATE_DIR", "/workspace/.spark-router-serving")
KEY_FILE = os.environ.get("SPARK_KEY_FILE", "/workspace/.vllm_api_key")
KEY = open(KEY_FILE, "r", encoding="utf-8").read().strip() if os.path.exists(KEY_FILE) else os.environ.get("SPARK_API_KEY", "").strip()
BACKENDS = [
    b.strip()
    for b in os.environ.get("SPARK_BACKENDS", "http://127.0.0.1:18001,http://127.0.0.1:18002").split(",")
    if b.strip()
]
PORT = int(os.environ.get("SPARK_PROXY_PORT", "18000"))
LAST_ACTIVITY_FILE = os.path.join(STATE_DIR, "last_activity")

_ROUTE_LOCK = threading.Lock()
_MODEL_MAP = {}


def touch_activity():
    try:
        os.makedirs(STATE_DIR, exist_ok=True)
        tmp = LAST_ACTIVITY_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(str(time.time()))
        os.replace(tmp, LAST_ACTIVITY_FILE)
    except OSError:
        pass


def refresh_routes():
    new_map = {}
    all_models = []
    for base in BACKENDS:
        try:
            req = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": f"Bearer {KEY}"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode())
            for item in data.get("data", []):
                mid = item.get("id")
                if mid:
                    new_map[mid] = base
                    all_models.append(item)
        except Exception:
            pass
    with _ROUTE_LOCK:
        _MODEL_MAP.clear()
        _MODEL_MAP.update(new_map)
    return all_models


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _authed(self):
        return bool(KEY) and self.headers.get("Authorization") == f"Bearer {KEY}"

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def do_GET(self):
        if self.path == "/health":
            return self._send_json(200, {"status": "ok"})
        if not self._authed():
            return self._send_json(401, {"error": "unauthorized"})
        if self.path.rstrip("/") == "/v1/models":
            models = refresh_routes()
            return self._send_json(200, {"object": "list", "data": models})
        self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if not self._authed():
            return self._send_json(401, {"error": "unauthorized"})
        touch_activity()
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode())
        except Exception:
            payload = {}
        model_id = payload.get("model")
        with _ROUTE_LOCK:
            target = _MODEL_MAP.get(model_id)
        if not target:
            refresh_routes()
            with _ROUTE_LOCK:
                target = _MODEL_MAP.get(model_id)
        if not target and BACKENDS:
            with _ROUTE_LOCK:
                avail = list(_MODEL_MAP.keys())
            return self._send_json(404, {"error": f"model '{model_id}' not loaded", "available": avail})

        url = f"{target}{self.path}"
        headers = {
            "Content-Type": self.headers.get("Content-Type", "application/json"),
            "Authorization": f"Bearer {KEY}",
        }
        req = urllib.request.Request(url, data=raw, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                self.send_response(resp.status)
                ctype = resp.headers.get("Content-Type", "application/json")
                self.send_header("Content-Type", ctype)
                is_stream = "text/event-stream" in ctype or payload.get("stream") is True
                if is_stream:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    body = resp.read()
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
        except urllib.error.HTTPError as e:
            err_body = e.read()
            try:
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(err_body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err_body)
            except BrokenPipeError:
                pass
        except BrokenPipeError:
            pass
        except Exception as e:
            self._send_json(502, {"error": "backend_error", "detail": str(e)})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), ProxyHandler).serve_forever()
