"""Remote browser backend: run Chromium in its own process/container and render over HTTP.

Use it when the training image cannot run Chrome (no root / no system libraries), or to take browser
work off the GPU workers. Same interface as render.Renderer, so Workspace and grading don't change.

Server (anywhere Playwright runs: a sidecar container on the training VM, or any CPU box):
    python -m pixelfix.render_server --host 0.0.0.0 --port 8790 --workers 8
    docker build -f docker/render.Dockerfile -t pixelfix-render . && docker run --rm -p 8790:8790 pixelfix-render
Client (training / eval side):
    export PIXELFIX_RENDER_URL=http://127.0.0.1:8790   [PIXELFIX_RENDER_TOKEN=...]
make_renderer() then returns a RemoteRenderer.

Protocol: POST /snapshot or /screenshot with JSON {files, condition, long_text, toggles}.
/snapshot returns the snapshot JSON; /screenshot returns {"png_b64": ...}. GET /health -> {"ok": true}.
Pages are rendered with network blocked (as locally); the server never fetches anything.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .conditions import Condition

MAX_BODY = 4 * 1024 * 1024  # a task's files are a few KB; refuse anything absurd


# ---- client ----------------------------------------------------------------------------------------
class RemoteRenderer:
    """Drop-in for render.Renderer that calls a render server. Thread-safe (stateless HTTP)."""

    def __init__(self, url: str, token: str | None = None, timeout: float = 30.0, retries: int = 3):
        self.url, self.token, self.timeout, self.retries = url.rstrip("/"), token, timeout, retries

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        pass

    def _post(self, path: str, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url + path, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
                if isinstance(e, urllib.error.HTTPError):
                    e.close()
                    if e.code < 500:
                        break
                time.sleep(0.5 * 2 ** attempt)
        raise RuntimeError(f"render server {self.url}{path} failed: {last}")

    @staticmethod
    def _payload(files, cond: Condition, long_text, toggles) -> dict:
        return {"files": files, "condition": cond.key, "long_text": long_text or {}, "toggles": list(toggles or ())}

    def snapshot(self, files, cond: Condition, long_text=None, toggles=()) -> dict:
        return self._post("/snapshot", self._payload(files, cond, long_text, toggles))

    def screenshot(self, files, cond: Condition, long_text=None, toggles=()) -> bytes:
        return base64.b64decode(self._post("/screenshot", self._payload(files, cond, long_text, toggles))["png_b64"])


def make_renderer():
    """Remote backend if PIXELFIX_RENDER_URL is set, else a local Playwright browser."""
    url = os.environ.get("PIXELFIX_RENDER_URL")
    if url:
        return RemoteRenderer(url, os.environ.get("PIXELFIX_RENDER_TOKEN"))
    from .render import Renderer
    return Renderer()


# ---- server ----------------------------------------------------------------------------------------
class _Pool:
    """N local Renderers (one browser each); a request borrows one."""

    def __init__(self, n: int):
        from .render import Renderer
        self._q: queue.Queue = queue.Queue()
        self._all = [Renderer() for _ in range(n)]
        for r in self._all:
            self._q.put(r)

    def run(self, method: str, *args):
        r = self._q.get()
        try:
            return getattr(r, method)(*args)
        finally:
            self._q.put(r)

    def close(self):
        for r in self._all:
            r.close()


def make_handler(pool: _Pool, token: str | None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet; one line per error only
            pass

        def _send(self, code: int, obj: dict):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if token and self.headers.get("Authorization") != f"Bearer {token}":
                return self._send(401, {"error": "unauthorized"})
            if self.path not in ("/snapshot", "/screenshot"):
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": "bad body size"})
            try:
                req = json.loads(self.rfile.read(n))
                files = {k: str(v) for k, v in dict(req["files"]).items()}
                cond = Condition.from_key(str(req["condition"]))
                args = (files, cond, dict(req.get("long_text") or {}), list(req.get("toggles") or []))
            except Exception as e:
                return self._send(400, {"error": f"bad request: {type(e).__name__}"})
            try:
                if self.path == "/snapshot":
                    return self._send(200, pool.run("snapshot", *args))
                png = pool.run("screenshot", *args)
                return self._send(200, {"png_b64": base64.b64encode(png).decode()})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"[:300]})

    return Handler


def serve(host: str, port: int, workers: int, token: str | None):
    pool = _Pool(workers)
    srv = ThreadingHTTPServer((host, port), make_handler(pool, token))
    srv.daemon_threads = True
    return srv, pool


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--workers", type=int, default=4, help="browsers (parallel renders)")
    a = ap.parse_args()
    token = os.environ.get("PIXELFIX_RENDER_TOKEN")
    if a.host not in ("127.0.0.1", "localhost") and not token:
        print("warning: listening on a public interface without PIXELFIX_RENDER_TOKEN", flush=True)
    srv, pool = serve(a.host, a.port, a.workers, token)
    print(f"pixelfix render server on http://{a.host}:{a.port} ({a.workers} browsers)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        pool.close()


if __name__ == "__main__":
    main()
