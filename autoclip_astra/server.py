"""Tiny local web UI server (standard library only). Binds to 127.0.0.1 by default."""

from __future__ import annotations

import json
import mimetypes
import os
import re
import threading
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import __version__, config
from .media import encoder_name, probe
from .pipeline import NeedsConfirmation, Options, jsonable, parse_length, run
from .transcribe import whisper_available

WEB = Path(__file__).parent / "web"
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("text/plain; charset=utf-8", ".md")


class Job:
    def __init__(self, path: Path, opts: Options):
        self.id = uuid.uuid4().hex[:10]
        self.path = path
        self.opts = opts
        self.state = "queued"        # queued | running | confirm | done | error
        self.message = "Queued"
        self.progress = 0.0
        self.report: dict | None = None
        self.estimate: dict | None = None
        self.error: str | None = None

    def to_dict(self) -> dict:
        return {"id": self.id, "state": self.state, "message": self.message, "progress": round(self.progress, 3),
                "report": self.report, "estimate": self.estimate, "error": self.error, "input": self.path.name}

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        self.state = "running"

        def prog(msg: str, frac: float) -> None:
            self.message, self.progress = msg, frac

        try:
            self.report = run(self.path, self.opts, progress=prog)
            self.state = "done"
        except NeedsConfirmation as nc:
            self.estimate = nc.estimate.to_dict()
            self.estimate["summary"] = nc.estimate.summary()
            self.state, self.message = "confirm", nc.estimate.summary()
        except Exception as exc:  # surface any failure to the UI
            self.state, self.error, self.message = "error", str(exc), "Failed"


class App:
    def __init__(self, out_root: Path):
        self.out_root = out_root.resolve()
        self.uploads = self.out_root / "_uploads"
        self.jobs: dict[str, Job] = {}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"AutoClipAstra/{__version__}"

        def log_message(self, fmt, *args):  # quiet
            pass

        # ---------- helpers
        def _json(self, data, status=HTTPStatus.OK):
            body = json.dumps(data, default=jsonable).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            return json.loads(self.rfile.read(n) or b"{}")

        def _file(self, path: Path):
            if not path.is_file():
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            start, end = 0, size - 1
            status = HTTPStatus.OK
            m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
            if m and size:
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2) or 0))
                end = min(end, size - 1)
                status = HTTPStatus.PARTIAL_CONTENT
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(path, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        chunk = fh.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                    pass

        def _safe(self, root: Path, rel: str) -> Path | None:
            p = (root / unquote(rel)).resolve()
            return p if str(p).startswith(str(root)) else None

        # ---------- routes
        def do_GET(self):
            url = urlparse(self.path)
            p = url.path
            if p in ("/", "/index.html"):
                return self._file(WEB / "index.html")
            if p.startswith("/static/"):
                f = self._safe(WEB.resolve(), p[len("/static/"):])
                return self._file(f) if f else self._json({"error": "bad path"}, HTTPStatus.BAD_REQUEST)
            if p.startswith("/out/"):
                f = self._safe(app.out_root, p[len("/out/"):])
                return self._file(f) if f else self._json({"error": "bad path"}, HTTPStatus.BAD_REQUEST)
            if p == "/api/status":
                key = config.api_key()
                return self._json({
                    "version": __version__, "key_source": config.key_source(), "key_masked": config.masked(key),
                    "whisper": whisper_available(), "encoder": encoder_name("auto"), "out_root": str(app.out_root),
                })
            m = re.fullmatch(r"/api/jobs/([a-f0-9]+)", p)
            if m:
                job = app.jobs.get(m.group(1))
                return self._json(job.to_dict()) if job else self._json({"error": "no job"}, HTTPStatus.NOT_FOUND)
            if p == "/api/recent":
                items = []
                for rep in sorted(app.out_root.glob("*/report.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:12]:
                    try:
                        d = json.loads(rep.read_text(encoding="utf-8"))
                        d["out_rel"] = rep.parent.name
                        items.append(d)
                    except ValueError:
                        continue
                return self._json(items)
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            p = urlparse(self.path).path
            if p == "/api/settings":
                data = self._body()
                if "openai_api_key" in data:
                    k = str(data["openai_api_key"] or "").strip()
                    cur = config.load()
                    if k:
                        cur["openai_api_key"] = k
                    else:
                        cur.pop("openai_api_key", None)
                    config.HOME.mkdir(parents=True, exist_ok=True)
                    config.SETTINGS.write_text(json.dumps(cur, indent=2), encoding="utf-8")
                return self._json({"ok": True, "key_source": config.key_source(),
                                   "key_masked": config.masked(config.api_key())})
            if p == "/api/upload":
                name = Path(unquote(self.headers.get("X-Filename") or "video.mp4")).name
                name = re.sub(r"[^\w.\- ()]+", "_", name)[:120] or "video.mp4"
                n = int(self.headers.get("Content-Length") or 0)
                app.uploads.mkdir(parents=True, exist_ok=True)
                dest = app.uploads / name
                with open(dest, "wb") as fh:
                    left = n
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        fh.write(chunk)
                        left -= len(chunk)
                try:
                    info = probe(dest).to_dict()
                except Exception as exc:
                    return self._json({"error": f"not a playable video: {exc}"}, HTTPStatus.BAD_REQUEST)
                return self._json({"path": str(dest), "video": info})
            if p == "/api/probe":
                data = self._body()
                try:
                    return self._json({"path": data["path"], "video": probe(data["path"]).to_dict()})
                except Exception as exc:
                    return self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            if p == "/api/jobs":
                data = self._body()
                try:
                    lo, hi = parse_length(str(data.get("length", "30-60")))
                    opts = Options(
                        clips=max(1, min(20, int(data.get("clips", 5)))), min_len=lo, max_len=hi,
                        style=data.get("style", "gaming"), mode=data.get("mode", "auto"), out_dir=app.out_root,
                        captions=bool(data.get("captions", True)), hook_overlay=bool(data.get("hook_overlay", False)),
                        zoom=max(1.0, float(data.get("zoom", 1.0))), strategy=data.get("strategy", "auto"),
                        effort=data.get("effort", "medium"),
                    )
                    job = Job(Path(data["path"]), opts)
                except (KeyError, ValueError) as exc:
                    return self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                app.jobs[job.id] = job
                job.start()
                return self._json(job.to_dict())
            m = re.fullmatch(r"/api/jobs/([a-f0-9]+)/confirm", p)
            if m and m.group(1) in app.jobs:
                job = app.jobs[m.group(1)]
                if job.state != "confirm":
                    return self._json({"error": "job is not waiting for confirmation"}, HTTPStatus.CONFLICT)
                job.opts.yes = True
                job.start()
                return self._json(job.to_dict())
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets two servers share a port silently; refuse instead.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def serve(host: str, port: int, out_root: Path, open_browser: bool = True) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    app = App(out_root)
    try:
        httpd = Server((host, port), make_handler(app))
    except OSError as exc:
        raise SystemExit(f"Port {port} is busy ({exc}). Try: autoclip ui --port {port + 1}")
    url = f"http://{host}:{port}/"
    print(f"AutoClip Astra UI on {url}  (Ctrl+C to stop). Output: {app.out_root}")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
