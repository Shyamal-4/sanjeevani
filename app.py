"""Sanjeevani web application server (pure Python stdlib, zero extra dependencies)."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from conversation import HealthChatBot
from diagnosis import diagnose, get_classifier, list_diseases

PROJECT_DIR = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_DIR / "static"
MAX_BODY_BYTES = 32 * 1024  # 32 KB request cap

mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("audio/mpeg", ".mp3")
mimetypes.add_type("application/javascript", ".js")

CHAT_BOT = HealthChatBot()


def _safe_static_path(url_path: str) -> Path | None:
    rel = url_path.lstrip("/") or "index.html"
    if rel == "":
        rel = "index.html"
    candidate = (STATIC_DIR / rel).resolve()
    try:
        candidate.relative_to(STATIC_DIR.resolve())
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


class SanjeevaniHandler(BaseHTTPRequestHandler):
    server_version = "Sanjeevani/2.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress noisy per-asset request logs in production/local use.
        if os.environ.get("SANJEEVANI_VERBOSE"):
            super().log_message(fmt, *args)

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any] | None:
        length_str = self.headers.get("Content-Length")
        if not length_str:
            return {}
        try:
            length = int(length_str)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
            return None
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request body too large."})
            return None
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body must be valid JSON."})
            return None
        if not isinstance(data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON payload must be an object."})
            return None
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            clf = get_classifier()
            clf.ensure_loaded()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "chat_provider": CHAT_BOT.provider,
                    "diseases_count": len(clf.classes),
                    "metrics": clf.metrics,
                },
            )
            return

        if path == "/api/diseases":
            self._send_json(HTTPStatus.OK, {"diseases": list_diseases()})
            return

        target = _safe_static_path(path)
        if target is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return

        mime_type, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        cache_ctrl = "no-cache" if target.suffix in {".html", ".js", ".css"} else "public, max-age=86400"
        self.send_header("Cache-Control", cache_ctrl)
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        data = self._read_json()
        if data is None:
            return

        if path == "/api/chat":
            message = str(data.get("message", "")).strip()
            session_id = str(data.get("session_id", "default")).strip() or "default"
            if len(message) > 2000:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Message is too long (max 2000 characters)."})
                return
            try:
                result = CHAT_BOT.reply(message, session_id=session_id)
            except Exception:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Failed to generate a response."})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        if path == "/api/diagnose":
            symptoms = str(data.get("symptoms", "")).strip()
            if len(symptoms) > 2000:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Symptom text is too long (max 2000 characters)."})
                return
            try:
                result = diagnose(symptoms)
            except Exception:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Failed to analyze symptoms."})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        if path == "/api/reset":
            session_id = str(data.get("session_id", "default")).strip() or "default"
            CHAT_BOT.reset(session_id)
            self._send_json(HTTPStatus.OK, {"status": "reset"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API endpoint."})


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    # Warm up the compact model once before serving (~20-50 ms).
    get_classifier().ensure_loaded()
    return ThreadingHTTPServer((host, port), SanjeevaniHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Sanjeevani web app.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"Sanjeevani web app running at {url}")
    print(f"Chat mode: {CHAT_BOT.provider} | Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Sanjeevani...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
