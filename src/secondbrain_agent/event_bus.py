"""Small HTTP/SSE event bus for live graph visualizer updates."""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse


@dataclass(frozen=True)
class EventBusConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8765
    topic_path: str = "/events"
    state_path: str = "/state"
    health_path: str = "/health"


class EvaluationEventBus:
    """In-process SSE topic and HTTP service endpoint."""

    def __init__(self, config: EventBusConfig) -> None:
        self.config = config
        self._clients: set[queue.Queue[dict[str, Any]]] = set()
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._last_event: dict[str, Any] | None = None

    @property
    def url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}{self.config.topic_path}"

    def start(self) -> None:
        if self._server is not None:
            return
        bus = self

        class Handler(BaseHTTPRequestHandler):
            def do_OPTIONS(self) -> None:  # noqa: N802
                self._send_cors_headers(204, "text/plain")

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path == bus.config.topic_path:
                    self._handle_events()
                    return
                if path == bus.config.state_path:
                    self._send_json(
                        {
                            "ok": True,
                            "topic": bus.config.topic_path,
                            "last_event": bus.last_event,
                        }
                    )
                    return
                if path == bus.config.health_path:
                    self._send_json({"ok": True, "topic_url": bus.url})
                    return
                self._send_json({"ok": False, "error": "not found"}, status=404)

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def _handle_events(self) -> None:
                client_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
                bus.add_client(client_queue)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    last = bus.last_event
                    if last:
                        self._write_sse(last)
                    while True:
                        try:
                            event = client_queue.get(timeout=15)
                            self._write_sse(event)
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionError, OSError):
                    return
                finally:
                    bus.remove_client(client_queue)

            def _write_sse(self, event: dict[str, Any]) -> None:
                payload = json.dumps(event, ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()

            def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_cors_headers(status, "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_cors_headers(self, status: int, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

        self._server = ThreadingHTTPServer((self.config.host, self.config.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        self._server = None
        self._thread = None

    @property
    def last_event(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._last_event) if self._last_event else None

    def publish(self, event: dict[str, Any]) -> None:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **event,
        }
        with self._lock:
            self._last_event = payload
            clients = list(self._clients)
        for client in clients:
            try:
                client.put_nowait(payload)
            except queue.Full:
                continue

    def add_client(self, client: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._clients.add(client)

    def remove_client(self, client: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._clients.discard(client)
