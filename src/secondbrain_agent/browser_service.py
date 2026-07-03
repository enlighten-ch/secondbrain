"""Local HTTP action service for Secondbrain Browser."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml


@dataclass(frozen=True)
class BrowserServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8766
    config_path: Path = Path("config.yaml")
    workdir: Path = Path(".")


class BrowserActionService:
    def __init__(self, config: BrowserServiceConfig) -> None:
        self.config = config
        self._actions = load_actions(config.config_path)
        self._server: ThreadingHTTPServer | None = None
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}"

    def serve_forever(self) -> None:
        service = self

        class Handler(BaseHTTPRequestHandler):
            def do_OPTIONS(self) -> None:  # noqa: N802
                self._send_cors_headers(204, "text/plain")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path == "/health":
                    self._send_json({"ok": True, "service": "secondbrain-browser", "actions": list(service._actions)})
                    return
                if path == "/actions":
                    self._send_json({"ok": True, "actions": service.action_descriptions()})
                    return
                if path == "/processes":
                    self._send_json({"ok": True, "processes": service.process_statuses()})
                    return
                if path == "/status":
                    self._send_json({"ok": True, "status": service.status_payload()})
                    return
                if path == "/settings":
                    self._send_json({"ok": True, "settings": service.settings_payload()})
                    return
                if path == "/graph":
                    self._send_json({"ok": True, "graph": service.graph_payload()})
                    return
                self._send_json({"ok": False, "error": "not found"}, status=404)

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                try:
                    payload = self._read_json()
                    if path == "/actions":
                        action_id = str(payload.get("action") or payload.get("id") or "")
                        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
                        result = service.run_action(action_id, params=params)
                        self._send_json({"ok": True, **result})
                        return
                    if path == "/settings":
                        settings = payload.get("settings") if isinstance(payload.get("settings"), dict) else {}
                        service.update_settings(settings)
                        self._send_json({"ok": True, "settings": service.settings_payload()})
                        return
                    self._send_json({"ok": False, "error": "not found"}, status=404)
                except Exception as exc:  # noqa: BLE001 - convert service errors to JSON
                    self._send_json({"ok": False, "error": str(exc)}, status=400)

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                return json.loads(raw.decode("utf-8") or "{}")

            def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
                body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                self._send_cors_headers(status, "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_cors_headers(self, status: int, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

        self._server = ThreadingHTTPServer((self.config.host, self.config.port), Handler)
        self._server.serve_forever()

    def run_action(self, action_id: str, *, params: dict[str, Any]) -> dict[str, Any]:
        if action_id not in self._actions:
            raise ValueError(f"Unsupported browser action: {action_id}")
        existing = self._running_process_for_action(action_id)
        if existing is not None:
            process_id, process = existing
            return {
                "action": action_id,
                "process_id": process_id,
                "pid": process.pid,
                "already_running": True,
                "started_at": "",
            }
        action = self._actions[action_id]
        external_pid = self._external_running_process_for_action(action)
        if external_pid is not None:
            return {
                "action": action_id,
                "process_id": f"{action_id}-{external_pid}",
                "pid": external_pid,
                "already_running": True,
                "external": True,
                "started_at": "",
            }
        args = resolve_action_args(action, params)
        cmd = [sys.executable, "-m", "secondbrain_agent.cli", "--config", str(self.config.config_path), *args]
        process = subprocess.Popen(
            cmd,
            cwd=self.config.workdir,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        process_id = f"{action_id}-{process.pid}"
        with self._lock:
            self._processes[process_id] = process
        return {
            "action": action_id,
            "process_id": process_id,
            "pid": process.pid,
            "command": " ".join(cmd),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }

    def _running_process_for_action(self, action_id: str) -> tuple[str, subprocess.Popen[str]] | None:
        with self._lock:
            items = list(self._processes.items())
        prefix = f"{action_id}-"
        for process_id, process in items:
            if process_id.startswith(prefix) and process.poll() is None:
                return process_id, process
        return None

    def action_descriptions(self) -> list[dict[str, Any]]:
        return [
            {
                "id": action_id,
                "label": action.label,
                "command": action.command,
                "requires_zip_path": action.requires_zip_path,
            }
            for action_id, action in self._actions.items()
        ]

    def process_statuses(self) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._processes.items())
        statuses = [
            {
                "process_id": process_id,
                "action": process_id.rsplit("-", 1)[0],
                "pid": process.pid,
                "returncode": process.poll(),
                "running": process.poll() is None,
            }
            for process_id, process in items
        ]
        known_process_ids = {item["process_id"] for item in statuses}
        for action_id, action in self._actions.items():
            pid = self._external_running_process_for_action(action)
            if pid is None:
                continue
            process_id = f"{action_id}-{pid}"
            if process_id in known_process_ids:
                continue
            statuses.append(
                {
                    "process_id": process_id,
                    "action": action_id,
                    "pid": pid,
                    "returncode": None,
                    "running": True,
                    "external": True,
                }
            )
        return statuses

    def status_payload(self) -> dict[str, Any]:
        cfg = load_config(self.config.config_path)
        status_path = resolve_status_path(cfg, self.config.config_path.parent)
        if not status_path.exists():
            return {
                "status": "not_found",
                "current_cycle": "idle",
                "current_step": "",
                "notification": {
                    "severity": "warning",
                    "title": "Secondbrain status file not found",
                    "message": str(status_path),
                },
            }
        data = json.loads(status_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        raise ValueError(f"Secondbrain status file is not a JSON object: {status_path}")

    def graph_payload(self) -> dict[str, Any]:
        cfg = load_config(self.config.config_path)
        graph_path = resolve_graph_path(cfg, self.config.config_path.parent)
        if not graph_path.exists():
            raise ValueError(f"Knowledge graph file not found: {graph_path}")
        data = json.loads(graph_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        raise ValueError(f"Knowledge graph file is not a JSON object: {graph_path}")

    def settings_payload(self) -> dict[str, Any]:
        cfg = load_config(self.config.config_path)
        browser_cfg = cfg.get("secondbrain_browser", {}) or {}
        settings = browser_cfg.get("visualizer", {}) or {}
        return settings if isinstance(settings, dict) else {}

    def update_settings(self, settings: dict[str, Any]) -> None:
        cfg = load_config(self.config.config_path)
        browser_cfg = cfg.setdefault("secondbrain_browser", {})
        if not isinstance(browser_cfg, dict):
            raise ValueError("secondbrain_browser config must be a map.")
        current = browser_cfg.get("visualizer", {}) or {}
        if not isinstance(current, dict):
            current = {}
        browser_cfg["visualizer"] = _deep_merge(current, settings)
        self.config.config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def _external_running_process_for_action(self, action: "BrowserAction") -> int | None:
        try:
            output = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
        except Exception:  # noqa: BLE001 - best-effort process discovery
            return None
        config_token = str(self.config.config_path)
        own_pid = os.getpid()
        for line in output.splitlines():
            line = line.strip()
            if not line:
                continue
            pid_text, _, command = line.partition(" ")
            try:
                pid = int(pid_text)
            except ValueError:
                continue
            if pid == own_pid or not _pid_is_running(pid):
                continue
            if "browser-service" in command:
                continue
            if "secondbrain_agent.cli" not in command and "secondbrain-agent" not in command:
                continue
            if config_token and config_token not in command:
                continue
            if all(token in command for token in action.args):
                return pid
        return None


def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


@dataclass(frozen=True)
class BrowserAction:
    id: str
    label: str
    command: str
    args: list[str]
    requires_zip_path: bool = False


def load_actions(config_path: Path) -> dict[str, BrowserAction]:
    cfg = load_config(config_path)
    browser_cfg = cfg.get("secondbrain_browser", {}) or {}
    raw_actions = browser_cfg.get("actions") or default_action_config()
    actions: dict[str, BrowserAction] = {}
    for raw in raw_actions:
        if not isinstance(raw, dict):
            continue
        action = parse_action(raw)
        actions[action.id] = action
    return actions


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def resolve_status_path(cfg: dict[str, Any], base_dir: Path) -> Path:
    browser_cfg = cfg.get("secondbrain_browser", {}) or {}
    status_value = str(browser_cfg.get("status_path") or "_Agent/Secondbrain/status.json")
    return _resolve_browser_vault_path(cfg, base_dir, status_value)


def resolve_graph_path(cfg: dict[str, Any], base_dir: Path) -> Path:
    browser_cfg = cfg.get("secondbrain_browser", {}) or {}
    graph_value = str(browser_cfg.get("graph_path") or "_Agent/Graph/knowledge_graph.json")
    return _resolve_browser_vault_path(cfg, base_dir, graph_value)


def _resolve_browser_vault_path(cfg: dict[str, Any], base_dir: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    vault_value = ((cfg.get("obsidian") or {}).get("vault_path") or "").strip()
    if vault_value:
        return Path(vault_value).expanduser() / path
    return base_dir / path


def default_action_config() -> list[dict[str, Any]]:
    return [
        {"id": "check_gmail_export", "label": "Check Gmail export", "command": "fetch-chatgpt-export"},
        {"id": "open_chatgpt_export", "label": "Open export link", "command": "fetch-chatgpt-export --open-link"},
        {
            "id": "register_chatgpt_export",
            "label": "Register downloaded zip",
            "command": "fetch-chatgpt-export --register-zip {zip_path}",
            "requires_zip_path": True,
        },
        {"id": "secondbrain_once", "label": "Run one cycle", "command": "secondbrain --once"},
        {"id": "run_import", "label": "Run import", "command": "import"},
        {"id": "run_summarize", "label": "Run summarize", "command": "process --limit 20"},
        {"id": "run_classify", "label": "Run classify", "command": "classify-notes --limit 50"},
        {"id": "run_link", "label": "Run link", "command": "link-notes --limit 50"},
        {"id": "refresh_knowledge_graph", "label": "Refresh KG", "command": "refresh-knowledge-graph"},
        {"id": "evaluate_links", "label": "Evaluate links", "command": "evaluate-links"},
    ]


def parse_action(raw: dict[str, Any]) -> BrowserAction:
    action_id = str(raw.get("id") or "").strip()
    command = str(raw.get("command") or "").strip()
    if not action_id:
        raise ValueError("secondbrain_browser.actions item is missing id")
    if not command:
        raise ValueError(f"secondbrain_browser.actions.{action_id} is missing command")
    args = shlex.split(command)
    if not args:
        raise ValueError(f"secondbrain_browser.actions.{action_id} has empty command")
    if args[0] == "secondbrain-agent":
        args = args[1:]
    if any(token in {";", "&&", "||", "|", ">", "<", "$(", "`"} for token in args):
        raise ValueError(f"secondbrain_browser.actions.{action_id} contains unsupported shell syntax")
    return BrowserAction(
        id=action_id,
        label=str(raw.get("label") or action_id.replace("_", " ")),
        command=command,
        args=args,
        requires_zip_path=bool(raw.get("requires_zip_path", "{zip_path}" in command)),
    )


def resolve_action_args(action: BrowserAction, params: dict[str, Any]) -> list[str]:
    args = list(action.args)
    if action.requires_zip_path:
        zip_path = str(params.get("zip_path") or "").strip()
        if not zip_path:
            raise ValueError(f"{action.id} requires params.zip_path")
        args = [zip_path if item == "{zip_path}" else item.replace("{zip_path}", zip_path) for item in args]
    return args
