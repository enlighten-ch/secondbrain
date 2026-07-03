"""Secondbrain operational state and scheduling helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SecondbrainConfig:
    enabled: bool
    scheduler_enabled: bool
    tick_seconds: int
    state_path: Path
    fetch_enabled: bool
    fetch_interval_minutes: int
    fetch_newer_than_days: int
    run_on_start_if_never_run: bool
    skip_if_previous_download_unprocessed: bool
    run_import: bool
    run_process: bool
    run_classify: bool
    run_link: bool
    run_refresh_graph: bool
    run_evaluate: bool
    process_limit: int | None
    classify_limit: int | None
    link_limit: int | None
    evaluate_limit: int | None
    stop_on_error: bool
    write_report: bool
    report_dir: str


def config_from_mapping(cfg: dict[str, Any], *, vault_path: Path) -> SecondbrainConfig:
    secondbrain = cfg.get("secondbrain", {}) or {}
    scheduler = secondbrain.get("scheduler", {}) or {}
    fetch = secondbrain.get("gpt_export_fetch", {}) or {}
    update = secondbrain.get("update", {}) or {}
    state_path = _resolve_vault_path(
        scheduler.get("state_path", "_Agent/Secondbrain/status.json"),
        vault_path,
    )
    return SecondbrainConfig(
        enabled=bool(secondbrain.get("enabled", True)),
        scheduler_enabled=bool(scheduler.get("enabled", False)),
        tick_seconds=int(scheduler.get("tick_seconds") or 60),
        state_path=state_path,
        fetch_enabled=bool(fetch.get("enabled", True)),
        fetch_interval_minutes=int(fetch.get("interval_minutes") or 360),
        fetch_newer_than_days=int(fetch.get("newer_than_days") or 14),
        run_on_start_if_never_run=bool(fetch.get("run_on_start_if_never_run", True)),
        skip_if_previous_download_unprocessed=bool(fetch.get("skip_if_previous_download_unprocessed", True)),
        run_import=bool(update.get("run_import", True)),
        run_process=bool(update.get("run_process", True)),
        run_classify=bool(update.get("run_classify", True)),
        run_link=bool(update.get("run_link", True)),
        run_refresh_graph=bool(update.get("run_refresh_graph", True)),
        run_evaluate=bool(update.get("run_evaluate", False)),
        process_limit=_optional_int(update.get("process_limit")),
        classify_limit=_optional_int(update.get("classify_limit")),
        link_limit=_optional_int(update.get("link_limit")),
        evaluate_limit=_optional_int(update.get("evaluate_limit")),
        stop_on_error=bool(update.get("stop_on_error", True)),
        write_report=bool(update.get("write_report", True)),
        report_dir=str(update.get("report_dir") or "_Agent/logs"),
    )


def read_status(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "status": "never_run",
            "current_cycle": "idle",
            "current_step": "",
        }
    return json.loads(path.read_text(encoding="utf-8"))


def write_status(path: Path, status: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def update_status(path: Path, **updates: Any) -> dict[str, Any]:
    status = read_status(path)
    status.update(updates)
    status["updated_at"] = now_iso()
    write_status(path, status)
    return status


def is_fetch_due(
    config: SecondbrainConfig,
    status: dict[str, Any],
    *,
    now: datetime | None = None,
) -> bool:
    if not config.fetch_enabled:
        return False
    now = now or datetime.now(timezone.utc)
    completed = status.get("last_gpt_export_fetch_completed_at")
    if not completed:
        return config.run_on_start_if_never_run
    try:
        completed_at = datetime.fromisoformat(str(completed))
    except ValueError:
        return True
    if completed_at.tzinfo is None:
        completed_at = completed_at.replace(tzinfo=timezone.utc)
    return now >= completed_at + timedelta(minutes=config.fetch_interval_minutes)


def next_fetch_due_at(
    config: SecondbrainConfig,
    status: dict[str, Any],
) -> str:
    completed = status.get("last_gpt_export_fetch_completed_at")
    if not completed:
        return now_iso() if config.run_on_start_if_never_run else ""
    try:
        completed_at = datetime.fromisoformat(str(completed))
    except ValueError:
        return now_iso()
    if completed_at.tzinfo is None:
        completed_at = completed_at.replace(tzinfo=timezone.utc)
    return (completed_at + timedelta(minutes=config.fetch_interval_minutes)).isoformat()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_vault_path(value: str | Path, vault_path: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else vault_path / path


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    return int(value)
