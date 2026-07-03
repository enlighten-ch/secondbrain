from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from click.testing import CliRunner

from secondbrain_agent.cli import main
from secondbrain_agent.secondbrain import (
    config_from_mapping,
    is_fetch_due,
    read_status,
    update_status,
)


def _write_config(tmp_path: Path, cfg: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _base_config(tmp_path: Path) -> dict:
    vault = tmp_path / "vault"
    imports = tmp_path / "imports"
    vault.mkdir()
    imports.mkdir()
    return {
        "obsidian": {
            "vault_path": str(vault),
            "raw_notes_dir": "raw",
            "summary_notes_dir": "summaries",
        },
        "importer": {
            "imports_dir": str(imports),
            "manifest_path": str(imports / ".manifest.json"),
        },
        "llm": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "max_output_tokens": 1024,
        },
        "secondbrain": {
            "scheduler": {"state_path": "_Agent/Secondbrain/status.json"},
            "gpt_export_fetch": {"interval_minutes": 60},
        },
    }


def test_status_file_persists_after_update(tmp_path: Path):
    status_path = tmp_path / "status.json"

    update_status(status_path, status="running", current_cycle="running", current_step="check")
    update_status(status_path, status="completed", current_cycle="idle", current_step="")

    data = read_status(status_path)
    assert data["status"] == "completed"
    assert data["current_cycle"] == "idle"
    assert status_path.exists()


def test_fetch_due_when_never_run_and_enabled(tmp_path: Path):
    cfg = config_from_mapping({"secondbrain": {}}, vault_path=tmp_path)

    assert is_fetch_due(cfg, {"status": "never_run"})


def test_fetch_not_due_before_interval(tmp_path: Path):
    cfg = config_from_mapping(
        {"secondbrain": {"gpt_export_fetch": {"interval_minutes": 60}}},
        vault_path=tmp_path,
    )
    now = datetime(2026, 6, 27, 10, 0, tzinfo=timezone.utc)
    status = {"last_gpt_export_fetch_completed_at": (now - timedelta(minutes=10)).isoformat()}

    assert not is_fetch_due(cfg, status, now=now)


def test_fetch_due_after_interval(tmp_path: Path):
    cfg = config_from_mapping(
        {"secondbrain": {"gpt_export_fetch": {"interval_minutes": 60}}},
        vault_path=tmp_path,
    )
    now = datetime(2026, 6, 27, 10, 0, tzinfo=timezone.utc)
    status = {"last_gpt_export_fetch_completed_at": (now - timedelta(minutes=61)).isoformat()}

    assert is_fetch_due(cfg, status, now=now)


def test_secondbrain_dry_run_writes_status_without_pipeline_execution(tmp_path: Path):
    cfg = _base_config(tmp_path)
    config_path = _write_config(tmp_path, cfg)

    result = CliRunner().invoke(main, ["--config", str(config_path), "secondbrain", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "[Secondbrain Plan]" in result.output
    status_path = Path(cfg["obsidian"]["vault_path"]) / "_Agent" / "Secondbrain" / "status.json"
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data["status"] == "dry_run_completed"
    assert data["current_cycle"] == "idle"
