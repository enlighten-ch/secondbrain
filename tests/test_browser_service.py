from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from secondbrain_agent.browser_service import BrowserActionService, BrowserServiceConfig


def test_browser_action_service_runs_only_allowlisted_action(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("obsidian: {}\n", encoding="utf-8")
    service = BrowserActionService(BrowserServiceConfig(config_path=config_path, workdir=tmp_path))

    with (
        patch("secondbrain_agent.browser_service.subprocess.Popen") as popen,
        patch("secondbrain_agent.browser_service.subprocess.check_output", return_value=""),
    ):
        popen.return_value.pid = 1234
        result = service.run_action("secondbrain_once", params={})

    assert result["action"] == "secondbrain_once"
    assert result["pid"] == 1234
    cmd = popen.call_args.args[0]
    assert "secondbrain" in cmd
    assert "--once" in cmd
    assert "--config" in cmd
    assert str(config_path) in cmd


def test_browser_action_service_reuses_running_action(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("obsidian: {}\n", encoding="utf-8")
    service = BrowserActionService(BrowserServiceConfig(config_path=config_path, workdir=tmp_path))

    with (
        patch("secondbrain_agent.browser_service.subprocess.Popen") as popen,
        patch("secondbrain_agent.browser_service.subprocess.check_output", return_value=""),
    ):
        popen.return_value.pid = 1234
        popen.return_value.poll.return_value = None
        first = service.run_action("evaluate_links", params={})
        second = service.run_action("evaluate_links", params={})

    assert first["process_id"] == "evaluate_links-1234"
    assert second["process_id"] == "evaluate_links-1234"
    assert second["already_running"] is True
    assert popen.call_count == 1


def test_browser_action_service_rejects_unknown_action(tmp_path: Path) -> None:
    service = BrowserActionService(BrowserServiceConfig(config_path=tmp_path / "config.yaml", workdir=tmp_path))

    with pytest.raises(ValueError, match="Unsupported browser action"):
        service.run_action("rm_everything", params={})


def test_browser_action_service_requires_zip_path_for_register(tmp_path: Path) -> None:
    service = BrowserActionService(BrowserServiceConfig(config_path=tmp_path / "config.yaml", workdir=tmp_path))

    with pytest.raises(ValueError, match="zip_path"):
        service.run_action("register_chatgpt_export", params={})


def test_browser_action_service_loads_actions_from_config(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
secondbrain_browser:
  actions:
    - id: custom_classify
      label: Custom classify
      command: classify-notes --limit 7
""",
        encoding="utf-8",
    )
    service = BrowserActionService(BrowserServiceConfig(config_path=config_path, workdir=tmp_path))

    with patch("secondbrain_agent.browser_service.subprocess.Popen") as popen:
        popen.return_value.pid = 1235
        result = service.run_action("custom_classify", params={})

    assert result["action"] == "custom_classify"
    cmd = popen.call_args.args[0]
    assert cmd[-3:] == ["classify-notes", "--limit", "7"]
    with pytest.raises(ValueError, match="Unsupported browser action"):
        service.run_action("run_link", params={})


def test_browser_action_service_reads_vault_status(tmp_path: Path) -> None:
    vault_path = tmp_path / "vault"
    status_path = vault_path / "_Agent" / "Secondbrain" / "status.json"
    status_path.parent.mkdir(parents=True)
    status_path.write_text('{"status": "waiting_for_user", "current_step": "gmail"}', encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
obsidian:
  vault_path: "{vault_path}"
secondbrain_browser:
  status_path: "_Agent/Secondbrain/status.json"
""",
        encoding="utf-8",
    )
    service = BrowserActionService(BrowserServiceConfig(config_path=config_path, workdir=tmp_path))

    status = service.status_payload()

    assert status["status"] == "waiting_for_user"
    assert status["current_step"] == "gmail"


def test_browser_action_service_reads_vault_graph(tmp_path: Path) -> None:
    vault_path = tmp_path / "vault"
    graph_path = vault_path / "_Agent" / "Graph" / "knowledge_graph.json"
    graph_path.parent.mkdir(parents=True)
    graph_path.write_text('{"nodes": [{"id": "a"}], "edges": []}', encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
obsidian:
  vault_path: "{vault_path}"
secondbrain_browser:
  graph_path: "_Agent/Graph/knowledge_graph.json"
""",
        encoding="utf-8",
    )
    service = BrowserActionService(BrowserServiceConfig(config_path=config_path, workdir=tmp_path))

    graph = service.graph_payload()

    assert graph["nodes"][0]["id"] == "a"
    assert graph["edges"] == []


def test_browser_action_service_updates_visualizer_settings(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
obsidian: {}
secondbrain_browser:
  visualizer:
    filters:
      linkOpacityScale: 1
""",
        encoding="utf-8",
    )
    service = BrowserActionService(BrowserServiceConfig(config_path=config_path, workdir=tmp_path))

    service.update_settings({"filters": {"linkOpacityScale": 1.2}, "cycle": {"enabled": True}})

    settings = service.settings_payload()
    assert settings["filters"]["linkOpacityScale"] == 1.2
    assert settings["cycle"]["enabled"] is True
