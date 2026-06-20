"""Tests for processing report writer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import yaml
from click.testing import CliRunner

from secondbrain_agent.cli import main
from secondbrain_agent.report import (
    ProcessingReport,
    _default_next_actions,
    render_report,
    write_report,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fixed_report(**kwargs) -> ProcessingReport:
    defaults = dict(
        command="process",
        started_at=datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        finished_at=datetime(2026, 6, 1, 12, 0, 30, tzinfo=timezone.utc),
        model="gpt-4o-mini",
        provider="openai",
        processed_count=3,
        skipped_count=1,
        failed_count=0,
        review_required_count=0,
        output_paths=["/vault/summaries/a.md", "/vault/summaries/b.md"],
        errors=[],
        next_actions=["Run generate-candidate."],
    )
    defaults.update(kwargs)
    return ProcessingReport(**defaults)


# ---------------------------------------------------------------------------
# ProcessingReport dataclass
# ---------------------------------------------------------------------------


class TestProcessingReport:
    def test_total_count(self) -> None:
        r = _fixed_report(processed_count=3, skipped_count=1, failed_count=1, review_required_count=2)
        assert r.total_count == 7

    def test_duration_seconds(self) -> None:
        r = _fixed_report()
        assert r.duration_seconds == 30.0

    def test_run_id_format(self) -> None:
        r = _fixed_report()
        assert r.run_id() == "20260601T120000"

    def test_default_fields(self) -> None:
        r = ProcessingReport(
            command="process",
            started_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
            finished_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
            model="gpt-4o-mini",
            provider="openai",
        )
        assert r.processed_count == 0
        assert r.skipped_count == 0
        assert r.failed_count == 0
        assert r.review_required_count == 0
        assert r.output_paths == []
        assert r.errors == []
        assert r.next_actions == []


# ---------------------------------------------------------------------------
# render_report
# ---------------------------------------------------------------------------


class TestRenderReport:
    def test_frontmatter_type(self) -> None:
        text = render_report(_fixed_report())
        assert "type: processing_report" in text

    def test_frontmatter_command(self) -> None:
        text = render_report(_fixed_report())
        assert "command: process" in text

    def test_frontmatter_model(self) -> None:
        text = render_report(_fixed_report())
        assert "model: gpt-4o-mini" in text

    def test_frontmatter_provider(self) -> None:
        text = render_report(_fixed_report())
        assert "provider: openai" in text

    def test_frontmatter_no_api_key(self) -> None:
        text = render_report(_fixed_report())
        assert "sk-" not in text
        assert "api_key" not in text.lower()

    def test_frontmatter_counts(self) -> None:
        r = _fixed_report(processed_count=5, skipped_count=2, failed_count=1, review_required_count=3)
        text = render_report(r)
        assert "processed_count: 5" in text
        assert "skipped_count: 2" in text
        assert "failed_count: 1" in text
        assert "review_required_count: 3" in text
        assert "total_count: 11" in text

    def test_frontmatter_duration(self) -> None:
        text = render_report(_fixed_report())
        assert "duration_seconds: 30.0" in text

    def test_frontmatter_run_id(self) -> None:
        text = render_report(_fixed_report())
        assert "run_id: 20260601T120000" in text

    def test_body_summary_section(self) -> None:
        text = render_report(_fixed_report())
        assert "## Summary" in text

    def test_body_counts_table(self) -> None:
        text = render_report(_fixed_report())
        assert "## Counts" in text
        assert "| Processed |" in text
        assert "| Skipped |" in text
        assert "| Failed |" in text
        assert "| Review Required |" in text

    def test_body_output_files_section(self) -> None:
        r = _fixed_report(output_paths=["/vault/summaries/a.md"])
        text = render_report(r)
        assert "## Output Files" in text
        assert "/vault/summaries/a.md" in text

    def test_body_no_output_files_section_when_empty(self) -> None:
        r = _fixed_report(output_paths=[])
        text = render_report(r)
        assert "## Output Files" not in text

    def test_body_errors_section(self) -> None:
        r = _fixed_report(errors=["conv A: timeout"])
        text = render_report(r)
        assert "## Errors" in text
        assert "conv A: timeout" in text

    def test_body_no_errors_section_when_empty(self) -> None:
        r = _fixed_report(errors=[])
        text = render_report(r)
        assert "## Errors" not in text

    def test_body_next_actions_section(self) -> None:
        r = _fixed_report(next_actions=["Run generate-candidate."])
        text = render_report(r)
        assert "## Recommended Next Actions" in text
        assert "Run generate-candidate." in text

    def test_valid_yaml_frontmatter(self) -> None:
        text = render_report(_fixed_report())
        lines = text.split("\n")
        start = lines.index("---")
        end = lines.index("---", start + 1)
        fm_text = "\n".join(lines[start + 1 : end])
        parsed = yaml.safe_load(fm_text)
        assert isinstance(parsed, dict)
        assert parsed["type"] == "processing_report"


# ---------------------------------------------------------------------------
# write_report
# ---------------------------------------------------------------------------


class TestWriteReport:
    def test_writes_file(self, tmp_path: Path) -> None:
        r = _fixed_report()
        out = write_report(r, tmp_path / "logs")
        assert out.exists()

    def test_filename_includes_run_id(self, tmp_path: Path) -> None:
        r = _fixed_report()
        out = write_report(r, tmp_path / "logs")
        assert "20260601T120000" in out.name

    def test_filename_includes_command(self, tmp_path: Path) -> None:
        r = _fixed_report()
        out = write_report(r, tmp_path / "logs")
        assert "process" in out.name

    def test_creates_logs_dir(self, tmp_path: Path) -> None:
        logs_dir = tmp_path / "nested" / "logs"
        r = _fixed_report()
        write_report(r, logs_dir)
        assert logs_dir.exists()

    def test_content_readable(self, tmp_path: Path) -> None:
        r = _fixed_report()
        out = write_report(r, tmp_path / "logs")
        content = out.read_text(encoding="utf-8")
        assert "processing_report" in content


# ---------------------------------------------------------------------------
# _default_next_actions
# ---------------------------------------------------------------------------


class TestDefaultNextActions:
    def test_review_required_suggests_review(self) -> None:
        r = _fixed_report(review_required_count=2, processed_count=0, failed_count=0)
        actions = _default_next_actions(r)
        assert any("Needs_Review" in a for a in actions)

    def test_failed_suggests_investigate(self) -> None:
        r = _fixed_report(failed_count=1, processed_count=0, review_required_count=0)
        actions = _default_next_actions(r)
        assert any("failed" in a for a in actions)

    def test_processed_suggests_generate_candidate(self) -> None:
        r = _fixed_report(processed_count=3, failed_count=0, review_required_count=0)
        actions = _default_next_actions(r)
        assert any("generate-candidate" in a for a in actions)

    def test_no_work_suggests_no_action(self) -> None:
        r = _fixed_report(processed_count=0, skipped_count=5, failed_count=0, review_required_count=0)
        actions = _default_next_actions(r)
        assert any("No further" in a for a in actions)


# ---------------------------------------------------------------------------
# CLI integration: process writes report
# ---------------------------------------------------------------------------


def _make_config(tmp_path: Path, vault: Path) -> Path:
    imports = tmp_path / "imports"
    imports.mkdir()
    logs_dir = tmp_path / "logs"
    cfg = {
        "obsidian": {
            "vault_path": str(vault),
            "raw_notes_dir": "raw",
            "summary_notes_dir": "summaries",
        },
        "importer": {
            "imports_dir": str(imports),
            "manifest_path": str(imports / ".manifest.json"),
        },
        "llm": {"provider": "openai", "model": "gpt-4o-mini", "max_output_tokens": 1024},
        "privacy": {"skip_if_sensitive": False, "sensitive_keywords": []},
        "agent": {"agent_dir": "_Agent"},
        "logs": {"logs_dir": str(logs_dir)},
    }
    cfg_path = tmp_path / "config.yaml"
    import yaml as _yaml
    cfg_path.write_text(_yaml.dump(cfg), encoding="utf-8")
    return cfg_path


def _make_chatgpt_export(imports_dir: Path) -> None:
    data = [
        {
            "id": "conv1",
            "title": "Test conv",
            "create_time": 1700000000.0,
            "mapping": {
                "n1": {
                    "message": {
                        "author": {"role": "user"},
                        "content": {"parts": ["Hello"]},
                        "create_time": 1700000001.0,
                    },
                    "parent": None,
                    "children": ["n2"],
                },
                "n2": {
                    "message": {
                        "author": {"role": "assistant"},
                        "content": {"parts": ["Hi there"]},
                        "create_time": 1700000002.0,
                    },
                    "parent": "n1",
                    "children": [],
                },
            },
        }
    ]
    import json
    (imports_dir / "conversations.json").write_text(json.dumps(data), encoding="utf-8")


class TestCLIProcessReport:
    def test_process_writes_report_file(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        cfg_path = _make_config(tmp_path, vault)
        imports_dir = tmp_path / "imports"
        logs_dir = tmp_path / "logs"
        _make_chatgpt_export(imports_dir)

        runner = CliRunner()
        import_result = runner.invoke(main, ["--config", str(cfg_path), "import"])
        assert import_result.exit_code == 0, import_result.output
        with patch("secondbrain_agent.cli.OpenAIProvider") as mock_provider_cls:
            mock_provider = mock_provider_cls.return_value
            mock_provider.complete.return_value = "## 핵심 요약\nSummary text.\n## 중요한 인사이트\nInsight."
            result = runner.invoke(
                main,
                ["--config", str(cfg_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )
        assert result.exit_code == 0, result.output
        report_files = list(logs_dir.glob("report_*.md"))
        assert len(report_files) == 1

    def test_process_report_contains_counts(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        cfg_path = _make_config(tmp_path, vault)
        imports_dir = tmp_path / "imports"
        logs_dir = tmp_path / "logs"
        _make_chatgpt_export(imports_dir)

        runner = CliRunner()
        import_result = runner.invoke(main, ["--config", str(cfg_path), "import"])
        assert import_result.exit_code == 0, import_result.output
        with patch("secondbrain_agent.cli.OpenAIProvider") as mock_provider_cls:
            mock_provider = mock_provider_cls.return_value
            mock_provider.complete.return_value = "## 핵심 요약\nSummary.\n## 중요한 인사이트\nInsight."
            runner.invoke(
                main,
                ["--config", str(cfg_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )
        report_file = next(logs_dir.glob("report_*.md"))
        content = report_file.read_text(encoding="utf-8")
        assert "processed_count:" in content
        assert "skipped_count:" in content
        assert "failed_count:" in content
        assert "review_required_count:" in content

    def test_process_report_no_api_key_in_report(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        cfg_path = _make_config(tmp_path, vault)
        imports_dir = tmp_path / "imports"
        logs_dir = tmp_path / "logs"
        _make_chatgpt_export(imports_dir)

        runner = CliRunner()
        import_result = runner.invoke(main, ["--config", str(cfg_path), "import"])
        assert import_result.exit_code == 0, import_result.output
        with patch("secondbrain_agent.cli.OpenAIProvider") as mock_provider_cls:
            mock_provider = mock_provider_cls.return_value
            mock_provider.complete.return_value = "## 핵심 요약\nSummary.\n## 중요한 인사이트\nInsight."
            runner.invoke(
                main,
                ["--config", str(cfg_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )
        report_file = next(logs_dir.glob("report_*.md"))
        content = report_file.read_text(encoding="utf-8")
        assert "test-key" not in content

    def test_process_output_mentions_report_path(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        cfg_path = _make_config(tmp_path, vault)
        imports_dir = tmp_path / "imports"
        _make_chatgpt_export(imports_dir)

        runner = CliRunner()
        import_result = runner.invoke(main, ["--config", str(cfg_path), "import"])
        assert import_result.exit_code == 0, import_result.output
        with patch("secondbrain_agent.cli.OpenAIProvider") as mock_provider_cls:
            mock_provider = mock_provider_cls.return_value
            mock_provider.complete.return_value = "## 핵심 요약\nSummary.\n## 중요한 인사이트\nInsight."
            result = runner.invoke(
                main,
                ["--config", str(cfg_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )
        assert "Report written to:" in result.output

    def test_process_uses_default_logs_dir_when_not_configured(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        imports_dir = tmp_path / "imports"
        imports_dir.mkdir()
        import yaml as _yaml
        cfg = {
            "obsidian": {
                "vault_path": str(vault),
                "raw_notes_dir": "raw",
                "summary_notes_dir": "summaries",
            },
            "importer": {
                "imports_dir": str(imports_dir),
                "manifest_path": str(imports_dir / ".manifest.json"),
            },
            "llm": {"provider": "openai", "model": "gpt-4o-mini", "max_output_tokens": 1024},
            "privacy": {"skip_if_sensitive": False, "sensitive_keywords": []},
            "agent": {"agent_dir": "_Agent"},
        }
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(_yaml.dump(cfg), encoding="utf-8")
        _make_chatgpt_export(imports_dir)

        runner = CliRunner()
        import_result = runner.invoke(main, ["--config", str(cfg_path), "import"])
        assert import_result.exit_code == 0, import_result.output
        with patch("secondbrain_agent.cli.OpenAIProvider") as mock_provider_cls:
            mock_provider = mock_provider_cls.return_value
            mock_provider.complete.return_value = "## 핵심 요약\nSummary.\n## 중요한 인사이트\nInsight."
            result = runner.invoke(
                main,
                ["--config", str(cfg_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )
        assert result.exit_code == 0, result.output
        default_logs = vault / "_Agent" / "logs"
        assert any(default_logs.glob("report_*.md"))
