"""Tests for the CLI commands."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml
from click.testing import CliRunner

from secondbrain_agent.cli import (
    _build_llm_provider,
    _format_classification_result,
    _format_classification_progress,
    _llm_model_name,
    main,
)
from secondbrain_agent.domain_linking import CategoryProposal, DomainMatch, LinkDecision, read_note, write_note
from secondbrain_agent.domain_linking import legacy_axes
from secondbrain_agent.llm import OpenAICompatibleProvider
from secondbrain_agent.llm import LLMProvider

FIXTURES = Path(__file__).parent / "fixtures"


def _make_config(tmp_path: Path) -> dict:
    imports_dir = tmp_path / "imports"
    imports_dir.mkdir()
    vault_path = tmp_path / "vault"
    vault_path.mkdir()
    return {
        "obsidian": {
            "vault_path": str(vault_path),
            "raw_notes_dir": "raw",
            "summary_notes_dir": "summaries",
        },
        "importer": {
            "imports_dir": str(imports_dir),
            "manifest_path": str(imports_dir / ".manifest.json"),
        },
        "llm": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "max_output_tokens": 1024,
        },
    }


def _write_config(tmp_path: Path, cfg: dict) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(cfg), encoding="utf-8")
    return config_path


def _copy_fixture(cfg: dict, fixture_name: str) -> None:
    dest = Path(cfg["importer"]["imports_dir"]) / fixture_name
    shutil.copy(FIXTURES / fixture_name, dest)


def _copy_fixture_and_import(cfg: dict, config_path: Path, fixture_name: str = "chatgpt_export.json") -> None:
    _copy_fixture(cfg, fixture_name)
    result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
    assert result.exit_code == 0, result.output


def _write_sensitive_chatgpt_export(cfg: dict) -> Path:
    dest = Path(cfg["importer"]["imports_dir"]) / "sensitive_chatgpt_export.json"
    data = [
        {
            "id": "sensitive-001",
            "title": "Sensitive Token",
            "create_time": 1700000000.0,
            "mapping": {
                "root": {
                    "id": "root",
                    "message": None,
                    "parent": None,
                    "children": ["user"],
                },
                "user": {
                    "id": "user",
                    "message": {
                        "id": "user",
                        "author": {"role": "user"},
                        "create_time": 1700000010.0,
                        "content": {
                            "content_type": "text",
                            "parts": ["Please use api_key=myverylongsecretvalue123"],
                        },
                    },
                    "parent": "root",
                    "children": ["assistant"],
                },
                "assistant": {
                    "id": "assistant",
                    "message": {
                        "id": "assistant",
                        "author": {"role": "assistant"},
                        "create_time": 1700000020.0,
                        "content": {
                            "content_type": "text",
                            "parts": ["I will not expose secrets."],
                        },
                    },
                    "parent": "user",
                    "children": [],
                },
            },
            "current_node": "assistant",
        }
    ]
    dest.write_text(json.dumps(data), encoding="utf-8")
    return dest


def _write_raw_chat_note(cfg: dict, name: str, *, status: str = "unprocessed") -> Path:
    raw_dir = Path(cfg["obsidian"]["vault_path"]) / cfg["obsidian"]["raw_notes_dir"]
    dest = raw_dir / "ChatGPT" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        f"""---
type: ai-chat-raw
source: ChatGPT
source_id: {Path(name).stem}
title: Raw Chat {Path(name).stem}
created: 2026-06-20
imported_at: 2026-06-20 23:00
status: {status}
summary_note:
sensitivity: unknown
tags:
  - ai-chat
  - raw
---

# Raw Chat {Path(name).stem}

**User:** Please summarize this raw chat.

**Assistant:** Use the secondbrain agent process command.
""",
        encoding="utf-8",
    )
    return dest


class _FakeLinkerProvider(LLMProvider):
    def __init__(self, response: dict) -> None:
        self.response = response

    def complete(self, prompt: str) -> str:
        return json.dumps(self.response)


def _write_summary_note_for_linker(
    cfg: dict,
    name: str,
    *,
    project: str = "secondbrain",
    tags: list[str] | None = None,
) -> Path:
    path = Path(cfg["obsidian"]["vault_path"]) / "summaries" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        + yaml.safe_dump(
            {
                "type": "ai-chat-summary",
                "title": Path(name).stem,
                "project": project,
                "tags": tags or ["secondbrain"],
                "sensitivity": "normal",
            },
            sort_keys=False,
            allow_unicode=True,
        )
        + "---\n"
        + f"# {Path(name).stem}\n\n## 핵심 요약\nSummary.\n\n## 중요한 인사이트\n- Insight\n",
        encoding="utf-8",
    )
    return path


class TestScanAdditional:
    def test_empty_imports_dir(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(main, ["--config", str(config_path), "scan"])
        assert result.exit_code == 0
        assert "Settings:" in result.output
        assert "imports_dir:" in result.output
        assert "llm.provider" not in result.output
        assert "No recognized export files found" in result.output

    def test_detects_chatgpt_export(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        result = CliRunner().invoke(main, ["--config", str(config_path), "scan"])
        assert result.exit_code == 0
        assert "chatgpt" in result.output
        assert "chatgpt_export.json" in result.output


class TestClassificationCommands:
    def test_classification_progress_output_includes_overall_note_and_eta(self):
        output = _format_classification_progress(
            Path("summaries/note.md"),
            "local LLM 처리중",
            50,
            note_index=1,
            total_notes=4,
            elapsed_seconds=30,
        )

        assert "[분류진행]" in output
        assert "전체 [" in output
        assert "(2/4)" in output
        assert "남은시간" in output
        assert "노트 [" in output
        assert " 50%" in output
        assert "local LLM 처리중" in output
        assert "summaries/note.md" in output

    def test_classification_result_output_includes_decision_context(self):
        decision = LinkDecision(
            status="candidate",
            method="claude_category_proposal",
            confidence=0.91,
            matches=[DomainMatch("project", "secondbrain", 0.88)],
            new_categories=[CategoryProposal("area", "Knowledge Systems", 0.91)],
            rationale="Existing areas were insufficient, so a new area candidate is recommended.",
        )

        output = _format_classification_result(
            decision,
            Path("summaries/note.md"),
            axes=legacy_axes(),
            outputs=["Knowledge Systems.md"],
        )

        assert "[분류결과]" in output
        assert "노트: summaries/note.md" in output
        assert "상태: candidate" in output
        assert "방법: claude_category_proposal" in output
        assert "project: secondbrain (existing, confidence=0.88)" in output
        assert "area: Knowledge Systems (new, confidence=0.91)" in output
        assert "결과:" in output
        assert "Knowledge Systems.md" in output
        assert "Rationale:" in output
        assert "overall: Existing areas were insufficient" in output

    def test_classification_result_output_lists_unclassified_axes(self):
        decision = LinkDecision(
            status="linked",
            method="claude_escalated",
            confidence=0.91,
            matches=[DomainMatch("project", "secondbrain", 0.91)],
            rationale="Area missing.",
        )

        output = _format_classification_result(
            decision,
            Path("summaries/note.md"),
            axes=legacy_axes(),
        )

        assert "project: secondbrain (existing, confidence=0.91)" in output
        assert "area: (unclassified, confidence=0.00)" in output


class TestLinkerCommands:
    def _cfg_with_linker(self, tmp_path: Path) -> tuple[dict, Path]:
        cfg = _make_config(tmp_path)
        cfg["linker"] = {
            "graph_dir": "_Agent/Graph",
            "link_candidates_dir": "00_Inbox/Link_Candidates",
            "reviews_dir": "_Agent/Reviews",
            "target_dirs": ["summaries"],
            "excluded_dirs": ["_Agent"],
            "thresholds": {"auto_link": 0.82, "candidate": 0.60},
            "max_candidates": 10,
            "allowed_relations": ["supports", "analogy"],
        }
        config_path = _write_config(tmp_path, cfg)
        return cfg, config_path

    def test_link_notes_dry_run_writes_nothing(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        cfg["linker"]["write_obsidian"] = True
        config_path = _write_config(tmp_path, cfg)
        _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "target.md")
        provider = _FakeLinkerProvider(
            {
                "links": [
                    {
                        "target_path": "summaries/target.md",
                        "relation": "supports",
                        "confidence": 0.9,
                        "rationale": "Strong support.",
                        "evidence": [],
                    }
                ],
                "rejected_candidates": [],
            }
        )

        with patch("secondbrain_agent.cli._build_llm_provider", return_value=provider):
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(config_path),
                    "link-notes",
                    "--note",
                    "summaries/source.md",
                    "--dry-run",
                ],
            )

        assert result.exit_code == 0, result.output
        assert "Linker dry-run" in result.output
        assert "[링크진행]" in result.output
        assert "남은시간" in result.output
        assert "remote LLM 응답 대기중" in result.output
        assert "prompt chars:" in result.output
        assert "would_write_obsidian" in result.output
        graph_dir = Path(cfg["obsidian"]["vault_path"]) / "_Agent" / "Graph"
        assert not (graph_dir / "semantic_edges.jsonl").exists()
        assert not (graph_dir / "knowledge_graph.json").exists()

    def test_link_notes_skips_completed_source_before_provider_build(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        source = _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "target.md")
        fm, body = read_note(source)
        fm["linking_status"] = "completed"
        write_note(source, fm, body)
        vault = Path(cfg["obsidian"]["vault_path"])
        graph_dir = vault / "_Agent" / "Graph"
        graph_dir.mkdir(parents=True)
        (graph_dir / "semantic_edges.jsonl").write_text(
            json.dumps(
                {
                    "source": "summaries/source.md",
                    "target": "summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.92,
                    "rationale": "Existing graph edge from an earlier run.",
                    "status": "linked",
                    "created_at": "2026-06-22T00:00:00+00:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        with patch(
            "secondbrain_agent.cli._build_llm_provider",
            side_effect=AssertionError("provider should not be built for skipped notes"),
        ):
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(config_path),
                    "link-notes",
                    "--note",
                    "summaries/source.md",
                ],
            )

        assert result.exit_code == 0, result.output
        assert "[skip linked] summaries/source.md" in result.output
        assert "Done: 0 note(s) linked; 1 skipped_completed." in result.output
        assert "Knowledge graph snapshot updated:" in result.output
        graph = json.loads((graph_dir / "knowledge_graph.json").read_text(encoding="utf-8"))
        assert len(graph["nodes"]) == 2
        assert graph["edges"][0]["source"] == "summaries/source.md"

    def test_link_notes_builds_claude_provider_only_when_escalating(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        cfg["linker"]["escalation"] = {
            "enabled": True,
            "on_candidate": True,
            "on_high_value_no_links": True,
        }
        config_path = _write_config(tmp_path, cfg)
        _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "target.md")
        provider = _FakeLinkerProvider(
            {
                "links": [
                    {
                        "target_path": "summaries/target.md",
                        "relation": "supports",
                        "confidence": 0.9,
                        "rationale": "Strong support.",
                        "evidence": [],
                    }
                ],
                "rejected_candidates": [],
            }
        )

        with patch("secondbrain_agent.cli._build_llm_provider", return_value=provider):
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(config_path),
                    "link-notes",
                    "--note",
                    "summaries/source.md",
                    "--dry-run",
                ],
                env={"ANTHROPIC_API_KEY": ""},
            )

        assert result.exit_code == 0, result.output
        assert "Claude escalation: no" in result.output

    def test_link_notes_writes_graph_candidate_and_obsidian_projection(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        cfg["linker"]["write_obsidian"] = True
        cfg["linker"]["candidates"] = {"enabled": True}
        config_path = _write_config(tmp_path, cfg)
        source = _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "target.md")
        _write_summary_note_for_linker(cfg, "medium.md")
        provider = _FakeLinkerProvider(
            {
                "links": [
                    {
                        "target_path": "summaries/target.md",
                        "relation": "supports",
                        "confidence": 0.9,
                        "rationale": "Strong support.",
                        "evidence": [],
                    },
                    {
                        "target_path": "summaries/medium.md",
                        "relation": "analogy",
                        "confidence": 0.7,
                        "rationale": "Medium analogy.",
                        "evidence": [],
                    },
                ],
                "rejected_candidates": [],
            }
        )

        with patch("secondbrain_agent.cli._build_llm_provider", return_value=provider):
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(config_path),
                    "link-notes",
                    "--note",
                    "summaries/source.md",
                ],
            )

        assert result.exit_code == 0, result.output
        assert "[링크진행]" in result.output
        assert "Obsidian related_links:" in result.output
        assert "  - [[summaries/target|target]]" in result.output
        assert "graph/candidate 저장중" in result.output
        assert "저장/로그 완료" in result.output
        vault = Path(cfg["obsidian"]["vault_path"])
        assert (vault / "_Agent" / "Graph" / "semantic_edges.jsonl").exists()
        assert (vault / "_Agent" / "Graph" / "knowledge_graph.json").exists()
        assert list((vault / "00_Inbox" / "Link_Candidates").glob("*.md"))
        content = source.read_text(encoding="utf-8")
        assert "semantic_links:" in content
        assert "related_links:" in content
        assert "linking_status: completed" in content
        assert "## 관련 노트" in content

    def test_link_notes_terminal_obsidian_links_match_relation_default_policy(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        cfg["linker"]["write_obsidian"] = True
        cfg["linker"]["allowed_relations"] = [
            "supports",
            "analogy",
            "weak_semantic_similarity",
        ]
        cfg["linker"]["relation_auto_link_default_threshold"] = 0.60
        cfg["linker"]["relation_auto_link_excluded"] = ["weak_semantic_similarity"]
        config_path = _write_config(tmp_path, cfg)
        source = _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "analogy.md")
        _write_summary_note_for_linker(cfg, "weak.md")
        provider = _FakeLinkerProvider(
            {
                "links": [
                    {
                        "target_path": "summaries/analogy.md",
                        "relation": "analogy",
                        "confidence": 0.61,
                        "rationale": "Useful analogy.",
                        "evidence": [],
                    },
                    {
                        "target_path": "summaries/weak.md",
                        "relation": "weak_semantic_similarity",
                        "confidence": 0.95,
                        "rationale": "Weak similarity.",
                        "evidence": [],
                    },
                ],
                "rejected_candidates": [],
            }
        )

        with patch("secondbrain_agent.cli._build_llm_provider", return_value=provider):
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(config_path),
                    "link-notes",
                    "--note",
                    "summaries/source.md",
                ],
            )

        assert result.exit_code == 0, result.output
        assert "linker.relation_auto_link_default_threshold: 0.6" in result.output
        assert "linker.relation_auto_link_excluded: weak_semantic_similarity" in result.output
        assert "Obsidian related_links:\n  - [[summaries/analogy|analogy]]" in result.output
        obsidian_section = result.output.split("Obsidian related_links:", 1)[1].split("Graph links:", 1)[0]
        assert "weak" not in obsidian_section
        content = source.read_text(encoding="utf-8")
        assert "[[summaries/analogy|analogy]]" in content
        assert "weak_semantic_similarity" not in content

    def test_link_notes_downgrades_candidates_when_candidate_notes_disabled(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        cfg["linker"]["candidates"] = {"enabled": False}
        config_path = _write_config(tmp_path, cfg)
        _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "medium.md")
        provider = _FakeLinkerProvider(
            {
                "links": [
                    {
                        "target_path": "summaries/medium.md",
                        "relation": "analogy",
                        "confidence": 0.7,
                        "rationale": "Medium analogy.",
                        "evidence": [],
                    },
                ],
                "rejected_candidates": [],
            }
        )

        with patch("secondbrain_agent.cli._build_llm_provider", return_value=provider):
            result = CliRunner().invoke(
                main,
                [
                    "--config",
                    str(config_path),
                    "link-notes",
                    "--note",
                    "summaries/source.md",
                ],
            )

        assert result.exit_code == 0, result.output
        vault = Path(cfg["obsidian"]["vault_path"])
        assert not list((vault / "00_Inbox" / "Link_Candidates").glob("*.md"))
        events = (vault / "_Agent" / "Graph" / "semantic_edges.jsonl").read_text(encoding="utf-8")
        assert '"status": "graph_only"' in events
        assert "0 candidate" in result.output

    def test_review_links_writes_dashboard(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)

        result = CliRunner().invoke(main, ["--config", str(config_path), "review-links"])

        assert result.exit_code == 0, result.output
        review = Path(cfg["obsidian"]["vault_path"]) / "_Agent" / "Reviews" / "Link Review.md"
        assert review.exists()
        assert "Pending Link Candidates" in review.read_text(encoding="utf-8")

    def test_sync_obsidian_links_projects_existing_graph_edges(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        cfg["linker"]["write_obsidian"] = True
        config_path = _write_config(tmp_path, cfg)
        source = _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "target.md")
        vault = Path(cfg["obsidian"]["vault_path"])
        graph_dir = vault / "_Agent" / "Graph"
        graph_dir.mkdir(parents=True)
        (graph_dir / "semantic_edges.jsonl").write_text(
            json.dumps(
                {
                    "source": "summaries/source.md",
                    "target": "summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.92,
                    "rationale": "Existing graph edge.",
                    "status": "linked",
                    "created_at": "2026-06-21T00:00:00+00:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = CliRunner().invoke(main, ["--config", str(config_path), "sync-obsidian-links"])

        assert result.exit_code == 0, result.output
        assert "projected" in result.output
        assert "Knowledge graph snapshot updated:" in result.output
        content = source.read_text(encoding="utf-8")
        assert "related_links:" in content
        assert "[[summaries/target|target]]" in content
        graph = json.loads((graph_dir / "knowledge_graph.json").read_text(encoding="utf-8"))
        assert graph["edges"][0]["strength"] == graph["edges"][0]["confidence"]

    def test_sync_obsidian_links_projects_supports_concept_graph_only_edges(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        cfg["linker"]["write_obsidian"] = True
        cfg["linker"]["allowed_relations"] = ["supports", "analogy", "supports_concept"]
        config_path = _write_config(tmp_path, cfg)
        source = _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "concept.md")
        vault = Path(cfg["obsidian"]["vault_path"])
        graph_dir = vault / "_Agent" / "Graph"
        graph_dir.mkdir(parents=True)
        (graph_dir / "semantic_edges.jsonl").write_text(
            json.dumps(
                {
                    "source": "summaries/source.md",
                    "target": "summaries/concept.md",
                    "relation": "supports_concept",
                    "confidence": 0.61,
                    "rationale": "Existing graph-only concept edge.",
                    "status": "graph_only",
                    "graph_only": True,
                    "write_to_obsidian": False,
                    "created_at": "2026-06-21T00:00:00+00:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = CliRunner().invoke(main, ["--config", str(config_path), "sync-obsidian-links"])

        assert result.exit_code == 0, result.output
        assert "1 link(s) projected" in result.output
        assert "Knowledge graph snapshot updated:" in result.output
        content = source.read_text(encoding="utf-8")
        assert "related_links:" in content
        assert "[[summaries/concept|concept]]" in content

    def test_sync_obsidian_links_respects_write_obsidian_config(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        cfg["linker"]["write_obsidian"] = False
        config_path = _write_config(tmp_path, cfg)
        source = _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "target.md")
        vault = Path(cfg["obsidian"]["vault_path"])
        graph_dir = vault / "_Agent" / "Graph"
        graph_dir.mkdir(parents=True)
        (graph_dir / "semantic_edges.jsonl").write_text(
            json.dumps(
                {
                    "source": "summaries/source.md",
                    "target": "summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.92,
                    "rationale": "Existing graph edge.",
                    "status": "linked",
                    "created_at": "2026-06-21T00:00:00+00:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = CliRunner().invoke(main, ["--config", str(config_path), "sync-obsidian-links"])

        assert result.exit_code == 0, result.output
        assert "linker.write_obsidian=false" in result.output
        assert "related_links:" not in source.read_text(encoding="utf-8")

    def test_refresh_knowledge_graph_does_not_modify_obsidian_notes(self, tmp_path: Path):
        cfg, config_path = self._cfg_with_linker(tmp_path)
        source = _write_summary_note_for_linker(cfg, "source.md")
        _write_summary_note_for_linker(cfg, "target.md")
        before = source.read_text(encoding="utf-8")
        vault = Path(cfg["obsidian"]["vault_path"])
        graph_dir = vault / "_Agent" / "Graph"
        graph_dir.mkdir(parents=True)
        (graph_dir / "semantic_edges.jsonl").write_text(
            json.dumps(
                {
                    "source": "summaries/source.md",
                    "target": "summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.92,
                    "rationale": "Existing graph edge.",
                    "status": "linked",
                    "created_at": "2026-06-21T00:00:00+00:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = CliRunner().invoke(main, ["--config", str(config_path), "refresh-knowledge-graph"])

        assert result.exit_code == 0, result.output
        assert "Knowledge graph snapshot updated:" in result.output
        assert "Obsidian notes were not modified." in result.output
        assert source.read_text(encoding="utf-8") == before
        graph = json.loads((graph_dir / "knowledge_graph.json").read_text(encoding="utf-8"))
        assert graph["edges"][0]["source"] == "summaries/source.md"
        assert graph["edges"][0]["strength"] == graph["edges"][0]["confidence"]

    def test_classify_notes_dry_run_does_not_require_api_keys(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["classification"] = {
            "target_dirs": ["summaries"],
            "axes": [
                {
                    "key": "project",
                    "label": "Projects",
                    "dirs": ["projects"],
                    "target_dir": "projects",
                    "link_field": "project_links",
                    "candidate_field": "candidate_project",
                    "corrected_field": "corrected_project",
                }
            ],
            "excluded_dirs": [],
            "thresholds": {
                "remote_auto_link": 0.82,
                "remote_escalate_min": 0.45,
                "claude_auto_link": 0.86,
                "claude_candidate": 0.75,
            },
            "escalation": {
                "enabled": True,
                "model": "claude-3-5-sonnet-latest",
                "timeout_seconds": 300,
                "max_output_tokens": 2048,
                "max_feedback_examples": 20,
            },
            "category_candidates_dir": "candidates",
            "classification_dir": "_Agent/Classification",
            "reviews_dir": "reviews",
        }
        vault = Path(cfg["obsidian"]["vault_path"])
        (vault / "summaries").mkdir()
        (vault / "summaries" / "note.md").write_text(
            "---\ntype: ai-chat-summary\ntitle: Note\n---\n# Note\n",
            encoding="utf-8",
        )
        (vault / "projects").mkdir()
        (vault / "projects" / "secondbrain.md").write_text(
            "---\ntitle: secondbrain\n---\n# secondbrain\n",
            encoding="utf-8",
        )
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "classify-notes", "--dry-run"],
            env={"OPENAI_API_KEY": ""},
        )

        assert result.exit_code == 0, result.output
        assert "[would classify]" in result.output
        assert "1 Project/Area domain" in result.output

    def test_classify_notes_syncs_stale_area_without_reclassification(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["classification"] = {
            "target_dirs": ["summaries"],
            "axes": [
                {
                    "key": "project",
                    "label": "Projects",
                    "dirs": ["projects"],
                    "target_dir": "projects",
                    "link_field": "project_links",
                    "candidate_field": "candidate_project",
                    "corrected_field": "corrected_project",
                },
                {
                    "key": "area",
                    "label": "Areas",
                    "dirs": ["areas"],
                    "target_dir": "areas",
                    "link_field": "area_links",
                    "candidate_field": "candidate_area",
                    "corrected_field": "corrected_area",
                },
            ],
            "excluded_dirs": [],
            "thresholds": {
                "remote_auto_link": 0.82,
                "remote_escalate_min": 0.45,
                "claude_auto_link": 0.86,
                "claude_candidate": 0.75,
            },
            "escalation": {
                "enabled": True,
                "model": "claude-3-5-sonnet-latest",
                "timeout_seconds": 300,
                "max_output_tokens": 2048,
                "max_feedback_examples": 20,
            },
            "category_candidates_dir": "candidates",
            "classification_dir": "_Agent/Classification",
            "reviews_dir": "reviews",
        }
        vault = Path(cfg["obsidian"]["vault_path"])
        (vault / "summaries").mkdir()
        (vault / "projects").mkdir()
        (vault / "areas").mkdir()
        (vault / "projects" / "secondbrain.md").write_text(
            "---\ntitle: secondbrain\n---\n# secondbrain\n",
            encoding="utf-8",
        )
        (vault / "areas" / "Knowledge Management.md").write_text(
            "---\ntitle: Knowledge Management\n---\n# Knowledge Management\n",
            encoding="utf-8",
        )
        note = vault / "summaries" / "linked.md"
        note.write_text(
            "---\n"
            "type: ai-chat-summary\n"
            "classification_status: linked\n"
            "project: unknown\n"
            "area: unknown\n"
            "project_links:\n"
            "  - '[[projects/secondbrain]]'\n"
            "area_links:\n"
            "  - '[[areas/Knowledge Management]]'\n"
            "---\n# Linked\n",
            encoding="utf-8",
        )
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(main, ["--config", str(config_path), "classify-notes"])

        assert result.exit_code == 0, result.output
        assert "[sync]" in result.output
        assert "no notes found for classification" in result.output
        content = note.read_text(encoding="utf-8")
        assert "project: secondbrain" in content
        assert "area: Knowledge Management" in content

    def test_classify_notes_backfills_missing_linker_metadata(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["classification"] = {
            "target_dirs": ["summaries"],
            "axes": [
                {
                    "key": "project",
                    "label": "Projects",
                    "dirs": ["projects"],
                    "target_dir": "projects",
                    "link_field": "project_links",
                    "candidate_field": "candidate_project",
                    "corrected_field": "corrected_project",
                },
            ],
            "excluded_dirs": [],
            "thresholds": {
                "remote_auto_link": 0.82,
                "remote_escalate_min": 0.45,
                "claude_auto_link": 0.86,
                "claude_candidate": 0.75,
            },
            "escalation": {
                "enabled": False,
                "model": "claude-3-5-sonnet-latest",
                "timeout_seconds": 300,
                "max_output_tokens": 2048,
                "max_feedback_examples": 20,
            },
            "category_candidates_dir": "candidates",
            "classification_dir": "_Agent/Classification",
            "reviews_dir": "reviews",
        }
        vault = Path(cfg["obsidian"]["vault_path"])
        (vault / "summaries").mkdir()
        (vault / "projects").mkdir()
        (vault / "projects" / "secondbrain.md").write_text(
            "---\ntitle: secondbrain\n---\n# secondbrain\n",
            encoding="utf-8",
        )
        note = vault / "summaries" / "note.md"
        note.write_text(
            "---\ntype: ai-chat-summary\ntitle: Note\n---\n"
            "# Note\n\n"
            "## 핵심 요약\nShort summary.\n\n"
            "## 중요한 인사이트\n- Useful claim.\n",
            encoding="utf-8",
        )
        config_path = _write_config(tmp_path, cfg)
        provider = _FakeLinkerProvider(
            {
                "matches": [
                    {
                        "kind": "project",
                        "title": "secondbrain",
                        "confidence": 0.9,
                        "rationale": "Project match.",
                    }
                ],
                "new_categories": [],
                "classification_gate": {
                    "complexity": "simple",
                    "importance": "low",
                    "depth": "shallow",
                    "enough_information": True,
                    "ambiguity_level": "low",
                    "requires_policy_judgment": False,
                    "requires_new_domain_judgment": False,
                    "escalate_to_claude": False,
                    "rationale": "Simple enough.",
                },
                "rationale": "Local classification.",
            }
        )

        with patch("secondbrain_agent.cli._build_llm_provider", return_value=provider):
            result = CliRunner().invoke(main, ["--config", str(config_path), "classify-notes"])

        assert result.exit_code == 0, result.output
        assert "[backfill]" in result.output
        assert "[분류진행]" in result.output
        assert "남은시간" in result.output
        assert "local LLM 처리중" in result.output
        assert "저장/로그 완료" in result.output
        content = note.read_text(encoding="utf-8")
        assert "linker_summary: Short summary." in content
        assert "classification_depth: shallow" in content
        assert "classification_status: linked" in content

    def test_review_categories_command_writes_dashboard(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["classification"] = {
            "category_candidates_dir": "candidates",
            "reviews_dir": "reviews",
            "classification_dir": "_Agent/Classification",
        }
        vault = Path(cfg["obsidian"]["vault_path"])
        candidate = vault / "candidates" / "New Domain.md"
        candidate.parent.mkdir()
        candidate.write_text(
            "---\n"
            "type: category_candidate\n"
            "status: pending\n"
            "candidate_project: New Domain\n"
            "candidate_area:\n"
            "confidence_project: 0.9\n"
            "---\n"
            "# New Domain\n",
            encoding="utf-8",
        )
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "review-categories"],
        )

        assert result.exit_code == 0, result.output
        assert (vault / "reviews" / "Category Review.md").exists()

    def test_apply_policy_dry_run_reports_approved_review(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["classification"] = {
            "classification_dir": "_Agent/Classification",
            "category_candidates_dir": "candidates",
        }
        vault = Path(cfg["obsidian"]["vault_path"])
        review = vault / "_Agent" / "Classification" / "Policy_Reviews" / "review.md"
        review.parent.mkdir(parents=True)
        review.write_text(
            "---\n"
            "type: classification_policy_review\n"
            "status: pending\n"
            "policy_decision: approve\n"
            "proposed_policy:\n"
            "  thresholds:\n"
            "    remote_auto_link: 0.87\n"
            "---\n"
            "# Review\n",
            encoding="utf-8",
        )
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "apply-policy", "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        assert "would apply" in result.output


class TestScan:
    def test_detects_chatgpt_export_in_subdirectory(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        nested_dir = Path(cfg["importer"]["imports_dir"]) / "chatgpt" / "2026-06-02"
        nested_dir.mkdir(parents=True)
        shutil.copy(FIXTURES / "chatgpt_export.json", nested_dir / "conversations.json")

        result = CliRunner().invoke(main, ["--config", str(config_path), "scan"])
        assert result.exit_code == 0
        assert "chatgpt" in result.output
        assert "chatgpt/2026-06-02/conversations.json" in result.output

    def test_detects_claude_export(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "claude_export.json")

        result = CliRunner().invoke(main, ["--config", str(config_path), "scan"])
        assert result.exit_code == 0
        assert "claude" in result.output

    def test_conversation_count_in_output(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        result = CliRunner().invoke(main, ["--config", str(config_path), "scan"])
        assert result.exit_code == 0
        assert "conversation" in result.output

    def test_missing_imports_dir(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["importer"]["imports_dir"] = str(tmp_path / "nonexistent")
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(main, ["--config", str(config_path), "scan"])
        assert result.exit_code != 0
        assert "not found" in result.output


class TestRemoteLLMConfig:
    def test_remote_provider_builds_openai_compatible_provider(self, monkeypatch):
        monkeypatch.setenv("REMOTE_LLM_API_KEY", "test-remote-key")
        cfg = {
            "llm": {
                "provider": "openai_compatible",
                "base_url": "http://llm.example.com/v1",
                "model": "remote-model",
                "temperature": 0.1,
                "timeout_seconds": 120,
                "max_output_tokens": 512,
            }
        }

        provider = _build_llm_provider(cfg)

        assert isinstance(provider, OpenAICompatibleProvider)
        assert provider._base_url == "http://llm.example.com/v1"
        assert provider._model == "remote-model"
        assert provider._api_key == "test-remote-key"
        assert provider._temperature == 0.1
        assert provider._timeout_seconds == 120
        assert provider._max_output_tokens == 512

    def test_remote_provider_requires_model_and_base_url_in_config(self):
        try:
            _build_llm_provider({"llm": {"provider": "remote", "max_output_tokens": 512}})
        except Exception as exc:
            assert "llm.model" in str(exc)
        else:
            raise AssertionError("Expected missing config value error")

    def test_remote_provider_requires_base_url_after_model_in_config(self):
        try:
            _build_llm_provider(
                {
                    "llm": {
                        "provider": "remote",
                        "model": "remote-model",
                        "max_output_tokens": 512,
                    }
                }
            )
        except Exception as exc:
            assert "llm.base_url" in str(exc)
        else:
            raise AssertionError("Expected missing config value error")

    def test_remote_model_name_reads_config_only(self):
        assert _llm_model_name({"llm": {"provider": "remote", "model": "configured-model"}}) == "configured-model"

    def test_loads_dotenv_next_to_config_when_run_from_other_directory(self, tmp_path, monkeypatch):
        cfg = _make_config(tmp_path)
        cfg["llm"] = {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "max_output_tokens": 1024,
        }
        config_path = _write_config(tmp_path, cfg)
        (tmp_path / ".env").write_text("OPENAI_API_KEY=config-dir-key\n", encoding="utf-8")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        with patch("secondbrain_agent.cli.OpenAIProvider") as mock_provider_cls:
            result = CliRunner().invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"PWD": str(tmp_path / "other")},
            )

        assert result.exit_code == 0, result.output
        mock_provider_cls.assert_called_once()
        assert mock_provider_cls.call_args.kwargs["api_key"] == "config-dir-key"
        assert "No unprocessed raw chat notes found" in result.output

    def test_missing_config_file(self, tmp_path):
        result = CliRunner().invoke(main, ["--config", str(tmp_path / "missing.yaml"), "scan"])
        assert result.exit_code != 0
        assert "not found" in result.output


class TestImport:
    def test_dry_run_no_files_written(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        result = CliRunner().invoke(main, ["--config", str(config_path), "import", "--dry-run"])
        assert result.exit_code == 0
        assert "would import" in result.output
        raw_dir = Path(cfg["obsidian"]["vault_path"]) / "raw"
        assert not raw_dir.exists() or list(raw_dir.glob("*.md")) == []

    def test_dry_run_no_manifest_written(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        CliRunner().invoke(main, ["--config", str(config_path), "import", "--dry-run"])
        assert not Path(cfg["importer"]["manifest_path"]).exists()

    def test_import_reads_export_in_subdirectory(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        nested_dir = Path(cfg["importer"]["imports_dir"]) / "chatgpt" / "2026-06-02"
        nested_dir.mkdir(parents=True)
        shutil.copy(FIXTURES / "chatgpt_export.json", nested_dir / "conversations.json")

        result = CliRunner().invoke(main, ["--config", str(config_path), "import", "--dry-run"])
        assert result.exit_code == 0
        assert "Found chatgpt export: chatgpt/2026-06-02/conversations.json" in result.output
        assert "would import" in result.output

    def test_import_writes_raw_notes(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
        assert result.exit_code == 0
        raw_dir = Path(cfg["obsidian"]["vault_path"]) / "raw"
        md_files = list(raw_dir.glob("*.md"))
        assert len(md_files) > 0

    def test_import_updates_manifest(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        CliRunner().invoke(main, ["--config", str(config_path), "import"])
        manifest_path = Path(cfg["importer"]["manifest_path"])
        assert manifest_path.exists()
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert len(data["entries"]) > 0

    def test_import_skips_duplicates(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        runner = CliRunner()
        runner.invoke(main, ["--config", str(config_path), "import"])
        result = runner.invoke(main, ["--config", str(config_path), "import"])
        assert result.exit_code == 0
        assert "skip" in result.output

    def test_import_count_in_output(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
        assert result.exit_code == 0
        assert "imported" in result.output

    def test_import_empty_dir(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
        assert result.exit_code == 0
        assert "No recognized export files found" in result.output

    def test_import_claude_export(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "claude_export.json")

        result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
        assert result.exit_code == 0
        raw_dir = Path(cfg["obsidian"]["vault_path"]) / "raw"
        assert len(list(raw_dir.glob("*.md"))) > 0

    def test_import_missing_imports_dir(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["importer"]["imports_dir"] = str(tmp_path / "nonexistent")
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
        assert result.exit_code != 0
        assert "not found" in result.output


class TestProcess:
    _mock_summary = (
        "## 핵심 요약\nTest summary.\n\n"
        "## 중요한 인사이트\n- Insight A\n\n"
        "## 장기 지식 후보\n- Topic A\n\n"
        "## Permanent Note 후보\n없음"
    )

    def test_process_creates_summary_notes(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = self._mock_summary
            MockProvider.return_value = mock_instance

            result = CliRunner().invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert result.exit_code == 0, result.output
        assert "[요약진행]" in result.output
        assert "summary LLM 처리중" in result.output
        assert "action item 추출중" in result.output
        assert "저장/로그 완료" in result.output
        summaries_dir = Path(cfg["obsidian"]["vault_path"]) / "summaries"
        assert len(list(summaries_dir.glob("*.md"))) > 0

    def test_process_summary_note_has_required_sections(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = self._mock_summary
            MockProvider.return_value = mock_instance

            CliRunner().invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        summaries_dir = Path(cfg["obsidian"]["vault_path"]) / "summaries"
        for md_file in summaries_dir.glob("*.md"):
            content = md_file.read_text(encoding="utf-8")
            assert "## 핵심 요약" in content
            assert "type: ai-chat-summary" in content

    def test_process_skips_existing_summaries(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        runner = CliRunner()
        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = self._mock_summary
            MockProvider.return_value = mock_instance

            runner.invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )
            first_call_count = mock_instance.complete.call_count

            result = runner.invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert result.exit_code == 0
        assert "No unprocessed raw chat notes found" in result.output
        assert mock_instance.complete.call_count == first_call_count

    def test_process_updates_raw_note_status_and_link_idempotently(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        runner = CliRunner()
        import_result = runner.invoke(main, ["--config", str(config_path), "import"])
        assert import_result.exit_code == 0, import_result.output

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = self._mock_summary
            MockProvider.return_value = mock_instance

            first_process = runner.invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )
            second_process = runner.invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert first_process.exit_code == 0, first_process.output
        assert second_process.exit_code == 0, second_process.output
        assert "No unprocessed raw chat notes found" in second_process.output

        raw_files = list((Path(cfg["obsidian"]["vault_path"]) / "raw").glob("*.md"))
        summary_files = list((Path(cfg["obsidian"]["vault_path"]) / "summaries").glob("*.md"))
        assert len(summary_files) == len(raw_files)

        raw_content = raw_files[0].read_text(encoding="utf-8")
        assert "status: processed" in raw_content
        assert "summary_note: '[[Python Tips - Summary]]'" in raw_content
        assert "processed_at:" in raw_content
        assert "sensitivity: low" in raw_content

    def test_process_requires_api_key(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process"],
            env={"OPENAI_API_KEY": ""},
        )
        assert result.exit_code != 0
        assert "OPENAI_API_KEY" in result.output

    def test_process_no_export_files(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process"],
            env={"OPENAI_API_KEY": "test-key"},
        )
        assert result.exit_code == 0
        assert "No unprocessed raw chat notes found" in result.output

    def test_process_missing_imports_dir(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["importer"]["imports_dir"] = str(tmp_path / "nonexistent")
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process"],
            env={"OPENAI_API_KEY": "test-key"},
        )
        assert result.exit_code == 0
        assert "No unprocessed raw chat notes found" in result.output

    def test_process_routes_sensitive_conversation_to_needs_review(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["privacy"] = {
            "skip_if_sensitive": True,
            "needs_review_dir": "needs_review",
            "sensitive_keywords": [],
        }
        config_path = _write_config(tmp_path, cfg)
        _write_sensitive_chatgpt_export(cfg)

        runner = CliRunner()
        import_result = runner.invoke(main, ["--config", str(config_path), "import"])
        assert import_result.exit_code == 0, import_result.output

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = self._mock_summary
            MockProvider.return_value = mock_instance

            result = runner.invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert result.exit_code == 0, result.output
        assert "needs review" in result.output
        assert "1 review-required" in result.output
        assert mock_instance.complete.call_count == 0

        review_files = list((Path(cfg["obsidian"]["vault_path"]) / "needs_review").glob("*.md"))
        assert len(review_files) == 1
        review_content = review_files[0].read_text(encoding="utf-8")
        assert "source_file:" in review_content
        assert "detected_sensitivity: high" in review_content
        assert "## Recommended Action" in review_content

        raw_files = list((Path(cfg["obsidian"]["vault_path"]) / "raw").glob("*.md"))
        raw_content = raw_files[0].read_text(encoding="utf-8")
        assert "status: needs_review" in raw_content
        assert "needs_review_note: '[[chatgpt_sensitive-001_needs_review]]'" in raw_content

    def test_process_routes_llm_failures_to_needs_review(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["privacy"] = {
            "skip_if_sensitive": True,
            "needs_review_dir": "needs_review",
            "sensitive_keywords": [],
        }
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.side_effect = RuntimeError("provider unavailable")
            MockProvider.return_value = mock_instance

            result = CliRunner().invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert result.exit_code == 0, result.output
        assert "2 failed" in result.output
        assert "0 review-required" in result.output
        review_files = list((Path(cfg["obsidian"]["vault_path"]) / "needs_review").glob("*.md"))
        assert len(review_files) == 2
        review_content = review_files[0].read_text(encoding="utf-8")
        assert "Processing failed: provider unavailable" in review_content

    def test_sensitive_conversation_is_masked_when_not_skipped(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["privacy"] = {
            "skip_if_sensitive": False,
            "needs_review_dir": "needs_review",
            "sensitive_keywords": [],
        }
        config_path = _write_config(tmp_path, cfg)
        _write_sensitive_chatgpt_export(cfg)
        import_result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
        assert import_result.exit_code == 0, import_result.output

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = self._mock_summary
            MockProvider.return_value = mock_instance

            result = CliRunner().invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert result.exit_code == 0, result.output
        prompt = mock_instance.complete.call_args.args[0]
        assert "myverylongsecretvalue123" not in prompt
        assert "***MASKED***" in prompt

    def test_process_reads_unprocessed_raw_notes_first(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        raw_note = _write_raw_chat_note(cfg, "chatgpt_raw_001.md")

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.side_effect = [
                self._mock_summary,
                '[{"text": "Review generated summary", "source": "user", "priority": "medium", "due_date": null}]',
                '{"project": "unknown", "area": "unknown", "tags": ["raw-chat"], "note_type": "summary", "permanent_candidate": false, "sensitivity": "low", "confidence": 0.8, "rationale": "Raw chat summary."}',
            ]
            MockProvider.return_value = mock_instance

            result = CliRunner().invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert result.exit_code == 0, result.output
        summaries_dir = Path(cfg["obsidian"]["vault_path"]) / "summaries"
        summary_files = list(summaries_dir.glob("*.md"))
        assert len(summary_files) == 1
        summary_content = summary_files[0].read_text(encoding="utf-8")
        assert "type: ai-chat-summary" in summary_content
        assert "- [ ] Review generated summary" in summary_content
        raw_content = raw_note.read_text(encoding="utf-8")
        assert "status: processed" in raw_content
        assert "summary_note: '[[Raw Chat chatgpt_raw_001 - Summary]]'" in raw_content

    def test_process_limit_applies_to_raw_notes(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _write_raw_chat_note(cfg, "chatgpt_raw_001.md")
        _write_raw_chat_note(cfg, "chatgpt_raw_002.md")

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process", "--limit", "1", "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        assert result.output.count("[would summarize]") == 1
        assert "Raw Chat chatgpt_raw_001" in result.output
        assert "Raw Chat chatgpt_raw_002" not in result.output


class TestProcessDryRun:
    """Tests for process --dry-run: no files written, correct preview output."""

    _mock_summary = (
        "## 핵심 요약\nTest summary.\n\n"
        "## 중요한 인사이트\n- Insight A\n\n"
        "## 장기 지식 후보\n- Topic A\n\n"
        "## Permanent Note 후보\n없음"
    )

    def test_dry_run_no_summary_files_written(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process", "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        summaries_dir = Path(cfg["obsidian"]["vault_path"]) / "summaries"
        assert not summaries_dir.exists() or list(summaries_dir.glob("*.md")) == []

    def test_dry_run_no_raw_note_updates(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture(cfg, "chatgpt_export.json")

        runner = CliRunner()
        runner.invoke(main, ["--config", str(config_path), "import"])
        raw_dir = Path(cfg["obsidian"]["vault_path"]) / "raw"
        raw_file = next(raw_dir.glob("*.md"))
        original_content = raw_file.read_text(encoding="utf-8")

        runner.invoke(main, ["--config", str(config_path), "process", "--dry-run"])

        assert raw_file.read_text(encoding="utf-8") == original_content

    def test_dry_run_no_report_written(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        vault_path = Path(cfg["obsidian"]["vault_path"])
        CliRunner().invoke(main, ["--config", str(config_path), "process", "--dry-run"])

        logs_dir = vault_path / "_Agent" / "logs"
        assert not logs_dir.exists() or list(logs_dir.glob("*.md")) == []

    def test_dry_run_shows_planned_summary_path(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process", "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        assert "would summarize" in result.output
        assert "Python Tips - Summary.md" in result.output

    def test_dry_run_shows_sensitivity_status(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process", "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        assert "sensitivity:" in result.output

    def test_dry_run_shows_review_planned_path_for_sensitive(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["privacy"] = {
            "skip_if_sensitive": True,
            "needs_review_dir": "needs_review",
            "sensitive_keywords": [],
        }
        config_path = _write_config(tmp_path, cfg)
        _write_sensitive_chatgpt_export(cfg)
        import_result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
        assert import_result.exit_code == 0, import_result.output

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process", "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        assert "would review" in result.output
        assert "_needs_review.md" in result.output

    def test_dry_run_no_needs_review_files_written(self, tmp_path):
        cfg = _make_config(tmp_path)
        cfg["privacy"] = {
            "skip_if_sensitive": True,
            "needs_review_dir": "needs_review",
            "sensitive_keywords": [],
        }
        config_path = _write_config(tmp_path, cfg)
        _write_sensitive_chatgpt_export(cfg)
        import_result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
        assert import_result.exit_code == 0, import_result.output

        CliRunner().invoke(
            main,
            ["--config", str(config_path), "process", "--dry-run"],
        )

        vault_path = Path(cfg["obsidian"]["vault_path"])
        review_dir = vault_path / "needs_review"
        assert not review_dir.exists() or list(review_dir.glob("*.md")) == []

    def test_dry_run_does_not_require_api_key(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process", "--dry-run"],
            env={"OPENAI_API_KEY": ""},
        )

        assert result.exit_code == 0, result.output

    def test_dry_run_shows_count_summary(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "process", "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        assert "No files written" in result.output

    def test_dry_run_no_llm_calls(self, tmp_path):
        cfg = _make_config(tmp_path)
        config_path = _write_config(tmp_path, cfg)
        _copy_fixture_and_import(cfg, config_path)

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = self._mock_summary
            MockProvider.return_value = mock_instance

            CliRunner().invoke(
                main,
                ["--config", str(config_path), "process", "--dry-run"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert MockProvider.call_count == 0


class TestSynthesizeDryRun:
    """Tests for synthesize --dry-run: shows source notes and planned path, no files written."""

    def _make_vault(self, tmp_path: Path) -> tuple[dict, Path]:
        cfg = _make_config(tmp_path)
        vault_path = Path(cfg["obsidian"]["vault_path"])
        notes_dir = vault_path / "notes"
        notes_dir.mkdir(parents=True)
        (notes_dir / "note_a.md").write_text(
            "---\ntitle: Note A\n---\n\nPython is a programming language.", encoding="utf-8"
        )
        cfg["search"] = {"allowed_dirs": ["notes"], "excluded_dirs": []}
        cfg["synthesize"] = {"syntheses_dir": "syntheses"}
        return cfg, vault_path

    def test_dry_run_no_synthesis_file_written(self, tmp_path):
        cfg, vault_path = self._make_vault(tmp_path)
        config_path = _write_config(tmp_path, cfg)

        CliRunner().invoke(
            main,
            ["--config", str(config_path), "synthesize", "--dry-run", "Python"],
            env={"OPENAI_API_KEY": "test-key"},
        )

        syntheses_dir = vault_path / "syntheses"
        assert not syntheses_dir.exists() or list(syntheses_dir.glob("*.md")) == []

    def test_dry_run_shows_source_notes(self, tmp_path):
        cfg, vault_path = self._make_vault(tmp_path)
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "synthesize", "--dry-run", "Python"],
            env={"OPENAI_API_KEY": "test-key"},
        )

        assert result.exit_code == 0, result.output
        assert "Note A" in result.output

    def test_dry_run_shows_planned_output_path(self, tmp_path):
        cfg, vault_path = self._make_vault(tmp_path)
        config_path = _write_config(tmp_path, cfg)

        result = CliRunner().invoke(
            main,
            ["--config", str(config_path), "synthesize", "--dry-run", "Python"],
            env={"OPENAI_API_KEY": "test-key"},
        )

        assert result.exit_code == 0, result.output
        assert "syntheses" in result.output

    def test_dry_run_no_llm_calls(self, tmp_path):
        cfg, vault_path = self._make_vault(tmp_path)
        config_path = _write_config(tmp_path, cfg)

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            MockProvider.return_value = mock_instance

            CliRunner().invoke(
                main,
                ["--config", str(config_path), "synthesize", "--dry-run", "Python"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert mock_instance.complete.call_count == 0
