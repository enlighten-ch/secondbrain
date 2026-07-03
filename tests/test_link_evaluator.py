from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import yaml
from click.testing import CliRunner

from secondbrain_agent.cli import main
from secondbrain_agent.event_bus import EventBusConfig, EvaluationEventBus
from secondbrain_agent.link_evaluator import (
    deterministic_precheck,
    evaluate_edge_deterministic,
    merge_latest_evaluations_into_snapshot,
    parse_link_evaluation_output,
    write_evaluation_events,
    write_link_evaluations,
)
from secondbrain_agent.linker import note_representation


def _write_note(path: Path, frontmatter: dict, body: str = "# Note\n\nBody") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        + yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True)
        + "---\n"
        + body,
        encoding="utf-8",
    )
    return path


def test_deterministic_precheck_flags_high_confidence_weak_evidence(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "concepts": ["remote-llm"]},
        "# Source\n\n## 핵심 요약\nRemote LLM tunnel operations.",
    )
    target = _write_note(
        vault / "summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "concepts": ["gardening"]},
        "# Target\n\n## 핵심 요약\nVegetable garden planning.",
    )
    edge = {
        "source": "summaries/source.md",
        "target": "summaries/target.md",
        "relation": "supports",
        "confidence": 0.91,
    }

    precheck = deterministic_precheck(
        edge,
        note_representation(source, vault),
        note_representation(target, vault),
    )

    assert precheck.status == "suspicious"
    assert "high confidence but weak deterministic evidence" in precheck.reasons


def test_deterministic_evaluation_scores_related_notes(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "project": "secondbrain",
            "area": "Knowledge Management",
            "concepts": ["linker", "knowledge-graph"],
            "salience": "high",
        },
        "# Source\n\n## 핵심 요약\nKnowledge graph linker design.",
    )
    target = _write_note(
        vault / "summaries" / "target.md",
        {
            "type": "ai-chat-summary",
            "title": "Target",
            "project": "secondbrain",
            "area": "Knowledge Management",
            "concepts": ["linker", "semantic-link"],
        },
        "# Target\n\n## 핵심 요약\nSemantic linker evaluation design.",
    )
    edge = {
        "source": "summaries/source.md",
        "target": "summaries/target.md",
        "relation": "extends",
        "confidence": 0.84,
    }

    evaluation = evaluate_edge_deterministic(
        edge,
        note_representation(source, vault),
        note_representation(target, vault),
    )

    assert evaluation.verdict in {"keep", "review"}
    assert evaluation.semantic_relatedness > 0.2
    assert evaluation.relation_precision >= 0.8
    assert evaluation.to_event()["overall_quality"] == round(evaluation.overall_quality, 3)


def test_parse_link_evaluation_output_normalizes_scores() -> None:
    edge = {
        "source": "a.md",
        "target": "b.md",
        "relation": "supports",
        "confidence": 0.86,
    }
    raw = json.dumps(
        {
            "semantic_relatedness": 0.9,
            "reasonableness": 0.8,
            "knowledge_utility": 0.7,
            "relation_precision": 0.6,
            "evidence_grounding": 0.5,
            "overall_quality": 1.4,
            "verdict": "invalid",
            "issues": ["broad relation"],
            "rationale": "Good semantic overlap.",
        }
    )

    evaluation = parse_link_evaluation_output(raw, edge)

    assert evaluation.overall_quality == 1.0
    assert evaluation.verdict == "keep"
    assert evaluation.issues == ["broad relation"]
    assert evaluation.generated_by == "evaluator_remote"


def test_write_evaluations_and_merge_snapshot(tmp_path: Path) -> None:
    graph_dir = tmp_path / "_Agent" / "Graph"
    graph_dir.mkdir(parents=True)
    edge = {
        "source": "a.md",
        "target": "b.md",
        "relation": "supports",
        "confidence": 0.86,
    }
    evaluation = parse_link_evaluation_output(
        json.dumps(
            {
                "semantic_relatedness": 0.9,
                "reasonableness": 0.8,
                "knowledge_utility": 0.7,
                "relation_precision": 0.6,
                "evidence_grounding": 0.5,
                "overall_quality": 0.76,
                "verdict": "keep",
                "rationale": "Useful relation.",
            }
        ),
        edge,
    )
    (graph_dir / "knowledge_graph.json").write_text(
        json.dumps(
            {
                "nodes": [],
                "edges": [
                    {
                        "source": "a.md",
                        "target": "b.md",
                        "relation": "supports",
                        "confidence": 0.86,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    write_link_evaluations(graph_dir, [evaluation])
    write_evaluation_events(graph_dir, [evaluation])
    merge_latest_evaluations_into_snapshot(graph_dir)

    assert (graph_dir / "link_evaluations.jsonl").exists()
    assert (graph_dir / "evaluation_events.jsonl").exists()
    snapshot = json.loads((graph_dir / "knowledge_graph.json").read_text(encoding="utf-8"))
    assert snapshot["edges"][0]["evaluation"]["overall_quality"] == 0.76
    assert snapshot["edges"][0]["evaluation"]["verdict"] == "keep"


def test_evaluate_links_cli_dry_run_does_not_write_graph_files(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(
        vault / "summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "project": "secondbrain",
            "concepts": ["linker"],
        },
        "# Source\n\n## 핵심 요약\nLinker graph evaluation.",
    )
    _write_note(
        vault / "summaries" / "target.md",
        {
            "type": "ai-chat-summary",
            "title": "Target",
            "project": "secondbrain",
            "concepts": ["linker"],
        },
        "# Target\n\n## 핵심 요약\nSemantic link quality.",
    )
    graph_dir = vault / "_Agent" / "Graph"
    graph_dir.mkdir(parents=True)
    (graph_dir / "semantic_edges.jsonl").write_text(
        json.dumps(
            {
                "source": "summaries/source.md",
                "target": "summaries/target.md",
                "relation": "supports",
                "confidence": 0.84,
                "strength": 0.84,
                "rationale": "Both describe linker evaluation.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "obsidian": {"vault_path": str(vault)},
                "llm": {"provider": "openai", "model": "gpt-4o-mini"},
                "linker": {"graph_dir": "_Agent/Graph"},
                "evaluator": {"use_llm": False, "event_bus": {"enabled": False}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(main, ["--config", str(config_path), "evaluate-links", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "[링크평가]" in result.output
    assert "Dry-run: graph evaluation files were not written." in result.output
    assert not (graph_dir / "link_evaluations.jsonl").exists()


def test_evaluate_links_cli_can_disable_llm_with_flag(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(
        vault / "summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "concepts": ["linker"]},
        "# Source\n\n## 핵심 요약\nLinker graph evaluation.",
    )
    _write_note(
        vault / "summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "concepts": ["linker"]},
        "# Target\n\n## 핵심 요약\nSemantic link quality.",
    )
    graph_dir = vault / "_Agent" / "Graph"
    graph_dir.mkdir(parents=True)
    (graph_dir / "semantic_edges.jsonl").write_text(
        json.dumps(
            {
                "source": "summaries/source.md",
                "target": "summaries/target.md",
                "relation": "supports",
                "confidence": 0.84,
                "strength": 0.84,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "obsidian": {"vault_path": str(vault)},
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "max_output_tokens": 1024,
                },
                "linker": {"graph_dir": "_Agent/Graph"},
                "evaluator": {"use_llm": True, "event_bus": {"enabled": False}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        main,
        ["--config", str(config_path), "evaluate-links", "--dry-run", "--no-llm"],
    )

    assert result.exit_code == 0, result.output
    assert "effective.use_llm: False" in result.output
    assert "[링크평가]" in result.output


def test_evaluation_event_bus_exposes_health_and_state() -> None:
    bus = EvaluationEventBus(EventBusConfig(port=18765))
    try:
        bus.start()
        bus.publish({"event": "evaluate_relation", "source": "a.md", "target": "b.md", "progress": 0.45})

        with urllib.request.urlopen("http://127.0.0.1:18765/health", timeout=3) as response:
            health = json.loads(response.read().decode("utf-8"))
        with urllib.request.urlopen("http://127.0.0.1:18765/state", timeout=3) as response:
            state = json.loads(response.read().decode("utf-8"))

        assert health["ok"] is True
        assert state["last_event"]["event"] == "evaluate_relation"
        assert state["last_event"]["source"] == "a.md"
    finally:
        bus.stop()
