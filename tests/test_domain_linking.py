from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path

import yaml

from secondbrain_agent.domain_linking import (
    apply_feedback,
    apply_link_decision,
    apply_policy,
    axes_from_config,
    backfill_linker_metadata_fields,
    build_domain_catalog,
    candidate_summary_notes,
    classify_note,
    parse_link_decision,
    read_note,
    review_categories,
    review_policy,
    sync_axis_fields_from_links,
    write_category_candidates,
)
from secondbrain_agent.llm import LLMProvider


class FakeProvider(LLMProvider):
    def __init__(self, response: dict | str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if isinstance(self.response, str):
            return self.response
        return json.dumps(self.response)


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


def test_build_domain_catalog_reads_project_and_area_notes(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(
        vault / "10_Projects" / "secondbrain.md",
        {"title": "secondbrain", "aliases": ["secondbrain-agent"]},
        "# secondbrain\n\nObsidian automation.",
    )
    _write_note(
        vault / "20_Areas" / "Knowledge Management.md",
        {"title": "Knowledge Management"},
        "# Knowledge Management\n\nPersonal knowledge systems.",
    )

    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])

    assert catalog.find("secondbrain", "project").wikilink == "[[10_Projects/secondbrain]]"
    assert catalog.find("[[20_Areas/Knowledge Management]]", "area").title == "Knowledge Management"


def test_build_domain_catalog_uses_configured_axes(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "50_Topics" / "LLM.md", {"title": "LLM"})
    axes = axes_from_config(
        {
            "axes": [
                {
                    "key": "topic",
                    "label": "Topics",
                    "dirs": ["50_Topics"],
                    "target_dir": "50_Topics",
                    "link_field": "topic_links",
                    "candidate_field": "candidate_topic",
                    "corrected_field": "corrected_topic",
                    "description": "Reusable subject matter.",
                }
            ]
        }
    )

    catalog = build_domain_catalog(vault, axes=axes)

    assert catalog.find("LLM", "topic").wikilink == "[[50_Topics/LLM]]"
    assert axes[0].candidate_field == "candidate_topic"


def test_classify_note_auto_links_existing_domains(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    project = _write_note(vault / "10_Projects" / "secondbrain.md", {"title": "secondbrain"})
    _write_note(vault / "20_Areas" / "Knowledge Management.md", {"title": "Knowledge Management"})
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {
            "type": "ai-chat-summary",
            "title": "Remote LLM setup",
            "project": "unknown",
            "area": "unknown",
        },
        "# Remote LLM setup\n\n## 프로젝트 연결\n\n- **Project:** unknown\n",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    provider = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.91,
                    "rationale": "Matches implementation work.",
                },
                {
                    "kind": "area",
                    "title": "Knowledge Management",
                    "confidence": 0.88,
                    "rationale": "KG automation.",
                },
            ],
            "new_categories": [],
            "rationale": "Strong existing match.",
        }
    )

    decision = classify_note(summary, catalog, provider, claude_provider=None)
    links = apply_link_decision(summary, decision, catalog)
    fm, body = read_note(summary)

    assert project.exists()
    assert decision.status == "linked"
    assert links == ["[[10_Projects/secondbrain]]", "[[20_Areas/Knowledge Management]]"]
    assert fm["classification_status"] == "linked"
    assert fm["project"] == "secondbrain"
    assert fm["area"] == "Knowledge Management"
    assert fm["project_links"] == ["[[10_Projects/secondbrain]]"]
    assert fm["area_links"] == ["[[20_Areas/Knowledge Management]]"]
    assert "### Projects" in body
    assert "[[20_Areas/Knowledge Management]]" in body


def test_classify_note_writes_linker_strategy_frontmatter(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "10_Projects" / "secondbrain.md", {"title": "secondbrain"})
    _write_note(vault / "20_Areas" / "Knowledge Management.md", {"title": "Knowledge Management"})
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {"type": "ai-chat-summary", "title": "Remote LLM setup"},
        "# Remote LLM setup\n\nBody",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    provider = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.91,
                    "rationale": "Matches implementation work.",
                },
                {
                    "kind": "area",
                    "title": "Knowledge Management",
                    "confidence": 0.88,
                    "rationale": "KG automation.",
                },
            ],
            "new_categories": [],
            "linker_strategy": {
                "abstraction_level": "architecture",
                "knowledge_role": "architecture_node",
                "salience": "high",
                "salience_reasons": ["Defines secondbrain architecture."],
                "narrative_axis": ["Secondbrain System"],
                "linker_mode": "architecture_linking",
                "relation_priors": ["depends_on", "implements", "invalid_relation"],
                "candidate_retrieval_policy": {
                    "use_project_overlap": True,
                    "use_area_overlap": False,
                    "use_tag_overlap": True,
                    "use_embedding_similarity": True,
                    "use_graph_neighbors": False,
                    "use_recency": True,
                    "max_candidates": 12,
                },
                "semantic_density": "hub",
                "max_auto_links": 6,
                "max_candidate_links": 14,
                "distinguishing_features": ["Architecture note, not command note."],
                "concept_abstraction_candidates": ["Agent tool separation"],
            },
            "rationale": "Strong existing match.",
        }
    )

    decision = classify_note(summary, catalog, provider, claude_provider=None)
    apply_link_decision(summary, decision, catalog)
    fm, _ = read_note(summary)

    assert decision.linker_strategy is not None
    assert fm["abstraction_level"] == "architecture"
    assert fm["knowledge_role"] == "architecture_node"
    assert fm["salience"] == "high"
    assert fm["narrative_axis"] == ["secondbrain-system"]
    assert fm["linker_mode"] == "architecture_linking"
    assert fm["relation_priors"] == ["depends_on", "implements"]
    assert fm["candidate_retrieval_policy"]["use_area_overlap"] is False
    assert fm["candidate_retrieval_policy"]["max_candidates"] == 12
    assert fm["semantic_density"] == "hub"
    assert fm["max_auto_links"] == 6
    assert fm["concept_abstraction_candidates"] == ["Agent tool separation"]
    assert "linker_strategy" in provider.prompts[0]
    assert "Do NOT create note-to-note links" in provider.prompts[0]


def test_parse_link_decision_normalizes_invalid_linker_strategy_values() -> None:
    decision = parse_link_decision(
        json.dumps(
            {
                "matches": [],
                "new_categories": [],
                "linker_strategy": {
                    "abstraction_level": "nonsense",
                    "knowledge_role": "bad-role",
                    "salience": "huge",
                    "linker_mode": "manual-review",
                    "relation_priors": ["supports", "bad"],
                    "semantic_density": "wide",
                    "max_auto_links": "4",
                    "max_candidate_links": "bad",
                },
                "rationale": "Bad enum values should normalize.",
            }
        )
    )

    assert decision.linker_strategy is not None
    assert decision.linker_strategy.abstraction_level == "summary"
    assert decision.linker_strategy.knowledge_role == "working_summary"
    assert decision.linker_strategy.salience == "medium"
    assert decision.linker_strategy.linker_mode == "manual_review"
    assert decision.linker_strategy.relation_priors == ["supports"]
    assert decision.linker_strategy.semantic_density == "medium"
    assert decision.linker_strategy.max_auto_links == 4
    assert decision.linker_strategy.max_candidate_links == 10


def test_classify_note_escalates_when_only_one_axis_is_confident(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "10_Projects" / "secondbrain.md", {"title": "secondbrain"})
    _write_note(vault / "20_Areas" / "Knowledge Management.md", {"title": "Knowledge Management"})
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {"type": "ai-chat-summary", "title": "Secondbrain KG"},
        "# Secondbrain KG\n\nBody",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    remote = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.91,
                    "rationale": "Project axis is clear.",
                }
            ],
            "new_categories": [],
            "rationale": "Only one axis found.",
        }
    )
    claude = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.93,
                    "rationale": "Active workstream.",
                },
                {
                    "kind": "area",
                    "title": "Knowledge Management",
                    "confidence": 0.9,
                    "rationale": "Knowledge graph domain.",
                },
            ],
            "new_categories": [],
            "rationale": "Projects and Areas are independent axes.",
        }
    )

    decision = classify_note(summary, catalog, remote, claude_provider=claude)

    assert decision.status == "linked"
    assert decision.method == "claude_escalated"
    assert {match.kind for match in decision.matches} == {"project", "area"}
    assert len(remote.prompts) == 1
    assert len(claude.prompts) == 1
    assert "Classification axes are not mutually exclusive" in remote.prompts[0]
    assert "REQUIRED AXIS COVERAGE CONTRACT" in remote.prompts[0]
    assert "You MUST return a classification result for EVERY configured axis key" in remote.prompts[0]
    assert "If any axis is absent" in remote.prompts[0]
    assert "your response\n    is invalid" in remote.prompts[0]
    assert "every summary note MUST include" in remote.prompts[0]
    assert '"candidate_field": "candidate_project"' in remote.prompts[0]


def test_classify_note_skips_claude_when_remote_confident_on_all_axes(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "10_Projects" / "secondbrain.md", {"title": "secondbrain"})
    _write_note(vault / "20_Areas" / "Knowledge Management.md", {"title": "Knowledge Management"})
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {"type": "ai-chat-summary", "title": "Secondbrain KG"},
        "# Secondbrain KG\n\nBody",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    remote = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.91,
                    "rationale": "Project axis is clear.",
                },
                {
                    "kind": "area",
                    "title": "Knowledge Management",
                    "confidence": 0.9,
                    "rationale": "Area axis is clear.",
                },
            ],
            "new_categories": [],
            "classification_gate": {
                "complexity": "moderate",
                "importance": "medium",
                "depth": "moderate",
                "enough_information": True,
                "ambiguity_level": "low",
                "requires_policy_judgment": False,
                "requires_new_domain_judgment": False,
                "escalate_to_claude": False,
                "rationale": "All axes are clear.",
            },
            "rationale": "Confident local classification.",
        }
    )
    claude = FakeProvider({"matches": [], "new_categories": [], "rationale": "Should not run."})

    decision = classify_note(summary, catalog, remote, claude_provider=claude)
    apply_link_decision(summary, decision, catalog)
    fm, _ = read_note(summary)

    assert decision.status == "linked"
    assert decision.method == "remote_auto"
    assert len(remote.prompts) == 1
    assert len(claude.prompts) == 0
    assert fm["classification_complexity"] == "moderate"
    assert fm["classification_depth"] == "moderate"
    assert fm["classification_escalate_to_claude"] is False


def test_classify_note_escalates_deep_high_importance_even_with_confident_axes(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "10_Projects" / "secondbrain.md", {"title": "secondbrain"})
    _write_note(vault / "20_Areas" / "Knowledge Management.md", {"title": "Knowledge Management"})
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {"type": "ai-chat-summary", "title": "Architecture decision"},
        "# Architecture decision\n\nDeep architecture note.",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    remote = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.93,
                    "rationale": "Project axis is clear.",
                },
                {
                    "kind": "area",
                    "title": "Knowledge Management",
                    "confidence": 0.92,
                    "rationale": "Area axis is clear.",
                },
            ],
            "new_categories": [],
            "classification_gate": {
                "complexity": "complex",
                "importance": "high",
                "depth": "deep",
                "enough_information": True,
                "ambiguity_level": "low",
                "requires_policy_judgment": True,
                "requires_new_domain_judgment": False,
                "escalate_to_claude": True,
                "rationale": "Deep architecture decision.",
            },
            "rationale": "Confident but important.",
        }
    )
    claude = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.94,
                    "rationale": "Confirmed project.",
                },
                {
                    "kind": "area",
                    "title": "Knowledge Management",
                    "confidence": 0.93,
                    "rationale": "Confirmed area.",
                },
            ],
            "new_categories": [],
            "classification_gate": {
                "complexity": "complex",
                "importance": "high",
                "depth": "deep",
                "enough_information": True,
                "ambiguity_level": "low",
                "requires_policy_judgment": True,
                "requires_new_domain_judgment": False,
                "escalate_to_claude": True,
                "rationale": "Escalated for policy quality.",
            },
            "rationale": "Escalated classification.",
        }
    )

    progress_events: list[tuple[str, int]] = []
    decision = classify_note(
        summary,
        catalog,
        remote,
        claude_provider=claude,
        progress_callback=lambda stage, percent: progress_events.append((stage, percent)),
    )

    assert decision.status == "linked"
    assert decision.method == "claude_escalated"
    assert len(claude.prompts) == 1
    assert decision.classification_gate is not None
    assert decision.classification_gate.importance == "high"
    assert ("노트 로드", 5) in progress_events
    assert ("local LLM 처리중", 30) in progress_events
    assert ("escalate 결정", 65) in progress_events
    assert ("claude 응답 대기중", 75) in progress_events
    assert ("claude 응답 완료", 90) in progress_events
    assert progress_events[-1] == ("결과 확정", 95)


def test_classify_note_skips_claude_for_shallow_low_importance_note(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "10_Projects" / "secondbrain.md", {"title": "secondbrain"})
    _write_note(vault / "20_Areas" / "Knowledge Management.md", {"title": "Knowledge Management"})
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {"type": "ai-chat-summary", "title": "Small command note"},
        "# Small command note\n\nOne simple command reminder.",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    remote = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.86,
                    "rationale": "Simple operational note for the project.",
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
                "rationale": "Too shallow for expensive escalation.",
            },
            "rationale": "Local classification is enough.",
        }
    )
    claude = FakeProvider({"matches": [], "new_categories": [], "rationale": "Should not run."})

    progress_events: list[tuple[str, int]] = []
    decision = classify_note(
        summary,
        catalog,
        remote,
        claude_provider=claude,
        progress_callback=lambda stage, percent: progress_events.append((stage, percent)),
    )

    assert decision.status == "linked"
    assert decision.method == "remote_gate_auto"
    assert len(claude.prompts) == 0
    assert "Local gate: Too shallow for expensive escalation." in decision.rationale
    assert "Missing classification axes: area." in decision.rationale
    assert ("local LLM 처리중", 30) in progress_events
    assert ("claude 응답 대기중", 75) not in progress_events
    assert progress_events[-1] == ("결과 확정", 95)


def test_classify_note_links_high_confidence_even_when_escalation_misses_axis(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "10_Projects" / "secondbrain.md", {"title": "secondbrain"})
    _write_note(vault / "20_Areas" / "Knowledge Management.md", {"title": "Knowledge Management"})
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {"type": "ai-chat-summary", "title": "Secondbrain KG"},
        "# Secondbrain KG\n\nBody",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    remote = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.92,
                    "rationale": "Project axis is clear.",
                }
            ],
            "new_categories": [],
            "rationale": "Only project is confidently classified.",
        }
    )
    claude = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.91,
                    "rationale": "Still a strong project match.",
                }
            ],
            "new_categories": [],
            "rationale": "Area is not clear.",
        }
    )

    decision = classify_note(summary, catalog, remote, claude_provider=claude)
    links = apply_link_decision(summary, decision, catalog)
    fm, body = read_note(summary)

    assert decision.status == "linked"
    assert decision.method == "claude_escalated"
    assert links == ["[[10_Projects/secondbrain]]"]
    assert fm["classification_status"] == "linked"
    assert fm["project"] == "secondbrain"
    assert fm["project_links"] == ["[[10_Projects/secondbrain]]"]
    assert fm["area_links"] == []
    assert "Missing classification axes: area." in fm["classification_rationale"]
    assert "### Areas\n- (none)" in body


def test_classify_note_handles_yaml_datetime_frontmatter(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "10_Projects" / "secondbrain.md", {"title": "secondbrain"})
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {
            "type": "ai-chat-summary",
            "title": "Dated note",
            "created": date(2026, 6, 20),
            "classified_at": datetime(2026, 6, 20, 12, 0, tzinfo=timezone.utc),
        },
        "# Dated note\n\nBody",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    provider = FakeProvider(
        {
            "matches": [
                {
                    "kind": "project",
                    "title": "secondbrain",
                    "confidence": 0.9,
                    "rationale": "Matches secondbrain.",
                }
            ],
            "new_categories": [],
            "rationale": "Dated metadata should be serializable.",
        }
    )

    decision = classify_note(summary, catalog, provider, claude_provider=None)

    assert decision.status == "linked"
    assert "2026-06-20" in provider.prompts[0]
    assert "2026-06-20T12:00:00+00:00" in provider.prompts[0]


def test_claude_high_confidence_new_categories_auto_create_domains_and_link(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {"type": "ai-chat-summary", "title": "Remote LLM setup"},
        "# Remote LLM setup\n\nBody",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    remote = FakeProvider({"matches": [], "new_categories": [], "rationale": "Unsure."})
    claude = FakeProvider(
        {
            "matches": [],
            "new_categories": [
                {
                    "kind": "project",
                    "title": "Remote LLM Infrastructure",
                    "confidence": 0.92,
                    "rationale": "Repeated infrastructure domain.",
                    "suggested_parent": "",
                },
                {
                    "kind": "area",
                    "title": "AI Operations",
                    "confidence": 0.91,
                    "rationale": "Ongoing operational knowledge domain.",
                    "suggested_parent": "",
                }
            ],
            "rationale": "Needs new domains on both axes.",
        }
    )

    decision = classify_note(
        summary,
        catalog,
        remote,
        claude_provider=claude,
        remote_escalate_min=0.0,
    )
    links = apply_link_decision(summary, decision, catalog, vault_path=vault)

    summary_fm, body = read_note(summary)

    assert decision.status == "linked"
    assert decision.method == "claude_auto_new_category"
    assert links == [
        "[[10_Projects/Remote-LLM-Infrastructure]]",
        "[[20_Areas/AI-Operations]]",
    ]
    assert (vault / "10_Projects" / "Remote-LLM-Infrastructure.md").exists()
    assert (vault / "20_Areas" / "AI-Operations.md").exists()
    assert summary_fm["classification_status"] == "linked"
    assert summary_fm["project"] == "Remote LLM Infrastructure"
    assert summary_fm["area"] == "AI Operations"
    assert summary_fm["project_links"] == ["[[10_Projects/Remote-LLM-Infrastructure]]"]
    assert summary_fm["area_links"] == ["[[20_Areas/AI-Operations]]"]
    assert "### Projects" in body
    assert "[[20_Areas/AI-Operations]]" in body


def test_claude_medium_confidence_new_category_writes_candidate_and_apply_feedback_approves(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "summary.md",
        {"type": "ai-chat-summary", "title": "Remote LLM setup"},
        "# Remote LLM setup\n\nBody",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])
    remote = FakeProvider({"matches": [], "new_categories": [], "rationale": "Unsure."})
    claude = FakeProvider(
        {
            "matches": [],
            "new_categories": [
                {
                    "kind": "project",
                    "title": "Remote LLM Infrastructure",
                    "confidence": 0.8,
                    "rationale": "Possible infrastructure domain.",
                    "suggested_parent": "",
                }
            ],
            "rationale": "Possible new project candidate.",
        }
    )

    decision = classify_note(
        summary,
        catalog,
        remote,
        claude_provider=claude,
        remote_escalate_min=0.0,
    )
    candidates_dir = vault / "00_Inbox" / "Category_Candidates"
    paths = write_category_candidates(vault, candidates_dir, summary, decision)
    assert decision.status == "candidate"
    assert paths[0].exists()

    fm, body = read_note(paths[0])
    assert "candidate_kind" not in fm
    assert "proposed_title" not in fm
    assert fm["candidate_project"] == "Remote LLM Infrastructure"
    assert fm["candidate_area"] is None
    assert fm["corrected_project"] is None
    assert fm["corrected_area"] is None
    fm["decision"] = "approve"
    paths[0].write_text(
        "---\n"
        + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True)
        + "---\n"
        + body,
        encoding="utf-8",
    )
    actions = apply_feedback(
        vault,
        candidates_dir,
        vault / "_Agent" / "Classification",
        catalog,
    )
    summary_fm, _ = read_note(summary)

    assert actions
    assert (vault / "10_Projects" / "Remote-LLM-Infrastructure.md").exists()
    assert summary_fm["project_links"] == ["[[10_Projects/Remote-LLM-Infrastructure]]"]


def test_candidate_summary_notes_skips_raw_and_already_classified(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "30_Resources" / "AI_Chat_Summaries" / "a.md", {"type": "ai-chat-summary"})
    _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "b.md",
        {"type": "ai-chat-summary", "classification_status": "linked"},
    )
    _write_note(vault / "00_Inbox" / "AI_Chats" / "Raw" / "raw.md", {"type": "ai-chat-raw"})

    notes = candidate_summary_notes(
        vault,
        target_dirs=["30_Resources", "00_Inbox"],
        excluded_dirs=["00_Inbox/AI_Chats/Raw"],
    )

    assert [p.name for p in notes] == ["a.md"]


def test_candidate_summary_notes_skips_classified_notes_missing_new_analysis_fields(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "linked.md",
        {"type": "ai-chat-summary", "classification_status": "linked"},
    )

    notes = candidate_summary_notes(
        vault,
        target_dirs=["30_Resources"],
        excluded_dirs=[],
    )

    assert notes == []


def test_backfill_linker_metadata_fields_adds_missing_retrieval_properties(
    tmp_path: Path,
) -> None:
    note = _write_note(
        tmp_path / "summary.md",
        {
            "type": "ai-chat-summary",
            "title": "Remote LLM Setup",
            "tags": ["ai-chat-summary", "remote-llm"],
            "project": "secondbrain",
            "area": "Knowledge Management",
        },
        "# Remote LLM Setup\n\n"
        "## 핵심 요약\nRemote LLM tunnel setup was discussed.\n\n"
        "## 중요한 인사이트\n- Decision: use local tunnel for remote inference.\n\n"
        "## 실행할 일\n- [ ] Verify tunnel health.\n\n"
        "## 장기 지식 후보\n- SSH tunnel endpoints should be stable for local tools.\n",
    )

    fields = backfill_linker_metadata_fields(note)
    fm, _ = read_note(note)

    assert "linker_summary" in fields
    assert fm["linker_summary"] == "Remote LLM tunnel setup was discussed."
    assert fm["key_claims"] == ["Decision: use local tunnel for remote inference."]
    assert fm["decisions"] == ["Decision: use local tunnel for remote inference."]
    assert fm["action_items"] == ["Verify tunnel health."]
    assert "remote-llm" in fm["concepts"]
    assert fm["has_decision"] is True
    assert fm["has_action_items"] is True


def test_sync_axis_fields_from_links_updates_stale_area_scalar(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "10_Projects" / "secondbrain.md", {"title": "secondbrain"})
    _write_note(vault / "20_Areas" / "Knowledge Management.md", {"title": "Knowledge Management"})
    summary = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "linked.md",
        {
            "type": "ai-chat-summary",
            "classification_status": "linked",
            "project": "unknown",
            "area": "unknown",
            "project_links": ["[[10_Projects/secondbrain]]"],
            "area_links": ["[[20_Areas/Knowledge Management]]"],
        },
        "# Linked\n",
    )
    catalog = build_domain_catalog(vault, ["10_Projects"], ["20_Areas"])

    updates = sync_axis_fields_from_links(summary, catalog)
    fm, _ = read_note(summary)

    assert updates == {"project": "secondbrain", "area": "Knowledge Management"}
    assert fm["project"] == "secondbrain"
    assert fm["area"] == "Knowledge Management"


def test_review_categories_writes_dashboard(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    candidate = _write_note(
        vault / "00_Inbox" / "Category_Candidates" / "New Domain.md",
        {
            "type": "category_candidate",
            "status": "pending",
            "candidate_project": "New Domain",
            "candidate_area": None,
            "confidence_project": 0.84,
        },
    )

    out = review_categories(
        vault,
        candidate.parent,
        vault / "_Agent" / "Reviews" / "Category Review.md",
    )

    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "[[00_Inbox/Category_Candidates/New Domain]]" in text
    assert "project: New Domain" in text


def test_review_policy_and_apply_policy(tmp_path: Path) -> None:
    classification_dir = tmp_path / "vault" / "_Agent" / "Classification"
    provider = FakeProvider(
        {
            "summary": "Raise remote threshold.",
            "suggested_policy": {"thresholds": {"remote_auto_link": 0.87}},
            "rationale": "Recent rejects increased.",
        }
    )

    review_path = review_policy(provider, classification_dir, {"thresholds": {"remote_auto_link": 0.82}})
    fm, body = read_note(review_path)
    fm["policy_decision"] = "approve"
    review_path.write_text(
        "---\n"
        + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True)
        + "---\n"
        + body,
        encoding="utf-8",
    )
    actions = apply_policy(classification_dir)

    assert actions
    policy = yaml.safe_load((classification_dir / "policy.yaml").read_text(encoding="utf-8"))
    assert policy["thresholds"]["remote_auto_link"] == 0.87
