from __future__ import annotations

import json
from pathlib import Path

import yaml

import secondbrain_agent.linker as linker_module
from secondbrain_agent.domain_linking import read_note
from secondbrain_agent.linker import (
    CandidateRetriever,
    RepresentationCache,
    apply_obsidian_links,
    link_note,
    mark_linking_completed,
    note_linking_completed,
    note_representation,
    parse_linker_output,
    project_graph_links_to_obsidian,
    replace_related_notes_section,
    target_note_paths,
    write_graph_events,
    write_knowledge_graph_snapshot,
    write_link_candidates,
    write_link_review_dashboard,
)
from secondbrain_agent.llm import LLMProvider


class FakeProvider(LLMProvider):
    def __init__(self, response: dict | str | list[dict | str]) -> None:
        self.responses = response if isinstance(response, list) else [response]
        self.prompts: list[str] = []
        self._index = 0

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        response = self.responses[min(self._index, len(self.responses) - 1)]
        self._index += 1
        if isinstance(response, str):
            return response
        return json.dumps(response)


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


def test_note_representation_extracts_linker_fields_and_sections(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    note = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "a.md",
        {
            "type": "ai-chat-summary",
            "title": "A",
            "project": "secondbrain",
            "tags": ["remote-llm"],
            "linker_summary": "Remote LLM setup summary.",
            "concepts": ["remote-llm"],
            "salience": "high",
        },
        "# A\n\n## 핵심 요약\nBody summary.\n\n## 중요한 인사이트\n- Insight one\n\n"
        "## 장기 지식 후보\n- Long term candidate\n\n## Permanent Note 후보\n없음\n",
    )

    rep = note_representation(note, vault)

    assert rep.path == "30_Resources/AI_Chat_Summaries/a.md"
    assert rep.title == "A"
    assert rep.summary == "Remote LLM setup summary."
    assert rep.insights == ["Insight one"]
    assert rep.long_term_knowledge_candidates == ["Long term candidate"]
    assert rep.metadata["project"] == "secondbrain"
    assert rep.metadata["concepts"] == ["remote-llm"]


def test_target_note_paths_excludes_raw_and_sensitive_by_default(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    good = _write_note(vault / "30_Resources" / "AI_Chat_Summaries" / "good.md", {"type": "ai-chat-summary"})
    _write_note(vault / "00_Inbox" / "AI_Chats" / "Raw" / "raw.md", {"type": "ai-chat-raw"})
    _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "secret.md",
        {"type": "ai-chat-summary", "sensitivity": "high"},
    )

    paths = target_note_paths(
        vault,
        target_dirs=["30_Resources/AI_Chat_Summaries", "00_Inbox/AI_Chats/Raw"],
    )

    assert paths == [good]


def test_candidate_retriever_scores_metadata_and_tag_overlap(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "project": "secondbrain",
            "area": "Knowledge Management",
            "tags": ["remote-llm", "agent"],
        },
    )
    related = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "related.md",
        {
            "type": "ai-chat-summary",
            "title": "Related",
            "project": "secondbrain",
            "area": "Knowledge Management",
            "tags": ["remote-llm"],
        },
    )
    unrelated = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "unrelated.md",
        {"type": "ai-chat-summary", "title": "Unrelated", "project": "other"},
    )

    candidates = CandidateRetriever(vault, [source, related, unrelated]).retrieve(source)

    assert candidates
    assert candidates[0].note.path == "30_Resources/AI_Chat_Summaries/related.md"
    assert candidates[0].retrieval_signals["metadata_overlap"] > 0
    assert candidates[0].retrieval_signals["tag_overlap"] > 0


def test_parse_linker_output_validates_relation_and_thresholds(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source_path = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    target_path = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    source = note_representation(source_path, vault)
    candidates = CandidateRetriever(vault, [source_path, target_path]).retrieve(source_path)
    raw = json.dumps(
        {
            "links": [
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.84,
                    "rationale": "Strong support.",
                    "evidence": ["Shared architecture."],
                },
                {
                    "target": "[[bad]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "bad_relation",
                    "confidence": 0.99,
                    "rationale": "Invalid relation.",
                },
            ],
            "rejected_candidates": [{"target": "[[x]]", "reason": "weak"}],
        }
    )

    links, rejected = parse_linker_output(
        raw,
        source,
        candidates,
        vault,
        allowed_relations=["supports"],
        auto_link_threshold=0.82,
        candidate_threshold=0.60,
        write_obsidian=True,
    )

    assert len(links) == 1
    assert links[0].status == "linked"
    assert links[0].target == "[[30_Resources/AI_Chat_Summaries/target|Target]]"
    assert links[0].write_to_obsidian is True
    assert rejected == [{"target": "[[x]]", "reason": "weak"}]


def test_link_note_builds_prompt_and_returns_candidate_status(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {
            "type": "ai-chat-summary",
            "title": "Target",
            "project": "secondbrain",
            "area": "Knowledge Management",
            "linker_summary": "Target compact summary.",
            "concepts": ["secondbrain"],
            "action_items": ["TARGET_ACTION_SHOULD_NOT_BE_SENT"],
            "classification_rationale": "TARGET_RATIONALE_SHOULD_NOT_BE_SENT",
        },
    )
    second_target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "second-target.md",
        {
            "type": "ai-chat-summary",
            "title": "Second Target",
            "project": "secondbrain",
            "area": "Knowledge Management",
            "linker_summary": "Second compact summary.",
            "concepts": ["knowledge-graph"],
        },
    )
    provider = FakeProvider(
        {
            "links": [
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "extends",
                    "confidence": 0.72,
                    "rationale": "Target extends source.",
                    "evidence": [],
                },
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/second-target.md",
                    "relation": "supports",
                    "confidence": 0.71,
                    "rationale": "Second target also supports source.",
                    "evidence": [],
                }
            ],
            "rejected_candidates": [],
        }
    )

    result = link_note(source, vault, provider, note_paths=[source, target, second_target])

    assert len(result.candidate_links) == 2
    assert {link.relation for link in result.candidate_links} == {"extends", "supports"}
    assert "source_note" in provider.prompts[0]
    assert "candidate_notes" in provider.prompts[0]
    assert "Return every useful semantic edge" in provider.prompts[0]
    assert "Do not stop after one link" in provider.prompts[0]
    assert "The combined number of links and rejected_candidates must equal" in provider.prompts[0]
    assert "write_to_obsidian" not in provider.prompts[0]
    assert "graph_only" not in provider.prompts[0]
    assert "Target compact summary." in provider.prompts[0]
    assert '"project": "secondbrain"' in provider.prompts[0]
    assert '"area": "Knowledge Management"' in provider.prompts[0]
    assert "TARGET_ACTION_SHOULD_NOT_BE_SENT" not in provider.prompts[0]
    assert "TARGET_RATIONALE_SHOULD_NOT_BE_SENT" not in provider.prompts[0]


def test_link_note_runs_coverage_pass_when_remote_returns_only_one_link(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    first = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "first.md",
        {
            "type": "ai-chat-summary",
            "title": "First",
            "project": "secondbrain",
            "linker_summary": "First related note.",
        },
    )
    second = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "second.md",
        {
            "type": "ai-chat-summary",
            "title": "Second",
            "project": "secondbrain",
            "linker_summary": "Second related note.",
        },
    )
    provider = FakeProvider(
        [
            {
                "links": [
                    {
                        "target_path": "30_Resources/AI_Chat_Summaries/first.md",
                        "relation": "supports",
                        "confidence": 0.91,
                        "rationale": "First supports source.",
                        "evidence": [],
                    }
                ],
                "rejected_candidates": [],
            },
            {
                "links": [
                    {
                        "target_path": "30_Resources/AI_Chat_Summaries/second.md",
                        "relation": "extends",
                        "confidence": 0.88,
                        "rationale": "Second extends source.",
                        "evidence": [],
                    }
                ],
                "rejected_candidates": [],
            },
        ]
    )

    result = link_note(
        source,
        vault,
        provider,
        note_paths=[source, first, second],
        write_obsidian=True,
    )

    assert len(provider.prompts) == 2
    assert "coverage_audit_for_missing_related_notes" in provider.prompts[1]
    assert len(result.linked) == 2
    assert {link.target_path for link in result.linked} == {
        "30_Resources/AI_Chat_Summaries/first.md",
        "30_Resources/AI_Chat_Summaries/second.md",
    }


def test_link_note_skips_coverage_when_every_candidate_is_accounted_for(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    first = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "first.md",
        {"type": "ai-chat-summary", "title": "First", "project": "secondbrain"},
    )
    second = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "second.md",
        {"type": "ai-chat-summary", "title": "Second", "project": "secondbrain"},
    )
    provider = FakeProvider(
        {
            "links": [
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/first.md",
                    "relation": "supports",
                    "confidence": 0.91,
                    "rationale": "First supports source.",
                    "evidence": [],
                }
            ],
            "rejected_candidates": [
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/second.md",
                    "reason": "Only broad topical overlap.",
                }
            ],
        }
    )

    result = link_note(
        source,
        vault,
        provider,
        note_paths=[source, first, second],
        write_obsidian=True,
    )

    assert len(provider.prompts) == 1
    assert len(result.linked) == 1
    assert result.rejected_candidates == [
        {
            "target": "",
            "target_path": "30_Resources/AI_Chat_Summaries/second.md",
            "reason": "Only broad topical overlap.",
        }
    ]


def test_link_note_trims_candidates_to_prompt_budget(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "project": "secondbrain",
            "tags": ["secondbrain"],
        },
    )
    targets = [
        _write_note(
            vault / "30_Resources" / "AI_Chat_Summaries" / f"target-{index}.md",
            {
                "type": "ai-chat-summary",
                "title": f"Target {index}",
                "project": "secondbrain",
                "tags": ["secondbrain"],
                "linker_summary": "Long candidate summary. " * 80,
            },
        )
        for index in range(6)
    ]
    provider = FakeProvider({"links": [], "rejected_candidates": []})

    result = link_note(
        source,
        vault,
        provider,
        note_paths=[source, *targets],
        max_candidates=6,
        max_prompt_chars=3500,
    )

    assert result.candidates_trimmed > 0
    assert len(result.candidates) < 6
    assert result.prompt_chars <= 3500
    assert len(provider.prompts[0]) <= 3500


def test_link_note_escalates_candidate_links_to_claude(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "project": "secondbrain",
            "salience": "high",
        },
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    primary = FakeProvider(
        {
            "links": [
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.72,
                    "rationale": "Possibly supports source.",
                    "evidence": [],
                }
            ],
            "rejected_candidates": [],
        }
    )
    claude = FakeProvider(
        {
            "links": [
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.91,
                    "rationale": "Claude confirms a strong support relation.",
                    "evidence": ["Shared implementation direction."],
                }
            ],
            "rejected_candidates": [],
        }
    )

    result = link_note(
        source,
        vault,
        primary,
        note_paths=[source, target],
        write_obsidian=True,
        claude_provider=claude,
        escalation_enabled=True,
    )

    assert result.escalated is True
    assert result.linked[0].generated_by == "linker_claude"
    assert result.linked[0].write_to_obsidian is True
    assert len(primary.prompts) == 1
    assert len(claude.prompts) == 1
    assert "remote_linker_output" in claude.prompts[0]
    assert "write_to_obsidian" not in claude.prompts[0]
    assert "graph_only" not in claude.prompts[0]


def test_link_note_does_not_escalate_strong_remote_link(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    primary = FakeProvider(
        {
            "links": [
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.91,
                    "rationale": "Strong support.",
                    "evidence": [],
                }
            ],
            "rejected_candidates": [],
        }
    )
    claude = FakeProvider({"links": [], "rejected_candidates": []})

    result = link_note(
        source,
        vault,
        primary,
        note_paths=[source, target],
        write_obsidian=True,
        claude_provider=claude,
        escalation_enabled=True,
    )

    assert result.escalated is False
    assert result.linked[0].generated_by == "linker_remote"
    assert len(claude.prompts) == 0


def test_link_note_skips_candidate_escalation_when_high_value_required(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "project": "secondbrain",
            "salience": "medium",
            "linker_mode": "semantic_similarity",
        },
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    primary = FakeProvider(
        {
            "links": [
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.81,
                    "rationale": "Potential support relation.",
                }
            ],
            "rejected_candidates": [],
        }
    )
    claude = FakeProvider({"links": [], "rejected_candidates": []})

    result = link_note(
        source,
        vault,
        primary,
        note_paths=[source, target],
        claude_provider=claude,
        escalation_enabled=True,
        candidate_requires_high_value=True,
        high_value_salience=["critical"],
        high_value_linker_modes=["architecture_linking", "decision_chain"],
        link_candidates_enabled=False,
    )

    assert result.escalated is False
    assert len(claude.prompts) == 0
    assert result.links[0].status == "graph_only"


def test_link_note_downgrades_candidates_when_disabled(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )

    result = link_note(
        source,
        vault,
        FakeProvider(
            {
                "links": [
                    {
                        "target": "[[30_Resources/AI_Chat_Summaries/target]]",
                        "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                        "relation": "supports",
                        "confidence": 0.72,
                        "rationale": "Possible support relation.",
                    }
                ],
                "rejected_candidates": [],
            }
        ),
        note_paths=[source, target],
        link_candidates_enabled=False,
    )

    assert not result.candidate_links
    assert result.links[0].status == "graph_only"
    assert result.links[0].graph_only is True


def test_supports_concept_candidate_is_auto_linked_when_candidates_disabled(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    concept = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "concept.md",
        {"type": "ai-chat-summary", "title": "Concept", "project": "secondbrain"},
    )

    result = link_note(
        source,
        vault,
        FakeProvider(
            {
                "links": [
                    {
                        "target_path": "30_Resources/AI_Chat_Summaries/concept.md",
                        "relation": "suppoers_concept",
                        "confidence": 0.61,
                        "rationale": "Concept supports the source.",
                    }
                ],
                "rejected_candidates": [],
            }
        ),
        note_paths=[source, concept],
        write_obsidian=True,
        link_candidates_enabled=False,
    )

    assert result.linked[0].relation == "supports_concept"
    assert result.linked[0].write_to_obsidian is True
    assert result.linked[0].graph_only is False


def test_relation_default_projects_non_weak_links_but_excludes_weak_similarity(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    analogy = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "analogy.md",
        {"type": "ai-chat-summary", "title": "Analogy", "project": "secondbrain"},
    )
    weak = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "weak.md",
        {"type": "ai-chat-summary", "title": "Weak", "project": "secondbrain"},
    )

    result = link_note(
        source,
        vault,
        FakeProvider(
            {
                "links": [
                    {
                        "target_path": "30_Resources/AI_Chat_Summaries/analogy.md",
                        "relation": "analogy",
                        "confidence": 0.61,
                        "rationale": "Useful analogy.",
                    },
                    {
                        "target_path": "30_Resources/AI_Chat_Summaries/weak.md",
                        "relation": "weak_semantic_similarity",
                        "confidence": 0.95,
                        "rationale": "Only weakly similar.",
                    },
                ],
                "rejected_candidates": [],
            }
        ),
        note_paths=[source, analogy, weak],
        write_obsidian=True,
        relation_auto_link_default_threshold=0.60,
        relation_auto_link_excluded=["weak_semantic_similarity"],
    )

    by_relation = {link.relation: link for link in result.links}
    assert by_relation["analogy"].write_to_obsidian is True
    assert by_relation["weak_semantic_similarity"].write_to_obsidian is False


def test_mark_linking_completed_writes_source_status(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    result = link_note(
        source,
        vault,
        FakeProvider(
            {
                "links": [
                    {
                        "target": "[[30_Resources/AI_Chat_Summaries/target]]",
                        "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                        "relation": "supports",
                        "confidence": 0.91,
                        "rationale": "Strong support.",
                    }
                ],
                "rejected_candidates": [],
            }
        ),
        note_paths=[source, target],
    )

    assert note_linking_completed(source) is False
    mark_linking_completed(source, result)
    fm, _ = read_note(source)

    assert note_linking_completed(source) is True
    assert fm["linking_status"] == "completed"
    assert fm["linking_method"] == "remote"
    assert fm["linking_link_count"] == 1


def test_link_note_reuses_representation_cache(tmp_path: Path, monkeypatch) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    original = linker_module.note_representation
    calls: list[Path] = []

    def counting_note_representation(path: Path, vault_path: Path):
        calls.append(path)
        return original(path, vault_path)

    monkeypatch.setattr(linker_module, "note_representation", counting_note_representation)
    provider = FakeProvider({"links": [], "rejected_candidates": []})
    cache = {}

    link_note(source, vault, provider, note_paths=[source, target], representation_cache=cache)
    link_note(target, vault, provider, note_paths=[source, target], representation_cache=cache)

    assert set(cache) == {source, target}
    assert calls.count(source) == 1
    assert calls.count(target) == 1


def test_representation_cache_respects_byte_budget(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    first = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "first.md",
        {"type": "ai-chat-summary", "title": "First", "project": "first"},
        "# First\n\n## 핵심 요약\n" + "A" * 1000,
    )
    second = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "second.md",
        {"type": "ai-chat-summary", "title": "Second", "project": "second"},
        "# Second\n\n## 핵심 요약\n" + "B" * 1000,
    )
    first_rep = note_representation(first, vault)
    second_rep = note_representation(second, vault)
    cache = RepresentationCache(max_bytes=1)

    cache[first] = first_rep
    assert len(cache) == 0

    cache = RepresentationCache(max_bytes=10_000)
    cache[first] = first_rep
    cache[second] = second_rep
    assert len(cache) == 2

    cache.max_bytes = 1_500
    cache[second] = second_rep
    assert len(cache) <= 1
    assert cache.current_bytes <= cache.max_bytes


def test_graph_writers_and_obsidian_projection_are_idempotent(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    second_target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "second-target.md",
        {"type": "ai-chat-summary", "title": "Second Target", "project": "secondbrain"},
    )
    provider = FakeProvider(
        {
            "links": [
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.91,
                    "rationale": "Strong support.",
                    "evidence": ["Shared architecture."],
                },
                {
                    "target_path": "30_Resources/AI_Chat_Summaries/second-target.md",
                    "relation": "extends",
                    "confidence": 0.9,
                    "rationale": "Second target extends source.",
                    "evidence": ["Related implementation detail."],
                }
            ],
            "rejected_candidates": [],
        }
    )
    result = link_note(source, vault, provider, note_paths=[source, target, second_target], write_obsidian=True)
    graph_dir = vault / "_Agent" / "Graph"

    write_graph_events(graph_dir, result.links)
    write_graph_events(graph_dir, result.links)
    apply_obsidian_links(source, result.links)
    apply_obsidian_links(source, result.links)
    snapshot = write_knowledge_graph_snapshot(vault, graph_dir, [source, target, second_target])
    fm, body = read_note(source)

    event_lines = (graph_dir / "semantic_edges.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(event_lines) == 2
    events = [json.loads(line) for line in event_lines]
    assert all(event["strength"] == event["confidence"] for event in events)
    assert snapshot.exists()
    assert len(fm["semantic_links"]) == 2
    assert fm["semantic_links"][0]["target"] == "[[30_Resources/AI_Chat_Summaries/target|Target]]"
    assert fm["related_links"] == [
        "[[30_Resources/AI_Chat_Summaries/target|Target]]",
        "[[30_Resources/AI_Chat_Summaries/second-target|Second Target]]",
    ]
    assert body.count("[[30_Resources/AI_Chat_Summaries/target|Target]]") == 1
    assert body.count("[[30_Resources/AI_Chat_Summaries/second-target|Second Target]]") == 1
    assert "confidence=0.91" in body
    assert "confidence=0.90" in body
    graph = json.loads(snapshot.read_text(encoding="utf-8"))
    assert graph["nodes"][0]["path"]
    assert graph["edges"][0]["relation"] == "supports"
    assert all(edge["strength"] == edge["confidence"] for edge in graph["edges"])


def test_project_graph_links_to_obsidian_writes_clickable_related_links(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    second_target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "second-target.md",
        {"type": "ai-chat-summary", "title": "Second Target", "project": "secondbrain"},
    )
    graph_dir = vault / "_Agent" / "Graph"
    write_graph_events(
        graph_dir,
        [
            linker_module.SemanticLink(
                source_path="30_Resources/AI_Chat_Summaries/source.md",
                target="[[old]]",
                target_path="30_Resources/AI_Chat_Summaries/target.md",
                relation="supports",
                confidence=0.91,
                rationale="Graph edge.",
                write_to_obsidian=False,
                graph_only=False,
                status="linked",
            ),
            linker_module.SemanticLink(
                source_path="30_Resources/AI_Chat_Summaries/source.md",
                target="[[old-second]]",
                target_path="30_Resources/AI_Chat_Summaries/second-target.md",
                relation="extends",
                confidence=0.9,
                rationale="Second graph edge.",
                write_to_obsidian=False,
                graph_only=False,
                status="linked",
            )
        ],
    )

    result = project_graph_links_to_obsidian(vault, graph_dir)
    fm, body = read_note(source)

    assert result == {"source_notes": 1, "projected_links": 2}
    assert fm["related_links"] == [
        "[[30_Resources/AI_Chat_Summaries/target|Target]]",
        "[[30_Resources/AI_Chat_Summaries/second-target|Second Target]]",
    ]
    assert fm["semantic_links"][0]["target"] == "[[30_Resources/AI_Chat_Summaries/target|Target]]"
    assert fm["semantic_links"][1]["target"] == "[[30_Resources/AI_Chat_Summaries/second-target|Second Target]]"
    assert "[[30_Resources/AI_Chat_Summaries/target|Target]]" in body
    assert "[[30_Resources/AI_Chat_Summaries/second-target|Second Target]]" in body
    assert "confidence=0.91" in body
    assert "confidence=0.90" in body
    assert target.exists()
    assert second_target.exists()


def test_project_graph_links_to_obsidian_projects_supports_concept_graph_only_edges(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    concept = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "concept.md",
        {"type": "ai-chat-summary", "title": "Concept", "project": "secondbrain"},
    )
    graph_dir = vault / "_Agent" / "Graph"
    write_graph_events(
        graph_dir,
        [
            linker_module.SemanticLink(
                source_path="30_Resources/AI_Chat_Summaries/source.md",
                target="[[old-concept]]",
                target_path="30_Resources/AI_Chat_Summaries/concept.md",
                relation="supports_concept",
                confidence=0.61,
                rationale="Graph-only concept support.",
                write_to_obsidian=False,
                graph_only=True,
                status="graph_only",
            )
        ],
    )

    result = project_graph_links_to_obsidian(vault, graph_dir)
    fm, body = read_note(source)

    assert result == {"source_notes": 1, "projected_links": 1}
    assert fm["related_links"] == ["[[30_Resources/AI_Chat_Summaries/concept|Concept]]"]
    assert fm["semantic_links"][0]["relation"] == "supports_concept"
    assert "[[30_Resources/AI_Chat_Summaries/concept|Concept]]" in body
    assert concept.exists()


def test_project_graph_links_to_obsidian_excludes_weak_similarity_with_default_threshold(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    analogy = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "analogy.md",
        {"type": "ai-chat-summary", "title": "Analogy", "project": "secondbrain"},
    )
    weak = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "weak.md",
        {"type": "ai-chat-summary", "title": "Weak", "project": "secondbrain"},
    )
    graph_dir = vault / "_Agent" / "Graph"
    write_graph_events(
        graph_dir,
        [
            linker_module.SemanticLink(
                source_path="30_Resources/AI_Chat_Summaries/source.md",
                target="[[analogy]]",
                target_path="30_Resources/AI_Chat_Summaries/analogy.md",
                relation="analogy",
                confidence=0.61,
                rationale="Useful analogy.",
                write_to_obsidian=False,
                graph_only=True,
                status="graph_only",
            ),
            linker_module.SemanticLink(
                source_path="30_Resources/AI_Chat_Summaries/source.md",
                target="[[weak]]",
                target_path="30_Resources/AI_Chat_Summaries/weak.md",
                relation="weak_semantic_similarity",
                confidence=0.95,
                rationale="Weak similarity.",
                write_to_obsidian=False,
                graph_only=True,
                status="graph_only",
            ),
        ],
    )

    result = project_graph_links_to_obsidian(
        vault,
        graph_dir,
        relation_auto_link_default_threshold=0.60,
        relation_auto_link_excluded=["weak_semantic_similarity"],
    )
    fm, body = read_note(source)

    assert result == {"source_notes": 1, "projected_links": 1}
    assert fm["related_links"] == ["[[30_Resources/AI_Chat_Summaries/analogy|Analogy]]"]
    assert "[[30_Resources/AI_Chat_Summaries/analogy|Analogy]]" in body
    assert "weak" not in body
    assert analogy.exists()
    assert weak.exists()


def test_project_graph_links_to_obsidian_prunes_existing_notes_without_graph_projection(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "semantic_links": [
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/low|Low]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/low.md",
                    "relation": "supports_concept",
                    "confidence": 0.60,
                    "rationale": "Old low-confidence projection.",
                    "status": "linked",
                }
            ],
            "related_links": ["[[30_Resources/AI_Chat_Summaries/low|Low]]"],
        },
        "# Source\n\n## 관련 노트\n\n"
        "- [[30_Resources/AI_Chat_Summaries/low|Low]] - supports_concept - confidence=0.60 - Old low-confidence projection.\n",
    )
    graph_dir = vault / "_Agent" / "Graph"
    graph_dir.mkdir(parents=True)
    (graph_dir / "semantic_edges.jsonl").write_text("", encoding="utf-8")

    result = project_graph_links_to_obsidian(
        vault,
        graph_dir,
        relation_auto_link_thresholds={},
        relation_auto_link_default_threshold=0.70,
        relation_auto_link_excluded=["weak_semantic_similarity"],
    )
    fm, body = read_note(source)

    assert result == {"source_notes": 1, "projected_links": 0}
    assert fm["semantic_links"] == []
    assert fm["related_links"] == []
    assert "## 관련 노트" not in body


def test_project_graph_links_to_obsidian_rechecks_old_linked_events_against_current_threshold(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source"},
    )
    low = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "low.md",
        {"type": "ai-chat-summary", "title": "Low"},
    )
    graph_dir = vault / "_Agent" / "Graph"
    write_graph_events(
        graph_dir,
        [
            linker_module.SemanticLink(
                source_path="30_Resources/AI_Chat_Summaries/source.md",
                target="[[low]]",
                target_path="30_Resources/AI_Chat_Summaries/low.md",
                relation="supports_concept",
                confidence=0.60,
                rationale="Old linked event below current threshold.",
                write_to_obsidian=True,
                graph_only=False,
                status="linked",
            )
        ],
    )

    result = project_graph_links_to_obsidian(
        vault,
        graph_dir,
        relation_auto_link_thresholds={},
        relation_auto_link_default_threshold=0.70,
        relation_auto_link_excluded=["weak_semantic_similarity"],
    )
    fm, body = read_note(source)

    assert result == {"source_notes": 0, "projected_links": 0}
    assert "semantic_links" not in fm
    assert "related_links" not in fm
    assert "## 관련 노트" not in body
    assert low.exists()


def test_apply_obsidian_links_regenerates_all_related_links_from_existing_semantic_links(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "semantic_links": [
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/first|First]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/first.md",
                    "relation": "supports",
                    "confidence": 0.91,
                    "rationale": "First support.",
                    "status": "linked",
                },
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/second|Second]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/second.md",
                    "relation": "extends",
                    "confidence": 0.88,
                    "rationale": "Second extension.",
                    "status": "linked",
                },
            ],
            "related_links": ["[[30_Resources/AI_Chat_Summaries/first|First]]"],
        },
        "# Source\n\n## 관련 노트\n\n- [[30_Resources/AI_Chat_Summaries/first|First]] - supports - First support.\n",
    )

    apply_obsidian_links(source, [])
    fm, body = read_note(source)

    assert fm["related_links"] == [
        "[[30_Resources/AI_Chat_Summaries/first|First]]",
        "[[30_Resources/AI_Chat_Summaries/second|Second]]",
    ]
    assert "[[30_Resources/AI_Chat_Summaries/first|First]]" in body
    assert "[[30_Resources/AI_Chat_Summaries/second|Second]]" in body
    assert "confidence=0.91" in body
    assert "confidence=0.88" in body


def test_apply_obsidian_links_normalizes_plain_target_to_wikilink(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "semantic_links": [
                {
                    "target": "Plain Target",
                    "target_path": "30_Resources/AI_Chat_Summaries/plain-target.md",
                    "relation": "supports",
                    "confidence": 0.91,
                    "rationale": "Plain target should become a wikilink.",
                    "status": "linked",
                },
            ],
            "related_links": ["Plain Target"],
        },
        "# Source\n",
    )

    apply_obsidian_links(source, [])
    fm, body = read_note(source)

    expected = "[[30_Resources/AI_Chat_Summaries/plain-target|Plain Target]]"
    assert fm["semantic_links"][0]["target"] == expected
    assert fm["related_links"] == [expected]
    assert f"- {expected} - supports - confidence=0.91" in body


def test_apply_obsidian_links_clears_stale_related_links_without_semantic_links(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "related_links": ["[[30_Resources/AI_Chat_Summaries/stale|Stale]]"],
        },
        "# Source\n\n## 관련 노트\n\n- [[30_Resources/AI_Chat_Summaries/stale|Stale]] - supports - confidence=0.91 - Stale.\n",
    )

    apply_obsidian_links(source, [])
    fm, body = read_note(source)

    assert fm["semantic_links"] == []
    assert fm["related_links"] == []
    assert "## 관련 노트" not in body


def test_related_notes_section_matches_related_links_for_duplicate_target_edges(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "semantic_links": [
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/target|Target]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.70,
                    "rationale": "Support rationale.",
                    "status": "linked",
                },
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/target|Target]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "extends",
                    "confidence": 0.82,
                    "rationale": "Extension rationale.",
                    "status": "linked",
                },
            ],
        },
    )

    apply_obsidian_links(
        source,
        [],
        relation_auto_link_default_threshold=0.70,
        relation_auto_link_excluded=["weak_semantic_similarity"],
    )
    fm, body = read_note(source)

    assert fm["related_links"] == ["[[30_Resources/AI_Chat_Summaries/target|Target]]"]
    assert body.count("[[30_Resources/AI_Chat_Summaries/target|Target]]") == 1
    assert "supports, extends" in body
    assert "confidence=0.82" in body
    assert "Extension rationale." in body


def test_apply_obsidian_links_prunes_excluded_existing_semantic_links(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "semantic_links": [
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/weak|Weak]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/weak.md",
                    "relation": "weak_semantic_similarity",
                    "confidence": 0.95,
                    "rationale": "Weak similarity.",
                    "status": "linked",
                },
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/analogy|Analogy]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/analogy.md",
                    "relation": "analogy",
                    "confidence": 0.70,
                    "rationale": "Useful analogy.",
                    "status": "linked",
                },
            ],
            "related_links": [
                "[[30_Resources/AI_Chat_Summaries/weak|Weak]]",
                "[[30_Resources/AI_Chat_Summaries/analogy|Analogy]]",
            ],
        },
        "# Source\n\n## 관련 노트\n\n"
        "- [[30_Resources/AI_Chat_Summaries/weak|Weak]] - weak_semantic_similarity - confidence=0.95 - Weak similarity.\n"
        "- [[30_Resources/AI_Chat_Summaries/analogy|Analogy]] - analogy - confidence=0.70 - Useful analogy.\n",
    )

    apply_obsidian_links(
        source,
        [],
        relation_auto_link_excluded=["weak_semantic_similarity"],
    )
    fm, body = read_note(source)

    assert [item["relation"] for item in fm["semantic_links"]] == ["analogy"]
    assert fm["related_links"] == ["[[30_Resources/AI_Chat_Summaries/analogy|Analogy]]"]
    assert "weak_semantic_similarity" not in body
    assert "Weak]]" not in body
    assert "Analogy]]" in body


def test_apply_obsidian_links_prunes_existing_links_below_current_threshold(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {
            "type": "ai-chat-summary",
            "title": "Source",
            "semantic_links": [
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/low|Low]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/low.md",
                    "relation": "analogy",
                    "confidence": 0.61,
                    "rationale": "Below current threshold.",
                    "status": "linked",
                },
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/high|High]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/high.md",
                    "relation": "analogy",
                    "confidence": 0.71,
                    "rationale": "Above current threshold.",
                    "status": "linked",
                },
            ],
            "related_links": [
                "[[30_Resources/AI_Chat_Summaries/low|Low]]",
                "[[30_Resources/AI_Chat_Summaries/high|High]]",
            ],
        },
        "# Source\n\n## 관련 노트\n\n"
        "- [[30_Resources/AI_Chat_Summaries/low|Low]] - analogy - confidence=0.61 - Below current threshold.\n"
        "- [[30_Resources/AI_Chat_Summaries/high|High]] - analogy - confidence=0.71 - Above current threshold.\n",
    )

    apply_obsidian_links(
        source,
        [],
        relation_auto_link_default_threshold=0.70,
        relation_auto_link_excluded=["weak_semantic_similarity"],
    )
    fm, body = read_note(source)

    assert [item["target_path"] for item in fm["semantic_links"]] == [
        "30_Resources/AI_Chat_Summaries/high.md"
    ]
    assert fm["related_links"] == ["[[30_Resources/AI_Chat_Summaries/high|High]]"]
    assert "Low]]" not in body
    assert "High]]" in body


def test_write_link_candidates_and_review_dashboard(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    source = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "source.md",
        {"type": "ai-chat-summary", "title": "Source", "project": "secondbrain"},
    )
    target = _write_note(
        vault / "30_Resources" / "AI_Chat_Summaries" / "target.md",
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    result = link_note(
        source,
        vault,
        FakeProvider(
            {
                "links": [
                    {
                        "target": "[[30_Resources/AI_Chat_Summaries/target]]",
                        "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                        "relation": "analogy",
                        "confidence": 0.7,
                        "rationale": "Analogous structure.",
                    }
                ],
                "rejected_candidates": [],
            }
        ),
        note_paths=[source, target],
    )
    candidates_dir = vault / "00_Inbox" / "Link_Candidates"

    paths = write_link_candidates(vault, candidates_dir, result.links)
    review = write_link_review_dashboard(vault, candidates_dir, vault / "_Agent" / "Reviews" / "Link Review.md")

    assert paths and paths[0].exists()
    fm, _ = read_note(paths[0])
    assert fm["type"] == "link_candidate"
    assert fm["relation"] == "analogy"
    assert review.exists()
    assert "Pending Link Candidates" in review.read_text(encoding="utf-8")


def test_replace_related_notes_section_appends_without_duplicates() -> None:
    body = "# Note\n\n## 관련 노트\n\n- [[A]] - supports - Old\n"
    link = type(
        "Link",
        (),
        {
            "target": "[[A]]",
            "relation": "supports",
            "confidence": 0.91,
            "rationale": "Old",
            "status": "linked",
        },
    )()

    updated = replace_related_notes_section(body, [link])

    assert updated.count("[[A]]") == 1
    assert "- [[A]] - supports - confidence=0.91 - Old" in updated
