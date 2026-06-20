from __future__ import annotations

import json
from pathlib import Path

import yaml

from secondbrain_agent.domain_linking import read_note
from secondbrain_agent.linker import (
    CandidateRetriever,
    apply_obsidian_links,
    link_note,
    note_representation,
    parse_linker_output,
    replace_related_notes_section,
    target_note_paths,
    write_graph_events,
    write_knowledge_graph_snapshot,
    write_link_candidates,
    write_link_review_dashboard,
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
                    "target": "[[30_Resources/AI_Chat_Summaries/target]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.84,
                    "rationale": "Strong support.",
                    "evidence": ["Shared architecture."],
                    "write_to_obsidian": True,
                    "graph_only": False,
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
        {"type": "ai-chat-summary", "title": "Target", "project": "secondbrain"},
    )
    provider = FakeProvider(
        {
            "links": [
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/target]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "extends",
                    "confidence": 0.72,
                    "rationale": "Target extends source.",
                    "evidence": [],
                    "write_to_obsidian": False,
                    "graph_only": False,
                }
            ],
            "rejected_candidates": [],
        }
    )

    result = link_note(source, vault, provider, note_paths=[source, target])

    assert result.candidate_links[0].relation == "extends"
    assert "source_note" in provider.prompts[0]
    assert "candidate_notes" in provider.prompts[0]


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
    provider = FakeProvider(
        {
            "links": [
                {
                    "target": "[[30_Resources/AI_Chat_Summaries/target]]",
                    "target_path": "30_Resources/AI_Chat_Summaries/target.md",
                    "relation": "supports",
                    "confidence": 0.91,
                    "rationale": "Strong support.",
                    "evidence": ["Shared architecture."],
                    "write_to_obsidian": True,
                    "graph_only": False,
                }
            ],
            "rejected_candidates": [],
        }
    )
    result = link_note(source, vault, provider, note_paths=[source, target], write_obsidian=True)
    graph_dir = vault / "_Agent" / "Graph"

    write_graph_events(graph_dir, result.links)
    write_graph_events(graph_dir, result.links)
    apply_obsidian_links(source, result.links)
    apply_obsidian_links(source, result.links)
    snapshot = write_knowledge_graph_snapshot(vault, graph_dir, [source, target])
    fm, body = read_note(source)

    assert len((graph_dir / "semantic_edges.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert snapshot.exists()
    assert len(fm["semantic_links"]) == 1
    assert body.count("[[30_Resources/AI_Chat_Summaries/target]]") == 1
    graph = json.loads(snapshot.read_text(encoding="utf-8"))
    assert graph["nodes"][0]["path"]
    assert graph["edges"][0]["relation"] == "supports"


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
            "rationale": "Old",
            "status": "linked",
        },
    )()

    updated = replace_related_notes_section(body, [link])

    assert updated.count("[[A]]") == 1
