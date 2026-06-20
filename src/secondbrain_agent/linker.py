"""Note-to-note semantic linker for the Second Brain vault."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from secondbrain_agent.domain_linking import read_note, write_note
from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.obsidian_writer import safe_filename


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```")
_H1_RE = re.compile(r"^#\s+(.+)", re.MULTILINE)
_H2_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)

ALLOWED_RELATIONS = {
    "supports",
    "extends",
    "contrasts",
    "implements",
    "depends_on",
    "duplicates",
    "summarizes",
    "example_of",
    "source_for",
    "context_for",
    "part_of",
    "enables",
    "updates_decision",
    "replaces",
    "follows_up",
    "precedes",
    "abstracted_into",
    "supports_concept",
    "analogy",
    "weak_semantic_similarity",
}

DEFAULT_TARGET_DIRS = [
    "30_Resources/AI_Chat_Summaries",
    "30_Resources/Syntheses",
    "40_Permanent/Candidates",
    "10_Projects",
    "20_Areas",
    "00_Inbox/Category_Candidates",
]
DEFAULT_EXCLUDED_DIRS = [
    "00_Inbox/AI_Chats/Raw",
    "00_Inbox/AI_Chats/Needs_Review",
    "_Agent",
    ".obsidian",
]


@dataclass(frozen=True)
class NoteRepresentation:
    path: str
    title: str
    note_type: str
    summary: str = ""
    insights: list[str] = field(default_factory=list)
    long_term_knowledge_candidates: list[str] = field(default_factory=list)
    permanent_note_candidates: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def prompt_payload(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "title": self.title,
            "type": self.note_type,
            "summary": self.summary,
            "insights": self.insights[:8],
            "long_term_knowledge_candidates": self.long_term_knowledge_candidates[:8],
            "permanent_note_candidates": self.permanent_note_candidates[:5],
            "metadata": _json_safe(self.metadata),
        }


@dataclass(frozen=True)
class CandidateNote:
    note: NoteRepresentation
    score: float
    retrieval_signals: dict[str, float]

    def prompt_payload(self) -> dict[str, Any]:
        payload = self.note.prompt_payload()
        payload["retrieval_signals"] = {
            key: round(value, 3) for key, value in self.retrieval_signals.items()
        }
        payload["candidate_score"] = round(self.score, 3)
        return payload


@dataclass(frozen=True)
class SemanticLink:
    source_path: str
    target: str
    target_path: str
    relation: str
    confidence: float
    rationale: str
    evidence: list[str] = field(default_factory=list)
    write_to_obsidian: bool = False
    graph_only: bool = True
    status: str = "graph_only"
    generated_by: str = "linker"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def edge_key(self) -> tuple[str, str, str]:
        return (self.source_path, self.target_path, self.relation)

    def to_frontmatter(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "target_path": self.target_path,
            "relation": self.relation,
            "confidence": round(self.confidence, 3),
            "rationale": self.rationale,
            "status": self.status,
            "generated_by": self.generated_by,
            "linked_at": self.created_at,
        }

    def to_event(self) -> dict[str, Any]:
        return {
            "source": self.source_path,
            "target": self.target_path,
            "target_link": self.target,
            "relation": self.relation,
            "confidence": round(self.confidence, 3),
            "rationale": self.rationale,
            "evidence": self.evidence,
            "write_to_obsidian": self.write_to_obsidian,
            "graph_only": self.graph_only,
            "status": self.status,
            "generated_by": self.generated_by,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class LinkCandidate:
    source_note: str
    target_note: str
    target_path: str
    relation: str
    confidence: float
    rationale: str
    evidence: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LinkerResult:
    source_note: NoteRepresentation
    candidates: list[CandidateNote]
    links: list[SemanticLink]
    rejected_candidates: list[dict[str, str]] = field(default_factory=list)

    @property
    def linked(self) -> list[SemanticLink]:
        return [link for link in self.links if link.status == "linked"]

    @property
    def candidate_links(self) -> list[SemanticLink]:
        return [link for link in self.links if link.status == "candidate"]


def target_note_paths(
    vault_path: Path,
    *,
    target_dirs: Iterable[str] | None = None,
    excluded_dirs: Iterable[str] | None = None,
    include_sensitive: bool = False,
) -> list[Path]:
    """Return linker-eligible note paths."""
    dirs = list(target_dirs or DEFAULT_TARGET_DIRS)
    excluded_parts = [Path(part).parts for part in (excluded_dirs or DEFAULT_EXCLUDED_DIRS)]
    paths: list[Path] = []
    for rel_dir in dirs:
        root = vault_path / rel_dir
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.md")):
            rel_parts = path.relative_to(vault_path).parts
            if any(rel_parts[: len(parts)] == parts for parts in excluded_parts):
                continue
            fm, _ = read_note(path)
            if not _is_eligible_frontmatter(fm, include_sensitive=include_sensitive):
                continue
            paths.append(path)
    return paths


def note_representation(path: Path, vault_path: Path) -> NoteRepresentation:
    fm, body = read_note(path)
    rel_path = str(path.relative_to(vault_path))
    sections = _sections(body)
    title = str(fm.get("title") or _extract_heading(body) or path.stem)
    summary = str(fm.get("linker_summary") or _first_section(sections, "핵심 요약") or "")
    metadata = {
        key: _json_safe(fm.get(key))
        for key in (
            "project",
            "area",
            "project_links",
            "area_links",
            "tags",
            "classification_status",
            "classification_confidence",
            "classification_rationale",
            "permanent_candidate",
            "sensitivity",
            "source",
            "created",
            "updated",
            "linker_summary",
            "key_claims",
            "decisions",
            "action_items",
            "concepts",
            "system_components",
            "temporal_context",
            "abstraction_level",
            "knowledge_role",
            "salience",
            "narrative_axis",
            "linker_mode",
            "relation_priors",
            "candidate_retrieval_policy",
            "semantic_density",
        )
        if key in fm
    }
    return NoteRepresentation(
        path=rel_path,
        title=title,
        note_type=str(fm.get("type") or "note"),
        summary=summary,
        insights=_section_bullets(sections, "중요한 인사이트"),
        long_term_knowledge_candidates=_frontmatter_or_section_list(
            fm,
            sections,
            "long_term_knowledge_candidates",
            "장기 지식 후보",
        ),
        permanent_note_candidates=_section_bullets(sections, "Permanent Note 후보"),
        metadata=metadata,
    )


class CandidateRetriever:
    """Deterministic retriever that narrows a source note to LLM-sized candidates."""

    def __init__(self, vault_path: Path, note_paths: Iterable[Path]) -> None:
        self.vault_path = vault_path
        self.note_paths = list(note_paths)

    def retrieve(self, source_path: Path, *, limit: int = 25) -> list[CandidateNote]:
        source = note_representation(source_path, self.vault_path)
        candidates: list[CandidateNote] = []
        for path in self.note_paths:
            if path == source_path:
                continue
            note = note_representation(path, self.vault_path)
            signals = {
                "metadata_overlap": _metadata_overlap(source.metadata, note.metadata),
                "tag_overlap": _tag_overlap(source.metadata, note.metadata),
                "graph_distance": _graph_signal(source.metadata, note.metadata),
                "recency_score": _recency_score(note.metadata),
                "salience_score": _salience_overlap(source.metadata, note.metadata),
            }
            score = (
                0.35 * signals["metadata_overlap"]
                + 0.25 * signals["tag_overlap"]
                + 0.20 * signals["graph_distance"]
                + 0.10 * signals["recency_score"]
                + 0.10 * signals["salience_score"]
            )
            if score <= 0:
                continue
            candidates.append(CandidateNote(note=note, score=score, retrieval_signals=signals))
        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates[:limit]

    def retrieve_by_embeddings(self, *_args: Any, **_kwargs: Any) -> list[CandidateNote]:
        """Embedding hook for later implementation."""
        return []


def link_note(
    source_path: Path,
    vault_path: Path,
    provider: LLMProvider,
    *,
    note_paths: Iterable[Path] | None = None,
    max_candidates: int = 25,
    auto_link_threshold: float = 0.82,
    candidate_threshold: float = 0.60,
    write_obsidian: bool = False,
    allowed_relations: Iterable[str] | None = None,
) -> LinkerResult:
    notes = list(note_paths) if note_paths is not None else target_note_paths(vault_path)
    source = note_representation(source_path, vault_path)
    candidates = CandidateRetriever(vault_path, notes).retrieve(
        source_path,
        limit=max_candidates,
    )
    prompt = build_linker_prompt(
        source,
        candidates,
        allowed_relations=allowed_relations or sorted(ALLOWED_RELATIONS),
    )
    raw = provider.complete(prompt)
    links, rejected = parse_linker_output(
        raw,
        source,
        candidates,
        vault_path,
        allowed_relations=allowed_relations or sorted(ALLOWED_RELATIONS),
        auto_link_threshold=auto_link_threshold,
        candidate_threshold=candidate_threshold,
        write_obsidian=write_obsidian,
    )
    return LinkerResult(source_note=source, candidates=candidates, links=links, rejected_candidates=rejected)


def build_linker_prompt(
    source: NoteRepresentation,
    candidates: list[CandidateNote],
    *,
    allowed_relations: Iterable[str],
) -> str:
    payload = {
        "source_note": source.prompt_payload(),
        "candidate_notes": [candidate.prompt_payload() for candidate in candidates],
        "allowed_relations": list(allowed_relations),
    }
    return (
        "You are the Secondbrain note-to-note semantic linker.\n"
        "Create semantic edges only between the source note and provided candidates.\n"
        "Do not create project_links or area_links. Classification owns those.\n"
        "Do not link raw chat notes. Do not invent target paths.\n"
        "Use pattern separation, pattern completion, spreading activation, "
        "episodic-to-semantic abstraction, narrative relevance, and temporal sequence.\n"
        "Return JSON only with keys 'links' and 'rejected_candidates'.\n"
        "Each link must include target, target_path, relation, confidence, rationale, "
        "evidence, write_to_obsidian, and graph_only.\n\n"
        f"{json.dumps(_json_safe(payload), ensure_ascii=False, indent=2)}"
    )


def parse_linker_output(
    raw: str,
    source: NoteRepresentation,
    candidates: list[CandidateNote],
    vault_path: Path,
    *,
    allowed_relations: Iterable[str],
    auto_link_threshold: float,
    candidate_threshold: float,
    write_obsidian: bool,
) -> tuple[list[SemanticLink], list[dict[str, str]]]:
    data = _extract_json(raw)
    allowed = set(allowed_relations)
    candidate_paths = {candidate.note.path: candidate.note for candidate in candidates}
    links: list[SemanticLink] = []
    for item in data.get("links", []) or []:
        if not isinstance(item, dict):
            continue
        target_path = str(item.get("target_path") or "").strip()
        if target_path not in candidate_paths:
            continue
        if not (vault_path / target_path).exists():
            continue
        if _is_raw_path_or_type(target_path, candidate_paths[target_path].note_type):
            continue
        relation = _normalize_relation(item.get("relation"))
        if relation not in allowed:
            continue
        confidence = _confidence(item.get("confidence"))
        rationale = str(item.get("rationale") or "").strip()
        if not rationale:
            continue
        if confidence >= auto_link_threshold:
            status = "linked"
            graph_only = False
            should_write = bool(write_obsidian and item.get("write_to_obsidian", True))
        elif confidence >= candidate_threshold:
            status = "candidate"
            graph_only = bool(item.get("graph_only", False))
            should_write = False
        else:
            status = "graph_only"
            graph_only = True
            should_write = False
        target = str(item.get("target") or _wikilink_for_path(target_path)).strip()
        links.append(
            SemanticLink(
                source_path=source.path,
                target=target,
                target_path=target_path,
                relation=relation,
                confidence=confidence,
                rationale=rationale,
                evidence=_string_list(item.get("evidence")),
                write_to_obsidian=should_write,
                graph_only=graph_only,
                status=status,
            )
        )
    rejected = []
    for item in data.get("rejected_candidates", []) or []:
        if isinstance(item, dict):
            rejected.append(
                {
                    "target": str(item.get("target") or ""),
                    "reason": str(item.get("reason") or ""),
                }
            )
    return _unique_links(links), rejected


def write_graph_events(graph_dir: Path, links: Iterable[SemanticLink], *, dry_run: bool = False) -> Path:
    path = graph_dir / "semantic_edges.jsonl"
    if dry_run:
        return path
    graph_dir.mkdir(parents=True, exist_ok=True)
    existing = _existing_edge_keys(path)
    with path.open("a", encoding="utf-8") as f:
        for link in links:
            if link.edge_key in existing:
                continue
            f.write(json.dumps(link.to_event(), ensure_ascii=False) + "\n")
            existing.add(link.edge_key)
    return path


def write_knowledge_graph_snapshot(
    vault_path: Path,
    graph_dir: Path,
    note_paths: Iterable[Path],
    links: Iterable[SemanticLink] | None = None,
    *,
    dry_run: bool = False,
) -> Path:
    path = graph_dir / "knowledge_graph.json"
    if dry_run:
        return path
    graph_dir.mkdir(parents=True, exist_ok=True)
    edge_events = _read_edge_events(graph_dir / "semantic_edges.jsonl")
    if links:
        edge_events.extend(link.to_event() for link in links)
    nodes = []
    for note_path in note_paths:
        rep = note_representation(note_path, vault_path)
        nodes.append(_graph_node(rep))
    snapshot = {
        "schema_version": "2026-06-21-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "nodes": nodes,
        "edges": [_graph_edge(event) for event in _dedupe_events(edge_events)],
    }
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def apply_obsidian_links(
    source_path: Path,
    links: Iterable[SemanticLink],
    *,
    dry_run: bool = False,
) -> list[SemanticLink]:
    writable = [link for link in links if link.status == "linked" and link.write_to_obsidian]
    if not writable:
        return []
    if dry_run:
        return writable
    fm, body = read_note(source_path)
    existing = fm.get("semantic_links") or []
    if not isinstance(existing, list):
        existing = []
    seen = {
        (
            str(item.get("target_path") or item.get("target") or ""),
            str(item.get("relation") or ""),
        )
        for item in existing
        if isinstance(item, dict)
    }
    for link in writable:
        key = (link.target_path, link.relation)
        if key in seen:
            continue
        existing.append(link.to_frontmatter())
        seen.add(key)
    fm["semantic_links"] = existing
    body = replace_related_notes_section(body, writable)
    write_note(source_path, fm, body)
    return writable


def replace_related_notes_section(body: str, links: Iterable[SemanticLink]) -> str:
    current = body.rstrip()
    items = [
        f"- {link.target} - {link.relation} - {link.rationale}"
        for link in links
        if link.status == "linked"
    ]
    if not items:
        return body
    section = "## 관련 노트\n\n" + "\n".join(items)
    pattern = re.compile(r"## 관련 노트\n[\s\S]*?(?=\n## |\Z)")
    if pattern.search(current):
        existing = pattern.search(current).group(0)
        existing_lines = set(line.strip() for line in existing.splitlines())
        merged = existing.rstrip()
        for item in items:
            if item.strip() not in existing_lines:
                merged += "\n" + item
        return pattern.sub(merged, current).rstrip() + "\n"
    return current + "\n\n" + section + "\n"


def write_link_candidates(
    vault_path: Path,
    candidates_dir: Path,
    links: Iterable[SemanticLink],
    *,
    dry_run: bool = False,
) -> list[Path]:
    paths = []
    for link in links:
        if link.status != "candidate":
            continue
        stem = safe_filename(f"{Path(link.source_path).stem}--{link.relation}--{Path(link.target_path).stem}")
        path = candidates_dir / f"{stem}.md"
        paths.append(path)
        if dry_run:
            continue
        if path.exists():
            continue
        candidates_dir.mkdir(parents=True, exist_ok=True)
        fm = {
            "type": "link_candidate",
            "status": "pending",
            "decision": "pending",
            "source_note": _wikilink_for_path(link.source_path),
            "target_note": link.target,
            "source_path": link.source_path,
            "target_path": link.target_path,
            "relation": link.relation,
            "confidence": round(link.confidence, 3),
            "rationale": link.rationale,
            "evidence": link.evidence,
            "created": datetime.now(timezone.utc).isoformat(),
        }
        body = (
            f"# Link Candidate - {Path(link.source_path).stem} -> {Path(link.target_path).stem}\n\n"
            "## Rationale\n\n"
            f"{link.rationale}\n\n"
            "## Decision\n\n"
            "Set `decision` to `approve`, `reject`, or `correct`.\n"
        )
        write_note(path, fm, body)
    return paths


def write_link_review_dashboard(vault_path: Path, candidates_dir: Path, review_path: Path) -> Path:
    review_path.parent.mkdir(parents=True, exist_ok=True)
    rel_candidates = candidates_dir.relative_to(vault_path)
    lines = [
        "---",
        "type: link_review_dashboard",
        f"updated: {datetime.now(timezone.utc).isoformat()}",
        "---",
        "",
        "# Link Review",
        "",
        "## Pending Link Candidates",
        "",
        "```dataview",
        "TABLE source_note, target_note, relation, confidence, decision",
        f'FROM "{rel_candidates}"',
        'WHERE type = "link_candidate" AND status = "pending"',
        "SORT confidence DESC",
        "```",
        "",
        "## Recent Semantic Links",
        "",
        "See `_Agent/Graph/semantic_edges.jsonl` and `_Agent/Graph/knowledge_graph.json`.",
        "",
    ]
    review_path.write_text("\n".join(lines), encoding="utf-8")
    return review_path


def apply_link_feedback(
    vault_path: Path,
    candidates_dir: Path,
    graph_dir: Path,
    *,
    dry_run: bool = False,
) -> list[str]:
    actions: list[str] = []
    if not candidates_dir.is_dir():
        return actions
    for path in sorted(candidates_dir.glob("*.md")):
        fm, body = read_note(path)
        if fm.get("type") != "link_candidate" or fm.get("status") != "pending":
            continue
        decision = str(fm.get("decision") or "pending").lower()
        if decision not in {"approve", "reject", "correct"}:
            continue
        if decision == "reject":
            actions.append(f"reject {path.name}")
            if not dry_run:
                fm["status"] = "rejected"
                fm["applied_at"] = datetime.now(timezone.utc).isoformat()
                write_note(path, fm, body)
            continue
        source_path = vault_path / str(fm.get("source_path") or "")
        if not source_path.exists():
            continue
        relation = str(fm.get("corrected_relation") or fm.get("relation") or "").strip()
        target_path = str(fm.get("corrected_target_path") or fm.get("target_path") or "").strip()
        target = str(fm.get("corrected_target_note") or fm.get("target_note") or _wikilink_for_path(target_path))
        link = SemanticLink(
            source_path=str(source_path.relative_to(vault_path)),
            target=target,
            target_path=target_path,
            relation=_normalize_relation(relation),
            confidence=_confidence(fm.get("confidence")),
            rationale=str(fm.get("rationale") or "Approved link candidate."),
            evidence=_string_list(fm.get("evidence")),
            write_to_obsidian=True,
            graph_only=False,
            status="linked",
        )
        actions.append(f"{decision} {path.name}")
        if dry_run:
            continue
        apply_obsidian_links(source_path, [link])
        write_graph_events(graph_dir, [link])
        fm["status"] = "approved" if decision == "approve" else "corrected"
        fm["applied_at"] = datetime.now(timezone.utc).isoformat()
        write_note(path, fm, body)
    return actions


def _is_eligible_frontmatter(frontmatter: dict[str, Any], *, include_sensitive: bool) -> bool:
    note_type = str(frontmatter.get("type") or "").strip().lower()
    if note_type == "ai-chat-raw":
        return False
    sensitivity = str(frontmatter.get("sensitivity") or "").strip().lower()
    if sensitivity == "high" and not include_sensitive:
        return False
    status = str(frontmatter.get("status") or "").strip().lower()
    if status in {"archived", "deleted"}:
        return False
    return True


def _sections(body: str) -> dict[str, str]:
    matches = list(_H2_RE.finditer(body))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        sections[match.group(1).strip()] = body[start:end].strip()
    return sections


def _first_section(sections: dict[str, str], title: str) -> str:
    return sections.get(title, "").strip()


def _section_bullets(sections: dict[str, str], title: str) -> list[str]:
    text = sections.get(title, "")
    result = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            result.append(stripped[2:].strip())
    return result or ([text.strip()] if text.strip() and text.strip() != "없음" else [])


def _frontmatter_or_section_list(
    frontmatter: dict[str, Any],
    sections: dict[str, str],
    key: str,
    section: str,
) -> list[str]:
    values = _string_list(frontmatter.get(key))
    return values if values else _section_bullets(sections, section)


def _extract_heading(body: str) -> str:
    match = _H1_RE.search(body)
    return match.group(1).strip() if match else ""


def _metadata_overlap(source: dict[str, Any], candidate: dict[str, Any]) -> float:
    keys = ("project", "area", "type", "abstraction_level", "knowledge_role")
    hits = 0
    possible = 0
    for key in keys:
        left = source.get(key)
        right = candidate.get(key)
        if left or right:
            possible += 1
            if left and right and str(left).lower() == str(right).lower():
                hits += 1
    for key in ("project_links", "area_links", "narrative_axis", "concepts"):
        left = set(_string_list(source.get(key)))
        right = set(_string_list(candidate.get(key)))
        if left or right:
            possible += 1
            if left & right:
                hits += 1
    return hits / possible if possible else 0.0


def _tag_overlap(source: dict[str, Any], candidate: dict[str, Any]) -> float:
    left = set(_string_list(source.get("tags")))
    right = set(_string_list(candidate.get("tags")))
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _graph_signal(source: dict[str, Any], candidate: dict[str, Any]) -> float:
    source_links = set(_string_list(source.get("project_links"))) | set(_string_list(source.get("area_links")))
    candidate_links = set(_string_list(candidate.get("project_links"))) | set(_string_list(candidate.get("area_links")))
    if source_links & candidate_links:
        return 1.0
    semantic_links = source.get("semantic_links")
    if isinstance(semantic_links, list):
        candidate_source = str(candidate.get("source") or "")
        for item in semantic_links:
            if isinstance(item, dict) and str(item.get("target") or "") == candidate_source:
                return 1.0
    return 0.0


def _recency_score(metadata: dict[str, Any]) -> float:
    dt = _parse_datetime(metadata.get("updated") or metadata.get("created"))
    if dt is None:
        return 0.0
    age_days = max(0, (datetime.now(timezone.utc) - dt).days)
    if age_days <= 7:
        return 1.0
    if age_days <= 30:
        return 0.5
    return 0.0


def _salience_overlap(source: dict[str, Any], candidate: dict[str, Any]) -> float:
    if source.get("salience") and source.get("salience") == candidate.get("salience"):
        return 1.0
    if candidate.get("salience") in {"high", "critical"}:
        return 0.5
    return 0.0


def _parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if not value:
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _extract_json(raw: str) -> dict[str, Any]:
    try:
        match = _JSON_BLOCK_RE.search(raw)
        payload = match.group(1) if match else raw.strip()
        data = json.loads(payload)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _normalize_relation(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        values = [value]
    result = []
    for item in values:
        text = str(item).strip()
        if text:
            result.append(text)
    return result


def _unique_links(links: Iterable[SemanticLink]) -> list[SemanticLink]:
    seen = set()
    result = []
    for link in links:
        if link.edge_key in seen:
            continue
        seen.add(link.edge_key)
        result.append(link)
    return result


def _wikilink_for_path(path: str) -> str:
    return f"[[{Path(path).with_suffix('')}]]"


def _is_raw_path_or_type(path: str, note_type: str) -> bool:
    return note_type == "ai-chat-raw" or Path(path).parts[:3] == ("00_Inbox", "AI_Chats", "Raw")


def _existing_edge_keys(path: Path) -> set[tuple[str, str, str]]:
    return {
        (str(event.get("source")), str(event.get("target")), str(event.get("relation")))
        for event in _read_edge_events(path)
    }


def _read_edge_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            events.append(data)
    return events


def _dedupe_events(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    result = []
    for event in events:
        key = (event.get("source"), event.get("target"), event.get("relation"))
        if key in seen:
            continue
        seen.add(key)
        result.append(event)
    return result


def _graph_node(rep: NoteRepresentation) -> dict[str, Any]:
    sensitivity = str(rep.metadata.get("sensitivity") or "").lower()
    return {
        "id": rep.path,
        "title": rep.title,
        "type": rep.note_type,
        "path": rep.path,
        "project": rep.metadata.get("project"),
        "area": rep.metadata.get("area"),
        "tags": _string_list(rep.metadata.get("tags")),
        "salience": rep.metadata.get("salience"),
        "semantic_density": rep.metadata.get("semantic_density"),
        "narrative_axis": _string_list(rep.metadata.get("narrative_axis")),
        "is_raw": rep.note_type == "ai-chat-raw",
        "is_sensitive": sensitivity == "high",
    }


def _graph_edge(event: dict[str, Any]) -> dict[str, Any]:
    source = str(event.get("source") or "")
    target = str(event.get("target") or "")
    relation = str(event.get("relation") or "")
    return {
        "id": f"{source}|{relation}|{target}",
        "source": source,
        "target": target,
        "relation": relation,
        "confidence": _confidence(event.get("confidence")),
        "status": event.get("status") or "graph_only",
        "write_to_obsidian": bool(event.get("write_to_obsidian")),
        "graph_only": bool(event.get("graph_only")),
        "rationale": event.get("rationale") or "",
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value
