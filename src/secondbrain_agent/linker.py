"""Note-to-note semantic linker for the Second Brain vault."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, MutableMapping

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
DEFAULT_LINKER_ESCALATION_HIGH_VALUE_MODES = {
    "architecture_linking",
    "decision_chain",
    "research_synthesis",
}
DEFAULT_RELATION_AUTO_LINK_THRESHOLDS = {
    "supports_concept": 0.60,
}
DEFAULT_RELATION_AUTO_LINK_DEFAULT_THRESHOLD = None
DEFAULT_RELATION_AUTO_LINK_EXCLUDED = {"weak_semantic_similarity"}
COMPLETED_LINKING_STATUSES = {"completed", "linked", "processed"}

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
LinkerProgressCallback = Callable[[str, int], None]


class RepresentationCache(MutableMapping[Path, "NoteRepresentation"]):
    """Bounded command-scoped cache for extracted note representations."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._items: OrderedDict[Path, NoteRepresentation] = OrderedDict()
        self._sizes: dict[Path, int] = {}
        self.current_bytes = 0

    @property
    def enabled(self) -> bool:
        return self.max_bytes > 0

    def __getitem__(self, key: Path) -> "NoteRepresentation":
        value = self._items[key]
        self._items.move_to_end(key)
        return value

    def __setitem__(self, key: Path, value: "NoteRepresentation") -> None:
        if not self.enabled:
            return
        size = _representation_cache_size(value)
        if size > self.max_bytes:
            self.pop(key, None)
            return
        if key in self._items:
            self.current_bytes -= self._sizes.get(key, 0)
            self._items.pop(key, None)
        self._items[key] = value
        self._sizes[key] = size
        self.current_bytes += size
        self._evict_to_budget()

    def __delitem__(self, key: Path) -> None:
        self._items.pop(key)
        self.current_bytes -= self._sizes.pop(key, 0)

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: Path, default: Any = None) -> Any:
        if key not in self._items:
            return default
        return self[key]

    def _evict_to_budget(self) -> None:
        while self.current_bytes > self.max_bytes and self._items:
            key, _ = self._items.popitem(last=False)
            self.current_bytes -= self._sizes.pop(key, 0)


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
        return self.source_prompt_payload()

    def source_prompt_payload(self) -> dict[str, Any]:
        metadata = self.metadata
        return {
            "path": self.path,
            "title": self.title,
            "type": self.note_type,
            "linker_summary": _truncate_text(self.summary, 900),
            "insights": _compact_list(self.insights, limit=6, max_chars=240),
            "key_claims": _compact_list(_string_list(metadata.get("key_claims")), limit=6, max_chars=240),
            "decisions": _compact_list(_string_list(metadata.get("decisions")), limit=5, max_chars=240),
            "long_term_knowledge_candidates": _compact_list(
                self.long_term_knowledge_candidates,
                limit=5,
                max_chars=260,
            ),
            "permanent_note_candidates": _compact_list(
                self.permanent_note_candidates,
                limit=3,
                max_chars=260,
            ),
            "concepts": _string_list(metadata.get("concepts"))[:12],
            "project": metadata.get("project"),
            "area": metadata.get("area"),
            "project_links": _string_list(metadata.get("project_links"))[:5],
            "area_links": _string_list(metadata.get("area_links"))[:5],
            "tags": _string_list(metadata.get("tags"))[:12],
            "abstraction_level": metadata.get("abstraction_level"),
            "knowledge_role": metadata.get("knowledge_role"),
            "salience": metadata.get("salience"),
            "linker_mode": metadata.get("linker_mode"),
            "semantic_density": metadata.get("semantic_density"),
        }

    def candidate_prompt_payload(self) -> dict[str, Any]:
        metadata = self.metadata
        return {
            "path": self.path,
            "title": self.title,
            "type": self.note_type,
            "linker_summary": _truncate_text(self.summary, 500),
            "concepts": _string_list(metadata.get("concepts"))[:10],
            "project": metadata.get("project"),
            "area": metadata.get("area"),
        }

@dataclass(frozen=True)
class CandidateNote:
    note: NoteRepresentation
    score: float
    retrieval_signals: dict[str, float]

    def prompt_payload(self) -> dict[str, Any]:
        payload = self.note.candidate_prompt_payload()
        payload["retrieval_signals"] = {
            key: round(value, 3) for key, value in self.retrieval_signals.items()
        }
        payload["candidate_score"] = round(self.score, 3)
        return payload


def _representation_cache_size(rep: NoteRepresentation) -> int:
    payload = {
        "path": rep.path,
        "title": rep.title,
        "type": rep.note_type,
        "summary": rep.summary,
        "insights": rep.insights,
        "long_term_knowledge_candidates": rep.long_term_knowledge_candidates,
        "permanent_note_candidates": rep.permanent_note_candidates,
        "metadata": _json_safe(rep.metadata),
    }
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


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
        strength = round(self.confidence, 3)
        return {
            "source": self.source_path,
            "target": self.target_path,
            "target_link": self.target,
            "relation": self.relation,
            "confidence": strength,
            "strength": strength,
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
    escalated: bool = False
    escalation_reason: str = ""
    prompt_chars: int = 0
    candidates_trimmed: int = 0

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
            "linking_status",
            "linking_processed_at",
            "linking_method",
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

    def __init__(
        self,
        vault_path: Path,
        note_paths: Iterable[Path],
        *,
        representation_cache: MutableMapping[Path, NoteRepresentation] | None = None,
    ) -> None:
        self.vault_path = vault_path
        self.note_paths = list(note_paths)
        self.representation_cache = representation_cache

    def retrieve(self, source_path: Path, *, limit: int = 25) -> list[CandidateNote]:
        source = self._note_representation(source_path)
        candidates: list[CandidateNote] = []
        for path in self.note_paths:
            if path == source_path:
                continue
            note = self._note_representation(path)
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

    def _note_representation(self, path: Path) -> NoteRepresentation:
        if self.representation_cache is None:
            return note_representation(path, self.vault_path)
        cached = self.representation_cache.get(path)
        if cached is None:
            cached = note_representation(path, self.vault_path)
            self.representation_cache[path] = cached
        return cached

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
    progress_callback: LinkerProgressCallback | None = None,
    representation_cache: MutableMapping[Path, NoteRepresentation] | None = None,
    claude_provider: LLMProvider | None = None,
    escalation_enabled: bool = False,
    escalate_on_candidate: bool = True,
    candidate_requires_high_value: bool = False,
    escalate_on_high_value_no_links: bool = True,
    high_value_linker_modes: Iterable[str] | None = None,
    high_value_salience: Iterable[str] | None = None,
    link_candidates_enabled: bool = True,
    max_prompt_chars: int | None = None,
    relation_auto_link_thresholds: dict[str, float] | None = None,
    relation_auto_link_default_threshold: float | None = None,
    relation_auto_link_excluded: Iterable[str] | None = None,
) -> LinkerResult:
    def progress(stage: str, percent: int) -> None:
        if progress_callback is not None:
            progress_callback(stage, percent)

    progress("노트 로드", 5)
    notes = list(note_paths) if note_paths is not None else target_note_paths(vault_path)
    if representation_cache is not None and source_path in representation_cache:
        source = representation_cache[source_path]
    else:
        source = note_representation(source_path, vault_path)
        if representation_cache is not None:
            representation_cache[source_path] = source
    progress("후보 검색중", 25)
    retrieved_candidates = CandidateRetriever(
        vault_path,
        notes,
        representation_cache=representation_cache,
    ).retrieve(
        source_path,
        limit=max_candidates,
    )
    progress("prompt 준비중", 45)
    prompt, candidates = build_linker_prompt_with_budget(
        source,
        retrieved_candidates,
        allowed_relations=allowed_relations or sorted(ALLOWED_RELATIONS),
        max_prompt_chars=max_prompt_chars,
    )
    candidates_trimmed = max(0, len(retrieved_candidates) - len(candidates))
    progress("remote LLM 응답 대기중", 65)
    raw = provider.complete(prompt)
    progress("응답 파싱중", 85)
    links, rejected = parse_linker_output(
        raw,
        source,
        candidates,
        vault_path,
        allowed_relations=allowed_relations or sorted(ALLOWED_RELATIONS),
        auto_link_threshold=auto_link_threshold,
        candidate_threshold=candidate_threshold,
        write_obsidian=write_obsidian,
        generated_by="linker_remote",
        candidate_links_enabled=True,
        relation_auto_link_thresholds=relation_auto_link_thresholds,
        relation_auto_link_default_threshold=relation_auto_link_default_threshold,
        relation_auto_link_excluded=relation_auto_link_excluded,
    )
    if _needs_link_coverage_pass(links, rejected, candidates):
        coverage_candidates = _coverage_candidates(candidates, links, rejected)
        if coverage_candidates:
            progress("관련 노트 coverage 확인중", 87)
            coverage_prompt = build_linker_coverage_prompt(
                source,
                coverage_candidates,
                existing_links=links,
                allowed_relations=allowed_relations or sorted(ALLOWED_RELATIONS),
            )
            coverage_raw = provider.complete(coverage_prompt)
            coverage_links, coverage_rejected = parse_linker_output(
                coverage_raw,
                source,
                coverage_candidates,
                vault_path,
                allowed_relations=allowed_relations or sorted(ALLOWED_RELATIONS),
                auto_link_threshold=auto_link_threshold,
                candidate_threshold=candidate_threshold,
                write_obsidian=write_obsidian,
                generated_by="linker_remote_coverage",
                candidate_links_enabled=True,
                relation_auto_link_thresholds=relation_auto_link_thresholds,
                relation_auto_link_default_threshold=relation_auto_link_default_threshold,
                relation_auto_link_excluded=relation_auto_link_excluded,
            )
            links = _merge_link_sets(links, coverage_links)
            rejected = _merge_rejected_candidates(rejected, coverage_rejected)
    escalated = False
    escalation_reason = ""
    should_escalate, escalation_reason = _should_escalate_linker(
        source,
        links,
        enabled=escalation_enabled and claude_provider is not None,
        escalate_on_candidate=escalate_on_candidate,
        candidate_requires_high_value=candidate_requires_high_value,
        escalate_on_high_value_no_links=escalate_on_high_value_no_links,
        high_value_linker_modes=high_value_linker_modes,
        high_value_salience=high_value_salience,
    )
    progress("Claude escalation 조건 확인", 88)
    if should_escalate and claude_provider is not None:
        escalation_prompt = build_linker_escalation_prompt(
            source,
            candidates,
            primary_links=links,
            rejected_candidates=rejected,
            allowed_relations=allowed_relations or sorted(ALLOWED_RELATIONS),
            escalation_reason=escalation_reason,
        )
        progress("claude 응답 대기중", 90)
        claude_raw = claude_provider.complete(escalation_prompt)
        progress("claude 응답 파싱중", 93)
        escalated_links, escalated_rejected = parse_linker_output(
            claude_raw,
            source,
            candidates,
            vault_path,
            allowed_relations=allowed_relations or sorted(ALLOWED_RELATIONS),
            auto_link_threshold=auto_link_threshold,
            candidate_threshold=candidate_threshold,
            write_obsidian=write_obsidian,
            generated_by="linker_claude",
            candidate_links_enabled=link_candidates_enabled,
            relation_auto_link_thresholds=relation_auto_link_thresholds,
            relation_auto_link_default_threshold=relation_auto_link_default_threshold,
            relation_auto_link_excluded=relation_auto_link_excluded,
        )
        if escalated_links or escalated_rejected:
            links = _merge_link_sets(links, escalated_links)
            rejected = escalated_rejected
            escalated = True
    if not link_candidates_enabled:
        links = _downgrade_candidate_links(
            links,
            write_obsidian=write_obsidian,
            relation_auto_link_thresholds=relation_auto_link_thresholds,
            relation_auto_link_default_threshold=relation_auto_link_default_threshold,
            relation_auto_link_excluded=relation_auto_link_excluded,
        )
    progress("결과 확정", 95)
    return LinkerResult(
        source_note=source,
        candidates=candidates,
        links=links,
        rejected_candidates=rejected,
        escalated=escalated,
        escalation_reason=escalation_reason if escalated else "",
        prompt_chars=len(prompt),
        candidates_trimmed=candidates_trimmed,
    )


def build_linker_prompt(
    source: NoteRepresentation,
    candidates: list[CandidateNote],
    *,
    allowed_relations: Iterable[str],
) -> str:
    payload = {
        "source_note": source.source_prompt_payload(),
        "candidate_notes": [candidate.prompt_payload() for candidate in candidates],
        "allowed_relations": list(allowed_relations),
    }
    return (
        "You are the Secondbrain note-to-note semantic linker.\n"
        "Create semantic edges only between the source note and provided candidates.\n"
        "You must evaluate every candidate note independently.\n"
        "For every candidate note, output exactly one of these decisions: "
        "a semantic edge in links, or a rejection in rejected_candidates.\n"
        "Return every useful semantic edge for the source note, not only the best one.\n"
        "Do not stop after one link when multiple candidates have distinct, useful relations.\n"
        "Do not cap the number of links. Do not suppress a valid related note just because "
        "another candidate is stronger or shares the same broad topic.\n"
        "Do not create project_links or area_links. Classification owns those.\n"
        "Do not link raw chat notes. Do not invent target paths.\n"
        "Use pattern separation, pattern completion, spreading activation, "
        "episodic-to-semantic abstraction, narrative relevance, and temporal sequence.\n"
        "Return JSON only with keys 'links' and 'rejected_candidates'.\n"
        "Each link must include target_path, relation, confidence, rationale, and evidence.\n"
        "Each rejected candidate must include target_path and reason.\n"
        "The combined number of links and rejected_candidates must equal the number of candidate_notes.\n"
        "Do not output write or visibility decisions. The agent decides status, "
        "Obsidian projection, and graph-only handling from config and thresholds.\n\n"
        f"{json.dumps(_json_safe(payload), ensure_ascii=False, indent=2)}"
    )


def build_linker_prompt_with_budget(
    source: NoteRepresentation,
    candidates: list[CandidateNote],
    *,
    allowed_relations: Iterable[str],
    max_prompt_chars: int | None,
) -> tuple[str, list[CandidateNote]]:
    selected = list(candidates)
    prompt = build_linker_prompt(source, selected, allowed_relations=allowed_relations)
    if max_prompt_chars is None or max_prompt_chars <= 0:
        return prompt, selected
    while len(prompt) > max_prompt_chars and selected:
        selected = selected[:-1]
        prompt = build_linker_prompt(source, selected, allowed_relations=allowed_relations)
    return prompt, selected


def build_linker_escalation_prompt(
    source: NoteRepresentation,
    candidates: list[CandidateNote],
    *,
    primary_links: list[SemanticLink],
    rejected_candidates: list[dict[str, str]],
    allowed_relations: Iterable[str],
    escalation_reason: str,
) -> str:
    payload = {
        "escalation_reason": escalation_reason,
        "source_note": source.source_prompt_payload(),
        "candidate_notes": [candidate.prompt_payload() for candidate in candidates],
        "remote_linker_output": {
            "links": [_link_reviewer_payload(link) for link in primary_links],
            "rejected_candidates": rejected_candidates,
        },
        "allowed_relations": list(allowed_relations),
    }
    return (
        "You are the Claude escalation reviewer for Secondbrain semantic linking.\n"
        "Review the remote linker's candidate edges and decide which edges are strong "
        "semantic links and which candidates should be rejected.\n"
        "Use only the provided source and candidate notes. Do not invent target paths.\n"
        "Prefer precision over recall. Keep links that are useful for a knowledge graph, "
        "not merely topical similarity.\n"
        "Evaluate every candidate independently. Return every useful confirmed edge, "
        "not only the best one.\n"
        "Do not cap the number of links. Do not suppress a valid related note just because "
        "another candidate is stronger or shares the same broad topic.\n"
        "Return JSON only with keys 'links' and 'rejected_candidates'.\n"
        "Each link must include target_path, relation, confidence, rationale, and evidence.\n"
        "Each rejected candidate must include target_path and reason.\n"
        "The combined number of links and rejected_candidates must equal the number of candidate_notes.\n"
        "Do not output write or visibility decisions. The agent decides status, "
        "Obsidian projection, and graph-only handling from config and thresholds.\n\n"
        f"{json.dumps(_json_safe(payload), ensure_ascii=False, indent=2)}"
    )


def build_linker_coverage_prompt(
    source: NoteRepresentation,
    candidates: list[CandidateNote],
    *,
    existing_links: list[SemanticLink],
    allowed_relations: Iterable[str],
) -> str:
    payload = {
        "task": "coverage_audit_for_missing_related_notes",
        "source_note": source.source_prompt_payload(),
        "candidate_notes": [candidate.prompt_payload() for candidate in candidates],
        "already_linked_edges": [_link_reviewer_payload(link) for link in existing_links],
        "allowed_relations": list(allowed_relations),
    }
    return (
        "You are auditing a previous Secondbrain linker response that returned too few related notes.\n"
        "The source note can have multiple useful related notes. Re-evaluate every candidate note.\n"
        "Return additional semantic edges that were missed. Do not repeat already_linked_edges.\n"
        "Do not choose a single best link. Include all candidates with a distinct useful relation.\n"
        "Reject candidates only when their relation is weak, redundant, or merely topical.\n"
        "Return JSON only with keys 'links' and 'rejected_candidates'.\n"
        "Each link must include target_path, relation, confidence, rationale, and evidence.\n"
        "Each rejected candidate should include target_path and reason.\n"
        "Every candidate_note in this coverage audit must appear either in links or rejected_candidates.\n"
        "Do not output write or visibility decisions. The agent decides status, "
        "Obsidian projection, and graph-only handling from config and thresholds.\n\n"
        f"{json.dumps(_json_safe(payload), ensure_ascii=False, indent=2)}"
    )


def _link_reviewer_payload(link: SemanticLink) -> dict[str, Any]:
    return {
        "target_path": link.target_path,
        "relation": link.relation,
        "confidence": link.confidence,
        "rationale": link.rationale,
        "evidence": link.evidence,
    }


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
    generated_by: str = "linker",
    candidate_links_enabled: bool = True,
    relation_auto_link_thresholds: dict[str, float] | None = None,
    relation_auto_link_default_threshold: float | None = None,
    relation_auto_link_excluded: Iterable[str] | None = None,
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
        relation_excluded = _relation_auto_link_excluded(relation, relation_auto_link_excluded)
        if (
            not relation_excluded
            and _relation_auto_link_allowed(
                relation,
                confidence,
                relation_auto_link_thresholds,
                relation_auto_link_default_threshold,
            )
        ):
            status = "linked"
            graph_only = False
            should_write = bool(write_obsidian)
        elif confidence >= auto_link_threshold:
            status = "linked"
            graph_only = False
            should_write = bool(write_obsidian) and not relation_excluded
        elif confidence >= candidate_threshold and candidate_links_enabled:
            status = "candidate"
            graph_only = False
            should_write = False
        else:
            status = "graph_only"
            graph_only = True
            should_write = False
        target = _wikilink_for_note(candidate_paths[target_path])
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
                generated_by=generated_by,
            )
        )
    rejected = []
    for item in data.get("rejected_candidates", []) or []:
        if isinstance(item, dict):
            rejected_item = {
                "target": str(item.get("target") or ""),
                "reason": str(item.get("reason") or ""),
            }
            target_path = str(item.get("target_path") or "")
            if target_path:
                rejected_item["target_path"] = target_path
            rejected.append(rejected_item)
    return _unique_links(links), rejected


def _needs_link_coverage_pass(
    links: list[SemanticLink],
    rejected_candidates: list[dict[str, str]],
    candidates: list[CandidateNote],
) -> bool:
    if not candidates:
        return False
    return bool(_coverage_candidates(candidates, links, rejected_candidates))


def _coverage_candidates(
    candidates: list[CandidateNote],
    links: list[SemanticLink],
    rejected_candidates: list[dict[str, str]],
) -> list[CandidateNote]:
    accounted_paths = {link.target_path for link in links}
    accounted_paths.update(
        str(item.get("target_path") or "").strip()
        for item in rejected_candidates
        if isinstance(item, dict)
    )
    accounted_paths.discard("")
    return [candidate for candidate in candidates if candidate.note.path not in accounted_paths]


def _merge_link_sets(
    primary: Iterable[SemanticLink],
    additional: Iterable[SemanticLink],
) -> list[SemanticLink]:
    merged = list(primary)
    by_key = {link.edge_key: index for index, link in enumerate(merged)}
    for link in additional:
        if link.edge_key in by_key:
            merged[by_key[link.edge_key]] = link
        else:
            by_key[link.edge_key] = len(merged)
            merged.append(link)
    return _unique_links(merged)


def _merge_rejected_candidates(
    primary: Iterable[dict[str, str]],
    additional: Iterable[dict[str, str]],
) -> list[dict[str, str]]:
    seen = set()
    merged = []
    for item in [*primary, *additional]:
        key = (str(item.get("target_path") or item.get("target") or ""), str(item.get("reason") or ""))
        if key in seen:
            continue
        seen.add(key)
        merged.append(dict(item))
    return merged


def _downgrade_candidate_links(
    links: Iterable[SemanticLink],
    *,
    write_obsidian: bool,
    relation_auto_link_thresholds: dict[str, float] | None,
    relation_auto_link_default_threshold: float | None,
    relation_auto_link_excluded: Iterable[str] | None,
) -> list[SemanticLink]:
    result: list[SemanticLink] = []
    for link in links:
        if link.status != "candidate":
            result.append(link)
            continue
        if _relation_auto_link_allowed(
            link.relation,
            link.confidence,
            relation_auto_link_thresholds,
            relation_auto_link_default_threshold,
        ):
            if _relation_auto_link_excluded(link.relation, relation_auto_link_excluded):
                result.append(link)
                continue
            result.append(
                SemanticLink(
                    source_path=link.source_path,
                    target=link.target,
                    target_path=link.target_path,
                    relation=link.relation,
                    confidence=link.confidence,
                    rationale=link.rationale,
                    evidence=link.evidence,
                    write_to_obsidian=bool(write_obsidian),
                    graph_only=False,
                    status="linked",
                    generated_by=link.generated_by,
                    created_at=link.created_at,
                )
            )
            continue
        result.append(
            SemanticLink(
                source_path=link.source_path,
                target=link.target,
                target_path=link.target_path,
                relation=link.relation,
                confidence=link.confidence,
                rationale=link.rationale,
                evidence=link.evidence,
                write_to_obsidian=False,
                graph_only=True,
                status="graph_only",
                generated_by=link.generated_by,
                created_at=link.created_at,
            )
        )
    return result


def note_linking_completed(path: Path) -> bool:
    fm, _ = read_note(path)
    status = str(fm.get("linking_status") or "").strip().lower()
    return status in COMPLETED_LINKING_STATUSES


def mark_linking_completed(
    source_path: Path,
    result: LinkerResult,
    *,
    dry_run: bool = False,
) -> None:
    if dry_run:
        return
    fm, body = read_note(source_path)
    fm["linking_status"] = "completed"
    fm["linking_processed_at"] = datetime.now(timezone.utc).isoformat()
    fm["linking_method"] = "remote_then_claude" if result.escalated else "remote"
    fm["linking_candidate_count"] = len(result.candidates)
    fm["linking_link_count"] = len(result.linked)
    fm["linking_review_candidate_count"] = len(result.candidate_links)
    fm["linking_graph_only_count"] = len(
        [link for link in result.links if link.status == "graph_only"]
    )
    if result.escalated:
        fm["linking_escalation_reason"] = result.escalation_reason
    write_note(source_path, fm, body)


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
    relation_auto_link_thresholds: dict[str, float] | None = None,
    relation_auto_link_default_threshold: float | None = None,
    relation_auto_link_excluded: Iterable[str] | None = None,
) -> list[SemanticLink]:
    writable = [link for link in links if link.status == "linked" and link.write_to_obsidian]
    if dry_run:
        return writable
    fm, body = read_note(source_path)
    existing = fm.get("semantic_links") or []
    if not isinstance(existing, list):
        existing = []
    had_related_links = bool(_string_list(fm.get("related_links")))
    had_related_section = "## 관련 노트" in body
    had_existing = bool(existing)
    existing = [
        item
        for item in existing
        if (
            isinstance(item, dict)
            and _frontmatter_link_projection_allowed(
                item,
                relation_auto_link_thresholds=relation_auto_link_thresholds,
                relation_auto_link_default_threshold=relation_auto_link_default_threshold,
                relation_auto_link_excluded=relation_auto_link_excluded,
            )
        )
    ]
    existing_links = _frontmatter_semantic_links(source_path, existing)
    existing = [link.to_frontmatter() for link in existing_links]
    if not writable and not existing and not had_existing and not had_related_links and not had_related_section:
        return []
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
    semantic_link_objects = _frontmatter_semantic_links(source_path, existing)
    fm["semantic_links"] = existing
    fm["related_links"] = _unique_strings(link.target for link in semantic_link_objects)
    body = replace_related_notes_section(body, semantic_link_objects)
    write_note(source_path, fm, body)
    return writable


def project_graph_links_to_obsidian(
    vault_path: Path,
    graph_dir: Path,
    *,
    dry_run: bool = False,
    relation_auto_link_thresholds: dict[str, float] | None = None,
    relation_auto_link_default_threshold: float | None = None,
    relation_auto_link_excluded: Iterable[str] | None = None,
) -> dict[str, int]:
    grouped: dict[Path, list[SemanticLink]] = {}
    for event in _read_edge_events(graph_dir / "semantic_edges.jsonl"):
        source_rel = str(event.get("source") or "").strip()
        target_rel = str(event.get("target") or "").strip()
        relation = _normalize_relation(event.get("relation"))
        if not source_rel or not target_rel or not relation:
            continue
        if _relation_auto_link_excluded(relation, relation_auto_link_excluded):
            continue
        confidence = _confidence(event.get("confidence"))
        if not _graph_event_projection_allowed(
            str(event.get("status") or ""),
            relation,
            confidence,
            relation_auto_link_thresholds=relation_auto_link_thresholds,
            relation_auto_link_default_threshold=relation_auto_link_default_threshold,
        ):
            continue
        source_path = vault_path / source_rel
        target_path = vault_path / target_rel
        if not source_path.exists() or not target_path.exists():
            continue
        target_note = note_representation(target_path, vault_path)
        link = SemanticLink(
            source_path=source_rel,
            target=_wikilink_for_note(target_note),
            target_path=target_rel,
            relation=relation,
            confidence=confidence,
            rationale=str(event.get("rationale") or "Projected from semantic graph."),
            evidence=_string_list(event.get("evidence")),
            write_to_obsidian=True,
            graph_only=False,
            status="linked",
            generated_by=str(event.get("generated_by") or "linker_graph_projection"),
            created_at=str(event.get("created_at") or datetime.now(timezone.utc).isoformat()),
        )
        grouped.setdefault(source_path, []).append(link)
    projected_links = 0
    source_paths = set(grouped)
    for source_path, links in grouped.items():
        projected_links += len(
            apply_obsidian_links(
                source_path,
                links,
                dry_run=dry_run,
                relation_auto_link_thresholds=relation_auto_link_thresholds,
                relation_auto_link_default_threshold=relation_auto_link_default_threshold,
                relation_auto_link_excluded=relation_auto_link_excluded,
            )
        )
    for source_path in _notes_with_agent_related_links(vault_path):
        if source_path in source_paths:
            continue
        source_paths.add(source_path)
        projected_links += len(
            apply_obsidian_links(
                source_path,
                [],
                dry_run=dry_run,
                relation_auto_link_thresholds=relation_auto_link_thresholds,
                relation_auto_link_default_threshold=relation_auto_link_default_threshold,
                relation_auto_link_excluded=relation_auto_link_excluded,
            )
        )
    return {
        "source_notes": len(source_paths),
        "projected_links": projected_links,
    }


def replace_related_notes_section(body: str, links: Iterable[SemanticLink]) -> str:
    current = body.rstrip()
    items = _related_note_section_items(links)
    pattern = re.compile(r"## 관련 노트\n[\s\S]*?(?=\n## |\Z)")
    if not items:
        if pattern.search(current):
            return pattern.sub("", current).rstrip() + "\n"
        return body
    section = "## 관련 노트\n\n" + "\n".join(items)
    if pattern.search(current):
        return pattern.sub(section, current).rstrip() + "\n"
    return current + "\n\n" + section + "\n"


def _related_note_section_items(links: Iterable[SemanticLink]) -> list[str]:
    by_target: dict[str, dict[str, Any]] = {}
    for link in links:
        if link.status != "linked":
            continue
        item = by_target.setdefault(
            link.target,
            {
                "target": link.target,
                "relations": [],
                "confidence": link.confidence,
                "rationale": link.rationale,
            },
        )
        if link.relation not in item["relations"]:
            item["relations"].append(link.relation)
        if link.confidence > item["confidence"]:
            item["confidence"] = link.confidence
            item["rationale"] = link.rationale
    return [
        (
            f"- {item['target']} - {', '.join(item['relations'])} - "
            f"confidence={item['confidence']:.2f} - {item['rationale']}"
        )
        for item in by_target.values()
    ]


def _notes_with_agent_related_links(vault_path: Path) -> list[Path]:
    paths: list[Path] = []
    for path in vault_path.rglob("*.md"):
        rel_parts = path.relative_to(vault_path).parts
        if any(part in {".obsidian", "_Agent"} for part in rel_parts):
            continue
        try:
            fm, body = read_note(path)
        except Exception:
            continue
        semantic_links = fm.get("semantic_links")
        related_links = _string_list(fm.get("related_links"))
        if (
            (isinstance(semantic_links, list) and semantic_links)
            or related_links
            or "## 관련 노트" in body
        ):
            paths.append(path)
    return paths


def _frontmatter_semantic_links(
    source_path: Path,
    entries: Iterable[Any],
) -> list[SemanticLink]:
    links: list[SemanticLink] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "linked").strip().lower()
        if status != "linked":
            continue
        relation = _normalize_relation(item.get("relation"))
        if not relation:
            continue
        target_path = str(item.get("target_path") or "").strip()
        target = str(item.get("target") or "").strip()
        if target_path:
            target = _normalized_target_wikilink(target_path, target)
        if not target:
            continue
        links.append(
            SemanticLink(
                source_path=str(source_path),
                target=target,
                target_path=target_path,
                relation=relation,
                confidence=_confidence(item.get("confidence")),
                rationale=str(item.get("rationale") or ""),
                write_to_obsidian=True,
                graph_only=False,
                status="linked",
                generated_by=str(item.get("generated_by") or "linker_frontmatter_projection"),
                created_at=str(item.get("linked_at") or datetime.now(timezone.utc).isoformat()),
            )
        )
    return _unique_links(links)


def _normalized_target_wikilink(target_path: str, target: str = "") -> str:
    if target.startswith("[[") and target.endswith("]]"):
        return target
    alias = target or Path(target_path).stem
    return _wikilink_for_path(target_path, alias)


def _frontmatter_link_projection_allowed(
    item: dict[str, Any],
    *,
    relation_auto_link_thresholds: dict[str, float] | None,
    relation_auto_link_default_threshold: float | None,
    relation_auto_link_excluded: Iterable[str] | None,
) -> bool:
    status = str(item.get("status") or "linked").strip().lower()
    if status != "linked":
        return False
    relation = _normalize_relation(item.get("relation"))
    if not relation:
        return False
    if _relation_auto_link_excluded(relation, relation_auto_link_excluded):
        return False
    if relation_auto_link_thresholds is None and relation_auto_link_default_threshold is None:
        return True
    confidence = _confidence(item.get("confidence"))
    return _relation_auto_link_allowed(
        relation,
        confidence,
        relation_auto_link_thresholds,
        relation_auto_link_default_threshold,
    )


def _graph_event_projection_allowed(
    status: str,
    relation: str,
    confidence: float,
    *,
    relation_auto_link_thresholds: dict[str, float] | None,
    relation_auto_link_default_threshold: float | None,
) -> bool:
    relation_thresholds = (
        DEFAULT_RELATION_AUTO_LINK_THRESHOLDS
        if relation_auto_link_thresholds is None
        else relation_auto_link_thresholds
    )
    relation_key = _normalize_relation(relation)
    if relation_key in relation_thresholds:
        return confidence >= relation_thresholds[relation_key]
    if relation_auto_link_default_threshold is not None:
        return confidence >= relation_auto_link_default_threshold
    return status.strip().lower() == "linked"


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


def _should_escalate_linker(
    source: NoteRepresentation,
    links: list[SemanticLink],
    *,
    enabled: bool,
    escalate_on_candidate: bool,
    candidate_requires_high_value: bool,
    escalate_on_high_value_no_links: bool,
    high_value_linker_modes: Iterable[str] | None,
    high_value_salience: Iterable[str] | None,
) -> tuple[bool, str]:
    if not enabled:
        return False, ""
    is_high_value = _is_high_value_linker_source(
        source,
        high_value_linker_modes=high_value_linker_modes,
        high_value_salience=high_value_salience,
    )
    if (
        escalate_on_candidate
        and any(link.status == "candidate" for link in links)
        and (is_high_value or not candidate_requires_high_value)
    ):
        return True, "remote linker produced review candidate links"
    if not escalate_on_high_value_no_links:
        return False, ""
    if any(link.status == "linked" for link in links):
        return False, ""
    if is_high_value:
        return True, "high-value source note has no high-confidence remote links"
    return False, ""


def _is_high_value_linker_source(
    source: NoteRepresentation,
    *,
    high_value_linker_modes: Iterable[str] | None,
    high_value_salience: Iterable[str] | None,
) -> bool:
    metadata = source.metadata
    modes = {
        str(value).strip().lower()
        for value in (high_value_linker_modes or DEFAULT_LINKER_ESCALATION_HIGH_VALUE_MODES)
        if str(value).strip()
    }
    salience_values = {
        str(value).strip().lower()
        for value in (high_value_salience or ["high", "critical"])
        if str(value).strip()
    }
    linker_mode = str(metadata.get("linker_mode") or "").strip().lower()
    salience = str(metadata.get("salience") or "").strip().lower()
    return linker_mode in modes or salience in salience_values


def _extract_json(raw: str) -> dict[str, Any]:
    try:
        match = _JSON_BLOCK_RE.search(raw)
        payload = match.group(1) if match else raw.strip()
        data = json.loads(payload)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _normalize_relation(value: Any) -> str:
    relation = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "support_concept": "supports_concept",
        "supporting_concept": "supports_concept",
        "suppoers_concept": "supports_concept",
        "supports_concepts": "supports_concept",
    }
    return aliases.get(relation, relation)


def _relation_auto_link_allowed(
    relation: str,
    confidence: float,
    thresholds: dict[str, float] | None,
    default_threshold: float | None = None,
) -> bool:
    relation_thresholds = (
        DEFAULT_RELATION_AUTO_LINK_THRESHOLDS if thresholds is None else thresholds
    )
    threshold = relation_thresholds.get(_normalize_relation(relation))
    if threshold is None:
        threshold = (
            default_threshold
            if default_threshold is not None
            else DEFAULT_RELATION_AUTO_LINK_DEFAULT_THRESHOLD
        )
    return threshold is not None and confidence >= threshold


def _relation_auto_link_excluded(
    relation: str,
    excluded: Iterable[str] | None,
) -> bool:
    excluded_relations = (
        {_normalize_relation(value) for value in excluded}
        if excluded is not None
        else DEFAULT_RELATION_AUTO_LINK_EXCLUDED
    )
    return _normalize_relation(relation) in excluded_relations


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


def _unique_strings(values: Iterable[Any]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _truncate_text(value: Any, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _compact_list(values: Iterable[Any], *, limit: int, max_chars: int) -> list[str]:
    result = []
    for value in values:
        text = _truncate_text(value, max_chars)
        if text:
            result.append(text)
        if len(result) >= limit:
            break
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


def _wikilink_for_path(path: str, alias: str | None = None) -> str:
    target = str(Path(path).with_suffix(""))
    clean_alias = _wikilink_alias(alias)
    if clean_alias:
        return f"[[{target}|{clean_alias}]]"
    return f"[[{target}]]"


def _wikilink_for_note(note: NoteRepresentation) -> str:
    return _wikilink_for_path(note.path, note.title)


def _wikilink_alias(value: str | None) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return text.replace("|", "-").replace("[[", "").replace("]]", "")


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
    confidence = _confidence(event.get("confidence"))
    return {
        "id": f"{source}|{relation}|{target}",
        "source": source,
        "target": target,
        "relation": relation,
        "confidence": confidence,
        "strength": confidence,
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
