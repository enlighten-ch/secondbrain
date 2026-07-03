"""Semantic link quality evaluator for graph-layer link audits."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from secondbrain_agent.linker import ALLOWED_RELATIONS, NoteRepresentation, note_representation
from secondbrain_agent.llm import LLMProvider

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```")

EVALUATION_VERDICTS = {"keep", "review", "hide", "reject"}


@dataclass(frozen=True)
class LinkPrecheck:
    status: str
    reasons: list[str] = field(default_factory=list)
    concept_overlap: float = 0.0
    metadata_overlap: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reasons": self.reasons,
            "concept_overlap": round(self.concept_overlap, 3),
            "metadata_overlap": round(self.metadata_overlap, 3),
        }


@dataclass(frozen=True)
class LinkEvaluation:
    source: str
    target: str
    relation: str
    link_confidence: float
    semantic_relatedness: float
    reasonableness: float
    knowledge_utility: float
    relation_precision: float
    evidence_grounding: float
    overall_quality: float
    verdict: str
    rationale: str
    issues: list[str] = field(default_factory=list)
    suggested_relation: str = ""
    suggested_action: str = ""
    precheck_status: str = "pass"
    precheck_reasons: list[str] = field(default_factory=list)
    generated_by: str = "evaluator_deterministic"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def edge_key(self) -> tuple[str, str, str]:
        return (self.source, self.target, self.relation)

    def to_event(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "link_confidence": round(self.link_confidence, 3),
            "semantic_relatedness": round(self.semantic_relatedness, 3),
            "reasonableness": round(self.reasonableness, 3),
            "knowledge_utility": round(self.knowledge_utility, 3),
            "relation_precision": round(self.relation_precision, 3),
            "evidence_grounding": round(self.evidence_grounding, 3),
            "overall_quality": round(self.overall_quality, 3),
            "verdict": self.verdict,
            "issues": self.issues,
            "suggested_relation": self.suggested_relation,
            "suggested_action": self.suggested_action,
            "rationale": self.rationale,
            "precheck_status": self.precheck_status,
            "precheck_reasons": self.precheck_reasons,
            "generated_by": self.generated_by,
            "created_at": self.created_at,
        }


def read_semantic_edge_events(graph_dir: Path) -> list[dict[str, Any]]:
    return _read_jsonl(graph_dir / "semantic_edges.jsonl")


def read_link_evaluations(graph_dir: Path) -> list[dict[str, Any]]:
    return _read_jsonl(graph_dir / "link_evaluations.jsonl")


def evaluate_edge_deterministic(
    edge: dict[str, Any],
    source: NoteRepresentation,
    target: NoteRepresentation,
) -> LinkEvaluation:
    precheck = deterministic_precheck(edge, source, target)
    confidence = _confidence(edge.get("confidence") or edge.get("strength"))
    relation = str(edge.get("relation") or "").strip()
    metadata_score = precheck.metadata_overlap
    concept_score = precheck.concept_overlap
    summary_score = _summary_relatedness(source.summary, target.summary)
    semantic_relatedness = _clamp(concept_score * 0.52 + summary_score * 0.28 + metadata_score * 0.20)
    relation_precision = 0.85 if relation in ALLOWED_RELATIONS else 0.25
    if relation == "weak_semantic_similarity":
        relation_precision = min(relation_precision, 0.55)
    evidence_grounding = _clamp(0.25 + concept_score * 0.45 + summary_score * 0.22 + min(confidence, 0.9) * 0.08)
    reasonableness = _clamp(semantic_relatedness * 0.48 + relation_precision * 0.26 + confidence * 0.26)
    knowledge_utility = _clamp(0.2 + semantic_relatedness * 0.45 + _salience_score(source, target) * 0.2 + confidence * 0.15)
    overall = _clamp(
        semantic_relatedness * 0.30
        + reasonableness * 0.22
        + knowledge_utility * 0.18
        + relation_precision * 0.15
        + evidence_grounding * 0.15
    )
    verdict = _verdict(overall)
    if precheck.status == "skip":
        verdict = "hide"
        overall = min(overall, 0.35)
    rationale = _deterministic_rationale(precheck, semantic_relatedness, relation_precision, overall)
    return LinkEvaluation(
        source=str(edge.get("source") or source.path),
        target=str(edge.get("target") or target.path),
        relation=relation,
        link_confidence=confidence,
        semantic_relatedness=semantic_relatedness,
        reasonableness=reasonableness,
        knowledge_utility=knowledge_utility,
        relation_precision=relation_precision,
        evidence_grounding=evidence_grounding,
        overall_quality=overall,
        verdict=verdict,
        issues=precheck.reasons,
        suggested_action=_suggested_action(verdict),
        rationale=rationale,
        precheck_status=precheck.status,
        precheck_reasons=precheck.reasons,
    )


def deterministic_precheck(
    edge: dict[str, Any],
    source: NoteRepresentation,
    target: NoteRepresentation,
) -> LinkPrecheck:
    reasons: list[str] = []
    relation = str(edge.get("relation") or "").strip()
    confidence = _confidence(edge.get("confidence") or edge.get("strength"))
    if source.path == target.path:
        reasons.append("source and target are the same note")
    if relation not in ALLOWED_RELATIONS:
        reasons.append("relation is not in allowed relation taxonomy")
    if confidence < 0.45:
        reasons.append("low linker confidence")
    if _is_raw_or_sensitive(source) or _is_raw_or_sensitive(target):
        reasons.append("raw or sensitive note should not be evaluated as semantic graph edge")
    concept_overlap = _jaccard(_terms(source.metadata.get("concepts")), _terms(target.metadata.get("concepts")))
    metadata_overlap = _metadata_overlap(source, target)
    if concept_overlap == 0 and metadata_overlap < 0.25:
        reasons.append("low concept and metadata overlap")
    if confidence >= 0.82 and concept_overlap < 0.2 and metadata_overlap < 0.35:
        reasons.append("high confidence but weak deterministic evidence")
    status = "pass"
    if any(reason.startswith("source and target") or reason.startswith("raw or sensitive") for reason in reasons):
        status = "skip"
    elif reasons:
        status = "suspicious"
    return LinkPrecheck(status=status, reasons=reasons, concept_overlap=concept_overlap, metadata_overlap=metadata_overlap)


def build_link_evaluation_prompt(
    edge: dict[str, Any],
    source: NoteRepresentation,
    target: NoteRepresentation,
    precheck: LinkPrecheck,
    *,
    graph_context: dict[str, Any] | None = None,
) -> str:
    payload = {
        "edge": {
            "source": edge.get("source"),
            "target": edge.get("target"),
            "relation": edge.get("relation"),
            "confidence": _confidence(edge.get("confidence") or edge.get("strength")),
            "rationale": edge.get("rationale") or "",
        },
        "source_note": _evaluation_note_payload(source),
        "target_note": _evaluation_note_payload(target),
        "graph_context": graph_context or {},
        "precheck": precheck.to_dict(),
    }
    return (
        "You are the Secondbrain semantic link evaluator.\n"
        "Evaluate whether the existing note-to-note edge is reasonable, semantically deep, "
        "useful for knowledge recall, relation-precise, and grounded in the note content.\n"
        "Do not decide whether to write to Obsidian. Do not modify notes. Return JSON only.\n\n"
        "Score every field from 0.0 to 1.0.\n"
        "Allowed verdict values: keep, review, hide, reject.\n"
        "Required JSON schema:\n"
        "{\n"
        '  "semantic_relatedness": 0.0,\n'
        '  "reasonableness": 0.0,\n'
        '  "knowledge_utility": 0.0,\n'
        '  "relation_precision": 0.0,\n'
        '  "evidence_grounding": 0.0,\n'
        '  "overall_quality": 0.0,\n'
        '  "verdict": "keep|review|hide|reject",\n'
        '  "issues": ["..."],\n'
        '  "suggested_relation": "",\n'
        '  "suggested_action": "",\n'
        '  "rationale": "..."\n'
        "}\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def evaluate_edge_with_llm(
    edge: dict[str, Any],
    source: NoteRepresentation,
    target: NoteRepresentation,
    provider: LLMProvider,
    *,
    graph_context: dict[str, Any] | None = None,
) -> LinkEvaluation:
    precheck = deterministic_precheck(edge, source, target)
    prompt = build_link_evaluation_prompt(edge, source, target, precheck, graph_context=graph_context)
    raw = provider.complete(prompt)
    return parse_link_evaluation_output(raw, edge, precheck=precheck, generated_by="evaluator_remote")


def parse_link_evaluation_output(
    raw: str,
    edge: dict[str, Any],
    *,
    precheck: LinkPrecheck | None = None,
    generated_by: str = "evaluator_remote",
) -> LinkEvaluation:
    data = _extract_json_object(raw)
    confidence = _confidence(edge.get("confidence") or edge.get("strength"))
    relation = str(edge.get("relation") or "").strip()
    if not isinstance(data, dict):
        fallback = _fallback_precheck(precheck)
        return LinkEvaluation(
            source=str(edge.get("source") or ""),
            target=str(edge.get("target") or ""),
            relation=relation,
            link_confidence=confidence,
            semantic_relatedness=0.0,
            reasonableness=0.0,
            knowledge_utility=0.0,
            relation_precision=0.0,
            evidence_grounding=0.0,
            overall_quality=0.0,
            verdict="review",
            issues=["LLM returned malformed or unparseable JSON"],
            suggested_action="review_manually",
            rationale="Link evaluation failed because the LLM output was not parseable JSON.",
            precheck_status=fallback.status,
            precheck_reasons=fallback.reasons,
            generated_by=generated_by,
        )
    overall = _score(data.get("overall_quality"))
    verdict = str(data.get("verdict") or _verdict(overall)).strip()
    if verdict not in EVALUATION_VERDICTS:
        verdict = _verdict(overall)
    fallback = _fallback_precheck(precheck)
    return LinkEvaluation(
        source=str(edge.get("source") or ""),
        target=str(edge.get("target") or ""),
        relation=relation,
        link_confidence=confidence,
        semantic_relatedness=_score(data.get("semantic_relatedness")),
        reasonableness=_score(data.get("reasonableness")),
        knowledge_utility=_score(data.get("knowledge_utility")),
        relation_precision=_score(data.get("relation_precision")),
        evidence_grounding=_score(data.get("evidence_grounding")),
        overall_quality=overall,
        verdict=verdict,
        issues=_string_list(data.get("issues")),
        suggested_relation=str(data.get("suggested_relation") or "").strip(),
        suggested_action=str(data.get("suggested_action") or "").strip(),
        rationale=str(data.get("rationale") or "").strip() or "LLM evaluator did not provide a rationale.",
        precheck_status=fallback.status,
        precheck_reasons=fallback.reasons,
        generated_by=generated_by,
    )


def write_link_evaluations(
    graph_dir: Path,
    evaluations: Iterable[LinkEvaluation],
    *,
    dry_run: bool = False,
) -> Path:
    path = graph_dir / "link_evaluations.jsonl"
    if dry_run:
        return path
    graph_dir.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for evaluation in evaluations:
            f.write(json.dumps(evaluation.to_event(), ensure_ascii=False) + "\n")
    return path


def write_evaluation_events(
    graph_dir: Path,
    evaluations: Iterable[LinkEvaluation],
    *,
    dry_run: bool = False,
) -> Path:
    path = graph_dir / "evaluation_events.jsonl"
    if dry_run:
        return path
    graph_dir.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for evaluation in evaluations:
            for event in evaluation_progress_events(evaluation):
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
    return path


def evaluation_progress_events(evaluation: LinkEvaluation) -> list[dict[str, Any]]:
    base = {
        "source": evaluation.source,
        "target": evaluation.target,
        "relation": evaluation.relation,
        "created_at": evaluation.created_at,
    }
    return [
        {**base, "event": "select_source", "progress": 0.05},
        {**base, "event": "scan_candidate", "progress": 0.20},
        {**base, "event": "evaluate_relation", "progress": 0.45},
        {
            **base,
            "event": "score_edge",
            "overall_quality": round(evaluation.overall_quality, 3),
            "progress": 0.80,
        },
        {**base, "event": "finalize_edge", "verdict": evaluation.verdict, "progress": 1.0},
    ]


def merge_latest_evaluations_into_snapshot(graph_dir: Path, *, dry_run: bool = False) -> Path:
    path = graph_dir / "knowledge_graph.json"
    if dry_run or not path.exists():
        return path
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    latest = _latest_evaluations(read_link_evaluations(graph_dir))
    for edge in snapshot.get("edges", []):
        key = (edge.get("source"), edge.get("target"), edge.get("relation"))
        evaluation = latest.get(key)
        if not evaluation:
            continue
        edge["evaluation"] = {
            "overall_quality": evaluation.get("overall_quality"),
            "verdict": evaluation.get("verdict"),
            "semantic_relatedness": evaluation.get("semantic_relatedness"),
            "reasonableness": evaluation.get("reasonableness"),
            "knowledge_utility": evaluation.get("knowledge_utility"),
            "relation_precision": evaluation.get("relation_precision"),
            "evidence_grounding": evaluation.get("evidence_grounding"),
            "generated_by": evaluation.get("generated_by"),
            "rationale": evaluation.get("rationale"),
        }
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def resolve_edge_notes(edge: dict[str, Any], vault_path: Path) -> tuple[NoteRepresentation, NoteRepresentation] | None:
    source = vault_path / str(edge.get("source") or "")
    target = vault_path / str(edge.get("target") or "")
    if not source.exists() or not target.exists():
        return None
    return note_representation(source, vault_path), note_representation(target, vault_path)


def _evaluation_note_payload(rep: NoteRepresentation) -> dict[str, Any]:
    payload = rep.source_prompt_payload()
    return {
        "path": payload.get("path"),
        "title": payload.get("title"),
        "type": payload.get("type"),
        "project": payload.get("project"),
        "area": payload.get("area"),
        "linker_summary": payload.get("linker_summary"),
        "concepts": payload.get("concepts"),
        "key_claims": payload.get("key_claims"),
        "decisions": payload.get("decisions"),
        "permanent_note_candidates": payload.get("permanent_note_candidates"),
        "salience": payload.get("salience"),
        "semantic_density": payload.get("semantic_density"),
    }


def _latest_evaluations(events: Iterable[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for event in events:
        key = (str(event.get("source") or ""), str(event.get("target") or ""), str(event.get("relation") or ""))
        latest[key] = event
    return latest


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    result: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            result.append(data)
    return result


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        text = match.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _fallback_precheck(precheck: LinkPrecheck | None) -> LinkPrecheck:
    return precheck or LinkPrecheck(status="pass")


def _deterministic_rationale(
    precheck: LinkPrecheck,
    semantic_relatedness: float,
    relation_precision: float,
    overall: float,
) -> str:
    reason_text = "; ".join(precheck.reasons) if precheck.reasons else "deterministic checks passed"
    return (
        f"{reason_text}. semantic_relatedness={semantic_relatedness:.2f}, "
        f"relation_precision={relation_precision:.2f}, overall_quality={overall:.2f}."
    )


def _suggested_action(verdict: str) -> str:
    return {
        "keep": "keep",
        "review": "review_manually",
        "hide": "hide_by_default",
        "reject": "consider_reject",
    }.get(verdict, "review_manually")


def _verdict(overall: float) -> str:
    if overall >= 0.80:
        return "keep"
    if overall >= 0.65:
        return "keep"
    if overall >= 0.45:
        return "review"
    if overall >= 0.25:
        return "hide"
    return "reject"


def _summary_relatedness(left: str, right: str) -> float:
    return _jaccard(_terms(left), _terms(right))


def _metadata_overlap(source: NoteRepresentation, target: NoteRepresentation) -> float:
    source_values = _terms(
        [
            source.metadata.get("project"),
            source.metadata.get("area"),
            *_string_list(source.metadata.get("tags")),
        ]
    )
    target_values = _terms(
        [
            target.metadata.get("project"),
            target.metadata.get("area"),
            *_string_list(target.metadata.get("tags")),
        ]
    )
    return _jaccard(source_values, target_values)


def _salience_score(source: NoteRepresentation, target: NoteRepresentation) -> float:
    values = {str(source.metadata.get("salience") or "").lower(), str(target.metadata.get("salience") or "").lower()}
    if "critical" in values:
        return 1.0
    if "high" in values:
        return 0.75
    return 0.35


def _is_raw_or_sensitive(rep: NoteRepresentation) -> bool:
    sensitivity = str(rep.metadata.get("sensitivity") or "").lower()
    return rep.note_type == "ai-chat-raw" or sensitivity == "high"


def _terms(value: Any) -> set[str]:
    values = _string_list(value)
    terms: set[str] = set()
    for item in values:
        for token in re.split(r"[^0-9A-Za-z가-힣_+-]+", item.lower()):
            if len(token) >= 2:
                terms.add(token)
    return terms


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                result.append(text)
        return result
    text = str(value).strip()
    return [text] if text else []


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _score(value: Any) -> float:
    return _clamp(_confidence(value))


def _confidence(value: Any) -> float:
    try:
        return _clamp(float(value))
    except (TypeError, ValueError):
        return 0.0


def _clamp(value: float, min_value: float = 0.0, max_value: float = 1.0) -> float:
    return max(min_value, min(max_value, value))
