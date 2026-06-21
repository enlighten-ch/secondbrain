"""Project/Area linking and category feedback workflow."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import yaml

from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.obsidian_writer import safe_filename


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?", re.DOTALL)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```")
_H1_RE = re.compile(r"^#\s+(.+)", re.MULTILINE)

_ABSTRACTION_LEVELS = {
    "raw_episode",
    "summary",
    "implementation_detail",
    "technical_decision",
    "architecture",
    "principle",
    "strategy",
    "research_idea",
    "permanent_concept",
}
_KNOWLEDGE_ROLES = {
    "source_evidence",
    "working_summary",
    "decision_record",
    "architecture_node",
    "implementation_note",
    "concept_note",
    "synthesis_note",
    "review_note",
    "candidate_permanent",
}
_SALIENCE_VALUES = {"low", "medium", "high", "critical"}
_LINKER_MODES = {
    "minimal",
    "same_project_only",
    "semantic_similarity",
    "architecture_linking",
    "decision_chain",
    "research_synthesis",
    "privacy_sensitive",
    "manual_review",
}
_SEMANTIC_DENSITIES = {"low", "medium", "high", "hub"}
_COMPLEXITY_VALUES = {"simple", "moderate", "complex"}
_DEPTH_VALUES = {"shallow", "moderate", "deep"}
_AMBIGUITY_VALUES = {"low", "medium", "high"}
_RELATION_PRIORS = {
    "supports",
    "extends",
    "contrasts",
    "implements",
    "depends_on",
    "part_of",
    "updates_decision",
    "replaces",
    "follows_up",
    "example_of",
    "abstracted_into",
    "supports_concept",
    "source_for",
    "duplicates",
}
_H2_RE = re.compile(r"^##\s+(.+)", re.MULTILINE)
ClassificationProgressCallback = Callable[[str, int], None]


@dataclass(frozen=True)
class ClassificationAxis:
    key: str
    label: str
    dirs: list[str]
    target_dir: str
    link_field: str
    candidate_field: str
    corrected_field: str
    description: str = ""

    def prompt_payload(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "dirs": self.dirs,
            "target_dir": self.target_dir,
            "link_field": self.link_field,
            "candidate_field": self.candidate_field,
            "corrected_field": self.corrected_field,
            "description": self.description,
        }


@dataclass(frozen=True)
class Domain:
    kind: str
    title: str
    path: Path
    vault_path: Path
    aliases: list[str] = field(default_factory=list)
    description: str = ""

    @property
    def rel_path(self) -> Path:
        return self.path.relative_to(self.vault_path)

    @property
    def link_target(self) -> str:
        return str(self.rel_path.with_suffix(""))

    @property
    def wikilink(self) -> str:
        return f"[[{self.link_target}]]"

    def prompt_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "title": self.title,
            "path": str(self.rel_path),
            "wikilink": self.wikilink,
            "aliases": self.aliases,
            "description": self.description,
        }


@dataclass
class DomainCatalog:
    domains: list[Domain]

    def find(self, title_or_link: str, kind: str | None = None) -> Domain | None:
        needle = _normalize_title(title_or_link)
        for domain in self.domains:
            if kind and domain.kind != kind:
                continue
            values = [
                domain.title,
                domain.wikilink,
                domain.link_target,
                domain.path.stem,
                *domain.aliases,
            ]
            if any(_normalize_title(v) == needle for v in values):
                return domain
        return None

    def prompt_payload(self) -> list[dict[str, Any]]:
        return [domain.prompt_payload() for domain in self.domains]


@dataclass(frozen=True)
class DomainMatch:
    kind: str
    title: str
    confidence: float
    rationale: str = ""


@dataclass(frozen=True)
class CategoryProposal:
    kind: str
    title: str
    confidence: float
    rationale: str = ""
    suggested_parent: str = ""


@dataclass
class LinkDecision:
    status: str
    method: str
    confidence: float
    matches: list[DomainMatch] = field(default_factory=list)
    new_categories: list[CategoryProposal] = field(default_factory=list)
    rationale: str = ""
    linker_strategy: "LinkerStrategy | None" = None
    classification_gate: "ClassificationGate | None" = None


@dataclass(frozen=True)
class ClassificationGate:
    complexity: str = "moderate"
    importance: str = "medium"
    depth: str = "moderate"
    enough_information: bool = True
    ambiguity_level: str = "medium"
    requires_policy_judgment: bool = False
    requires_new_domain_judgment: bool = False
    escalate_to_claude: bool | None = None
    rationale: str = ""

    def to_frontmatter(self) -> dict[str, Any]:
        return {
            "classification_complexity": self.complexity,
            "classification_importance": self.importance,
            "classification_depth": self.depth,
            "classification_enough_information": self.enough_information,
            "classification_ambiguity": self.ambiguity_level,
            "classification_requires_policy_judgment": self.requires_policy_judgment,
            "classification_requires_new_domain_judgment": self.requires_new_domain_judgment,
            "classification_escalate_to_claude": self.escalate_to_claude,
            "classification_gate_rationale": self.rationale,
        }


@dataclass(frozen=True)
class CandidateRetrievalPolicy:
    use_project_overlap: bool = True
    use_area_overlap: bool = True
    use_tag_overlap: bool = True
    use_embedding_similarity: bool = True
    use_graph_neighbors: bool = True
    use_recency: bool = True
    max_candidates: int = 25

    def to_frontmatter(self) -> dict[str, Any]:
        return {
            "use_project_overlap": self.use_project_overlap,
            "use_area_overlap": self.use_area_overlap,
            "use_tag_overlap": self.use_tag_overlap,
            "use_embedding_similarity": self.use_embedding_similarity,
            "use_graph_neighbors": self.use_graph_neighbors,
            "use_recency": self.use_recency,
            "max_candidates": self.max_candidates,
        }


@dataclass(frozen=True)
class LinkerStrategy:
    abstraction_level: str = "summary"
    knowledge_role: str = "working_summary"
    salience: str = "medium"
    salience_reasons: list[str] = field(default_factory=list)
    narrative_axis: list[str] = field(default_factory=list)
    linker_mode: str = "semantic_similarity"
    relation_priors: list[str] = field(default_factory=list)
    candidate_retrieval_policy: CandidateRetrievalPolicy = field(
        default_factory=CandidateRetrievalPolicy
    )
    semantic_density: str = "medium"
    max_auto_links: int = 3
    max_candidate_links: int = 10
    distinguishing_features: list[str] = field(default_factory=list)
    concept_abstraction_candidates: list[str] = field(default_factory=list)

    def to_frontmatter(self) -> dict[str, Any]:
        return {
            "abstraction_level": self.abstraction_level,
            "knowledge_role": self.knowledge_role,
            "salience": self.salience,
            "salience_reasons": self.salience_reasons,
            "narrative_axis": self.narrative_axis,
            "linker_mode": self.linker_mode,
            "relation_priors": self.relation_priors,
            "candidate_retrieval_policy": self.candidate_retrieval_policy.to_frontmatter(),
            "semantic_density": self.semantic_density,
            "max_auto_links": self.max_auto_links,
            "max_candidate_links": self.max_candidate_links,
            "distinguishing_features": self.distinguishing_features,
            "concept_abstraction_candidates": self.concept_abstraction_candidates,
        }


def axes_from_config(classification_cfg: dict[str, Any]) -> list[ClassificationAxis]:
    raw_axes = classification_cfg.get("axes") or []
    axes = []
    if isinstance(raw_axes, list):
        for raw in raw_axes:
            if not isinstance(raw, dict):
                continue
            key = str(raw.get("key") or "").strip()
            if not key:
                continue
            dirs = raw.get("dirs") or raw.get("source_dirs") or []
            if isinstance(dirs, str):
                dirs = [dirs]
            if not isinstance(dirs, list):
                dirs = []
            target_dir = str(raw.get("target_dir") or (dirs[0] if dirs else ""))
            axes.append(
                ClassificationAxis(
                    key=key,
                    label=str(raw.get("label") or key.title()),
                    dirs=[str(d) for d in dirs],
                    target_dir=target_dir,
                    link_field=str(raw.get("link_field") or f"{key}_links"),
                    candidate_field=str(raw.get("candidate_field") or f"candidate_{key}"),
                    corrected_field=str(raw.get("corrected_field") or f"corrected_{key}"),
                    description=str(raw.get("description") or ""),
                )
            )
    if axes:
        return axes
    return legacy_axes(
        classification_cfg.get("project_dirs") or ["10_Projects"],
        classification_cfg.get("area_dirs") or ["20_Areas"],
    )


def legacy_axes(
    project_dirs: Iterable[str] = ("10_Projects",),
    area_dirs: Iterable[str] = ("20_Areas",),
) -> list[ClassificationAxis]:
    project_dirs = [str(d) for d in project_dirs]
    area_dirs = [str(d) for d in area_dirs]
    return [
        ClassificationAxis(
            key="project",
            label="Projects",
            dirs=project_dirs,
            target_dir=project_dirs[0] if project_dirs else "10_Projects",
            link_field="project_links",
            candidate_field="candidate_project",
            corrected_field="corrected_project",
            description="Active outcomes, workstreams, or deliverables.",
        ),
        ClassificationAxis(
            key="area",
            label="Areas",
            dirs=area_dirs,
            target_dir=area_dirs[0] if area_dirs else "20_Areas",
            link_field="area_links",
            candidate_field="candidate_area",
            corrected_field="corrected_area",
            description="Ongoing responsibilities, interests, or knowledge domains.",
        ),
    ]


def _axis_by_key(axes: Iterable[ClassificationAxis]) -> dict[str, ClassificationAxis]:
    return {axis.key: axis for axis in axes}


def _normalize_title(value: str) -> str:
    value = value.strip()
    if value.startswith("[[") and value.endswith("]]"):
        value = value[2:-2]
    value = value.split("|", 1)[0]
    value = value.removesuffix(".md")
    return value.lower().replace("_", " ").replace("-", " ").strip()


def split_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER_RE.match(content)
    if not match:
        return {}, content
    try:
        data = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    return data, content[match.end():]


def render_frontmatter(data: dict[str, Any], body: str) -> str:
    frontmatter = yaml.safe_dump(data, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{frontmatter}\n---\n{body.lstrip()}"


def read_note(path: Path) -> tuple[dict[str, Any], str]:
    return split_frontmatter(path.read_text(encoding="utf-8", errors="replace"))


def write_note(path: Path, frontmatter: dict[str, Any], body: str) -> None:
    path.write_text(render_frontmatter(frontmatter, body), encoding="utf-8")


def build_domain_catalog(
    vault_path: Path,
    project_dirs: Iterable[str] | None = None,
    area_dirs: Iterable[str] | None = None,
    axes: Iterable[ClassificationAxis] | None = None,
) -> DomainCatalog:
    domains: list[Domain] = []
    resolved_axes = (
        list(axes)
        if axes is not None
        else legacy_axes(
            project_dirs or ("10_Projects",),
            area_dirs or ("20_Areas",),
        )
    )
    for axis in resolved_axes:
        for rel_dir in axis.dirs:
            root = vault_path / rel_dir
            if not root.is_dir():
                continue
            for note_path in sorted(root.rglob("*.md")):
                fm, body = read_note(note_path)
                title = str(fm.get("title") or _extract_heading(body) or note_path.stem)
                aliases = fm.get("aliases") or []
                if isinstance(aliases, str):
                    aliases = [aliases]
                if not isinstance(aliases, list):
                    aliases = []
                description = str(
                    fm.get("description")
                    or fm.get("summary")
                    or _first_body_paragraph(body)
                    or ""
                )
                domains.append(
                    Domain(
                        kind=axis.key,
                        title=title,
                        path=note_path,
                        vault_path=vault_path,
                        aliases=[str(a) for a in aliases],
                        description=description[:500],
                    )
                )
    return DomainCatalog(domains)


def _extract_heading(body: str) -> str:
    match = _H1_RE.search(body)
    return match.group(1).strip() if match else ""


def _first_body_paragraph(body: str) -> str:
    for block in body.split("\n\n"):
        block = block.strip()
        if block and not block.startswith("#"):
            return re.sub(r"\s+", " ", block)
    return ""


def candidate_summary_notes(
    vault_path: Path,
    target_dirs: Iterable[str],
    excluded_dirs: Iterable[str],
    limit: int | None = None,
) -> list[Path]:
    notes: list[Path] = []
    for path in target_markdown_notes(vault_path, target_dirs, excluded_dirs):
        fm, _ = read_note(path)
        if fm.get("classification_status") in ("linked", "candidate", "needs_review"):
            continue
        notes.append(path)
        if limit is not None and len(notes) >= limit:
            return notes
    return notes


def target_markdown_notes(
    vault_path: Path,
    target_dirs: Iterable[str],
    excluded_dirs: Iterable[str],
) -> list[Path]:
    excluded_parts = [Path(d).parts for d in excluded_dirs]
    notes: list[Path] = []
    for rel_dir in target_dirs:
        root = vault_path / rel_dir
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.md")):
            rel_parts = path.relative_to(vault_path).parts
            if any(rel_parts[: len(parts)] == parts for parts in excluded_parts):
                continue
            notes.append(path)
    return notes


def classify_note(
    note_path: Path,
    catalog: DomainCatalog,
    primary_provider: LLMProvider,
    *,
    axes: Iterable[ClassificationAxis] | None = None,
    claude_provider: LLMProvider | None = None,
    remote_auto_link: float = 0.82,
    remote_escalate_min: float = 0.45,
    claude_auto_link: float = 0.86,
    claude_candidate: float = 0.75,
    feedback_context: str = "",
    progress_callback: ClassificationProgressCallback | None = None,
) -> LinkDecision:
    def progress(stage: str, percent: int) -> None:
        if progress_callback is not None:
            progress_callback(stage, percent)

    def finish(decision: LinkDecision) -> LinkDecision:
        progress("결과 확정", 95)
        return decision

    progress("노트 로드", 5)
    resolved_axes = list(axes) if axes is not None else _axes_from_catalog(catalog)
    fm, body = read_note(note_path)
    progress("분석 중", 15)
    note_payload = {
        "title": fm.get("title") or note_path.stem,
        "path": note_path.name,
        "frontmatter": fm,
        "body": body[:5000],
    }
    progress("local LLM 처리중", 30)
    primary = _ask_classifier(
        primary_provider,
        note_payload=note_payload,
        catalog=catalog,
        axes=resolved_axes,
        mode="primary",
        feedback_context=feedback_context,
    )
    progress("local LLM 완료", 55)
    top_primary = _top_existing_match(primary, catalog)
    primary_confident = _validated_matches(
        primary.matches,
        catalog,
        min_confidence=remote_auto_link,
    )
    primary_auto_new = [
        p for p in primary.new_categories if p.confidence >= remote_auto_link
    ]
    primary_complete_existing = _all_axes_have_confident_existing_matches(
        primary,
        catalog,
        resolved_axes,
        remote_auto_link,
    )
    if (
        primary_complete_existing
        and not primary.new_categories
        and (
            claude_provider is None
            or _gate_says_local_is_enough(primary.classification_gate)
        )
    ) or ((primary_confident or primary_auto_new) and claude_provider is None):
        return finish(LinkDecision(
            status="linked",
            method="remote_auto_new_category" if primary_auto_new else "remote_auto",
            confidence=max(
                [m.confidence for m in primary_confident]
                + [p.confidence for p in primary_auto_new]
            ),
            matches=primary_confident,
            new_categories=primary_auto_new,
            rationale=_with_missing_axis_note(
                primary.rationale,
                primary_confident,
                primary_auto_new,
                resolved_axes,
            ),
            linker_strategy=primary.linker_strategy,
            classification_gate=primary.classification_gate,
        ))

    if (
        claude_provider is not None
        and _gate_says_local_is_enough(primary.classification_gate)
        and primary_confident
        and not primary_auto_new
    ):
        return finish(LinkDecision(
            status="linked",
            method="remote_gate_auto_new_category" if primary_auto_new else "remote_gate_auto",
            confidence=max(
                [m.confidence for m in primary_confident]
                + [p.confidence for p in primary_auto_new]
            ),
            matches=primary_confident,
            new_categories=primary_auto_new,
            rationale=_with_missing_axis_note(
                _with_gate_note(primary.rationale, primary.classification_gate),
                primary_confident,
                primary_auto_new,
                resolved_axes,
            ),
            linker_strategy=primary.linker_strategy,
            classification_gate=primary.classification_gate,
        ))

    progress("escalate 결정", 65)
    should_escalate = _should_escalate_to_claude(
        primary,
        catalog,
        resolved_axes,
        claude_provider=claude_provider,
        remote_escalate_min=remote_escalate_min,
        remote_auto_link=remote_auto_link,
    )
    if should_escalate:
        progress("claude 응답 대기중", 75)
        escalated = _ask_classifier(
            claude_provider,
            note_payload=note_payload,
            catalog=catalog,
            axes=resolved_axes,
            mode="claude_escalation",
            feedback_context=feedback_context,
        )
        progress("claude 응답 완료", 90)
        top_claude = _top_existing_match(escalated, catalog)
        claude_confident = _validated_matches(
            escalated.matches,
            catalog,
            min_confidence=claude_auto_link,
        )
        claude_auto_new = [
            p for p in escalated.new_categories if p.confidence >= claude_auto_link
        ]
        if claude_confident or claude_auto_new:
            return finish(LinkDecision(
                status="linked",
                method="claude_auto_new_category" if claude_auto_new else "claude_escalated",
                confidence=max(
                    [m.confidence for m in claude_confident]
                    + [p.confidence for p in claude_auto_new]
                ),
                matches=claude_confident,
                new_categories=claude_auto_new,
                rationale=_with_missing_axis_note(
                    escalated.rationale,
                    claude_confident,
                    claude_auto_new,
                    resolved_axes,
                ),
                linker_strategy=escalated.linker_strategy or primary.linker_strategy,
                classification_gate=escalated.classification_gate or primary.classification_gate,
            ))
        if primary_confident or primary_auto_new:
            return finish(LinkDecision(
                status="linked",
                method="remote_auto_after_incomplete_escalation",
                confidence=max(
                    [m.confidence for m in primary_confident]
                    + [p.confidence for p in primary_auto_new]
                ),
                matches=primary_confident,
                new_categories=primary_auto_new,
                rationale=_with_missing_axis_note(
                    primary.rationale
                    or "Claude escalation did not improve the high-confidence remote classification.",
                    primary_confident,
                    primary_auto_new,
                    resolved_axes,
                ),
                linker_strategy=escalated.linker_strategy or primary.linker_strategy,
                classification_gate=escalated.classification_gate or primary.classification_gate,
            ))
        strong_new = [
            p
            for p in escalated.new_categories
            if claude_candidate <= p.confidence < claude_auto_link
        ]
        if strong_new:
            return finish(LinkDecision(
                status="candidate",
                method="claude_category_proposal",
                confidence=max(p.confidence for p in strong_new),
                matches=claude_confident,
                new_categories=strong_new,
                rationale=escalated.rationale,
                linker_strategy=escalated.linker_strategy or primary.linker_strategy,
                classification_gate=escalated.classification_gate or primary.classification_gate,
            ))
        return finish(LinkDecision(
            status="needs_review",
            method="claude_escalated",
            confidence=top_claude.confidence if top_claude else 0.0,
            matches=claude_confident,
            new_categories=escalated.new_categories,
            rationale=escalated.rationale or "Claude escalation did not produce a confident decision.",
            linker_strategy=escalated.linker_strategy or primary.linker_strategy,
            classification_gate=escalated.classification_gate or primary.classification_gate,
        ))

    return finish(LinkDecision(
        status="needs_review",
        method="remote",
        confidence=top_primary.confidence if top_primary else 0.0,
        matches=_validated_matches(primary.matches, catalog),
        new_categories=primary.new_categories,
        rationale=primary.rationale or "Remote classifier confidence was too low.",
        linker_strategy=primary.linker_strategy,
        classification_gate=primary.classification_gate,
    ))


def _ask_classifier(
    provider: LLMProvider,
    *,
    note_payload: dict[str, Any],
    catalog: DomainCatalog,
    axes: Iterable[ClassificationAxis],
    mode: str,
    feedback_context: str,
) -> LinkDecision:
    prompt = _classification_prompt(
        note_payload=note_payload,
        axes=[axis.prompt_payload() for axis in axes],
        domains=catalog.prompt_payload(),
        mode=mode,
        feedback_context=feedback_context,
    )
    raw = provider.complete(prompt)
    return parse_link_decision(raw, method=mode)


def _classification_prompt(
    *,
    note_payload: dict[str, Any],
    axes: list[dict[str, Any]],
    domains: list[dict[str, Any]],
    mode: str,
    feedback_context: str,
) -> str:
    axes_json = json.dumps(_json_safe(axes), ensure_ascii=False, indent=2)
    domains_json = json.dumps(_json_safe(domains), ensure_ascii=False, indent=2)
    note_payload_json = json.dumps(_json_safe(note_payload), ensure_ascii=False, indent=2)
    return f"""\
You classify Obsidian summary notes along the configured independent axes.

MODE: {mode}

Rules:
- Prefer existing domains when they fit the note.
- Classification axes are not mutually exclusive. A note can and often should
  belong to multiple axes at the same time.
- REQUIRED AXIS COVERAGE CONTRACT:
  - You MUST return a classification result for EVERY configured axis key.
  - NEVER omit an axis, even when confidence is low or the note seems weakly related.
  - Do not stop after classifying one axis. Classify all axes independently.
  - The union of "matches" and "new_categories" MUST contain exactly one best
    result for each configured axis key.
  - For the standard "project" and "area" axes, every summary note MUST include
    one Project result and one Area result.
  - If no existing domain fits an axis, return a "new_categories" item for that
    axis with a provisional best title, calibrated confidence, and rationale.
  - If confidence is low, still return the axis result with low confidence and
    explain the uncertainty in rationale.
  - Before returning, verify that every configured axis key appears once in
    either "matches" or "new_categories". If any axis is absent, your response
    is invalid.
- Only return existing domain titles in "matches".
- Use "new_categories" only when the existing domains are insufficient for
  that specific axis.
- Return JSON only. Do not include markdown fences unless unavoidable.
- Confidence must be between 0.0 and 1.0.
- In addition to axis classification, produce "linker_strategy".
- Also produce "classification_gate" to decide whether Claude escalation is
  worth the extra analysis cost.
- Do NOT create note-to-note links here.
- Do NOT infer links to specific vault notes.
- Do NOT generate YAML frontmatter.
- Only decide the current note's linking strategy and relation priors.
- "linker_strategy" must be present even when classification confidence is low.
- "classification_gate" must judge not only confidence, but also note
  importance, depth, ambiguity, and whether policy/category governance is
  needed. For shallow/simple/low-importance notes, set escalate_to_claude=false
  unless a new domain or policy decision is genuinely required.
- If uncertain, choose conservative enum values and explain uncertainty in
  salience_reasons or distinguishing_features.

Configured classification axes:
{axes_json}

Existing domains:
{domains_json}

User feedback and policy context:
{feedback_context or "(none)"}

Note to classify:
{note_payload_json}

Return exactly this JSON shape:
{{
  "matches": [
    {{"kind": "axis key", "title": "existing title", "confidence": 0.0, "rationale": "..."}}
  ],
  "new_categories": [
    {{"kind": "axis key", "title": "new title", "confidence": 0.0, "rationale": "...", "suggested_parent": ""}}
  ],
  "linker_strategy": {{
    "abstraction_level": "summary",
    "knowledge_role": "working_summary",
    "salience": "medium",
    "salience_reasons": ["..."],
    "narrative_axis": ["secondbrain-system"],
    "linker_mode": "semantic_similarity",
    "relation_priors": ["supports", "extends"],
    "candidate_retrieval_policy": {{
      "use_project_overlap": true,
      "use_area_overlap": true,
      "use_tag_overlap": true,
      "use_embedding_similarity": true,
      "use_graph_neighbors": true,
      "use_recency": true,
      "max_candidates": 25
    }},
    "semantic_density": "medium",
    "max_auto_links": 3,
    "max_candidate_links": 10,
    "distinguishing_features": ["..."],
    "concept_abstraction_candidates": ["..."]
  }},
  "classification_gate": {{
    "complexity": "simple",
    "importance": "low",
    "depth": "shallow",
    "enough_information": true,
    "ambiguity_level": "low",
    "requires_policy_judgment": false,
    "requires_new_domain_judgment": false,
    "escalate_to_claude": false,
    "rationale": "Simple operational note; local classification is sufficient."
  }},
  "rationale": "short explanation"
}}
"""


def _json_safe(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    return value


def parse_link_decision(raw: str, method: str = "unknown") -> LinkDecision:
    try:
        match = _JSON_BLOCK_RE.search(raw)
        payload = match.group(1) if match else raw.strip()
        data = json.loads(payload)
    except Exception:
        return LinkDecision(
            status="needs_review",
            method=method,
            confidence=0.0,
            rationale="Classifier returned malformed JSON.",
        )
    matches = []
    for item in data.get("matches", []) or []:
        if not isinstance(item, dict):
            continue
        matches.append(
            DomainMatch(
                kind=str(item.get("kind", "")),
                title=str(item.get("title", "")),
                confidence=_coerce_confidence(item.get("confidence")),
                rationale=str(item.get("rationale", "")),
            )
        )
    proposals = []
    for item in data.get("new_categories", []) or []:
        if not isinstance(item, dict):
            continue
        proposals.append(
            CategoryProposal(
                kind=str(item.get("kind", "")),
                title=str(item.get("title", "")),
                confidence=_coerce_confidence(item.get("confidence")),
                rationale=str(item.get("rationale", "")),
                suggested_parent=str(item.get("suggested_parent", "")),
            )
        )
    confidence = max([m.confidence for m in matches] + [0.0])
    return LinkDecision(
        status="needs_review",
        method=method,
        confidence=confidence,
        matches=matches,
        new_categories=proposals,
        rationale=str(data.get("rationale", "")),
        linker_strategy=_parse_linker_strategy(data.get("linker_strategy")),
        classification_gate=_parse_classification_gate(data.get("classification_gate")),
    )


def _parse_classification_gate(value: Any) -> ClassificationGate | None:
    if not isinstance(value, dict):
        return None
    return ClassificationGate(
        complexity=_enum_value(value.get("complexity"), _COMPLEXITY_VALUES, "moderate"),
        importance=_enum_value(value.get("importance"), _SALIENCE_VALUES, "medium"),
        depth=_enum_value(value.get("depth"), _DEPTH_VALUES, "moderate"),
        enough_information=_bool_value(value.get("enough_information"), True),
        ambiguity_level=_enum_value(
            value.get("ambiguity_level"),
            _AMBIGUITY_VALUES,
            "medium",
        ),
        requires_policy_judgment=_bool_value(
            value.get("requires_policy_judgment"),
            False,
        ),
        requires_new_domain_judgment=_bool_value(
            value.get("requires_new_domain_judgment"),
            False,
        ),
        escalate_to_claude=_optional_bool(value.get("escalate_to_claude")),
        rationale=str(value.get("rationale") or "").strip(),
    )


def _parse_linker_strategy(value: Any) -> LinkerStrategy | None:
    if not isinstance(value, dict):
        return None
    policy = value.get("candidate_retrieval_policy")
    if not isinstance(policy, dict):
        policy = {}
    return LinkerStrategy(
        abstraction_level=_enum_value(
            value.get("abstraction_level"),
            _ABSTRACTION_LEVELS,
            "summary",
        ),
        knowledge_role=_enum_value(
            value.get("knowledge_role"),
            _KNOWLEDGE_ROLES,
            "working_summary",
        ),
        salience=_enum_value(value.get("salience"), _SALIENCE_VALUES, "medium"),
        salience_reasons=_string_list(value.get("salience_reasons")),
        narrative_axis=_slug_list(value.get("narrative_axis")),
        linker_mode=_enum_value(value.get("linker_mode"), _LINKER_MODES, "semantic_similarity"),
        relation_priors=_enum_list(value.get("relation_priors"), _RELATION_PRIORS),
        candidate_retrieval_policy=CandidateRetrievalPolicy(
            use_project_overlap=_bool_value(policy.get("use_project_overlap"), True),
            use_area_overlap=_bool_value(policy.get("use_area_overlap"), True),
            use_tag_overlap=_bool_value(policy.get("use_tag_overlap"), True),
            use_embedding_similarity=_bool_value(
                policy.get("use_embedding_similarity"),
                True,
            ),
            use_graph_neighbors=_bool_value(policy.get("use_graph_neighbors"), True),
            use_recency=_bool_value(policy.get("use_recency"), True),
            max_candidates=_int_value(policy.get("max_candidates"), 25),
        ),
        semantic_density=_enum_value(
            value.get("semantic_density"),
            _SEMANTIC_DENSITIES,
            "medium",
        ),
        max_auto_links=_int_value(value.get("max_auto_links"), 3),
        max_candidate_links=_int_value(value.get("max_candidate_links"), 10),
        distinguishing_features=_string_list(value.get("distinguishing_features")),
        concept_abstraction_candidates=_string_list(
            value.get("concept_abstraction_candidates")
        ),
    )


def _enum_value(value: Any, allowed: set[str], default: str) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    return text if text in allowed else default


def _enum_list(value: Any, allowed: set[str]) -> list[str]:
    result = []
    for item in _string_list(value):
        normalized = item.strip().lower().replace("-", "_").replace(" ", "_")
        normalized = re.sub(r"[^a-z0-9_/]+", "_", normalized).strip("_/")
        if normalized in allowed and normalized not in result:
            result.append(normalized)
    return result


def _slug_list(value: Any) -> list[str]:
    result = []
    for item in _string_list(value):
        slug = item.strip().lower().replace(" ", "-").replace("_", "-")
        slug = re.sub(r"[^a-z0-9/-]+", "-", slug)
        slug = re.sub(r"-{2,}", "-", slug).strip("-/")
        if slug and slug not in result:
            result.append(slug)
    return result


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


def _bool_value(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return default


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "on", "y"}:
            return True
        if lowered in {"false", "no", "0", "off", "n"}:
            return False
    return None


def _int_value(value: Any, default: int) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _coerce_confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _top_existing_match(decision: LinkDecision, catalog: DomainCatalog) -> DomainMatch | None:
    valid = _validated_matches(decision.matches, catalog)
    return max(valid, key=lambda m: m.confidence, default=None)


def _axes_from_catalog(catalog: DomainCatalog) -> list[ClassificationAxis]:
    keys = sorted({domain.kind for domain in catalog.domains})
    if not keys:
        return legacy_axes()
    if set(keys).issubset({"project", "area"}):
        legacy = {axis.key: axis for axis in legacy_axes()}
        return [legacy[key] for key in ("project", "area") if key in keys]
    return [
        ClassificationAxis(
            key=key,
            label=key.title(),
            dirs=[],
            target_dir="",
            link_field=f"{key}_links",
            candidate_field=f"candidate_{key}",
            corrected_field=f"corrected_{key}",
        )
        for key in keys
    ]


def _available_axes(
    catalog: DomainCatalog,
    axes: Iterable[ClassificationAxis] | None = None,
) -> set[str]:
    domain_kinds = {domain.kind for domain in catalog.domains}
    if axes is None:
        return domain_kinds
    return {axis.key for axis in axes if axis.key in domain_kinds}


def _has_all_available_axes(
    matches: list[DomainMatch],
    catalog: DomainCatalog,
    axes: Iterable[ClassificationAxis] | None = None,
) -> bool:
    available = _available_axes(catalog, axes)
    if not available:
        return False
    matched = {match.kind for match in matches}
    return available.issubset(matched)


def _all_axes_have_confident_existing_matches(
    decision: LinkDecision,
    catalog: DomainCatalog,
    axes: Iterable[ClassificationAxis],
    min_confidence: float,
) -> bool:
    axis_keys = {axis.key for axis in axes}
    if not axis_keys:
        return False
    matched = {
        match.kind
        for match in _validated_matches(
            decision.matches,
            catalog,
            min_confidence=min_confidence,
        )
    }
    return axis_keys.issubset(matched)


def _gate_says_local_is_enough(gate: ClassificationGate | None) -> bool:
    if gate is None:
        return False
    if gate.escalate_to_claude is True:
        return False
    if not gate.enough_information:
        return True
    if gate.requires_policy_judgment or gate.requires_new_domain_judgment:
        return False
    if gate.importance in {"high", "critical"}:
        return False
    if gate.ambiguity_level != "low":
        return False
    if gate.escalate_to_claude is False:
        return True
    return (
        gate.complexity == "simple"
        and gate.depth == "shallow"
        and gate.importance in {"low", "medium"}
    )


def _should_escalate_to_claude(
    decision: LinkDecision,
    catalog: DomainCatalog,
    axes: Iterable[ClassificationAxis],
    *,
    claude_provider: LLMProvider | None,
    remote_escalate_min: float,
    remote_auto_link: float,
) -> bool:
    if claude_provider is None:
        return False
    if decision.new_categories:
        return True
    gate = decision.classification_gate
    if _all_axes_have_confident_existing_matches(
        decision,
        catalog,
        axes,
        remote_auto_link,
    ):
        return not _gate_says_local_is_enough(gate)
    if _gate_says_local_is_enough(gate):
        return False
    if gate and gate.escalate_to_claude is True:
        return True
    top_match = _top_existing_match(decision, catalog)
    if top_match is None:
        return True
    return (
        top_match.confidence >= remote_escalate_min
        or bool(_validated_matches(decision.matches, catalog, min_confidence=remote_auto_link))
    )


def _with_gate_note(rationale: str, gate: ClassificationGate | None) -> str:
    if gate is None or not gate.rationale:
        return rationale
    note = f"Local gate: {gate.rationale}"
    return f"{rationale} {note}".strip() if rationale else note


def _missing_axis_keys(
    matches: list[DomainMatch],
    proposals: list[CategoryProposal],
    axes: Iterable[ClassificationAxis],
) -> list[str]:
    covered = {match.kind for match in matches}
    covered.update(proposal.kind for proposal in proposals)
    return [axis.key for axis in axes if axis.key not in covered]


def _with_missing_axis_note(
    rationale: str,
    matches: list[DomainMatch],
    proposals: list[CategoryProposal],
    axes: Iterable[ClassificationAxis],
) -> str:
    missing = _missing_axis_keys(matches, proposals, axes)
    if not missing:
        return rationale
    note = "Missing classification axes: " + ", ".join(missing) + "."
    return f"{rationale} {note}".strip() if rationale else note


def _validated_matches(
    matches: list[DomainMatch],
    catalog: DomainCatalog,
    *,
    min_confidence: float | None = None,
) -> list[DomainMatch]:
    return [
        match
        for match in matches
        if catalog.find(match.title, match.kind)
        and (min_confidence is None or match.confidence >= min_confidence)
    ]


def apply_link_decision(
    note_path: Path,
    decision: LinkDecision,
    catalog: DomainCatalog,
    *,
    axes: Iterable[ClassificationAxis] | None = None,
    vault_path: Path | None = None,
    dry_run: bool = False,
) -> list[str]:
    resolved_axes = list(axes) if axes is not None else _axes_from_catalog(catalog)
    axis_map = _axis_by_key(resolved_axes)
    resolved_vault_path = vault_path or _catalog_vault_path(catalog)
    link_axis_pairs: list[tuple[str, str]] = []
    for match in _validated_matches(decision.matches, catalog):
        domain = catalog.find(match.title, match.kind)
        if domain:
            link_axis_pairs.append((match.kind, domain.wikilink))

    if decision.status == "linked":
        for proposal in decision.new_categories:
            axis = axis_map.get(proposal.kind)
            if axis is None:
                continue
            link = _ensure_domain_for_proposal(
                proposal,
                axis,
                catalog,
                note_path=note_path,
                vault_path=resolved_vault_path,
                dry_run=dry_run,
            )
            if link:
                link_axis_pairs.append((axis.key, link))

    links = [link for _, link in link_axis_pairs]

    if dry_run:
        return links

    fm, body = read_note(note_path)
    links_by_axis: dict[str, list[str]] = {}
    titles_by_axis = _decision_titles_by_axis(decision, resolved_axes, catalog)
    for axis in resolved_axes:
        axis_links = [
            link
            for kind, link in link_axis_pairs
            if kind == axis.key
        ]
        existing = _as_list(fm.get(axis.link_field) or [])
        links_by_axis[axis.key] = _unique([*existing, *axis_links])

    axis_frontmatter = {
        axis.link_field: links_by_axis.get(axis.key, [])
        for axis in resolved_axes
    }
    scalar_axis_frontmatter = _scalar_axis_frontmatter(
        resolved_axes,
        links_by_axis,
        titles_by_axis,
        catalog,
    )
    fm.update(
        {
            **axis_frontmatter,
            **scalar_axis_frontmatter,
            **_linker_strategy_frontmatter(decision.linker_strategy),
            **_classification_gate_frontmatter(decision.classification_gate),
            "classification_status": decision.status,
            "classification_method": decision.method,
            "classification_confidence": round(decision.confidence, 3),
            "classification_rationale": decision.rationale,
            "classified_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    body = replace_project_links_section(
        body,
        links_by_axis.get("project", []),
        links_by_axis.get("area", []),
        axes=resolved_axes,
        links_by_axis=links_by_axis,
    )
    write_note(note_path, fm, body)
    return links


def _linker_strategy_frontmatter(strategy: LinkerStrategy | None) -> dict[str, Any]:
    return (strategy or LinkerStrategy()).to_frontmatter()


def _classification_gate_frontmatter(gate: ClassificationGate | None) -> dict[str, Any]:
    return (gate or ClassificationGate()).to_frontmatter()


def _scalar_axis_frontmatter(
    axes: Iterable[ClassificationAxis],
    links_by_axis: dict[str, list[str]],
    titles_by_axis: dict[str, list[str]],
    catalog: DomainCatalog,
) -> dict[str, str]:
    updates: dict[str, str] = {}
    for axis in axes:
        links = links_by_axis.get(axis.key, [])
        if not links:
            continue
        titles = titles_by_axis.get(axis.key) or _titles_from_links(axis.key, links, catalog)
        if titles:
            updates[axis.key] = titles[0]
    return updates


def sync_axis_fields_from_links(
    note_path: Path,
    catalog: DomainCatalog,
    *,
    axes: Iterable[ClassificationAxis] | None = None,
    dry_run: bool = False,
) -> dict[str, str]:
    resolved_axes = list(axes) if axes is not None else _axes_from_catalog(catalog)
    fm, body = read_note(note_path)
    updates: dict[str, str] = {}
    for axis in resolved_axes:
        links = _as_list(fm.get(axis.link_field) or [])
        titles = _titles_from_links(axis.key, links, catalog)
        if not titles:
            continue
        title = titles[0]
        if fm.get(axis.key) != title:
            updates[axis.key] = title
    if updates and not dry_run:
        fm.update(updates)
        write_note(note_path, fm, body)
    return updates


def backfill_linker_metadata_fields(note_path: Path, *, dry_run: bool = False) -> list[str]:
    """Fill deterministic linker metadata fields needed by linker retrieval."""
    fm, body = read_note(note_path)
    sections = _sections(body)
    updates: dict[str, Any] = {}

    title = str(fm.get("title") or _extract_heading(body) or note_path.stem).strip()
    summary = str(fm.get("linker_summary") or "").strip()
    if not summary:
        summary = _first_section(sections, "핵심 요약") or _first_body_paragraph(body)
        if summary:
            updates["linker_summary"] = _compact_text(summary, 500)

    for field, section in (
        ("key_claims", "중요한 인사이트"),
        ("long_term_knowledge_candidates", "장기 지식 후보"),
    ):
        if field not in fm:
            updates[field] = _section_items(sections, section)

    if "decisions" not in fm:
        decision_items = [
            item
            for item in [
                *_section_items(sections, "중요한 인사이트"),
                *_section_items(sections, "Permanent Note 후보"),
            ]
            if _looks_like_decision(item)
        ]
        updates["decisions"] = decision_items

    if "action_items" not in fm:
        updates["action_items"] = _section_items(sections, "실행할 일")

    if "concepts" not in fm:
        concepts = _slug_list(
            [
                *_string_list(fm.get("tags")),
                *_string_list(fm.get("project")),
                *_string_list(fm.get("area")),
                title,
            ]
        )
        updates["concepts"] = concepts[:10]

    if "system_components" not in fm:
        updates["system_components"] = []

    if "temporal_context" not in fm:
        updates["temporal_context"] = {
            "stage": "unknown",
            "follows_up": [],
            "decision_timing": "unknown",
        }

    action_items = updates.get("action_items", fm.get("action_items") or [])
    decisions = updates.get("decisions", fm.get("decisions") or [])
    if "has_action_items" not in fm:
        updates["has_action_items"] = bool(action_items)
    if "actionable" not in fm:
        updates["actionable"] = bool(action_items)
    if "has_decision" not in fm:
        updates["has_decision"] = bool(decisions)
    if "decision_count" not in fm:
        updates["decision_count"] = len(decisions) if isinstance(decisions, list) else 0

    if updates and not dry_run:
        fm.update(updates)
        write_note(note_path, fm, body)
    return sorted(updates)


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


def _section_items(sections: dict[str, str], title: str) -> list[str]:
    text = sections.get(title, "")
    result = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- [ ]"):
            item = stripped[5:].strip()
        elif stripped.startswith("- "):
            item = stripped[2:].strip()
        else:
            continue
        if item and item != "없음":
            result.append(item)
    compact = _compact_text(text, 500)
    if not result and compact and compact != "없음":
        result.append(compact)
    return result


def _compact_text(text: str, max_len: int) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    return compact[:max_len].rstrip()


def _looks_like_decision(text: str) -> bool:
    lowered = text.lower()
    markers = (
        "decide",
        "decision",
        "chosen",
        "confirmed",
        "adopt",
        "policy",
        "결정",
        "확정",
        "채택",
        "방향",
    )
    return any(marker in lowered for marker in markers)


def _decision_titles_by_axis(
    decision: LinkDecision,
    axes: Iterable[ClassificationAxis],
    catalog: DomainCatalog,
) -> dict[str, list[str]]:
    axis_keys = {axis.key for axis in axes}
    titles_by_axis: dict[str, list[str]] = {axis_key: [] for axis_key in axis_keys}
    for match in _validated_matches(decision.matches, catalog):
        if match.kind in axis_keys:
            titles_by_axis[match.kind].append(match.title)
    if decision.status == "linked":
        for proposal in decision.new_categories:
            if proposal.kind in axis_keys:
                titles_by_axis[proposal.kind].append(proposal.title)
    return {
        axis_key: _unique(titles)
        for axis_key, titles in titles_by_axis.items()
    }


def _titles_from_links(axis_key: str, links: Iterable[Any], catalog: DomainCatalog) -> list[str]:
    titles: list[str] = []
    for link in links:
        link_text = str(link)
        domain = catalog.find(link_text, axis_key)
        if domain:
            titles.append(domain.title)
            continue
        fallback = _title_from_wikilink(link_text)
        if fallback:
            titles.append(fallback)
    return _unique(titles)


def _title_from_wikilink(link: str) -> str:
    value = link.strip()
    if value.startswith("[[") and value.endswith("]]"):
        value = value[2:-2]
    value = value.split("|", 1)[0].strip()
    if not value:
        return ""
    return Path(value).with_suffix("").name


def _catalog_vault_path(catalog: DomainCatalog) -> Path | None:
    if not catalog.domains:
        return None
    return catalog.domains[0].vault_path


def _ensure_domain_for_proposal(
    proposal: CategoryProposal,
    axis: ClassificationAxis,
    catalog: DomainCatalog,
    *,
    note_path: Path,
    vault_path: Path | None,
    dry_run: bool,
) -> str | None:
    existing = catalog.find(proposal.title, proposal.kind)
    if existing:
        return existing.wikilink
    if vault_path is None:
        return None
    domain_path = vault_path / axis.target_dir / f"{safe_filename(proposal.title)}.md"
    try:
        domain_link = f"[[{domain_path.relative_to(vault_path).with_suffix('')}]]"
    except ValueError:
        domain_link = f"[[{domain_path.stem}]]"
    if dry_run:
        return domain_link
    if not domain_path.exists():
        domain_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            source_link = f"[[{note_path.relative_to(vault_path).with_suffix('')}]]"
        except ValueError:
            source_link = f"[[{note_path.stem}]]"
        domain_fm = {
            "type": axis.key,
            "title": proposal.title,
            "status": "active",
            "created": datetime.now(timezone.utc).isoformat(),
            "created_from_classification": source_link,
            "classification_confidence": round(proposal.confidence, 3),
            "classification_rationale": proposal.rationale,
        }
        domain_body = f"# {proposal.title}\n\n## Notes\n\n"
        write_note(domain_path, domain_fm, domain_body)
    catalog.domains.append(
        Domain(
            kind=axis.key,
            title=proposal.title,
            path=domain_path,
            vault_path=vault_path,
            aliases=[],
            description=proposal.rationale,
        )
    )
    return domain_link


def _link_kind(link: str, catalog: DomainCatalog) -> str:
    domain = catalog.find(link)
    return domain.kind if domain else ""


def _unique(values: Iterable[Any]) -> list[Any]:
    seen = set()
    result = []
    for value in values:
        key = str(value)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def replace_project_links_section(
    body: str,
    project_links: list[str],
    area_links: list[str],
    *,
    axes: Iterable[ClassificationAxis] | None = None,
    links_by_axis: dict[str, list[str]] | None = None,
) -> str:
    resolved_axes = list(axes) if axes is not None else legacy_axes()
    if links_by_axis is None:
        links_by_axis = {"project": project_links, "area": area_links}
    section = [
        "## 프로젝트 연결",
        "",
    ]
    for axis in resolved_axes:
        items = [f"- {link}" for link in links_by_axis.get(axis.key, [])] or ["- (none)"]
        section.extend([f"### {axis.label}", *items, ""])
    replacement = "\n".join(section)
    pattern = re.compile(r"## 프로젝트 연결\n[\s\S]*?(?=\n## |\Z)")
    if pattern.search(body):
        return pattern.sub(replacement.rstrip(), body).rstrip() + "\n"
    return body.rstrip() + "\n\n" + replacement


def write_category_candidates(
    vault_path: Path,
    candidates_dir: Path,
    note_path: Path,
    decision: LinkDecision,
    *,
    axes: Iterable[ClassificationAxis] | None = None,
    dry_run: bool = False,
) -> list[Path]:
    resolved_axes = list(axes) if axes is not None else legacy_axes()
    axis_map = _axis_by_key(resolved_axes)
    written = []
    try:
        related_link = f"[[{note_path.relative_to(vault_path).with_suffix('')}]]"
    except ValueError:
        related_link = f"[[{note_path.stem}]]"
    for proposal in decision.new_categories:
        axis = axis_map.get(proposal.kind)
        if axis is None:
            continue
        stem = safe_filename(proposal.title)
        path = candidates_dir / f"{stem}.md"
        written.append(path)
        if dry_run:
            continue
        if path.exists():
            fm, body = read_note(path)
            related = _unique([*(fm.get("related_notes") or []), related_link])
            fm["related_notes"] = related
            if not fm.get(axis.candidate_field):
                fm[axis.candidate_field] = proposal.title
            fm[f"confidence_{axis.key}"] = round(proposal.confidence, 3)
            fm[f"rationale_{axis.key}"] = proposal.rationale
            write_note(path, fm, body)
            continue
        candidate_fields = {
            configured_axis.candidate_field: (
                proposal.title if configured_axis.key == axis.key else None
            )
            for configured_axis in resolved_axes
        }
        corrected_fields = {
            configured_axis.corrected_field: None
            for configured_axis in resolved_axes
        }
        confidence_fields = {
            f"confidence_{configured_axis.key}": (
                round(proposal.confidence, 3) if configured_axis.key == axis.key else None
            )
            for configured_axis in resolved_axes
        }
        rationale_fields = {
            f"rationale_{configured_axis.key}": (
                proposal.rationale if configured_axis.key == axis.key else None
            )
            for configured_axis in resolved_axes
        }
        fm = {
            "type": "category_candidate",
            "status": "pending",
            "decision": "pending",
            **candidate_fields,
            **corrected_fields,
            **confidence_fields,
            **rationale_fields,
            "target_dir": axis.target_dir,
            "proposed_by": decision.method,
            "related_notes": [related_link],
            "suggested_parent": proposal.suggested_parent,
            "rationale": proposal.rationale,
            "user_feedback": None,
            "corrected_parent": None,
            "created": datetime.now(timezone.utc).isoformat(),
        }
        body = (
            f"# {proposal.title}\n\n"
            "## Rationale\n\n"
            f"{proposal.rationale or decision.rationale or '(none)'}\n\n"
            "## Related Notes\n\n"
            f"- {related_link}\n"
        )
        candidates_dir.mkdir(parents=True, exist_ok=True)
        write_note(path, fm, body)
    return written


def write_decision_log(classification_dir: Path, event: dict[str, Any]) -> None:
    classification_dir.mkdir(parents=True, exist_ok=True)
    path = classification_dir / "decisions.jsonl"
    event = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def read_feedback_context(classification_dir: Path, max_lines: int = 20) -> str:
    chunks = []
    for name in ("feedback.jsonl", "decisions.jsonl"):
        path = classification_dir / name
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        chunks.append(f"{name} recent entries:\n" + "\n".join(lines[-max_lines:]))
    return "\n\n".join(chunks)


def review_categories(
    vault_path: Path,
    candidates_dir: Path,
    review_path: Path,
    axes: Iterable[ClassificationAxis] | None = None,
) -> Path:
    resolved_axes = list(axes) if axes is not None else legacy_axes()
    pending = []
    if candidates_dir.is_dir():
        for path in sorted(candidates_dir.glob("*.md")):
            fm, _ = read_note(path)
            if fm.get("type") == "category_candidate" and fm.get("status") == "pending":
                rel = path.relative_to(vault_path).with_suffix("")
                pending.append((path, fm, f"[[{rel}]]"))
    lines = [
        "---",
        "type: category_review_dashboard",
        f"updated: {datetime.now(timezone.utc).isoformat()}",
        "---",
        "",
        "# Category Review",
        "",
        "## Pending",
        "",
    ]
    if pending:
        for _, fm, link in pending:
            candidates = _candidate_field_summary(fm)
            lines.append(f"- {link} — {candidates}")
    else:
        lines.append("- (none)")
    lines.extend(
        [
            "",
            "## Dataview",
            "",
            "```dataview",
            "TABLE "
            + ", ".join([axis.candidate_field for axis in resolved_axes])
            + ", decision, proposed_by",
            f'FROM "{candidates_dir.relative_to(vault_path)}"',
            'WHERE type = "category_candidate" AND status = "pending"',
            "SORT file.name ASC",
            "```",
            "",
        ]
    )
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text("\n".join(lines), encoding="utf-8")
    return review_path


def _candidate_field_summary(frontmatter: dict[str, Any]) -> str:
    parts = []
    for key, value in sorted(frontmatter.items()):
        if key.startswith("candidate_") and value:
            axis = key.removeprefix("candidate_")
            parts.append(f"{axis}: {value}")
    return ", ".join(parts) if parts else "no candidate axis"


def apply_feedback(
    vault_path: Path,
    candidates_dir: Path,
    classification_dir: Path,
    catalog: DomainCatalog,
    *,
    axes: Iterable[ClassificationAxis] | None = None,
    dry_run: bool = False,
) -> list[str]:
    resolved_axes = list(axes) if axes is not None else legacy_axes()
    actions: list[str] = []
    if not candidates_dir.is_dir():
        return actions
    feedback_log = classification_dir / "feedback.jsonl"
    if not dry_run:
        classification_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(candidates_dir.glob("*.md")):
        fm, body = read_note(path)
        if fm.get("type") != "category_candidate" or fm.get("status") != "pending":
            continue
        decision = str(fm.get("decision") or "pending").lower()
        if decision not in ("approve", "reject", "correct"):
            continue
        action = _apply_single_feedback(
            vault_path,
            path,
            fm,
            body,
            catalog,
            axes=resolved_axes,
            dry_run=dry_run,
        )
        actions.append(action)
        if not dry_run:
            event = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "candidate": str(path.relative_to(vault_path)),
                "decision": decision,
                "candidate_values": _candidate_values(fm, resolved_axes),
                "corrected_values": _corrected_values(fm, resolved_axes),
                "user_feedback": fm.get("user_feedback"),
            }
            with feedback_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
    return actions


def _apply_single_feedback(
    vault_path: Path,
    candidate_path: Path,
    fm: dict[str, Any],
    body: str,
    catalog: DomainCatalog,
    *,
    axes: Iterable[ClassificationAxis],
    dry_run: bool,
) -> str:
    decision = str(fm.get("decision") or "").lower()
    related_notes = fm.get("related_notes") or []
    if isinstance(related_notes, str):
        related_notes = [related_notes]

    if decision == "reject":
        if not dry_run:
            fm["status"] = "rejected"
            fm["applied_at"] = datetime.now(timezone.utc).isoformat()
            write_note(candidate_path, fm, body)
        return f"rejected {candidate_path.name}"

    applied_links: list[str] = []
    axis_actions: list[str] = []

    if not dry_run:
        for axis in axes:
            title = _candidate_title_for_axis(fm, axis, decision)
            if not title:
                continue
            domain = catalog.find(title, axis.key)
            domain_path = (
                domain.path
                if domain
                else vault_path / axis.target_dir / f"{safe_filename(title)}.md"
            )
            domain_link = (
                domain.wikilink
                if domain
                else f"[[{domain_path.relative_to(vault_path).with_suffix('')}]]"
            )
            if not domain_path.exists():
                domain_path.parent.mkdir(parents=True, exist_ok=True)
                domain_fm = {
                    "type": axis.key,
                    "title": title,
                    "status": "active",
                    "created": datetime.now(timezone.utc).isoformat(),
                    "created_from_candidate": f"[[{candidate_path.relative_to(vault_path).with_suffix('')}]]",
                }
                domain_body = f"# {title}\n\n## Notes\n\n"
                write_note(domain_path, domain_fm, domain_body)
            _link_related_notes(vault_path, related_notes, domain_link, axis, axes)
            applied_links.append(domain_link)
            axis_actions.append(f"{axis.key}: {domain_link}")
        fm["status"] = "approved" if decision == "approve" else "corrected"
        fm["applied_at"] = datetime.now(timezone.utc).isoformat()
        fm["applied_links"] = applied_links
        write_note(candidate_path, fm, body)
    else:
        for axis in axes:
            title = _candidate_title_for_axis(fm, axis, decision)
            if title:
                axis_actions.append(f"{axis.key}: {title}")
    return f"{decision} {candidate_path.name} -> {', '.join(axis_actions) if axis_actions else '(no axis values)'}"


def _candidate_title_for_axis(
    frontmatter: dict[str, Any],
    axis: ClassificationAxis,
    decision: str,
) -> str:
    if decision == "correct":
        return str(frontmatter.get(axis.corrected_field) or "").strip()
    return str(frontmatter.get(axis.candidate_field) or "").strip()


def _candidate_values(
    frontmatter: dict[str, Any],
    axes: Iterable[ClassificationAxis],
) -> dict[str, Any]:
    return {
        axis.key: frontmatter.get(axis.candidate_field)
        for axis in axes
        if frontmatter.get(axis.candidate_field)
    }


def _corrected_values(
    frontmatter: dict[str, Any],
    axes: Iterable[ClassificationAxis],
) -> dict[str, Any]:
    return {
        axis.key: frontmatter.get(axis.corrected_field)
        for axis in axes
        if frontmatter.get(axis.corrected_field)
    }


def _link_related_notes(
    vault_path: Path,
    related_notes: list[str],
    domain_link: str,
    axis: ClassificationAxis,
    axes: Iterable[ClassificationAxis],
) -> None:
    resolved_axes = list(axes)
    for related in related_notes:
        path = _resolve_wikilink(vault_path, str(related))
        if not path or not path.exists():
            continue
        fm, body = read_note(path)
        key = axis.link_field
        fm[key] = _unique([*_as_list(fm.get(key)), domain_link])
        fm["classification_status"] = "linked"
        links_by_axis = {
            configured_axis.key: _as_list(fm.get(configured_axis.link_field))
            for configured_axis in resolved_axes
        }
        body = replace_project_links_section(
            body,
            fm.get("project_links") or [],
            fm.get("area_links") or [],
            axes=resolved_axes,
            links_by_axis=links_by_axis,
        )
        write_note(path, fm, body)


def _resolve_wikilink(vault_path: Path, link: str) -> Path | None:
    target = link.strip()
    if target.startswith("[[") and target.endswith("]]"):
        target = target[2:-2]
    target = target.split("|", 1)[0].removesuffix(".md")
    direct = vault_path / f"{target}.md"
    if direct.exists():
        return direct
    matches = list(vault_path.rglob(f"{Path(target).name}.md"))
    return matches[0] if matches else direct


def review_policy(
    provider: LLMProvider,
    classification_dir: Path,
    current_policy: dict[str, Any],
    *,
    dry_run: bool = False,
) -> Path:
    context = read_feedback_context(classification_dir, max_lines=50)
    prompt = f"""\
Review this secondbrain classification policy.

Classification axes are policy. You may recommend changes to thresholds and
also recommend adding, removing, renaming, splitting, or merging axes when the
feedback history suggests the current axes do not match the user's mental model.
Keep each axis independent and include candidate/corrected/link field names for
any suggested new axis.

Current policy:
{json.dumps(current_policy, ensure_ascii=False, indent=2)}

Recent classification and feedback history:
{context or "(none)"}

Return JSON only:
{{
  "summary": "short policy review",
  "suggested_policy": {{
    "thresholds": {{}},
    "axes": []
  }},
  "rationale": "why this change helps"
}}
"""
    raw = provider.complete(prompt)
    data = _parse_policy_review(raw)
    reviews_dir = classification_dir / "Policy_Reviews"
    out_path = reviews_dir / f"Classification Policy Review - {datetime.now().strftime('%Y-%m-%d-%H%M%S')}.md"
    if dry_run:
        return out_path
    reviews_dir.mkdir(parents=True, exist_ok=True)
    fm = {
        "type": "classification_policy_review",
        "status": "pending",
        "policy_decision": "pending",
        "created": datetime.now(timezone.utc).isoformat(),
        "proposed_policy": data.get("suggested_policy") or {},
    }
    body = (
        "# Classification Policy Review\n\n"
        "## Summary\n\n"
        f"{data.get('summary') or '(none)'}\n\n"
        "## Rationale\n\n"
        f"{data.get('rationale') or raw}\n"
    )
    write_note(out_path, fm, body)
    return out_path


def _parse_policy_review(raw: str) -> dict[str, Any]:
    try:
        match = _JSON_BLOCK_RE.search(raw)
        payload = match.group(1) if match else raw.strip()
        data = json.loads(payload)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {"summary": "Policy review returned unparseable JSON.", "rationale": raw}


def apply_policy(classification_dir: Path, *, dry_run: bool = False) -> list[str]:
    reviews_dir = classification_dir / "Policy_Reviews"
    actions: list[str] = []
    if not reviews_dir.is_dir():
        return actions
    policy_path = classification_dir / "policy.yaml"
    policy = {}
    if policy_path.exists():
        loaded = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            policy = loaded
    for path in sorted(reviews_dir.glob("*.md")):
        fm, body = read_note(path)
        if fm.get("type") != "classification_policy_review":
            continue
        if fm.get("status") != "pending" or fm.get("policy_decision") != "approve":
            continue
        proposed = fm.get("proposed_policy") or {}
        if not isinstance(proposed, dict):
            continue
        actions.append(f"apply {path.name}")
        if dry_run:
            continue
        policy.update(proposed)
        fm["status"] = "applied"
        fm["applied_at"] = datetime.now(timezone.utc).isoformat()
        write_note(path, fm, body)
    if actions and not dry_run:
        classification_dir.mkdir(parents=True, exist_ok=True)
        policy_path.write_text(
            yaml.safe_dump(policy, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    return actions
