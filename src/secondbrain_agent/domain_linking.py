"""Project/Area linking and category feedback workflow."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.obsidian_writer import safe_filename


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?", re.DOTALL)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```")
_H1_RE = re.compile(r"^#\s+(.+)", re.MULTILINE)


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
    project_dirs: Iterable[str],
    area_dirs: Iterable[str],
) -> DomainCatalog:
    domains: list[Domain] = []
    for kind, dirs in (("project", project_dirs), ("area", area_dirs)):
        for rel_dir in dirs:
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
                        kind=kind,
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
            fm, _ = read_note(path)
            if fm.get("classification_status") in ("linked", "candidate", "needs_review"):
                continue
            notes.append(path)
            if limit is not None and len(notes) >= limit:
                return notes
    return notes


def classify_note(
    note_path: Path,
    catalog: DomainCatalog,
    primary_provider: LLMProvider,
    *,
    claude_provider: LLMProvider | None = None,
    remote_auto_link: float = 0.82,
    remote_escalate_min: float = 0.45,
    claude_auto_link: float = 0.86,
    claude_candidate: float = 0.75,
    feedback_context: str = "",
) -> LinkDecision:
    fm, body = read_note(note_path)
    note_payload = {
        "title": fm.get("title") or note_path.stem,
        "path": note_path.name,
        "frontmatter": fm,
        "body": body[:5000],
    }
    primary = _ask_classifier(
        primary_provider,
        note_payload=note_payload,
        catalog=catalog,
        mode="primary",
        feedback_context=feedback_context,
    )
    top_primary = _top_existing_match(primary, catalog)
    primary_confident = _validated_matches(
        primary.matches,
        catalog,
        min_confidence=remote_auto_link,
    )
    if primary_confident and (
        _has_all_available_axes(primary_confident, catalog) or claude_provider is None
    ):
        return LinkDecision(
            status="linked",
            method="remote_auto",
            confidence=max(m.confidence for m in primary_confident),
            matches=primary_confident,
            rationale=primary.rationale,
        )

    should_escalate = (
        claude_provider is not None
        and (
            top_primary is None
            or top_primary.confidence >= remote_escalate_min
            or bool(primary_confident)
        )
    )
    if should_escalate:
        escalated = _ask_classifier(
            claude_provider,
            note_payload=note_payload,
            catalog=catalog,
            mode="claude_escalation",
            feedback_context=feedback_context,
        )
        top_claude = _top_existing_match(escalated, catalog)
        claude_confident = _validated_matches(
            escalated.matches,
            catalog,
            min_confidence=claude_auto_link,
        )
        if claude_confident and _has_all_available_axes(claude_confident, catalog):
            return LinkDecision(
                status="linked",
                method="claude_escalated",
                confidence=max(m.confidence for m in claude_confident),
                matches=claude_confident,
                new_categories=escalated.new_categories,
                rationale=escalated.rationale,
            )
        strong_new = [
            p for p in escalated.new_categories if p.confidence >= claude_candidate
        ]
        if strong_new:
            return LinkDecision(
                status="candidate",
                method="claude_category_proposal",
                confidence=max(p.confidence for p in strong_new),
                matches=claude_confident,
                new_categories=strong_new,
                rationale=escalated.rationale,
            )
        return LinkDecision(
            status="needs_review",
            method="claude_escalated",
            confidence=top_claude.confidence if top_claude else 0.0,
            matches=claude_confident,
            new_categories=escalated.new_categories,
            rationale=escalated.rationale or "Claude escalation did not produce a confident decision.",
        )

    return LinkDecision(
        status="needs_review",
        method="remote",
        confidence=top_primary.confidence if top_primary else 0.0,
        matches=_validated_matches(primary.matches, catalog),
        new_categories=primary.new_categories,
        rationale=primary.rationale or "Remote classifier confidence was too low.",
    )


def _ask_classifier(
    provider: LLMProvider,
    *,
    note_payload: dict[str, Any],
    catalog: DomainCatalog,
    mode: str,
    feedback_context: str,
) -> LinkDecision:
    prompt = _classification_prompt(
        note_payload=note_payload,
        domains=catalog.prompt_payload(),
        mode=mode,
        feedback_context=feedback_context,
    )
    raw = provider.complete(prompt)
    return parse_link_decision(raw, method=mode)


def _classification_prompt(
    *,
    note_payload: dict[str, Any],
    domains: list[dict[str, Any]],
    mode: str,
    feedback_context: str,
) -> str:
    domains_json = json.dumps(_json_safe(domains), ensure_ascii=False, indent=2)
    note_payload_json = json.dumps(_json_safe(note_payload), ensure_ascii=False, indent=2)
    return f"""\
You classify Obsidian summary notes along two independent axes: Projects and Areas.

MODE: {mode}

Rules:
- Prefer existing domains when they fit the note.
- Projects and Areas are not mutually exclusive. A note can and often should
  belong to both a Project and an Area at the same time.
- Treat Projects as active outcomes or workstreams.
- Treat Areas as ongoing responsibility, interest, or knowledge domains.
- Evaluate the Project axis and Area axis independently.
- Return the best existing Project matches and the best existing Area matches
  when both axes apply.
- Only return existing domain titles in "matches".
- Use "new_categories" only when the existing domains are insufficient for
  that specific axis.
- Return JSON only. Do not include markdown fences unless unavoidable.
- Confidence must be between 0.0 and 1.0.

Existing domains:
{domains_json}

User feedback and policy context:
{feedback_context or "(none)"}

Note to classify:
{note_payload_json}

Return exactly this JSON shape:
{{
  "matches": [
    {{"kind": "project", "title": "existing title", "confidence": 0.0, "rationale": "..."}},
    {{"kind": "area", "title": "existing title", "confidence": 0.0, "rationale": "..."}}
  ],
  "new_categories": [
    {{"kind": "project", "title": "new title", "confidence": 0.0, "rationale": "...", "suggested_parent": ""}}
  ],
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
    )


def _coerce_confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _top_existing_match(decision: LinkDecision, catalog: DomainCatalog) -> DomainMatch | None:
    valid = _validated_matches(decision.matches, catalog)
    return max(valid, key=lambda m: m.confidence, default=None)


def _available_axes(catalog: DomainCatalog) -> set[str]:
    return {domain.kind for domain in catalog.domains if domain.kind in ("project", "area")}


def _has_all_available_axes(matches: list[DomainMatch], catalog: DomainCatalog) -> bool:
    available = _available_axes(catalog)
    if not available:
        return False
    matched = {match.kind for match in matches}
    return available.issubset(matched)


def _validated_matches(
    matches: list[DomainMatch],
    catalog: DomainCatalog,
    *,
    min_confidence: float | None = None,
) -> list[DomainMatch]:
    return [
        match
        for match in matches
        if match.kind in ("project", "area")
        and catalog.find(match.title, match.kind)
        and (min_confidence is None or match.confidence >= min_confidence)
    ]


def apply_link_decision(
    note_path: Path,
    decision: LinkDecision,
    catalog: DomainCatalog,
    *,
    dry_run: bool = False,
) -> list[str]:
    links = []
    for match in _validated_matches(decision.matches, catalog):
        domain = catalog.find(match.title, match.kind)
        if domain:
            links.append(domain.wikilink)

    if dry_run:
        return links

    fm, body = read_note(note_path)
    project_links = _unique(
        [
            *(fm.get("project_links") or []),
            *[link for link in links if _link_kind(link, catalog) == "project"],
        ]
    )
    area_links = _unique(
        [
            *(fm.get("area_links") or []),
            *[link for link in links if _link_kind(link, catalog) == "area"],
        ]
    )
    fm.update(
        {
            "project_links": project_links,
            "area_links": area_links,
            "classification_status": decision.status,
            "classification_method": decision.method,
            "classification_confidence": round(decision.confidence, 3),
            "classification_rationale": decision.rationale,
            "classified_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    body = replace_project_links_section(body, project_links, area_links)
    write_note(note_path, fm, body)
    return links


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


def replace_project_links_section(body: str, project_links: list[str], area_links: list[str]) -> str:
    project_items = [f"- {link}" for link in project_links] or ["- (none)"]
    area_items = [f"- {link}" for link in area_links] or ["- (none)"]
    section = [
        "## 프로젝트 연결",
        "",
        "### Projects",
        *project_items,
        "",
        "### Areas",
        *area_items,
        "",
    ]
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
    dry_run: bool = False,
) -> list[Path]:
    written = []
    try:
        related_link = f"[[{note_path.relative_to(vault_path).with_suffix('')}]]"
    except ValueError:
        related_link = f"[[{note_path.stem}]]"
    for proposal in decision.new_categories:
        if proposal.kind not in ("project", "area"):
            continue
        target_dir = "10_Projects" if proposal.kind == "project" else "20_Areas"
        stem = safe_filename(proposal.title)
        path = candidates_dir / f"{stem}.md"
        written.append(path)
        if dry_run:
            continue
        if path.exists():
            fm, body = read_note(path)
            related = _unique([*(fm.get("related_notes") or []), related_link])
            fm["related_notes"] = related
            write_note(path, fm, body)
            continue
        fm = {
            "type": "category_candidate",
            "status": "pending",
            "decision": "pending",
            "candidate_kind": proposal.kind,
            "proposed_title": proposal.title,
            "target_dir": target_dir,
            "confidence": round(proposal.confidence, 3),
            "proposed_by": decision.method,
            "related_notes": [related_link],
            "suggested_parent": proposal.suggested_parent,
            "rationale": proposal.rationale,
            "user_feedback": None,
            "corrected_title": None,
            "corrected_kind": None,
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


def review_categories(vault_path: Path, candidates_dir: Path, review_path: Path) -> Path:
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
            lines.append(
                f"- {link} — {fm.get('candidate_kind', 'unknown')}, "
                f"confidence {fm.get('confidence', 0)}"
            )
    else:
        lines.append("- (none)")
    lines.extend(
        [
            "",
            "## Dataview",
            "",
            "```dataview",
            "TABLE candidate_kind, confidence, proposed_by, decision",
            f'FROM "{candidates_dir.relative_to(vault_path)}"',
            'WHERE type = "category_candidate" AND status = "pending"',
            "SORT confidence DESC",
            "```",
            "",
        ]
    )
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text("\n".join(lines), encoding="utf-8")
    return review_path


def apply_feedback(
    vault_path: Path,
    candidates_dir: Path,
    classification_dir: Path,
    catalog: DomainCatalog,
    *,
    dry_run: bool = False,
) -> list[str]:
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
        action = _apply_single_feedback(vault_path, path, fm, body, catalog, dry_run=dry_run)
        actions.append(action)
        if not dry_run:
            event = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "candidate": str(path.relative_to(vault_path)),
                "decision": decision,
                "proposed_title": fm.get("proposed_title"),
                "corrected_title": fm.get("corrected_title"),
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
    dry_run: bool,
) -> str:
    decision = str(fm.get("decision") or "").lower()
    kind = str(fm.get("corrected_kind") or fm.get("candidate_kind") or "project")
    title = str(fm.get("corrected_title") or fm.get("proposed_title") or candidate_path.stem)
    target_dir = "10_Projects" if kind == "project" else "20_Areas"
    related_notes = fm.get("related_notes") or []
    if isinstance(related_notes, str):
        related_notes = [related_notes]

    if decision == "reject":
        if not dry_run:
            fm["status"] = "rejected"
            fm["applied_at"] = datetime.now(timezone.utc).isoformat()
            write_note(candidate_path, fm, body)
        return f"rejected {candidate_path.name}"

    domain = catalog.find(title, kind)
    domain_path = domain.path if domain else vault_path / target_dir / f"{safe_filename(title)}.md"
    domain_link = domain.wikilink if domain else f"[[{domain_path.relative_to(vault_path).with_suffix('')}]]"

    if not dry_run:
        if not domain_path.exists():
            domain_path.parent.mkdir(parents=True, exist_ok=True)
            domain_fm = {
                "type": kind,
                "title": title,
                "status": "active",
                "created": datetime.now(timezone.utc).isoformat(),
                "created_from_candidate": f"[[{candidate_path.relative_to(vault_path).with_suffix('')}]]",
            }
            domain_body = f"# {title}\n\n## Notes\n\n"
            write_note(domain_path, domain_fm, domain_body)
        _link_related_notes(vault_path, related_notes, domain_link, kind)
        fm["status"] = "approved" if decision == "approve" else "corrected"
        fm["applied_at"] = datetime.now(timezone.utc).isoformat()
        fm["applied_link"] = domain_link
        write_note(candidate_path, fm, body)
    return f"{decision} {candidate_path.name} -> {domain_link}"


def _link_related_notes(
    vault_path: Path,
    related_notes: list[str],
    domain_link: str,
    kind: str,
) -> None:
    for related in related_notes:
        path = _resolve_wikilink(vault_path, str(related))
        if not path or not path.exists():
            continue
        fm, body = read_note(path)
        key = "project_links" if kind == "project" else "area_links"
        fm[key] = _unique([*(fm.get(key) or []), domain_link])
        fm["classification_status"] = "linked"
        body = replace_project_links_section(
            body,
            fm.get("project_links") or [],
            fm.get("area_links") or [],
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

Current policy:
{json.dumps(current_policy, ensure_ascii=False, indent=2)}

Recent classification and feedback history:
{context or "(none)"}

Return JSON only:
{{
  "summary": "short policy review",
  "suggested_policy": {{}},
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
