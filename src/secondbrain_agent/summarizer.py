"""Conversation summarizer: calls an LLMProvider and writes summary notes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from secondbrain_agent.action_extractor import ActionItem, render_action_items_markdown
from secondbrain_agent.classifier import ClassificationResult
from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.models import Conversation
from secondbrain_agent.tags import sanitize_tags

_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_MULTI_SPACE = re.compile(r"\s+")
_MULTI_DASH = re.compile(r"-{2,}")
_LINKER_METADATA_BLOCK_RE = re.compile(
    r"```linker-metadata\s*\n(.*?)\n```",
    re.DOTALL | re.IGNORECASE,
)

_PROMPT_TEMPLATE = """\
You are a knowledge assistant. Analyze the following AI conversation and produce a structured summary.

CONVERSATION:
{conversation_text}

Respond with exactly this structure (use the exact headings):

## 핵심 요약
[One paragraph overview of what was discussed]

## 중요한 인사이트
[Bullet list of the most important takeaways, decisions, or patterns]

## 장기 지식 후보
[Bullet list of reusable knowledge candidates. Each bullet must be self-contained:
state the concept, explain the reusable detail, include important constraints,
examples, commands, parameters, or decision criteria when available. The reader
should be able to reuse the knowledge without opening the original raw note.
Write "없음" if there is no reusable knowledge.]

## Permanent Note 후보
[If a core idea is worth a permanent evergreen note, write one or more
self-contained candidate note drafts. For each candidate include a candidate
title, the core idea, when to use it, key details/steps, and any caveats or
open questions. The candidate must be detailed enough to become an evergreen
note without consulting the original raw note. Otherwise write "없음".]

After the Markdown summary, add a fenced metadata block exactly like this:

```linker-metadata
linker_summary: "1-3 sentence compact summary for note-to-note candidate retrieval."
key_claims:
  - "Self-contained core claim."
decisions:
  - "Important decision made or confirmed."
action_items:
  - "Concrete action item mentioned in the conversation."
concepts:
  - english-lowercase-concept
system_components:
  - component: secondbrain-agent
    role: local-tool
temporal_context:
  stage: design
  follows_up: []
  decision_timing: current
long_term_knowledge_candidates:
  - "Reusable knowledge candidate with enough detail to stand alone."
has_decision: true
decision_count: 1
has_action_items: true
actionable: true
```

Metadata rules:
- These metadata fields will be written into Obsidian YAML properties by secondbrain-agent.
- Do not generate full YAML frontmatter.
- Do not modify or mention existing Obsidian properties such as source, tags, project_links, or area_links.
- Use empty lists when no items exist.
- concepts must be English lowercase ASCII Obsidian-safe values.
"""


@dataclass(frozen=True)
class SystemComponent:
    component: str
    role: str

    def to_frontmatter(self) -> dict[str, str]:
        return {"component": self.component, "role": self.role}


@dataclass(frozen=True)
class LinkerMetadata:
    linker_summary: str = ""
    key_claims: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)
    system_components: list[SystemComponent] = field(default_factory=list)
    temporal_context: dict[str, object] = field(default_factory=dict)
    long_term_knowledge_candidates: list[str] = field(default_factory=list)
    has_decision: bool = False
    decision_count: int = 0
    has_action_items: bool = False
    actionable: bool = False

    def to_frontmatter(self) -> dict[str, object]:
        return {
            "linker_summary": self.linker_summary,
            "key_claims": self.key_claims,
            "decisions": self.decisions,
            "action_items": self.action_items,
            "concepts": self.concepts,
            "system_components": [
                component.to_frontmatter() for component in self.system_components
            ],
            "temporal_context": self.temporal_context,
            "long_term_knowledge_candidates": self.long_term_knowledge_candidates,
            "has_decision": self.has_decision,
            "decision_count": self.decision_count,
            "has_action_items": self.has_action_items,
            "actionable": self.actionable,
        }


@dataclass(frozen=True)
class SummaryResult:
    markdown_summary: str
    linker_metadata: LinkerMetadata


def _build_prompt(conv: Conversation) -> str:
    lines = [f"{msg.role.upper()}: {msg.content}" for msg in conv.messages]
    conversation_text = "\n\n".join(lines)
    return _PROMPT_TEMPLATE.format(conversation_text=conversation_text)


def _format_tags_yaml(tags: list[str]) -> str:
    if not tags:
        return "[]"
    return "[" + ", ".join(f'"{t}"' for t in tags) + "]"


def summarize_conversation(conv: Conversation, provider: LLMProvider) -> str:
    """Return LLM-generated summary text for a conversation."""
    return parse_summary_response(provider.complete(_build_prompt(conv))).markdown_summary


def summarize_conversation_with_metadata(
    conv: Conversation,
    provider: LLMProvider,
) -> SummaryResult:
    """Return LLM-generated summary text and linker metadata."""
    return parse_summary_response(provider.complete(_build_prompt(conv)))


def parse_summary_response(raw: str) -> SummaryResult:
    """Parse a summary response, tolerating missing or malformed metadata blocks."""
    match = _LINKER_METADATA_BLOCK_RE.search(raw)
    if not match:
        return SummaryResult(raw.strip(), default_linker_metadata())
    markdown = (raw[: match.start()] + raw[match.end() :]).strip()
    try:
        metadata = _coerce_linker_metadata(_parse_metadata_payload(match.group(1)))
    except Exception:
        metadata = default_linker_metadata()
    return SummaryResult(markdown, metadata)


def default_linker_metadata() -> LinkerMetadata:
    return LinkerMetadata()


def _parse_metadata_payload(payload: str) -> dict:
    data = yaml.safe_load(payload)
    if isinstance(data, dict):
        return data
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _coerce_linker_metadata(data: dict) -> LinkerMetadata:
    decisions = _string_list(data.get("decisions"))
    action_items = _string_list(data.get("action_items"))
    system_components = []
    for item in data.get("system_components") or []:
        if not isinstance(item, dict):
            continue
        component = sanitize_tags([item.get("component")])
        role = str(item.get("role") or "").strip()
        if component and role:
            system_components.append(SystemComponent(component=component[0], role=role))
    return LinkerMetadata(
        linker_summary=str(data.get("linker_summary") or "").strip(),
        key_claims=_string_list(data.get("key_claims")),
        decisions=decisions,
        action_items=action_items,
        concepts=sanitize_tags(data.get("concepts")),
        system_components=system_components,
        temporal_context=_coerce_temporal_context(data.get("temporal_context")),
        long_term_knowledge_candidates=_string_list(
            data.get("long_term_knowledge_candidates")
        ),
        has_decision=bool(data.get("has_decision", bool(decisions))),
        decision_count=_coerce_int(data.get("decision_count"), len(decisions)),
        has_action_items=bool(data.get("has_action_items", bool(action_items))),
        actionable=bool(data.get("actionable", bool(action_items))),
    )


def _string_list(value: object) -> list[str]:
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


def _coerce_temporal_context(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, object] = {}
    for key in ("stage", "decision_timing"):
        text = str(value.get(key) or "").strip()
        if text:
            result[key] = text
    follows_up = _string_list(value.get("follows_up"))
    if follows_up:
        result["follows_up"] = follows_up
    return result


def _coerce_int(value: object, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _summary_note_title(conv: Conversation) -> str:
    return f"{conv.title} - Summary"


def title_filename(name: str, max_len: int = 100) -> str:
    name = _UNSAFE_FILENAME_CHARS.sub("-", name)
    name = _MULTI_SPACE.sub(" ", name)
    name = _MULTI_DASH.sub("-", name)
    name = name.strip(" .-")
    return name[:max_len] if name else "untitled"


def summary_note_filename(conv: Conversation) -> str:
    return f"{title_filename(_summary_note_title(conv))}.md"


def render_summary_note(
    conv: Conversation,
    summary: str,
    action_items: Optional[list[ActionItem]] = None,
    classification: Optional[ClassificationResult] = None,
    raw_note_path: Optional[str] = None,
    linker_metadata: Optional[LinkerMetadata] = None,
) -> str:
    """Render a full Obsidian summary note from a conversation and its summary."""
    project = classification.project if classification else "unknown"
    area = classification.area if classification else "unknown"
    tags = classification.tags if classification else []
    tags = sanitize_tags(["ai-chat-summary", *[tag for tag in tags if tag != "ai-chat-summary"]])
    permanent_candidate = classification.permanent_candidate if classification else False
    sensitivity = classification.sensitivity if classification else "low"
    confidence = classification.confidence if classification else 0.0

    tags_yaml = _format_tags_yaml(tags)
    source_link = f"[[{raw_note_path}]]" if raw_note_path else ""
    action_block = render_action_items_markdown(action_items or [])
    note_title = _summary_note_title(conv)

    lines = [
        "---",
        "type: ai-chat-summary",
        f"source: {source_link}",
        f"source_platform: {conv.source}",
        f"source_id: {conv.source_id}",
        f'title: "{note_title}"',
        f"created: {conv.created_at.isoformat()}",
        "status: review",
        f"project: {project}",
        f"area: {area}",
        f"tags: {tags_yaml}",
        f"permanent_candidate: {str(permanent_candidate).lower()}",
        f"sensitivity: {'normal' if sensitivity == 'low' else sensitivity}",
        f"confidence: {confidence:.2f}",
    ]
    if linker_metadata is not None:
        metadata_yaml = yaml.safe_dump(
            linker_metadata.to_frontmatter(),
            sort_keys=False,
            allow_unicode=True,
        ).strip()
        if metadata_yaml:
            lines.extend(metadata_yaml.splitlines())
    lines.extend(
        [
            "---",
            "",
            f"# {note_title}",
            "",
            summary.strip(),
            "",
            "## 실행할 일",
            "",
            action_block,
            "",
            "## 프로젝트 연결",
            "",
            f"- **Project:** {project}",
            f"- **Area:** {area}",
            "",
            "## 원본 링크",
            "",
            f"- {source_link}" if source_link else "- (raw note path not provided)",
            "",
        ]
    )
    return "\n".join(lines)


def write_summary_note(
    conv: Conversation,
    summary: str,
    output_dir: Path,
    action_items: Optional[list[ActionItem]] = None,
    classification: Optional[ClassificationResult] = None,
    raw_note_path: Optional[str] = None,
    linker_metadata: Optional[LinkerMetadata] = None,
) -> Path:
    """Write summary note to output_dir and return the path written."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / summary_note_filename(conv)
    dest.write_text(
        render_summary_note(
            conv,
            summary,
            action_items,
            classification,
            raw_note_path,
            linker_metadata,
        ),
        encoding="utf-8",
    )
    return dest
