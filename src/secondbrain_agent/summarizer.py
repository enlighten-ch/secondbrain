"""Conversation summarizer: calls an LLMProvider and writes summary notes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from secondbrain_agent.action_extractor import ActionItem, render_action_items_markdown
from secondbrain_agent.classifier import ClassificationResult
from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.models import Conversation
from secondbrain_agent.tags import sanitize_tags

_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_MULTI_SPACE = re.compile(r"\s+")
_MULTI_DASH = re.compile(r"-{2,}")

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
"""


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
    return provider.complete(_build_prompt(conv))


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
    return "\n".join(lines)


def write_summary_note(
    conv: Conversation,
    summary: str,
    output_dir: Path,
    action_items: Optional[list[ActionItem]] = None,
    classification: Optional[ClassificationResult] = None,
    raw_note_path: Optional[str] = None,
) -> Path:
    """Write summary note to output_dir and return the path written."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / summary_note_filename(conv)
    dest.write_text(
        render_summary_note(conv, summary, action_items, classification, raw_note_path),
        encoding="utf-8",
    )
    return dest
