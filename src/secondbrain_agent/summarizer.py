"""Conversation summarizer: calls an LLMProvider and writes summary notes."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from secondbrain_agent.action_extractor import ActionItem, render_action_items_markdown
from secondbrain_agent.classifier import ClassificationResult
from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.models import Conversation
from secondbrain_agent.obsidian_writer import safe_filename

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
[Bullet list of concepts or patterns worth preserving long-term, or "없음" if none]

## Permanent Note 후보
[If a core idea is worth a permanent evergreen note, describe it in one sentence; otherwise write "없음"]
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
    tags = ["ai-chat-summary", *[tag for tag in tags if tag != "ai-chat-summary"]]
    permanent_candidate = classification.permanent_candidate if classification else False
    sensitivity = classification.sensitivity if classification else "low"
    confidence = classification.confidence if classification else 0.0

    tags_yaml = _format_tags_yaml(tags)
    source_link = f"[[{raw_note_path}]]" if raw_note_path else ""
    action_block = render_action_items_markdown(action_items or [])

    lines = [
        "---",
        "type: ai-chat-summary",
        f"source: {source_link}",
        f"source_platform: {conv.source}",
        f"source_id: {conv.source_id}",
        f'title: "{conv.title}"',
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
        f"# {conv.title} - Summary",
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
    stem = safe_filename(f"{conv.source}_{conv.source_id}_summary")
    dest = output_dir / f"{stem}.md"
    dest.write_text(
        render_summary_note(conv, summary, action_items, classification, raw_note_path),
        encoding="utf-8",
    )
    return dest
