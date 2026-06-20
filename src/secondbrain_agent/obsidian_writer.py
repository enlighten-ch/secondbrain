"""Write normalized conversations as Obsidian Markdown raw notes."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

from secondbrain_agent.models import Conversation


_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_MULTI_DASH = re.compile(r'-{2,}')
_SPACES = re.compile(r'\s+')


def safe_filename(name: str, max_len: int = 100) -> str:
    """Return a filesystem-safe filename stem from an arbitrary string."""
    name = _UNSAFE_CHARS.sub('-', name)
    name = _SPACES.sub('-', name)
    name = _MULTI_DASH.sub('-', name)
    name = name.strip('-')
    return name[:max_len] if name else 'untitled'


def conversation_filename(conv: Conversation) -> str:
    """Return the deterministic .md filename for a conversation."""
    stem = safe_filename(f"{conv.source}_{conv.source_id}")
    return f"{stem}.md"


def note_wikilink(path: Path) -> str:
    """Return an Obsidian wikilink target for a note path."""
    return f"[[{path.stem}]]"


def render_frontmatter(conv: Conversation) -> str:
    """Render YAML frontmatter block for a conversation."""
    lines = [
        "---",
        "type: ai-chat-raw",
        f"source: {conv.source}",
        f"source_id: {conv.source_id}",
        f'title: "{conv.title}"',
        f"created: {conv.created_at.date().isoformat()}",
        f"created_at: {conv.created_at.isoformat()}",
        f"imported_at: {conv.created_at.isoformat()}",
        "status: unprocessed",
        "summary_note:",
        "sensitivity: unknown",
        "tags:",
        "  - ai-chat",
        "  - raw",
        f"message_count: {len(conv.messages)}",
        "---",
    ]
    return "\n".join(lines)


def render_messages(conv: Conversation) -> str:
    """Render conversation messages as Markdown."""
    parts: list[str] = []
    for msg in conv.messages:
        role_label = msg.role.capitalize()
        parts.append(f"**{role_label}:** {msg.content}")
    return "\n\n".join(parts)


def render_note(conv: Conversation) -> str:
    """Render full Markdown note for a conversation."""
    frontmatter = render_frontmatter(conv)
    title_line = f"# {conv.title}"
    messages_block = render_messages(conv)
    return f"{frontmatter}\n\n{title_line}\n\n{messages_block}\n"


def write_note(conv: Conversation, output_dir: Path) -> Path:
    """Write a conversation note to output_dir; return the output path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / conversation_filename(conv)
    dest.write_text(render_note(conv), encoding="utf-8")
    return dest


def _split_frontmatter(content: str) -> tuple[dict, str]:
    if not content.startswith("---\n"):
        return {}, content

    end = content.find("\n---", 4)
    if end == -1:
        return {}, content

    raw_frontmatter = content[4:end]
    body_start = end + len("\n---")
    if content.startswith("\n", body_start):
        body_start += 1
    data = yaml.safe_load(raw_frontmatter) or {}
    if not isinstance(data, dict):
        data = {}
    return data, content[body_start:]


def _render_frontmatter_data(data: dict) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True).strip()


def update_raw_note_processed(
    raw_note_path: Path,
    summary_note_path: Path,
    *,
    sensitivity: str = "low",
    processed_at: datetime | None = None,
) -> Path:
    """Update a raw note frontmatter after successful summary processing."""
    content = raw_note_path.read_text(encoding="utf-8")
    frontmatter, body = _split_frontmatter(content)

    existing_processed_at = frontmatter.get("processed_at")
    if existing_processed_at:
        processed_at_value = existing_processed_at
    else:
        processed_at_value = (processed_at or datetime.now(tz=timezone.utc)).isoformat()

    frontmatter.update(
        {
            "status": "processed",
            "summary_note": note_wikilink(summary_note_path),
            "processed_at": processed_at_value,
            "sensitivity": sensitivity,
        }
    )

    raw_note_path.write_text(
        f"---\n{_render_frontmatter_data(frontmatter)}\n---\n{body}",
        encoding="utf-8",
    )
    return raw_note_path


def update_raw_note_needs_review(
    raw_note_path: Path,
    review_note_path: Path,
    *,
    sensitivity: str = "high",
    review_required_at: datetime | None = None,
) -> Path:
    """Update raw note frontmatter when automatic processing is skipped."""
    content = raw_note_path.read_text(encoding="utf-8")
    frontmatter, body = _split_frontmatter(content)

    existing_review_required_at = frontmatter.get("review_required_at")
    if existing_review_required_at:
        review_required_at_value = existing_review_required_at
    else:
        review_required_at_value = (
            review_required_at or datetime.now(tz=timezone.utc)
        ).isoformat()

    frontmatter.update(
        {
            "status": "needs_review",
            "needs_review_note": note_wikilink(review_note_path),
            "review_required_at": review_required_at_value,
            "sensitivity": sensitivity,
        }
    )

    raw_note_path.write_text(
        f"---\n{_render_frontmatter_data(frontmatter)}\n---\n{body}",
        encoding="utf-8",
    )
    return raw_note_path
