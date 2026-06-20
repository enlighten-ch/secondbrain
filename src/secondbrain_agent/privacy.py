"""Privacy and sensitivity filter for conversation content.

Masks common secret patterns before sending text to a cloud LLM and detects
sensitive conversations that should be routed to manual review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from secondbrain_agent.models import Conversation
from secondbrain_agent.obsidian_writer import safe_filename

# (compiled_pattern, replacement) pairs applied left-to-right
_MASK_RULES: list[tuple[re.Pattern, str]] = [
    # PEM private keys (multi-line)
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----"),
        "***MASKED_PRIVATE_KEY***",
    ),
    # OpenAI / Anthropic-style bearer keys: sk-... or sk-ant-...
    (
        re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
        "***MASKED_API_KEY***",
    ),
    # AWS access key IDs
    (
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "***MASKED_AWS_KEY***",
    ),
    # Generic key/token/secret/password assignments (key = "value" or key: value)
    (
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|bearer[_-]?token"
            r"|client[_-]?secret|private[_-]?key|password|passwd|pwd|secret)\s*[:=]\s*['\"]?([^\s'\"]{6,})['\"]?",
            re.MULTILINE,
        ),
        r"\1=***MASKED***",
    ),
    # Database connection strings containing credentials (user:pass@host)
    (
        re.compile(r"(?i)(postgres|mysql|mongodb|redis|amqp)://[^:@\s]+:[^@\s]+@"),
        r"\1://***MASKED***@",
    ),
]


@dataclass
class SensitivityResult:
    is_sensitive: bool
    reasons: list[str] = field(default_factory=list)


class PrivacyFilter:
    """Detect and mask sensitive information in conversation text."""

    def __init__(self, sensitive_keywords: list[str] | None = None) -> None:
        self._keywords = [kw.lower() for kw in (sensitive_keywords or [])]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def mask(self, text: str) -> str:
        """Return *text* with known secret patterns replaced by placeholders."""
        for pattern, replacement in _MASK_RULES:
            text = pattern.sub(replacement, text)
        return text

    def check_text(self, text: str) -> SensitivityResult:
        """Return a SensitivityResult for arbitrary text."""
        reasons: list[str] = []

        for pattern, _ in _MASK_RULES:
            if pattern.search(text):
                # Use a short, human-readable label derived from the pattern
                label = pattern.pattern[:60].split("\\")[0].strip("(?i)(")
                reasons.append(f"Matched secret pattern: {label!r}")

        text_lower = text.lower()
        for kw in self._keywords:
            if kw in text_lower:
                reasons.append(f"Detected sensitive keyword: {kw!r}")

        return SensitivityResult(is_sensitive=bool(reasons), reasons=reasons)

    def check_conversation(self, conv: Conversation) -> SensitivityResult:
        """Check all messages in *conv* for sensitive content."""
        combined = "\n".join(msg.content for msg in conv.messages)
        return self.check_text(combined)

    def mask_conversation(self, conv: Conversation) -> Conversation:
        """Return a new Conversation with all message content masked."""
        from secondbrain_agent.models import Message  # avoid circular at module level

        masked_messages = [
            Message(
                role=msg.role,
                content=self.mask(msg.content),
                created_at=msg.created_at,
            )
            for msg in conv.messages
        ]
        return Conversation(
            source=conv.source,
            source_id=conv.source_id,
            title=conv.title,
            created_at=conv.created_at,
            messages=masked_messages,
        )


# ------------------------------------------------------------------
# Needs_Review note writer
# ------------------------------------------------------------------


def write_needs_review_note(
    conv: Conversation,
    reasons: list[str],
    output_dir: Path,
    *,
    source_file: str | None = None,
    detected_sensitivity: str = "high",
) -> Path:
    """Write a Needs_Review Markdown note and return the path written."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_filename(f"{conv.source}_{conv.source_id}_needs_review")
    dest = output_dir / f"{stem}.md"

    now = datetime.now(tz=timezone.utc).isoformat()
    reasons_md = "\n".join(f"- {r}" for r in reasons) if reasons else "- (unspecified)"

    content_lines = [
        "---",
        f"source: {conv.source}",
        f"source_id: {conv.source_id}",
        f'title: "{conv.title}"',
        f"created_at: {conv.created_at.isoformat()}",
        "note_type: needs_review",
        f"source_file: {source_file or ''}",
        f"detected_sensitivity: {detected_sensitivity}",
        f"review_created_at: {now}",
        "status: needs_review",
        "---",
        "",
        f"# {conv.title} — Needs Review",
        "",
        "This conversation was **not automatically processed** because it may contain sensitive information.",
        "",
        "## Source File",
        "",
        f"- {source_file or '(unknown)'}",
        "",
        "## Detected Sensitivity",
        "",
        f"- {detected_sensitivity}",
        "",
        "## Detection Reasons",
        "",
        reasons_md,
        "",
        "## Recommended Action",
        "",
        "1. Review the original source file for sensitive content.",
        "2. Remove or redact sensitive information if appropriate.",
        "3. Re-run `process` after manual review.",
        "",
    ]
    dest.write_text("\n".join(content_lines), encoding="utf-8")
    return dest
