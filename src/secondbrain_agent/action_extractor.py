"""Action item extractor: identifies actionable tasks from AI conversation summaries.

Uses an LLMProvider to extract structured action items from a conversation or summary
text.  Falls back to an empty list on any parse error.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.models import Conversation

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```")

_PRIORITY_VALUES = ("high", "medium", "low")

_PROMPT_TEMPLATE = """\
You are a knowledge assistant. Read the following AI conversation and extract all \
actionable tasks or action items that the user or assistant committed to or recommended.

CONVERSATION TITLE: {title}

CONVERSATION:
{conversation_text}

Return ONLY valid JSON — an array of objects, each with exactly these keys:
[
  {{
    "text": "<concise description of the action item>",
    "source": "<whose action: user | assistant | both>",
    "priority": "<high | medium | low>",
    "due_date": "<ISO date string or null>"
  }}
]

If there are no action items, return an empty array: []
"""


@dataclass
class ActionItem:
    text: str
    source: str
    priority: str
    due_date: Optional[str] = None


class ActionItemExtractor:
    """Extract action items from a Conversation using a configured LLMProvider."""

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider

    def extract(self, conv: Conversation) -> list[ActionItem]:
        """Return a list of ActionItems from *conv*, falling back to [] on error."""
        prompt = self._build_prompt(conv)
        raw = self._provider.complete(prompt)
        return self._parse_response(raw)

    def _build_prompt(self, conv: Conversation) -> str:
        lines = [f"{msg.role.upper()}: {msg.content}" for msg in conv.messages]
        conversation_text = "\n\n".join(lines) or "(empty)"
        return _PROMPT_TEMPLATE.format(
            title=conv.title,
            conversation_text=conversation_text,
        )

    def _parse_response(self, raw: str) -> list[ActionItem]:
        try:
            data = self._extract_json(raw)
            if not isinstance(data, list):
                return []
            return [self._parse_item(item) for item in data if isinstance(item, dict)]
        except Exception:
            return []

    def _extract_json(self, text: str) -> object:
        match = _JSON_BLOCK_RE.search(text)
        payload = match.group(1) if match else text.strip()
        return json.loads(payload)

    def _parse_item(self, item: dict) -> ActionItem:
        text = str(item.get("text", "")).strip() or "Unknown action"
        source = str(item.get("source", "user")).strip()
        priority = str(item.get("priority", "medium")).strip().lower()
        if priority not in _PRIORITY_VALUES:
            priority = "medium"
        due_date_raw = item.get("due_date")
        due_date = str(due_date_raw).strip() if due_date_raw and str(due_date_raw).strip() not in ("", "null", "None") else None
        return ActionItem(text=text, source=source, priority=priority, due_date=due_date)


def render_action_items_markdown(items: list[ActionItem]) -> str:
    """Render action items as Markdown checkboxes for inclusion in summary notes."""
    if not items:
        return "- (no action items identified)"
    lines = []
    for item in items:
        suffix_parts = [f"[{item.priority}]", f"({item.source})"]
        if item.due_date:
            suffix_parts.append(f"due: {item.due_date}")
        suffix = " ".join(suffix_parts)
        lines.append(f"- [ ] {item.text} {suffix}")
    return "\n".join(lines)
