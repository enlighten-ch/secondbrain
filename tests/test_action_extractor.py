"""Tests for action item extractor (S011)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from secondbrain_agent.action_extractor import (
    ActionItem,
    ActionItemExtractor,
    render_action_items_markdown,
)
from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.models import Conversation, Message

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DT = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _make_conv(title: str = "Test Conversation", content: str = "Let's fix the bug.") -> Conversation:
    return Conversation(
        source="chatgpt",
        source_id="test001",
        title=title,
        created_at=_DT,
        messages=[Message(role="user", content=content, created_at=_DT)],
    )


def _valid_json_response(items: list[dict] | None = None) -> str:
    if items is None:
        items = [
            {
                "text": "Fix the authentication bug",
                "source": "user",
                "priority": "high",
                "due_date": "2024-01-15",
            }
        ]
    return json.dumps(items)


class MockProvider(LLMProvider):
    def __init__(self, response: str) -> None:
        self._response = response

    def complete(self, prompt: str) -> str:
        return self._response


# ---------------------------------------------------------------------------
# ActionItem dataclass
# ---------------------------------------------------------------------------


class TestActionItemDataclass:
    def test_has_required_fields(self):
        item = ActionItem(text="Do something", source="user", priority="high")
        assert item.text == "Do something"
        assert item.source == "user"
        assert item.priority == "high"
        assert item.due_date is None

    def test_optional_due_date(self):
        item = ActionItem(text="Do something", source="assistant", priority="medium", due_date="2024-03-01")
        assert item.due_date == "2024-03-01"

    def test_fields_are_mutable(self):
        item = ActionItem(text="x", source="user", priority="low")
        item.text = "updated"
        assert item.text == "updated"


# ---------------------------------------------------------------------------
# ActionItemExtractor — valid responses
# ---------------------------------------------------------------------------


class TestActionItemExtractorValidResponse:
    def test_single_action_item_returned(self):
        provider = MockProvider(_valid_json_response())
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert len(items) == 1
        assert items[0].text == "Fix the authentication bug"
        assert items[0].priority == "high"
        assert items[0].source == "user"
        assert items[0].due_date == "2024-01-15"

    def test_multiple_action_items(self):
        payload = [
            {"text": "Write tests", "source": "assistant", "priority": "medium", "due_date": None},
            {"text": "Deploy fix", "source": "user", "priority": "high", "due_date": "2024-02-01"},
        ]
        provider = MockProvider(json.dumps(payload))
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert len(items) == 2
        assert items[0].text == "Write tests"
        assert items[0].due_date is None
        assert items[1].text == "Deploy fix"
        assert items[1].due_date == "2024-02-01"

    def test_empty_array_returns_empty_list(self):
        provider = MockProvider("[]")
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items == []

    def test_null_due_date_becomes_none(self):
        payload = [{"text": "Review PR", "source": "user", "priority": "low", "due_date": None}]
        provider = MockProvider(json.dumps(payload))
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items[0].due_date is None

    def test_string_null_due_date_becomes_none(self):
        payload = [{"text": "Review PR", "source": "user", "priority": "low", "due_date": "null"}]
        provider = MockProvider(json.dumps(payload))
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items[0].due_date is None


# ---------------------------------------------------------------------------
# ActionItemExtractor — JSON in markdown code fences
# ---------------------------------------------------------------------------


class TestActionItemExtractorCodeFence:
    def test_json_wrapped_in_code_fence(self):
        raw = "```json\n" + _valid_json_response() + "\n```"
        provider = MockProvider(raw)
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert len(items) == 1

    def test_json_wrapped_in_generic_fence(self):
        raw = "```\n" + _valid_json_response() + "\n```"
        provider = MockProvider(raw)
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert len(items) == 1


# ---------------------------------------------------------------------------
# ActionItemExtractor — validation / coercion
# ---------------------------------------------------------------------------


class TestActionItemExtractorValidation:
    def test_invalid_priority_defaults_to_medium(self):
        payload = [{"text": "Do thing", "source": "user", "priority": "urgent", "due_date": None}]
        provider = MockProvider(json.dumps(payload))
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items[0].priority == "medium"

    def test_missing_text_uses_fallback(self):
        payload = [{"source": "user", "priority": "low", "due_date": None}]
        provider = MockProvider(json.dumps(payload))
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items[0].text == "Unknown action"

    def test_missing_source_uses_fallback(self):
        payload = [{"text": "Do thing", "priority": "high", "due_date": None}]
        provider = MockProvider(json.dumps(payload))
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items[0].source == "user"

    def test_missing_priority_uses_medium(self):
        payload = [{"text": "Do thing", "source": "assistant", "due_date": None}]
        provider = MockProvider(json.dumps(payload))
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items[0].priority == "medium"


# ---------------------------------------------------------------------------
# ActionItemExtractor — fallback on error
# ---------------------------------------------------------------------------


class TestActionItemExtractorFallback:
    def test_invalid_json_returns_empty_list(self):
        provider = MockProvider("not valid json at all")
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items == []

    def test_non_array_json_returns_empty_list(self):
        provider = MockProvider('{"text": "item"}')
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items == []

    def test_empty_string_returns_empty_list(self):
        provider = MockProvider("")
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items == []

    def test_non_dict_array_items_are_skipped(self):
        provider = MockProvider('["string", 42, null]')
        extractor = ActionItemExtractor(provider)
        items = extractor.extract(_make_conv())
        assert items == []


# ---------------------------------------------------------------------------
# ActionItemExtractor — prompt content
# ---------------------------------------------------------------------------


class TestActionItemExtractorPrompt:
    def test_prompt_contains_conversation_title(self):
        captured: list[str] = []

        class CapturingProvider(LLMProvider):
            def complete(self, prompt: str) -> str:
                captured.append(prompt)
                return "[]"

        conv = _make_conv(title="My Special Conversation")
        ActionItemExtractor(CapturingProvider()).extract(conv)
        assert "My Special Conversation" in captured[0]

    def test_prompt_contains_message_content(self):
        captured: list[str] = []

        class CapturingProvider(LLMProvider):
            def complete(self, prompt: str) -> str:
                captured.append(prompt)
                return "[]"

        conv = _make_conv(content="Please fix the critical bug immediately")
        ActionItemExtractor(CapturingProvider()).extract(conv)
        assert "Please fix the critical bug immediately" in captured[0]

    def test_empty_conversation_uses_placeholder(self):
        captured: list[str] = []

        class CapturingProvider(LLMProvider):
            def complete(self, prompt: str) -> str:
                captured.append(prompt)
                return "[]"

        conv = Conversation(
            source="chatgpt",
            source_id="empty",
            title="Empty",
            created_at=_DT,
            messages=[],
        )
        ActionItemExtractor(CapturingProvider()).extract(conv)
        assert "(empty)" in captured[0]


# ---------------------------------------------------------------------------
# render_action_items_markdown
# ---------------------------------------------------------------------------


class TestRenderActionItemsMarkdown:
    def test_empty_list_returns_placeholder(self):
        result = render_action_items_markdown([])
        assert "no action items" in result.lower()

    def test_single_item_formatted_as_checkbox(self):
        items = [ActionItem(text="Fix bug", source="user", priority="high")]
        result = render_action_items_markdown(items)
        assert "- [ ] Fix bug" in result
        assert "[high]" in result
        assert "(user)" in result

    def test_due_date_included_when_present(self):
        items = [ActionItem(text="Deploy", source="assistant", priority="medium", due_date="2024-03-01")]
        result = render_action_items_markdown(items)
        assert "due: 2024-03-01" in result

    def test_no_due_date_not_shown(self):
        items = [ActionItem(text="Deploy", source="assistant", priority="medium", due_date=None)]
        result = render_action_items_markdown(items)
        assert "due:" not in result

    def test_multiple_items_produce_multiple_checkboxes(self):
        items = [
            ActionItem(text="Task A", source="user", priority="high"),
            ActionItem(text="Task B", source="assistant", priority="low"),
        ]
        result = render_action_items_markdown(items)
        lines = [l for l in result.splitlines() if l.startswith("- [ ]")]
        assert len(lines) == 2

    def test_all_priority_levels_rendered(self):
        for priority in ("high", "medium", "low"):
            items = [ActionItem(text="x", source="user", priority=priority)]
            result = render_action_items_markdown(items)
            assert f"[{priority}]" in result


# ---------------------------------------------------------------------------
# Integration: action items appear in summary note
# ---------------------------------------------------------------------------


class TestSummaryNoteIntegration:
    def test_render_summary_note_includes_action_items_section(self):
        from secondbrain_agent.summarizer import render_summary_note

        conv = _make_conv()
        items = [ActionItem(text="Review code", source="user", priority="high")]
        note = render_summary_note(conv, "Test summary text", action_items=items)
        assert "## 실행할 일" in note
        assert "- [ ] Review code" in note

    def test_render_summary_note_no_action_items_shows_placeholder(self):
        from secondbrain_agent.summarizer import render_summary_note

        conv = _make_conv()
        note = render_summary_note(conv, "Test summary text", action_items=[])
        assert "## 실행할 일" in note
        assert "no action items" in note.lower()

    def test_render_summary_note_default_action_items_is_empty(self):
        from secondbrain_agent.summarizer import render_summary_note

        conv = _make_conv()
        note = render_summary_note(conv, "Test summary text")
        assert "## 실행할 일" in note

    def test_write_summary_note_includes_action_items(self, tmp_path):
        from secondbrain_agent.summarizer import write_summary_note

        conv = _make_conv()
        items = [ActionItem(text="Ship it", source="user", priority="medium")]
        path = write_summary_note(conv, "Summary content", tmp_path, action_items=items)
        content = path.read_text(encoding="utf-8")
        assert "## 실행할 일" in content
        assert "- [ ] Ship it" in content
