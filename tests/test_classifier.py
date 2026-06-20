"""Tests for structured classification model (S010)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from secondbrain_agent.classifier import (
    ClassificationResult,
    Classifier,
    _DEFAULT_NOTE_TYPES,
)
from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.models import Conversation, Message

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DT = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _make_conv(title: str = "Test Conversation", content: str = "Hello world") -> Conversation:
    return Conversation(
        source="chatgpt",
        source_id="test001",
        title=title,
        created_at=_DT,
        messages=[Message(role="user", content=content, created_at=_DT)],
    )


def _valid_json(**overrides) -> str:
    payload = {
        "project": "ProjectA",
        "area": "Engineering",
        "tags": ["python", "testing"],
        "note_type": "how-to",
        "permanent_candidate": False,
        "sensitivity": "low",
        "confidence": 0.9,
        "rationale": "This is a technical how-to conversation.",
    }
    payload.update(overrides)
    return json.dumps(payload)


class MockProvider(LLMProvider):
    def __init__(self, response: str) -> None:
        self._response = response

    def complete(self, prompt: str) -> str:
        return self._response


# ---------------------------------------------------------------------------
# ClassificationResult dataclass
# ---------------------------------------------------------------------------


class TestClassificationResultDataclass:
    def test_has_all_required_fields(self):
        result = ClassificationResult(
            project="ProjectA",
            area="Engineering",
            tags=["python"],
            note_type="how-to",
            permanent_candidate=True,
            sensitivity="low",
            confidence=0.9,
            rationale="A test rationale.",
        )
        assert result.project == "ProjectA"
        assert result.area == "Engineering"
        assert result.tags == ["python"]
        assert result.note_type == "how-to"
        assert result.permanent_candidate is True
        assert result.sensitivity == "low"
        assert result.confidence == 0.9
        assert result.rationale == "A test rationale."

    def test_tags_can_be_empty_list(self):
        result = ClassificationResult(
            project="unknown",
            area="unknown",
            tags=[],
            note_type="other",
            permanent_candidate=False,
            sensitivity="low",
            confidence=0.0,
            rationale="",
        )
        assert result.tags == []


# ---------------------------------------------------------------------------
# Classifier — valid classification
# ---------------------------------------------------------------------------


class TestClassifierValidResponse:
    def test_parses_valid_json(self):
        provider = MockProvider(_valid_json())
        clf = Classifier(
            provider,
            projects=["ProjectA", "ProjectB"],
            areas=["Engineering", "Design"],
        )
        result = clf.classify(_make_conv())
        assert isinstance(result, ClassificationResult)

    def test_project_field(self):
        provider = MockProvider(_valid_json(project="ProjectA"))
        clf = Classifier(provider, projects=["ProjectA", "ProjectB"])
        result = clf.classify(_make_conv())
        assert result.project == "ProjectA"

    def test_area_field(self):
        provider = MockProvider(_valid_json(area="Engineering"))
        clf = Classifier(provider, areas=["Engineering", "Design"])
        result = clf.classify(_make_conv())
        assert result.area == "Engineering"

    def test_tags_field(self):
        provider = MockProvider(_valid_json(tags=["python", "testing"]))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.tags == ["python", "testing"]

    def test_invalid_tags_are_sanitized(self):
        provider = MockProvider(_valid_json(tags=["#AI Chat", "C++ Notes", "2026", "ai-chat"]))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.tags == ["ai-chat", "c-notes", "tag-2026"]

    def test_note_type_field(self):
        provider = MockProvider(_valid_json(note_type="how-to"))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.note_type == "how-to"

    def test_permanent_candidate_true(self):
        provider = MockProvider(_valid_json(permanent_candidate=True))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.permanent_candidate is True

    def test_permanent_candidate_false(self):
        provider = MockProvider(_valid_json(permanent_candidate=False))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.permanent_candidate is False

    def test_sensitivity_field(self):
        provider = MockProvider(_valid_json(sensitivity="medium"))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.sensitivity == "medium"

    def test_confidence_field(self):
        provider = MockProvider(_valid_json(confidence=0.85))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert abs(result.confidence - 0.85) < 1e-9

    def test_rationale_field(self):
        provider = MockProvider(_valid_json(rationale="My rationale."))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.rationale == "My rationale."

    def test_strips_markdown_code_fence(self):
        fenced = "```json\n" + _valid_json() + "\n```"
        provider = MockProvider(fenced)
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert isinstance(result, ClassificationResult)
        assert result.project != "unknown" or result.area != "unknown"  # not a fallback

    def test_strips_plain_code_fence(self):
        fenced = "```\n" + _valid_json() + "\n```"
        provider = MockProvider(fenced)
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.note_type == "how-to"


# ---------------------------------------------------------------------------
# Classifier — configured projects/areas/note_types constraint
# ---------------------------------------------------------------------------


class TestClassifierConfiguredConstraints:
    def test_project_not_in_configured_list_becomes_unknown(self):
        provider = MockProvider(_valid_json(project="UnknownProject"))
        clf = Classifier(provider, projects=["ProjectA", "ProjectB"])
        result = clf.classify(_make_conv())
        assert result.project == "unknown"

    def test_area_not_in_configured_list_becomes_unknown(self):
        provider = MockProvider(_valid_json(area="NonExistentArea"))
        clf = Classifier(provider, areas=["Engineering", "Design"])
        result = clf.classify(_make_conv())
        assert result.area == "unknown"

    def test_no_projects_configured_accepts_any_project(self):
        provider = MockProvider(_valid_json(project="AnythingGoes"))
        clf = Classifier(provider, projects=[])
        result = clf.classify(_make_conv())
        assert result.project == "AnythingGoes"

    def test_no_areas_configured_accepts_any_area(self):
        provider = MockProvider(_valid_json(area="AnythingGoes"))
        clf = Classifier(provider, areas=[])
        result = clf.classify(_make_conv())
        assert result.area == "AnythingGoes"

    def test_note_type_not_in_configured_list_becomes_other(self):
        provider = MockProvider(_valid_json(note_type="invalid-type"))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.note_type == "other"

    def test_custom_note_types_accepted(self):
        provider = MockProvider(_valid_json(note_type="design-doc"))
        clf = Classifier(provider, note_types=["design-doc", "adr"])
        result = clf.classify(_make_conv())
        assert result.note_type == "design-doc"

    def test_custom_note_type_not_in_list_becomes_other(self):
        provider = MockProvider(_valid_json(note_type="summary"))
        clf = Classifier(provider, note_types=["design-doc", "adr"])
        result = clf.classify(_make_conv())
        assert result.note_type == "other"

    def test_invalid_sensitivity_defaults_to_low(self):
        provider = MockProvider(_valid_json(sensitivity="extreme"))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.sensitivity == "low"

    def test_confidence_clamped_above_one(self):
        provider = MockProvider(_valid_json(confidence=1.5))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.confidence == 1.0

    def test_confidence_clamped_below_zero(self):
        provider = MockProvider(_valid_json(confidence=-0.2))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.confidence == 0.0

    def test_default_note_types_include_standard_values(self):
        for nt in ("summary", "how-to", "reference", "log", "idea", "meeting", "other"):
            assert nt in _DEFAULT_NOTE_TYPES


# ---------------------------------------------------------------------------
# Classifier — fallback on malformed / missing JSON
# ---------------------------------------------------------------------------


class TestClassifierFallback:
    def test_plain_text_response_returns_default(self):
        provider = MockProvider("I could not classify this conversation.")
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.project == "unknown"
        assert result.area == "unknown"
        assert result.tags == []
        assert result.note_type == "other"
        assert result.permanent_candidate is False
        assert result.sensitivity == "low"
        assert result.confidence == 0.0

    def test_empty_response_returns_default(self):
        provider = MockProvider("")
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.project == "unknown"

    def test_partial_json_missing_fields_returns_default(self):
        provider = MockProvider('{"project": "ProjectA"}')
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.project == "unknown"
        assert result.confidence == 0.0

    def test_invalid_json_returns_default(self):
        provider = MockProvider("{not valid json}")
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.note_type == "other"

    def test_fallback_rationale_mentions_failure(self):
        provider = MockProvider("garbage response")
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert "failed" in result.rationale.lower() or "malformed" in result.rationale.lower()

    def test_returns_classification_result_type_on_fallback(self):
        provider = MockProvider("not json at all")
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert isinstance(result, ClassificationResult)

    def test_null_tags_becomes_empty_list(self):
        # Tags field is a non-list type — coerced to []
        provider = MockProvider(_valid_json(tags="not-a-list"))
        clf = Classifier(provider)
        result = clf.classify(_make_conv())
        assert result.tags == []


# ---------------------------------------------------------------------------
# Classifier — prompt construction
# ---------------------------------------------------------------------------


class TestClassifierPrompt:
    def _capture_prompt(self, clf: Classifier, conv: Conversation) -> str:
        captured: list[str] = []

        class CapturingProvider(LLMProvider):
            def complete(self, prompt: str) -> str:
                captured.append(prompt)
                return _valid_json()

        clf._provider = CapturingProvider()
        clf.classify(conv)
        return captured[0]

    def test_prompt_contains_conversation_title(self):
        clf = Classifier(MockProvider(_valid_json()))
        conv = _make_conv(title="My Special Conversation")
        prompt = self._capture_prompt(clf, conv)
        assert "My Special Conversation" in prompt

    def test_prompt_contains_message_content(self):
        clf = Classifier(MockProvider(_valid_json()))
        conv = _make_conv(content="What is dependency injection?")
        prompt = self._capture_prompt(clf, conv)
        assert "What is dependency injection?" in prompt

    def test_prompt_lists_configured_projects(self):
        clf = Classifier(MockProvider(_valid_json()), projects=["Alpha", "Beta"])
        prompt = self._capture_prompt(clf, _make_conv())
        assert "Alpha" in prompt
        assert "Beta" in prompt

    def test_prompt_lists_configured_areas(self):
        clf = Classifier(MockProvider(_valid_json()), areas=["Engineering", "Design"])
        prompt = self._capture_prompt(clf, _make_conv())
        assert "Engineering" in prompt
        assert "Design" in prompt

    def test_prompt_lists_note_types(self):
        clf = Classifier(MockProvider(_valid_json()))
        prompt = self._capture_prompt(clf, _make_conv())
        assert "how-to" in prompt
        assert "summary" in prompt

    def test_prompt_mentions_tag_rules(self):
        clf = Classifier(MockProvider(_valid_json()))
        prompt = self._capture_prompt(clf, _make_conv())
        assert "Tag rules:" in prompt
        assert "English lowercase" in prompt
        assert "leading #" in prompt
