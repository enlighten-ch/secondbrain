"""Tests for summarizer and LLM provider abstraction (updated for S012 template)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from secondbrain_agent.classifier import ClassificationResult
from secondbrain_agent.llm import (
    LLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
)
from secondbrain_agent.models import Conversation, Message
from secondbrain_agent.summarizer import (
    _build_prompt,
    LinkerMetadata,
    SystemComponent,
    parse_summary_response,
    render_summary_note,
    summary_note_filename,
    summarize_conversation,
    summarize_conversation_with_metadata,
    title_filename,
    write_summary_note,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DT = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _make_conv(source: str = "chatgpt", source_id: str = "abc123") -> Conversation:
    return Conversation(
        source=source,
        source_id=source_id,
        title="Test Conversation",
        created_at=_DT,
        messages=[
            Message(role="user", content="How do I reverse a list in Python?", created_at=_DT),
            Message(role="assistant", content="Use `list.reverse()` or slicing `lst[::-1]`.", created_at=_DT),
        ],
    )


def _make_classification(**kwargs) -> ClassificationResult:
    defaults = dict(
        project="python-utils",
        area="engineering",
        tags=["python", "algorithms"],
        note_type="summary",
        permanent_candidate=False,
        sensitivity="low",
        confidence=0.9,
        rationale="Clear technical question.",
    )
    defaults.update(kwargs)
    return ClassificationResult(**defaults)


_CANNED_SUMMARY = """\
## 핵심 요약
The user asked about reversing lists in Python. The assistant explained two approaches.

## 중요한 인사이트
- `list.reverse()` mutates in place; `lst[::-1]` returns a new list
- Choose `lst[::-1]` when you need to preserve the original list

## 장기 지식 후보
- Python list reversal patterns are commonly needed in algorithm problems

## Permanent Note 후보
없음
"""


class MockProvider(LLMProvider):
    """Records calls and returns a canned response."""

    def __init__(self, response: str = _CANNED_SUMMARY) -> None:
        self._response = response
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self._response


# ---------------------------------------------------------------------------
# LLMProvider
# ---------------------------------------------------------------------------


class TestLLMProviderInterface:
    def test_mock_provider_is_llm_provider(self):
        assert isinstance(MockProvider(), LLMProvider)

    def test_mock_provider_returns_canned_response(self):
        provider = MockProvider("hello")
        assert provider.complete("any prompt") == "hello"

    def test_mock_provider_records_calls(self):
        provider = MockProvider()
        provider.complete("prompt1")
        provider.complete("prompt2")
        assert provider.calls == ["prompt1", "prompt2"]


class TestOpenAIProvider:
    def test_instantiation(self):
        provider = OpenAIProvider(
            api_key="sk-test",
            model="gpt-4o-mini",
            max_output_tokens=1024,
        )
        assert isinstance(provider, LLMProvider)

    def test_model_is_explicit(self):
        provider = OpenAIProvider(
            api_key="sk-test",
            model="gpt-4o-mini",
            max_output_tokens=1024,
        )
        assert provider._model == "gpt-4o-mini"

    def test_client_starts_uninitialized(self):
        provider = OpenAIProvider(
            api_key="sk-test",
            model="gpt-4o-mini",
            max_output_tokens=1024,
        )
        assert provider._client is None


class TestOllamaProvider:
    def test_instantiation(self):
        provider = OllamaProvider(
            model="exaone3.5:7.8b",
            base_url="http://localhost:11434",
            temperature=0.2,
            num_ctx=4096,
            timeout_seconds=300,
            max_output_tokens=1024,
        )
        assert isinstance(provider, LLMProvider)

    def test_model_is_explicit(self):
        provider = OllamaProvider(
            model="exaone3.5:7.8b",
            base_url="http://localhost:11434",
            temperature=0.2,
            num_ctx=4096,
            timeout_seconds=300,
            max_output_tokens=1024,
        )
        assert provider._model == "exaone3.5:7.8b"

    def test_complete_posts_to_generate_endpoint(self, monkeypatch):
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return b'{"response": "local summary"}'

        def fake_urlopen(req, timeout):
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["body"] = req.data.decode("utf-8")
            return FakeResponse()

        monkeypatch.setattr("secondbrain_agent.llm.request.urlopen", fake_urlopen)
        provider = OllamaProvider(
            model="exaone3.5:7.8b",
            base_url="http://localhost:11434",
            temperature=0.2,
            num_ctx=4096,
            timeout_seconds=300,
            max_output_tokens=1024,
        )

        result = provider.complete("summarize this")

        assert result == "local summary"
        assert captured["url"] == "http://localhost:11434/api/generate"
        assert captured["timeout"] == 300
        assert '"model": "exaone3.5:7.8b"' in captured["body"]
        assert '"prompt": "summarize this"' in captured["body"]
        assert '"num_predict": 1024' in captured["body"]


class TestOpenAICompatibleProvider:
    def test_instantiation(self):
        provider = OpenAICompatibleProvider(
            model="remote-model",
            base_url="http://llm.example.com/v1",
            api_key=None,
            temperature=0.2,
            timeout_seconds=300,
            max_output_tokens=1024,
        )
        assert isinstance(provider, LLMProvider)

    def test_complete_posts_to_chat_completions_endpoint(self, monkeypatch):
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return b'{"choices": [{"message": {"content": "remote summary"}}]}'

        def fake_urlopen(req, timeout):
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["body"] = req.data.decode("utf-8")
            captured["headers"] = dict(req.header_items())
            return FakeResponse()

        monkeypatch.setattr("secondbrain_agent.llm.request.urlopen", fake_urlopen)
        provider = OpenAICompatibleProvider(
            model="remote-model",
            base_url="http://llm.example.com/v1",
            api_key="remote-key",
            temperature=0.2,
            timeout_seconds=120,
            max_output_tokens=512,
        )

        result = provider.complete("summarize this")

        assert result == "remote summary"
        assert captured["url"] == "http://llm.example.com/v1/chat/completions"
        assert captured["timeout"] == 120
        assert '"model": "remote-model"' in captured["body"]
        assert '"content": "summarize this"' in captured["body"]
        assert '"max_tokens": 512' in captured["body"]
        assert '"temperature": 0.2' in captured["body"]
        assert captured["headers"]["Authorization"] == "Bearer remote-key"


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


class TestBuildPrompt:
    def test_prompt_contains_conversation_text(self):
        conv = _make_conv()
        prompt = _build_prompt(conv)
        assert "How do I reverse a list in Python?" in prompt
        assert "Use `list.reverse()`" in prompt

    def test_prompt_contains_role_labels(self):
        conv = _make_conv()
        prompt = _build_prompt(conv)
        assert "USER:" in prompt
        assert "ASSISTANT:" in prompt

    def test_prompt_requests_korean_summary_section(self):
        conv = _make_conv()
        prompt = _build_prompt(conv)
        assert "## 핵심 요약" in prompt

    def test_prompt_requests_korean_insights_section(self):
        conv = _make_conv()
        prompt = _build_prompt(conv)
        assert "## 중요한 인사이트" in prompt

    def test_prompt_requests_korean_knowledge_section(self):
        conv = _make_conv()
        prompt = _build_prompt(conv)
        assert "## 장기 지식 후보" in prompt
        assert "self-contained" in prompt
        assert "without opening the original raw note" in prompt

    def test_prompt_requests_permanent_note_section(self):
        conv = _make_conv()
        prompt = _build_prompt(conv)
        assert "## Permanent Note 후보" in prompt
        assert "candidate note drafts" in prompt
        assert "without consulting the original raw note" in prompt

    def test_prompt_requests_linker_metadata_properties(self):
        conv = _make_conv()
        prompt = _build_prompt(conv)
        assert "```linker-metadata" in prompt
        assert "linker_summary" in prompt
        assert "key_claims" in prompt
        assert "Obsidian YAML properties" in prompt
        assert "Do not generate full YAML frontmatter" in prompt

    def test_prompt_empty_conversation(self):
        conv = Conversation(source="x", source_id="y", title="Empty", created_at=_DT)
        prompt = _build_prompt(conv)
        assert "CONVERSATION:" in prompt


# ---------------------------------------------------------------------------
# summarize_conversation
# ---------------------------------------------------------------------------


class TestSummarizeConversation:
    def test_calls_provider_complete(self):
        provider = MockProvider()
        conv = _make_conv()
        summarize_conversation(conv, provider)
        assert len(provider.calls) == 1

    def test_returns_provider_response(self):
        provider = MockProvider("my summary")
        conv = _make_conv()
        result = summarize_conversation(conv, provider)
        assert result == "my summary"

    def test_prompt_passed_to_provider(self):
        provider = MockProvider()
        conv = _make_conv()
        summarize_conversation(conv, provider)
        assert "How do I reverse a list" in provider.calls[0]

    def test_strips_linker_metadata_from_legacy_summary_return(self):
        provider = MockProvider(
            _CANNED_SUMMARY
            + "\n```linker-metadata\n"
            + "linker_summary: Python list reversal options.\n"
            + "concepts:\n  - Python Lists\n"
            + "decisions: []\n"
            + "action_items: []\n"
            + "```\n"
        )
        conv = _make_conv()
        result = summarize_conversation(conv, provider)
        assert "```linker-metadata" not in result
        assert "## 핵심 요약" in result

    def test_structured_summary_returns_metadata(self):
        provider = MockProvider(
            _CANNED_SUMMARY
            + "\n```linker-metadata\n"
            + "linker_summary: Python list reversal options.\n"
            + "key_claims:\n  - list.reverse mutates the original list.\n"
            + "decisions:\n  - Use slicing when preserving the original matters.\n"
            + "action_items: []\n"
            + "concepts:\n  - Python Lists\n"
            + "system_components:\n"
            + "  - component: Python Runtime\n"
            + "    role: execution environment\n"
            + "temporal_context:\n"
            + "  stage: reference\n"
            + "  follows_up: []\n"
            + "  decision_timing: evergreen\n"
            + "long_term_knowledge_candidates:\n"
            + "  - Prefer slicing when a non-mutating reversed list is needed.\n"
            + "has_decision: true\n"
            + "decision_count: 1\n"
            + "has_action_items: false\n"
            + "actionable: false\n"
            + "```\n"
        )
        conv = _make_conv()
        result = summarize_conversation_with_metadata(conv, provider)
        assert result.linker_metadata.linker_summary == "Python list reversal options."
        assert result.linker_metadata.concepts == ["python-lists"]
        assert result.linker_metadata.system_components[0].component == "python-runtime"
        assert result.linker_metadata.decision_count == 1

    def test_malformed_metadata_falls_back_safely(self):
        result = parse_summary_response(_CANNED_SUMMARY + "\n```linker-metadata\n[broken\n```\n")
        assert result.markdown_summary.startswith("## 핵심 요약")
        assert result.linker_metadata.linker_summary == ""


# ---------------------------------------------------------------------------
# render_summary_note — frontmatter
# ---------------------------------------------------------------------------


class TestRenderSummaryNoteFrontmatter:
    def test_contains_frontmatter_delimiters(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert note.startswith("---\n")
        assert "---" in note[4:]

    def test_frontmatter_has_type_summary(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "type: ai-chat-summary" in note

    def test_frontmatter_has_source_platform(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "source_platform: chatgpt" in note

    def test_frontmatter_has_source_id(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "source_id: abc123" in note

    def test_frontmatter_has_title(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert 'title: "Test Conversation - Summary"' in note

    def test_frontmatter_has_created(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "created: 2024-01-01" in note

    def test_frontmatter_has_status_processed(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "status: review" in note

    def test_frontmatter_has_project_default(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "project: unknown" in note

    def test_frontmatter_has_area_default(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "area: unknown" in note

    def test_frontmatter_has_tags_empty(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert '"ai-chat-summary"' in note

    def test_frontmatter_has_permanent_candidate_false(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "permanent_candidate: false" in note

    def test_frontmatter_has_sensitivity_default(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "sensitivity: normal" in note

    def test_frontmatter_has_confidence_default(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "confidence: 0.00" in note

    def test_frontmatter_source_wikilink_when_raw_note_path_given(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY, raw_note_path="chatgpt_abc123_raw")
        assert "source: [[chatgpt_abc123_raw]]" in note

    def test_frontmatter_source_empty_when_no_raw_note_path(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "source: \n" in note or "source: " in note

    def test_frontmatter_includes_linker_metadata_when_provided(self):
        conv = _make_conv()
        metadata = LinkerMetadata(
            linker_summary="Python list reversal options.",
            key_claims=["list.reverse mutates the original list."],
            decisions=["Use slicing when preserving the original matters."],
            concepts=["python-lists"],
            system_components=[
                SystemComponent(component="python-runtime", role="execution environment")
            ],
            has_decision=True,
            decision_count=1,
        )
        note = render_summary_note(conv, _CANNED_SUMMARY, linker_metadata=metadata)
        parsed = yaml.safe_load(note.split("---", 2)[1])
        assert parsed["linker_summary"] == "Python list reversal options."
        assert parsed["key_claims"] == ["list.reverse mutates the original list."]
        assert parsed["concepts"] == ["python-lists"]
        assert parsed["system_components"] == [
            {"component": "python-runtime", "role": "execution environment"}
        ]
        assert parsed["has_decision"] is True


# ---------------------------------------------------------------------------
# render_summary_note — classification integration
# ---------------------------------------------------------------------------


class TestRenderSummaryNoteClassification:
    def test_classification_project_in_frontmatter(self):
        conv = _make_conv()
        cls = _make_classification(project="python-utils")
        note = render_summary_note(conv, _CANNED_SUMMARY, classification=cls)
        assert "project: python-utils" in note

    def test_classification_area_in_frontmatter(self):
        conv = _make_conv()
        cls = _make_classification(area="engineering")
        note = render_summary_note(conv, _CANNED_SUMMARY, classification=cls)
        assert "area: engineering" in note

    def test_classification_tags_in_frontmatter(self):
        conv = _make_conv()
        cls = _make_classification(tags=["python", "algorithms"])
        note = render_summary_note(conv, _CANNED_SUMMARY, classification=cls)
        assert '"python"' in note
        assert '"algorithms"' in note

    def test_classification_tags_are_sanitized_in_frontmatter(self):
        conv = _make_conv()
        cls = _make_classification(tags=["#AI Chat", "C++ Notes", "2026"])
        note = render_summary_note(conv, _CANNED_SUMMARY, classification=cls)
        assert 'tags: ["ai-chat-summary", "ai-chat", "c-notes", "tag-2026"]' in note

    def test_classification_tags_empty_list(self):
        conv = _make_conv()
        cls = _make_classification(tags=[])
        note = render_summary_note(conv, _CANNED_SUMMARY, classification=cls)
        assert '"ai-chat-summary"' in note

    def test_classification_permanent_candidate_true(self):
        conv = _make_conv()
        cls = _make_classification(permanent_candidate=True)
        note = render_summary_note(conv, _CANNED_SUMMARY, classification=cls)
        assert "permanent_candidate: true" in note

    def test_classification_sensitivity_high(self):
        conv = _make_conv()
        cls = _make_classification(sensitivity="high")
        note = render_summary_note(conv, _CANNED_SUMMARY, classification=cls)
        assert "sensitivity: high" in note

    def test_classification_confidence_in_frontmatter(self):
        conv = _make_conv()
        cls = _make_classification(confidence=0.9)
        note = render_summary_note(conv, _CANNED_SUMMARY, classification=cls)
        assert "confidence: 0.90" in note

    def test_project_connection_section_reflects_classification(self):
        conv = _make_conv()
        cls = _make_classification(project="python-utils", area="engineering")
        note = render_summary_note(conv, _CANNED_SUMMARY, classification=cls)
        assert "## 프로젝트 연결" in note
        assert "**Project:** python-utils" in note
        assert "**Area:** engineering" in note


# ---------------------------------------------------------------------------
# render_summary_note — body sections
# ---------------------------------------------------------------------------


class TestRenderSummaryNoteBody:
    def test_h1_title_line(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "# Test Conversation - Summary" in note

    def test_contains_핵심_요약_section(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "## 핵심 요약" in note

    def test_contains_중요한_인사이트_section(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "## 중요한 인사이트" in note

    def test_contains_실행할_일_section(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "## 실행할 일" in note

    def test_contains_프로젝트_연결_section(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "## 프로젝트 연결" in note

    def test_contains_장기_지식_후보_section(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "## 장기 지식 후보" in note

    def test_contains_permanent_note_후보_section(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "## Permanent Note 후보" in note

    def test_contains_원본_링크_section(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "## 원본 링크" in note

    def test_summary_text_embedded(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "The user asked about reversing lists" in note

    def test_원본_링크_contains_wikilink(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY, raw_note_path="chatgpt_abc123_raw")
        assert "[[chatgpt_abc123_raw]]" in note

    def test_원본_링크_fallback_when_no_path(self):
        conv = _make_conv()
        note = render_summary_note(conv, _CANNED_SUMMARY)
        assert "raw note path not provided" in note


# ---------------------------------------------------------------------------
# write_summary_note
# ---------------------------------------------------------------------------


class TestWriteSummaryNote:
    def test_creates_file(self, tmp_path: Path):
        conv = _make_conv()
        path = write_summary_note(conv, _CANNED_SUMMARY, tmp_path)
        assert path.exists()

    def test_filename_uses_note_title(self, tmp_path: Path):
        conv = _make_conv()
        path = write_summary_note(conv, _CANNED_SUMMARY, tmp_path)
        assert path.name == "Test Conversation - Summary.md"

    def test_summary_note_filename_matches_rendered_title(self):
        conv = _make_conv()
        assert summary_note_filename(conv) == "Test Conversation - Summary.md"

    def test_title_filename_preserves_spaces_and_replaces_unsafe_chars(self):
        assert title_filename("ROS Service: Callback Summary") == "ROS Service- Callback Summary"

    def test_filename_ends_with_md(self, tmp_path: Path):
        conv = _make_conv()
        path = write_summary_note(conv, _CANNED_SUMMARY, tmp_path)
        assert path.suffix == ".md"

    def test_file_content_matches_render(self, tmp_path: Path):
        conv = _make_conv()
        cls = _make_classification()
        path = write_summary_note(conv, _CANNED_SUMMARY, tmp_path, classification=cls, raw_note_path="chatgpt_abc123_raw")
        expected = render_summary_note(conv, _CANNED_SUMMARY, classification=cls, raw_note_path="chatgpt_abc123_raw")
        assert path.read_text(encoding="utf-8") == expected

    def test_creates_output_dir_if_missing(self, tmp_path: Path):
        conv = _make_conv()
        nested = tmp_path / "a" / "b" / "c"
        write_summary_note(conv, _CANNED_SUMMARY, nested)
        assert nested.is_dir()

    def test_returns_path_to_written_file(self, tmp_path: Path):
        conv = _make_conv()
        path = write_summary_note(conv, _CANNED_SUMMARY, tmp_path)
        assert isinstance(path, Path)
        assert path.parent == tmp_path

    def test_write_with_classification(self, tmp_path: Path):
        conv = _make_conv()
        cls = _make_classification(project="ml-tools", sensitivity="medium")
        path = write_summary_note(conv, _CANNED_SUMMARY, tmp_path, classification=cls)
        content = path.read_text(encoding="utf-8")
        assert "project: ml-tools" in content
        assert "sensitivity: medium" in content
