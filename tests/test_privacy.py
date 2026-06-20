"""Tests for privacy and sensitivity filter (S009)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from secondbrain_agent.models import Conversation, Message
from secondbrain_agent.privacy import (
    PrivacyFilter,
    SensitivityResult,
    write_needs_review_note,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DT = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _make_conv(content: str = "Hello world") -> Conversation:
    return Conversation(
        source="chatgpt",
        source_id="test001",
        title="Test Conversation",
        created_at=_DT,
        messages=[Message(role="user", content=content, created_at=_DT)],
    )


# ---------------------------------------------------------------------------
# PrivacyFilter.mask — pattern masking
# ---------------------------------------------------------------------------


class TestMaskPatterns:
    def test_masks_openai_api_key(self):
        text = "Use key sk-abc123XYZabcdefghijkl for auth"
        result = PrivacyFilter().mask(text)
        assert "sk-abc123XYZabcdefghijkl" not in result
        assert "***MASKED" in result

    def test_masks_aws_access_key(self):
        text = "AWS key: AKIAIOSFODNN7EXAMPLE"
        result = PrivacyFilter().mask(text)
        assert "AKIAIOSFODNN7EXAMPLE" not in result
        assert "***MASKED" in result

    def test_masks_password_assignment(self):
        text = "password=supersecret123"
        result = PrivacyFilter().mask(text)
        assert "supersecret123" not in result
        assert "***MASKED***" in result

    def test_masks_api_key_assignment(self):
        text = "api_key=myverylongkey12345678"
        result = PrivacyFilter().mask(text)
        assert "myverylongkey12345678" not in result
        assert "***MASKED***" in result

    def test_masks_access_token(self):
        text = "access_token: ghp_abcdefghijklmnopqrstuvwxyz"
        result = PrivacyFilter().mask(text)
        assert "ghp_abcdefghijklmnopqrstuvwxyz" not in result

    def test_masks_pem_private_key(self):
        pem = (
            "-----BEGIN PRIVATE KEY-----\n"
            "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7\n"
            "-----END PRIVATE KEY-----"
        )
        result = PrivacyFilter().mask(pem)
        assert "MIIEvQIBADANBgk" not in result
        assert "***MASKED_PRIVATE_KEY***" in result

    def test_masks_database_url_credentials(self):
        text = "postgres://admin:p@ssw0rd@localhost:5432/mydb"
        result = PrivacyFilter().mask(text)
        assert "p@ssw0rd" not in result
        assert "***MASKED***" in result

    def test_masks_client_secret(self):
        text = "client_secret=abc123verylongsecretvalue"
        result = PrivacyFilter().mask(text)
        assert "abc123verylongsecretvalue" not in result

    def test_safe_text_unchanged(self):
        text = "Hello, this is a normal message with no secrets."
        result = PrivacyFilter().mask(text)
        assert result == text

    def test_mask_is_idempotent(self):
        text = "api_key=myverylongkey12345678"
        once = PrivacyFilter().mask(text)
        twice = PrivacyFilter().mask(once)
        assert once == twice


# ---------------------------------------------------------------------------
# PrivacyFilter.check_text — sensitivity detection
# ---------------------------------------------------------------------------


class TestCheckText:
    def test_sensitive_api_key_detected(self):
        text = "My key is sk-abc123XYZLONGENOUGHKEY1234"
        result = PrivacyFilter().check_text(text)
        assert result.is_sensitive is True
        assert result.reasons

    def test_sensitive_password_detected(self):
        text = "password=mySuperSecret99"
        result = PrivacyFilter().check_text(text)
        assert result.is_sensitive is True

    def test_clean_text_not_sensitive(self):
        text = "This is a completely normal conversation about Python."
        result = PrivacyFilter().check_text(text)
        assert result.is_sensitive is False
        assert result.reasons == []

    def test_keyword_detection(self):
        pf = PrivacyFilter(sensitive_keywords=["confidential"])
        result = pf.check_text("This document is CONFIDENTIAL.")
        assert result.is_sensitive is True
        assert any("confidential" in r for r in result.reasons)

    def test_multiple_keywords(self):
        pf = PrivacyFilter(sensitive_keywords=["secret", "private"])
        result = pf.check_text("This is my private secret project.")
        assert result.is_sensitive is True
        # Both keywords should be found
        reasons_text = " ".join(result.reasons)
        assert "secret" in reasons_text or "private" in reasons_text

    def test_keyword_case_insensitive(self):
        pf = PrivacyFilter(sensitive_keywords=["MyKeyword"])
        result = pf.check_text("this text contains mykeyword in lowercase")
        assert result.is_sensitive is True

    def test_no_keywords_configured(self):
        pf = PrivacyFilter(sensitive_keywords=[])
        result = pf.check_text("totally safe text")
        assert result.is_sensitive is False

    def test_sensitivity_result_type(self):
        result = PrivacyFilter().check_text("hello")
        assert isinstance(result, SensitivityResult)
        assert isinstance(result.is_sensitive, bool)
        assert isinstance(result.reasons, list)


# ---------------------------------------------------------------------------
# PrivacyFilter.check_conversation
# ---------------------------------------------------------------------------


class TestCheckConversation:
    def test_sensitive_conversation_detected(self):
        conv = _make_conv("Here is my api_key=superlong1234567890 please use it")
        result = PrivacyFilter().check_conversation(conv)
        assert result.is_sensitive is True

    def test_clean_conversation_not_sensitive(self):
        conv = _make_conv("How do I sort a list in Python?")
        result = PrivacyFilter().check_conversation(conv)
        assert result.is_sensitive is False

    def test_checks_all_messages(self):
        conv = Conversation(
            source="chatgpt",
            source_id="x",
            title="Multi",
            created_at=_DT,
            messages=[
                Message(role="user", content="Normal question", created_at=_DT),
                Message(role="assistant", content="password=hunter2 used here", created_at=_DT),
            ],
        )
        result = PrivacyFilter().check_conversation(conv)
        assert result.is_sensitive is True


# ---------------------------------------------------------------------------
# PrivacyFilter.mask_conversation
# ---------------------------------------------------------------------------


class TestMaskConversation:
    def test_returns_new_conversation(self):
        conv = _make_conv("api_key=supersecretlongvalue123")
        pf = PrivacyFilter()
        masked = pf.mask_conversation(conv)
        assert masked is not conv

    def test_original_unchanged(self):
        conv = _make_conv("api_key=supersecretlongvalue123")
        pf = PrivacyFilter()
        pf.mask_conversation(conv)
        assert conv.messages[0].content == "api_key=supersecretlongvalue123"

    def test_masked_conv_does_not_contain_secret(self):
        conv = _make_conv("api_key=supersecretlongvalue123")
        pf = PrivacyFilter()
        masked = pf.mask_conversation(conv)
        assert "supersecretlongvalue123" not in masked.messages[0].content

    def test_metadata_preserved(self):
        conv = _make_conv("some content")
        pf = PrivacyFilter()
        masked = pf.mask_conversation(conv)
        assert masked.source == conv.source
        assert masked.source_id == conv.source_id
        assert masked.title == conv.title
        assert masked.created_at == conv.created_at


# ---------------------------------------------------------------------------
# write_needs_review_note
# ---------------------------------------------------------------------------


class TestWriteNeedsReviewNote:
    def test_creates_file(self, tmp_path: Path):
        conv = _make_conv()
        path = write_needs_review_note(conv, ["Detected keyword: 'secret'"], tmp_path)
        assert path.exists()

    def test_filename_contains_source_and_id(self, tmp_path: Path):
        conv = _make_conv()
        path = write_needs_review_note(conv, [], tmp_path)
        assert "chatgpt" in path.name
        assert "test001" in path.name

    def test_filename_ends_with_md(self, tmp_path: Path):
        conv = _make_conv()
        path = write_needs_review_note(conv, [], tmp_path)
        assert path.suffix == ".md"

    def test_frontmatter_present(self, tmp_path: Path):
        conv = _make_conv()
        path = write_needs_review_note(conv, [], tmp_path)
        content = path.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        assert "note_type: needs_review" in content
        assert "status: needs_review" in content
        assert "detected_sensitivity: high" in content

    def test_reasons_included(self, tmp_path: Path):
        conv = _make_conv()
        reasons = ["Detected keyword: 'password'", "Matched secret pattern"]
        path = write_needs_review_note(conv, reasons, tmp_path)
        content = path.read_text(encoding="utf-8")
        assert "Detected keyword" in content
        assert "Matched secret pattern" in content

    def test_source_file_included(self, tmp_path: Path):
        conv = _make_conv()
        path = write_needs_review_note(
            conv,
            ["Detected keyword: 'nda'"],
            tmp_path,
            source_file="/imports/conversations.json",
        )
        content = path.read_text(encoding="utf-8")
        assert "source_file: /imports/conversations.json" in content
        assert "## Source File" in content
        assert "/imports/conversations.json" in content

    def test_creates_output_dir_if_missing(self, tmp_path: Path):
        conv = _make_conv()
        nested = tmp_path / "needs" / "review"
        write_needs_review_note(conv, [], nested)
        assert nested.is_dir()

    def test_returns_path(self, tmp_path: Path):
        conv = _make_conv()
        result = write_needs_review_note(conv, [], tmp_path)
        assert isinstance(result, Path)

    def test_idempotent_overwrite(self, tmp_path: Path):
        conv = _make_conv()
        path1 = write_needs_review_note(conv, ["reason1"], tmp_path)
        path2 = write_needs_review_note(conv, ["reason2"], tmp_path)
        assert path1 == path2
        content = path2.read_text(encoding="utf-8")
        assert "reason2" in content


# ---------------------------------------------------------------------------
# skip_if_sensitive integration (simulated process flow)
# ---------------------------------------------------------------------------


class TestSkipIfSensitive:
    """Verify the skip-and-review-note logic used by the process command."""

    def _run_process(
        self,
        conv: Conversation,
        tmp_path: Path,
        skip_if_sensitive: bool,
        keywords: list[str] | None = None,
    ) -> tuple[bool, Path | None]:
        """
        Simulate the process-command logic for a single conversation.
        Returns (was_skipped, review_note_path).
        """
        pf = PrivacyFilter(sensitive_keywords=keywords)
        result = pf.check_conversation(conv)
        if skip_if_sensitive and result.is_sensitive:
            note_path = write_needs_review_note(conv, result.reasons, tmp_path / "Needs_Review")
            return True, note_path
        return False, None

    def test_sensitive_conv_skipped_when_flag_true(self, tmp_path: Path):
        conv = _make_conv("password=SuperSecret99!")
        skipped, review_path = self._run_process(conv, tmp_path, skip_if_sensitive=True)
        assert skipped is True
        assert review_path is not None
        assert review_path.exists()

    def test_sensitive_conv_not_skipped_when_flag_false(self, tmp_path: Path):
        conv = _make_conv("password=SuperSecret99!")
        skipped, review_path = self._run_process(conv, tmp_path, skip_if_sensitive=False)
        assert skipped is False
        assert review_path is None

    def test_clean_conv_not_skipped(self, tmp_path: Path):
        conv = _make_conv("How does Python handle memory?")
        skipped, review_path = self._run_process(conv, tmp_path, skip_if_sensitive=True)
        assert skipped is False

    def test_review_note_has_reason(self, tmp_path: Path):
        conv = _make_conv("api_key=myverylongkeyvalue1234")
        skipped, review_path = self._run_process(conv, tmp_path, skip_if_sensitive=True)
        assert skipped is True
        content = review_path.read_text(encoding="utf-8")
        assert "## Detection Reasons" in content

    def test_keyword_triggers_skip(self, tmp_path: Path):
        conv = _make_conv("This project is under NDA, do not share.")
        skipped, _ = self._run_process(
            conv, tmp_path, skip_if_sensitive=True, keywords=["nda"]
        )
        assert skipped is True
