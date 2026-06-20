"""Tests for Obsidian tag sanitization helpers."""

from __future__ import annotations

from secondbrain_agent.tags import invalid_tags, is_valid_tag, sanitize_tag, sanitize_tags


def test_sanitize_tag_removes_hash_and_lowercases() -> None:
    assert sanitize_tag("#AI Chat") == "ai-chat"


def test_sanitize_tag_replaces_punctuation() -> None:
    assert sanitize_tag("C++ / ROS 2") == "c/ros-2"


def test_sanitize_tag_prefixes_numeric_only_tags() -> None:
    assert sanitize_tag("2026") == "tag-2026"


def test_sanitize_tags_preserves_order_and_removes_duplicates() -> None:
    assert sanitize_tags(["#AI Chat", "ai-chat", "ROS 2"]) == ["ai-chat", "ros-2"]


def test_is_valid_tag_rejects_obsidian_invalid_values() -> None:
    assert not is_valid_tag("#ai")
    assert not is_valid_tag("ai chat")
    assert not is_valid_tag("2026")
    assert is_valid_tag("ai-chat")
    assert is_valid_tag("project/secondbrain")


def test_invalid_tags_lists_original_invalid_values() -> None:
    assert invalid_tags(["#ai", "valid-tag", "bad tag", "123"]) == ["#ai", "bad tag", "123"]
