"""Tests for the note tag bulk edit helper script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import yaml

from secondbrain_agent.llm import LLMProvider


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "edit_note_tags.py"
SPEC = importlib.util.spec_from_file_location("edit_note_tags", SCRIPT_PATH)
assert SPEC is not None
edit_note_tags = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = edit_note_tags
SPEC.loader.exec_module(edit_note_tags)


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def _frontmatter(path: Path) -> dict:
    content = path.read_text(encoding="utf-8")
    raw = content.split("---", 2)[1]
    loaded = yaml.safe_load(raw) or {}
    assert isinstance(loaded, dict)
    return loaded


def test_normalize_tags_removes_hashes_and_duplicates() -> None:
    assert edit_note_tags.normalize_tags(["#ai", "ai", " Second Brain "]) == (
        "ai",
        "second-brain",
    )


def test_apply_tag_edit_adds_and_removes_tags() -> None:
    result = edit_note_tags.apply_tag_edit(
        ["ai-chat", "raw"],
        edit_note_tags.TagEdit(add=("summary",), remove=("raw",)),
    )

    assert result == ("ai-chat", "summary")


def test_apply_tag_edit_renames_tags() -> None:
    result = edit_note_tags.apply_tag_edit(
        ["old-tag", "keep"],
        edit_note_tags.TagEdit(rename=(("old-tag", "new-tag"),)),
    )

    assert result == ("new-tag", "keep")


def test_apply_tag_edit_set_replaces_existing_tags() -> None:
    result = edit_note_tags.apply_tag_edit(
        ["old"],
        edit_note_tags.TagEdit(set_tags=("project", "area")),
    )

    assert result == ("project", "area")


def test_edit_note_tags_updates_frontmatter(tmp_path: Path) -> None:
    note = _write(
        tmp_path / "note.md",
        "---\ntitle: Note\ntags:\n  - raw\n---\n\n# Note\n",
    )

    result = edit_note_tags.edit_note_tags(
        note,
        edit_note_tags.TagEdit(add=("summary",), remove=("raw",)),
    )

    assert result.status == "updated"
    assert result.before == ("raw",)
    assert result.after == ("summary",)
    assert _frontmatter(note)["tags"] == ["summary"]


def test_edit_note_tags_adds_frontmatter_when_missing(tmp_path: Path) -> None:
    note = _write(tmp_path / "note.md", "# Note\n\nBody")

    result = edit_note_tags.edit_note_tags(note, edit_note_tags.TagEdit(add=("ai",)))

    assert result.status == "updated"
    assert _frontmatter(note)["tags"] == ["ai"]


def test_edit_note_tags_dry_run_does_not_write(tmp_path: Path) -> None:
    note = _write(tmp_path / "note.md", "---\ntags: [raw]\n---\n\n# Note\n")

    result = edit_note_tags.edit_note_tags(
        note,
        edit_note_tags.TagEdit(add=("summary",)),
        dry_run=True,
    )

    assert result.status == "updated"
    assert result.after == ("raw", "summary")
    assert _frontmatter(note)["tags"] == ["raw"]


def test_edit_note_tags_skips_no_change(tmp_path: Path) -> None:
    note = _write(tmp_path / "note.md", "---\ntags: [raw]\n---\n\n# Note\n")

    result = edit_note_tags.edit_note_tags(note, edit_note_tags.TagEdit(add=("raw",)))

    assert result.status == "skip"
    assert result.reason == "no-change"


def test_edit_note_tags_sanitizes_invalid_existing_tags(tmp_path: Path) -> None:
    note = _write(tmp_path / "note.md", "---\ntags: ['#AI Chat', 'C++ Notes', '2026']\n---\n\n# Note\n")

    result = edit_note_tags.edit_note_tags(note, edit_note_tags.TagEdit(sanitize=True))

    assert result.status == "updated"
    assert result.before == ("#AI Chat", "C++ Notes", "2026")
    assert result.after == ("ai-chat", "c-notes", "tag-2026")
    assert _frontmatter(note)["tags"] == ["ai-chat", "c-notes", "tag-2026"]


def test_translate_tags_with_provider_returns_sanitized_english_tags() -> None:
    class FakeProvider(LLMProvider):
        def complete(self, prompt: str) -> str:
            assert "한글 태그" in prompt
            return '{"한글 태그": "Korean Knowledge", "개발": "Software Development"}'

    result = edit_note_tags.translate_tags_with_provider(("한글 태그", "개발"), FakeProvider())

    assert result == ("korean-knowledge", "software-development")


def test_edit_note_tags_translates_korean_tags_with_remote_provider(tmp_path: Path) -> None:
    class FakeProvider(LLMProvider):
        def complete(self, prompt: str) -> str:
            assert "한글 태그" in prompt
            return '{"한글 태그": "Korean Knowledge"}'

    note = _write(tmp_path / "note.md", "---\ntags: ['한글 태그']\n---\n\n# Note\n")

    result = edit_note_tags.edit_note_tags(
        note,
        edit_note_tags.TagEdit(),
        translator=FakeProvider(),
    )

    assert result.status == "updated"
    assert result.before == ("한글 태그",)
    assert result.after == ("korean-knowledge",)
    assert _frontmatter(note)["tags"] == ["korean-knowledge"]


def test_main_prints_update_and_skip_summary(tmp_path: Path, monkeypatch, capsys) -> None:
    _write(tmp_path / "a.md", "---\ntags: [raw]\n---\n\n# A\n")
    _write(tmp_path / "b.md", "---\ntags: [summary]\n---\n\n# B\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["edit_note_tags.py", str(tmp_path), "--add", "summary", "--dry-run"],
    )

    exit_code = edit_note_tags.main()

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "[update]" in output
    assert "[skip]" in output
    assert "Done: 1 would update, 1 skipped." in output
