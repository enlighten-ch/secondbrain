"""Tests for the note title backfill helper script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import yaml


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "backfill_note_titles.py"
SPEC = importlib.util.spec_from_file_location("backfill_note_titles", SCRIPT_PATH)
assert SPEC is not None
backfill_note_titles = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = backfill_note_titles
SPEC.loader.exec_module(backfill_note_titles)


def _frontmatter(path: Path) -> dict:
    content = path.read_text(encoding="utf-8")
    raw = content.split("---", 2)[1]
    loaded = yaml.safe_load(raw) or {}
    assert isinstance(loaded, dict)
    return loaded


def test_first_body_title_prefers_h1_text() -> None:
    body = "\n\n# Node Header\n\nBody"

    assert backfill_note_titles.first_body_title(body) == "Node Header"


def test_title_filename_preserves_spaces_and_replaces_unsafe_chars() -> None:
    assert backfill_note_titles.title_filename("ROS Service: Callback Summary") == (
        "ROS Service- Callback Summary"
    )


def test_update_title_fills_missing_title_from_first_heading(tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text("---\ntype: ai-chat-summary\n---\n\n# Summary Header\n\nBody", encoding="utf-8")

    result = backfill_note_titles.update_title(note)

    assert result == "updated:Summary Header"
    assert _frontmatter(note)["title"] == "Summary Header"


def test_update_title_overwrites_existing_title_by_default(tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text(
        "---\ntitle: Existing Title\n---\n\n# New Header\n\nBody",
        encoding="utf-8",
    )

    result = backfill_note_titles.update_title(note)

    assert result == "updated:New Header"
    assert _frontmatter(note)["title"] == "New Header"


def test_update_title_preserves_existing_title_when_requested(tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text(
        "---\ntitle: Existing Title\n---\n\n# New Header\n\nBody",
        encoding="utf-8",
    )

    result = backfill_note_titles.update_title(note, preserve_existing=True)

    assert result == "skip:title-exists"
    assert _frontmatter(note)["title"] == "Existing Title"


def test_update_title_dry_run_does_not_write(tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text("---\ntype: ai-chat-summary\n---\n\n# Summary Header\n\nBody", encoding="utf-8")

    result = backfill_note_titles.update_title(note, dry_run=True)

    assert result == "updated:Summary Header"
    assert "title" not in _frontmatter(note)


def test_update_note_renames_file_from_heading(tmp_path: Path) -> None:
    note = tmp_path / "old_name.md"
    note.write_text("---\ntype: ai-chat-summary\n---\n\n# Summary Header\n\nBody", encoding="utf-8")

    result = backfill_note_titles.update_note(note)

    renamed = tmp_path / "Summary Header.md"
    assert result.status == "updated"
    assert result.new_path == renamed
    assert not note.exists()
    assert renamed.exists()
    assert _frontmatter(renamed)["title"] == "Summary Header"


def test_update_note_skips_rename_when_target_exists_but_updates_title(tmp_path: Path) -> None:
    note = tmp_path / "old_name.md"
    note.write_text("---\ntype: ai-chat-summary\n---\n\n# Summary Header\n\nBody", encoding="utf-8")
    target = tmp_path / "Summary Header.md"
    target.write_text("---\ntitle: Other\n---\n\n# Other\n", encoding="utf-8")

    result = backfill_note_titles.update_note(note)

    assert result.status == "updated"
    assert result.path == note
    assert result.new_path == note
    assert result.reason == "rename-target-exists"
    assert note.exists()
    assert _frontmatter(note)["title"] == "Summary Header"


def test_update_note_dry_run_does_not_rename_or_write(tmp_path: Path) -> None:
    note = tmp_path / "old_name.md"
    note.write_text("---\ntype: ai-chat-summary\n---\n\n# Summary Header\n\nBody", encoding="utf-8")

    result = backfill_note_titles.update_note(note, dry_run=True)

    assert result.status == "updated"
    assert result.new_path == tmp_path / "Summary Header.md"
    assert note.exists()
    assert not (tmp_path / "Summary Header.md").exists()
    assert "title" not in _frontmatter(note)


def test_main_prints_skip_reason_for_preserved_existing_title(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    note = tmp_path / "note.md"
    note.write_text(
        "---\ntitle: Existing Title\n---\n\n# New Header\n\nBody",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["backfill_note_titles.py", str(tmp_path), "--preserve-existing"],
    )

    exit_code = backfill_note_titles.main()

    assert exit_code == 0
    assert "reason=title-exists" in capsys.readouterr().out


def test_main_prints_target_filename(tmp_path: Path, monkeypatch, capsys) -> None:
    note = tmp_path / "old_name.md"
    note.write_text("---\ntype: ai-chat-summary\n---\n\n# Summary Header\n\nBody", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["backfill_note_titles.py", str(tmp_path), "--dry-run"])

    exit_code = backfill_note_titles.main()

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "title=Summary Header" in output
    assert "file=Summary Header.md" in output
