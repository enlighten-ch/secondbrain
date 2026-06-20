"""Tests for the note title backfill helper script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "backfill_note_titles.py"
SPEC = importlib.util.spec_from_file_location("backfill_note_titles", SCRIPT_PATH)
assert SPEC is not None
backfill_note_titles = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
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


def test_update_title_fills_missing_title_from_first_heading(tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text("---\ntype: ai-chat-summary\n---\n\n# Summary Header\n\nBody", encoding="utf-8")

    result = backfill_note_titles.update_title(note)

    assert result == "updated:Summary Header"
    assert _frontmatter(note)["title"] == "Summary Header"


def test_update_title_keeps_existing_title_without_overwrite(tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text(
        "---\ntitle: Existing Title\n---\n\n# New Header\n\nBody",
        encoding="utf-8",
    )

    result = backfill_note_titles.update_title(note)

    assert result == "skip:title-exists"
    assert _frontmatter(note)["title"] == "Existing Title"


def test_update_title_overwrites_when_requested(tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text(
        "---\ntitle: Existing Title\n---\n\n# New Header\n\nBody",
        encoding="utf-8",
    )

    result = backfill_note_titles.update_title(note, overwrite=True)

    assert result == "updated:New Header"
    assert _frontmatter(note)["title"] == "New Header"


def test_update_title_dry_run_does_not_write(tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text("---\ntype: ai-chat-summary\n---\n\n# Summary Header\n\nBody", encoding="utf-8")

    result = backfill_note_titles.update_title(note, dry_run=True)

    assert result == "updated:Summary Header"
    assert "title" not in _frontmatter(note)
