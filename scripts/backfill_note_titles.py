#!/usr/bin/env python3
"""Backfill Obsidian frontmatter titles from the first note body line."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def split_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    if not content.startswith("---\n"):
        return {}, content
    end = content.find("\n---", 4)
    if end == -1:
        return {}, content
    raw = content[4:end]
    body_start = end + len("\n---")
    if content.startswith("\n", body_start):
        body_start += 1
    loaded = yaml.safe_load(raw) or {}
    if not isinstance(loaded, dict):
        loaded = {}
    return loaded, content[body_start:]


def first_body_title(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
        return stripped
    return ""


def render_note(frontmatter: dict[str, Any], body: str) -> str:
    rendered = yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{rendered}\n---\n{body.lstrip()}"


def update_title(
    path: Path,
    *,
    preserve_existing: bool = False,
    dry_run: bool = False,
) -> str:
    content = path.read_text(encoding="utf-8")
    frontmatter, body = split_frontmatter(content)
    title = first_body_title(body)
    if not title:
        return "skip:no-body-title"
    if frontmatter.get("title") and preserve_existing:
        return "skip:title-exists"
    if not dry_run:
        frontmatter["title"] = title
        path.write_text(render_note(frontmatter, body), encoding="utf-8")
    return f"updated:{title}"


def iter_notes(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix == ".md" else []
    return sorted(root.rglob("*.md"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Set frontmatter title values from each note's first body line."
    )
    parser.add_argument("path", type=Path, help="Markdown file or directory to scan.")
    parser.add_argument(
        "--preserve-existing",
        action="store_true",
        help="Skip notes that already have a title instead of overwriting them.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without writing files.",
    )
    args = parser.parse_args()

    notes = iter_notes(args.path.expanduser())
    updated = 0
    skipped = 0
    for note_path in notes:
        result = update_title(
            note_path,
            preserve_existing=args.preserve_existing,
            dry_run=args.dry_run,
        )
        if result.startswith("updated:"):
            updated += 1
            print(f"[update] {note_path} -> {result.removeprefix('updated:')}")
        else:
            skipped += 1
            print(f"[skip] {note_path} reason={result.removeprefix('skip:')}")
    verb = "would update" if args.dry_run else "updated"
    print(f"\nDone: {updated} {verb}, {skipped} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
