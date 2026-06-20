#!/usr/bin/env python3
"""Backfill Obsidian frontmatter titles from the first note body line."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_MULTI_SPACE = re.compile(r"\s+")
_MULTI_DASH = re.compile(r"-{2,}")


@dataclass(frozen=True)
class UpdateResult:
    status: str
    title: str = ""
    path: Path | None = None
    new_path: Path | None = None
    reason: str = ""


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


def title_filename(name: str, max_len: int = 100) -> str:
    name = _UNSAFE_CHARS.sub("-", name)
    name = _MULTI_SPACE.sub(" ", name)
    name = _MULTI_DASH.sub("-", name)
    name = name.strip(" .-")
    return name[:max_len] if name else "untitled"


def target_path_for_title(path: Path, title: str) -> Path:
    return path.with_name(f"{title_filename(title)}.md")


def update_note(
    path: Path,
    *,
    preserve_existing: bool = False,
    rename_file: bool = True,
    dry_run: bool = False,
) -> UpdateResult:
    content = path.read_text(encoding="utf-8")
    frontmatter, body = split_frontmatter(content)
    title = first_body_title(body)
    if not title:
        return UpdateResult(status="skip", path=path, reason="no-body-title")
    if frontmatter.get("title") and preserve_existing:
        return UpdateResult(status="skip", title=title, path=path, reason="title-exists")

    new_path = target_path_for_title(path, title) if rename_file else path
    rename_reason = ""
    if rename_file and new_path != path and new_path.exists():
        rename_reason = "rename-target-exists"
        new_path = path

    if not dry_run:
        frontmatter["title"] = title
        path.write_text(render_note(frontmatter, body), encoding="utf-8")
        if rename_file and new_path != path:
            path.rename(new_path)
    return UpdateResult(
        status="updated",
        title=title,
        path=path,
        new_path=new_path,
        reason=rename_reason,
    )


def update_title(
    path: Path,
    *,
    preserve_existing: bool = False,
    dry_run: bool = False,
) -> str:
    result = update_note(
        path,
        preserve_existing=preserve_existing,
        rename_file=False,
        dry_run=dry_run,
    )
    if result.status == "skip":
        return f"skip:{result.reason}"
    return f"updated:{result.title}"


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
        "--no-rename",
        action="store_true",
        help="Update frontmatter titles without renaming Markdown files.",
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
        result = update_note(
            note_path,
            preserve_existing=args.preserve_existing,
            rename_file=not args.no_rename,
            dry_run=args.dry_run,
        )
        if result.status == "updated":
            updated += 1
            rename_text = ""
            if result.new_path and result.new_path != note_path:
                rename_text = f" file={result.new_path.name}"
            elif result.reason:
                rename_text = f" file-skip-reason={result.reason}"
            print(f"[update] {note_path} -> title={result.title}{rename_text}")
        else:
            skipped += 1
            print(f"[skip] {note_path} reason={result.reason}")
    verb = "would update" if args.dry_run else "updated"
    print(f"\nDone: {updated} {verb}, {skipped} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
