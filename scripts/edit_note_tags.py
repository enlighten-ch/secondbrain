#!/usr/bin/env python3
"""Bulk edit Obsidian frontmatter tags."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TagEdit:
    add: tuple[str, ...] = ()
    remove: tuple[str, ...] = ()
    rename: tuple[tuple[str, str], ...] = ()
    set_tags: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TagEditResult:
    status: str
    path: Path
    before: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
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


def render_note(frontmatter: dict[str, Any], body: str) -> str:
    rendered = yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{rendered}\n---\n{body.lstrip()}"


def normalize_tag(tag: object) -> str:
    value = str(tag).strip()
    while value.startswith("#"):
        value = value[1:].strip()
    return value


def normalize_tags(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set)):
        return unique_tags(normalize_tag(item) for item in value)
    if isinstance(value, str):
        if "," in value:
            return unique_tags(normalize_tag(item) for item in value.split(","))
        return unique_tags([normalize_tag(value)])
    return unique_tags([normalize_tag(value)])


def unique_tags(tags: object) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        normalized = normalize_tag(tag)
        if not normalized or normalized in seen:
            continue
        result.append(normalized)
        seen.add(normalized)
    return tuple(result)


def apply_tag_edit(existing: object, edit: TagEdit) -> tuple[str, ...]:
    tags = list(normalize_tags(edit.set_tags if edit.set_tags is not None else existing))

    rename_map = {
        normalize_tag(source): normalize_tag(target)
        for source, target in edit.rename
        if normalize_tag(source) and normalize_tag(target)
    }
    if rename_map:
        tags = [rename_map.get(tag, tag) for tag in tags]

    remove_set = set(normalize_tags(edit.remove))
    if remove_set:
        tags = [tag for tag in tags if tag not in remove_set]

    tags.extend(normalize_tags(edit.add))
    return unique_tags(tags)


def edit_note_tags(path: Path, edit: TagEdit, *, dry_run: bool = False) -> TagEditResult:
    content = path.read_text(encoding="utf-8")
    frontmatter, body = split_frontmatter(content)
    before = normalize_tags(frontmatter.get("tags"))
    after = apply_tag_edit(before, edit)
    if before == after:
        return TagEditResult(status="skip", path=path, before=before, after=after, reason="no-change")
    if not dry_run:
        frontmatter["tags"] = list(after)
        path.write_text(render_note(frontmatter, body), encoding="utf-8")
    return TagEditResult(status="updated", path=path, before=before, after=after)


def iter_notes(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix == ".md" else []
    return sorted(root.rglob("*.md"))


def parse_rename(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("rename must use OLD=NEW")
    source, target = value.split("=", 1)
    source = normalize_tag(source)
    target = normalize_tag(target)
    if not source or not target:
        raise argparse.ArgumentTypeError("rename source and target must not be empty")
    return source, target


def _format_tags(tags: tuple[str, ...]) -> str:
    return "[" + ", ".join(tags) + "]"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bulk edit YAML frontmatter tags in Obsidian Markdown notes."
    )
    parser.add_argument("path", type=Path, help="Markdown file or directory to scan.")
    parser.add_argument("--add", action="append", default=[], help="Add a tag. Repeatable.")
    parser.add_argument("--remove", action="append", default=[], help="Remove a tag. Repeatable.")
    parser.add_argument(
        "--rename",
        action="append",
        default=[],
        type=parse_rename,
        metavar="OLD=NEW",
        help="Rename a tag. Repeatable.",
    )
    parser.add_argument(
        "--set",
        dest="set_tags",
        action="append",
        help="Replace all tags with this tag list. Repeatable.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without writing files.",
    )
    args = parser.parse_args()

    edit = TagEdit(
        add=normalize_tags(args.add),
        remove=normalize_tags(args.remove),
        rename=tuple(args.rename),
        set_tags=normalize_tags(args.set_tags) if args.set_tags is not None else None,
    )
    if not (edit.add or edit.remove or edit.rename or edit.set_tags is not None):
        parser.error("at least one of --add, --remove, --rename, or --set is required")

    notes = iter_notes(args.path.expanduser())
    updated = 0
    skipped = 0
    for note_path in notes:
        result = edit_note_tags(note_path, edit, dry_run=args.dry_run)
        if result.status == "updated":
            updated += 1
            print(
                f"[update] {note_path} "
                f"tags={_format_tags(result.before)} -> {_format_tags(result.after)}"
            )
        else:
            skipped += 1
            print(f"[skip] {note_path} reason={result.reason} tags={_format_tags(result.before)}")

    verb = "would update" if args.dry_run else "updated"
    print(f"\nDone: {updated} {verb}, {skipped} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
