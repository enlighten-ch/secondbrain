#!/usr/bin/env python3
"""Bulk edit Obsidian frontmatter tags."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv

    from secondbrain_agent.llm import LLMProvider, OpenAICompatibleProvider
    from secondbrain_agent.tags import has_non_english_text, sanitize_tag, sanitize_tags
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from dotenv import load_dotenv

    from secondbrain_agent.llm import LLMProvider, OpenAICompatibleProvider
    from secondbrain_agent.tags import has_non_english_text, sanitize_tag, sanitize_tags


@dataclass(frozen=True)
class TagEdit:
    add: tuple[str, ...] = ()
    remove: tuple[str, ...] = ()
    rename: tuple[tuple[str, str], ...] = ()
    set_tags: tuple[str, ...] | None = None
    sanitize: bool = False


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
    return sanitize_tag(tag)


def normalize_tags(value: object) -> tuple[str, ...]:
    return tuple(sanitize_tags(value))


def raw_tags(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set)):
        return tuple(str(item).strip() for item in value if str(item).strip())
    if isinstance(value, str):
        values = value.split(",") if "," in value else [value]
        return tuple(str(item).strip() for item in values if str(item).strip())
    text = str(value).strip()
    return (text,) if text else ()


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


def translate_tags_with_provider(tags: tuple[str, ...], provider: LLMProvider) -> tuple[str, ...]:
    targets = [tag for tag in tags if has_non_english_text(tag)]
    if not targets:
        return tags
    prompt = """\
Translate these Obsidian tags to concise English slug tags.

Rules:
- Return JSON only.
- Preserve the exact original strings as JSON object keys.
- Values must be lowercase English ASCII tags.
- Use only letters, numbers, hyphens, underscores, or / for nested tags.
- Do not include a leading #.
- Do not return tags made only of numbers.

Tags:
{tags_json}
""".format(tags_json=json.dumps(targets, ensure_ascii=False, indent=2))
    raw = provider.complete(prompt)
    mapping = _parse_translation_mapping(raw)
    translated = [mapping.get(tag, tag) for tag in tags]
    return tuple(translated)


def _parse_translation_mapping(raw: str) -> dict[str, str]:
    data = json.loads(_strip_code_fence(raw))
    if not isinstance(data, dict):
        raise ValueError("LLM tag translation must return a JSON object")
    return {
        str(key): sanitize_tag(value)
        for key, value in data.items()
        if sanitize_tag(value)
    }


def _strip_code_fence(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def edit_note_tags(
    path: Path,
    edit: TagEdit,
    *,
    dry_run: bool = False,
    translator: LLMProvider | None = None,
) -> TagEditResult:
    content = path.read_text(encoding="utf-8")
    frontmatter, body = split_frontmatter(content)
    before = raw_tags(frontmatter.get("tags"))
    source_tags = translate_tags_with_provider(before, translator) if translator else before
    after = apply_tag_edit(source_tags, edit)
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


def build_remote_provider(config_path: Path) -> LLMProvider:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    load_dotenv(dotenv_path=config_path.parent / ".env")
    load_dotenv()
    with config_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    llm_cfg = cfg.get("llm") or {}
    provider = str(llm_cfg.get("provider", "")).lower()
    if provider not in ("remote", "openai-compatible", "openai_compatible"):
        raise ValueError("tag translation requires llm.provider: openai_compatible or remote")
    return OpenAICompatibleProvider(
        model=str(llm_cfg["model"]),
        base_url=str(llm_cfg["base_url"]),
        api_key=os.getenv("REMOTE_LLM_API_KEY"),
        temperature=float(llm_cfg.get("temperature", 0.0)),
        timeout_seconds=int(llm_cfg.get("timeout_seconds", 300)),
        max_output_tokens=min(int(llm_cfg.get("max_output_tokens", 1024)), 512),
    )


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
    parser.add_argument(
        "--sanitize",
        action="store_true",
        help="Rewrite existing tags using Obsidian-safe tag syntax.",
    )
    parser.add_argument(
        "--translate-korean",
        action="store_true",
        help="Use the configured remote LLM to translate Korean/non-English tags to English.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to config.yaml used for --translate-korean.",
    )
    args = parser.parse_args()

    edit = TagEdit(
        add=normalize_tags(args.add),
        remove=normalize_tags(args.remove),
        rename=tuple(args.rename),
        set_tags=normalize_tags(args.set_tags) if args.set_tags is not None else None,
        sanitize=args.sanitize,
    )
    if not (edit.add or edit.remove or edit.rename or edit.set_tags is not None or edit.sanitize):
        if not args.translate_korean:
            parser.error("at least one of --add, --remove, --rename, --set, --sanitize, or --translate-korean is required")

    translator = build_remote_provider(args.config.expanduser()) if args.translate_korean else None

    notes = iter_notes(args.path.expanduser())
    updated = 0
    skipped = 0
    for note_path in notes:
        result = edit_note_tags(note_path, edit, dry_run=args.dry_run, translator=translator)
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
