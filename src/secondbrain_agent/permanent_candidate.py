"""Permanent note candidate generator.

Generates evergreen note candidates from high-value AI chat summaries.
Candidates are written exclusively to 40_Permanent/Candidates and include
a one-sentence thesis, core idea, supporting source links, and open questions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import yaml

from secondbrain_agent.llm import LLMProvider

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---", re.DOTALL)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```")

_PROMPT_TEMPLATE = """\
You are a knowledge curator. Based on the following AI chat summary note, generate a permanent (evergreen) note candidate.

SOURCE NOTE:
{note_body}

Return ONLY valid JSON with exactly these keys:
{{
  "thesis": "<one clear sentence that captures the core insight or claim>",
  "core_idea": "<two to three sentences expanding on the thesis with essential context>",
  "open_questions": ["<question 1>", "<question 2>"]
}}

Rules:
- thesis must be a single declarative sentence
- core_idea should be self-contained and timeless
- open_questions should be genuine uncertainties or future directions
"""


@dataclass
class PermanentCandidateResult:
    source_title: str
    source_link: str
    thesis: str
    core_idea: str
    open_questions: list[str]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def _read_note_body(path: Path, max_chars: int = 3000) -> str:
    """Read a note file, strip YAML frontmatter, and return the body."""
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    m = _FRONTMATTER_RE.match(content)
    if m:
        content = content[m.end():].strip()
    return content[:max_chars]


def _read_note_frontmatter(path: Path) -> dict:
    """Parse YAML frontmatter from a note file."""
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    m = _FRONTMATTER_RE.match(content)
    if not m:
        return {}
    try:
        data = yaml.safe_load(m.group(1)) or {}
        return data if isinstance(data, dict) else {}
    except yaml.YAMLError:
        return {}


def _extract_title(path: Path) -> str:
    """Extract title from note frontmatter or stem."""
    fm = _read_note_frontmatter(path)
    if "title" in fm and fm["title"]:
        return str(fm["title"]).strip('"')
    return path.stem.replace("_", " ")


def is_permanent_candidate(path: Path) -> bool:
    """Return True if the note has permanent_candidate: true in frontmatter."""
    fm = _read_note_frontmatter(path)
    value = fm.get("permanent_candidate", False)
    if isinstance(value, bool):
        return value
    return str(value).lower() in ("true", "yes", "1")


class PermanentCandidateGenerator:
    """Generate permanent note candidates from summary notes using an LLM."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def generate(
        self,
        source_path: Path,
        extra_source_links: Sequence[str] | None = None,
    ) -> PermanentCandidateResult:
        """Generate a permanent note candidate from a source note."""
        title = _extract_title(source_path)
        body = _read_note_body(source_path)
        source_link = f"[[{source_path.stem}]]"

        prompt = _PROMPT_TEMPLATE.format(note_body=body or "(empty note)")
        raw = self.provider.complete(prompt)
        parsed = self._parse_response(raw)

        return PermanentCandidateResult(
            source_title=title,
            source_link=source_link,
            thesis=parsed.get("thesis", title),
            core_idea=parsed.get("core_idea", ""),
            open_questions=parsed.get("open_questions", []),
        )

    def _parse_response(self, raw: str) -> dict:
        try:
            m = _JSON_BLOCK_RE.search(raw)
            payload = m.group(1) if m else raw.strip()
            data = json.loads(payload)
            if not isinstance(data, dict):
                return {}
            questions = data.get("open_questions", [])
            if not isinstance(questions, list):
                questions = []
            return {
                "thesis": str(data.get("thesis", "")).strip(),
                "core_idea": str(data.get("core_idea", "")).strip(),
                "open_questions": [str(q) for q in questions],
            }
        except Exception:
            return {}


def render_candidate_note(result: PermanentCandidateResult) -> str:
    """Render a PermanentCandidateResult as an Obsidian Markdown note."""
    created = result.created_at.strftime("%Y-%m-%dT%H:%M:%S")
    thesis_yaml = result.thesis.replace('"', '\\"')

    open_questions_block = (
        "\n".join(f"- {q}" for q in result.open_questions)
        if result.open_questions
        else "- (none identified)"
    )

    lines = [
        "---",
        "type: permanent_candidate",
        "status: candidate",
        f"source: {result.source_link}",
        f'title: "{thesis_yaml}"',
        f"created: {created}",
        "---",
        "",
        f"# {result.thesis}",
        "",
        "## Core Idea",
        "",
        result.core_idea if result.core_idea else "(core idea not generated)",
        "",
        "## Supporting Sources",
        "",
        f"- {result.source_link}",
        "",
        "## Open Questions",
        "",
        open_questions_block,
        "",
    ]
    return "\n".join(lines)


def write_candidate_note(result: PermanentCandidateResult, candidates_dir: Path) -> Path:
    """Write the candidate note to candidates_dir and return the path written.

    candidates_dir must be (or be equivalent to) 40_Permanent/Candidates or
    an explicitly configured candidates directory.  The function always writes
    inside candidates_dir and never escapes it.
    """
    from secondbrain_agent.obsidian_writer import safe_filename

    candidates_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_filename(f"candidate_{result.thesis[:60]}")
    dest = candidates_dir / f"{stem}.md"
    dest.write_text(render_candidate_note(result), encoding="utf-8")
    return dest
