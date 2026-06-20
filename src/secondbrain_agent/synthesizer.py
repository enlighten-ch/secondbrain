"""LLM-based knowledge synthesis over Obsidian vault search results."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.vault_search import SearchResult

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---", re.DOTALL)
_MAX_NOTE_CHARS = 2000  # characters per source note included in prompt


@dataclass
class SynthesisResult:
    query: str
    synthesis: str
    source_links: list[str]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def _note_excerpt(path: Path, max_chars: int = _MAX_NOTE_CHARS) -> str:
    """Read a note, strip frontmatter, and return up to max_chars of content."""
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    m = _FRONTMATTER_RE.match(content)
    if m:
        content = content[m.end():].strip()
    return content[:max_chars]


def _build_synthesis_prompt(query: str, notes: list[tuple[str, str, Path]]) -> str:
    """Build an LLM prompt from a query and a list of (title, excerpt, path) tuples."""
    sources_block = ""
    for i, (title, excerpt, _path) in enumerate(notes, 1):
        sources_block += f"### Source {i}: {title}\n{excerpt}\n\n"

    return f"""\
You are a knowledge synthesis assistant. Given the user's query and a set of relevant notes from their Obsidian vault, produce a grounded synthesis that directly answers the query.

QUERY: {query}

RELEVANT NOTES:
{sources_block.rstrip()}

Respond with exactly this structure:

## 종합 요약
[A focused answer to the query, drawing on the provided notes. Be concise and precise.]

## 핵심 인사이트
[Bullet list of the most important insights from the notes that relate to the query]

## 출처 노트
[List each source note title that you drew from, prefixed with a dash]
"""


class KnowledgeSynthesizer:
    """Synthesize knowledge from vault search results using an LLM provider."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def synthesize(
        self,
        query: str,
        search_results: Sequence[SearchResult],
        max_sources: int = 5,
    ) -> SynthesisResult:
        """Run LLM synthesis over the top search results and return a SynthesisResult."""
        selected = list(search_results[:max_sources])
        notes = [
            (r.title, _note_excerpt(r.note_path), r.note_path)
            for r in selected
        ]
        source_links = [f"[[{r.note_path.stem}]]" for r in selected]

        if not notes:
            return SynthesisResult(
                query=query,
                synthesis="(No relevant notes found for this query.)",
                source_links=[],
            )

        prompt = _build_synthesis_prompt(query, notes)
        synthesis_text = self.provider.complete(prompt)

        return SynthesisResult(
            query=query,
            synthesis=synthesis_text,
            source_links=source_links,
        )


def render_synthesis_note(result: SynthesisResult) -> str:
    """Render a SynthesisResult as an Obsidian Markdown note."""
    created = result.created_at.strftime("%Y-%m-%dT%H:%M:%S")
    source_links_yaml = (
        "[" + ", ".join(f'"{lnk}"' for lnk in result.source_links) + "]"
        if result.source_links
        else "[]"
    )

    source_block = "\n".join(f"- {lnk}" for lnk in result.source_links) if result.source_links else "- (none)"

    lines = [
        "---",
        "type: synthesis",
        f'query: "{result.query}"',
        f"created: {created}",
        f"sources: {source_links_yaml}",
        "---",
        "",
        f"# Synthesis: {result.query}",
        "",
        result.synthesis.strip(),
        "",
        "## 원본 노트",
        "",
        source_block,
        "",
    ]
    return "\n".join(lines)


def write_synthesis_note(result: SynthesisResult, output_dir: Path) -> Path:
    """Write the synthesis note to output_dir and return the path written."""
    from secondbrain_agent.obsidian_writer import safe_filename

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = result.created_at.strftime("%Y%m%d_%H%M%S")
    stem = safe_filename(f"synthesis_{timestamp}_{result.query[:40]}")
    dest = output_dir / f"{stem}.md"
    dest.write_text(render_synthesis_note(result), encoding="utf-8")
    return dest
