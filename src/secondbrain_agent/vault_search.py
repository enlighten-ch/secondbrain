"""Lightweight keyword search over the Obsidian vault."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import yaml


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---", re.DOTALL)
_HEADING_RE = re.compile(r"^#\s+(.+)", re.MULTILINE)
_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SNIPPET_WINDOW = 120  # characters on each side of first match


@dataclass
class SearchResult:
    note_path: Path
    title: str
    snippet: str
    score: float


def _extract_title(content: str, path: Path) -> str:
    m = _FRONTMATTER_RE.match(content)
    if m:
        try:
            data = yaml.safe_load(m.group(1)) or {}
            if isinstance(data, dict) and data.get("title"):
                return str(data["title"])
        except yaml.YAMLError:
            pass

    m2 = _HEADING_RE.search(content)
    if m2:
        return m2.group(1).strip()

    return path.stem


def _tokenize(text: str) -> list[str]:
    text = _PUNCTUATION_RE.sub(" ", text.lower())
    return [t for t in text.split() if t]


def _find_snippet(content: str, query_terms: list[str]) -> str:
    lower = content.lower()
    best_pos = -1
    for term in query_terms:
        pos = lower.find(term)
        if pos != -1:
            best_pos = pos
            break

    if best_pos == -1:
        return content[:_SNIPPET_WINDOW * 2].replace("\n", " ").strip()

    start = max(0, best_pos - _SNIPPET_WINDOW)
    end = min(len(content), best_pos + _SNIPPET_WINDOW)
    snippet = content[start:end].replace("\n", " ").strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(content):
        snippet = snippet + "…"
    return snippet


def _score(content: str, title: str, query_terms: list[str]) -> float:
    if not query_terms:
        return 0.0

    combined = (title + " " + content).lower()
    matched_terms = set()
    total_hits = 0

    for term in query_terms:
        count = combined.count(term)
        if count:
            matched_terms.add(term)
            total_hits += count

    term_coverage = len(matched_terms) / len(query_terms)
    frequency_bonus = min(1.0, total_hits / (len(query_terms) * 5))
    return term_coverage * 0.7 + frequency_bonus * 0.3


class VaultSearch:
    """Keyword search over Markdown files in the Obsidian vault."""

    def __init__(
        self,
        vault_path: Path,
        allowed_dirs: Sequence[str],
        excluded_dirs: Sequence[str] = (),
    ) -> None:
        self.vault_path = vault_path
        self.allowed_dirs = list(allowed_dirs)
        self.excluded_dirs = [d.rstrip("/") for d in excluded_dirs]

    def _is_excluded(self, path: Path) -> bool:
        try:
            rel = path.relative_to(self.vault_path)
        except ValueError:
            return True
        parts = rel.parts
        for excluded in self.excluded_dirs:
            excluded_parts = Path(excluded).parts
            if parts[: len(excluded_parts)] == excluded_parts:
                return True
        return False

    def _candidate_files(self) -> list[Path]:
        files: list[Path] = []
        for allowed in self.allowed_dirs:
            search_root = self.vault_path / allowed
            if not search_root.is_dir():
                continue
            for md_file in search_root.rglob("*.md"):
                if not self._is_excluded(md_file):
                    files.append(md_file)
        return files

    def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        """Return up to max_results notes matching the query, ranked by score."""
        query_terms = _tokenize(query)
        if not query_terms:
            return []

        results: list[SearchResult] = []
        for path in self._candidate_files():
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            title = _extract_title(content, path)
            s = _score(content, title, query_terms)
            if s <= 0.0:
                continue

            snippet = _find_snippet(content, query_terms)
            results.append(SearchResult(note_path=path, title=title, snippet=snippet, score=s))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:max_results]
