"""Tests for vault keyword search."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from secondbrain_agent.vault_search import VaultSearch, SearchResult, _tokenize, _extract_title, _score
from secondbrain_agent.cli import main


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _frontmatter_note(title: str, body: str) -> str:
    return f"---\ntitle: \"{title}\"\n---\n\n# {title}\n\n{body}\n"


# ---------------------------------------------------------------------------
# _tokenize
# ---------------------------------------------------------------------------


class TestTokenize:
    def test_lowercase(self) -> None:
        assert "python" in _tokenize("Python")

    def test_strips_punctuation(self) -> None:
        tokens = _tokenize("hello, world!")
        assert "hello" in tokens
        assert "world" in tokens

    def test_empty_string(self) -> None:
        assert _tokenize("") == []

    def test_multiple_terms(self) -> None:
        assert _tokenize("foo bar baz") == ["foo", "bar", "baz"]


# ---------------------------------------------------------------------------
# _extract_title
# ---------------------------------------------------------------------------


class TestExtractTitle:
    def test_frontmatter_title(self, tmp_path: Path) -> None:
        p = tmp_path / "note.md"
        content = "---\ntitle: \"My Title\"\n---\n\nBody here."
        assert _extract_title(content, p) == "My Title"

    def test_h1_heading_fallback(self, tmp_path: Path) -> None:
        p = tmp_path / "note.md"
        content = "# Heading Title\n\nBody here."
        assert _extract_title(content, p) == "Heading Title"

    def test_stem_fallback(self, tmp_path: Path) -> None:
        p = tmp_path / "my_note.md"
        content = "No frontmatter or heading."
        assert _extract_title(content, p) == "my_note"

    def test_prefers_frontmatter_over_heading(self, tmp_path: Path) -> None:
        p = tmp_path / "note.md"
        content = "---\ntitle: \"FM Title\"\n---\n\n# H1 Title\n\nBody."
        assert _extract_title(content, p) == "FM Title"


# ---------------------------------------------------------------------------
# VaultSearch - allowed directories
# ---------------------------------------------------------------------------


class TestAllowedDirs:
    def test_only_scans_allowed_dir(self, tmp_path: Path) -> None:
        allowed = tmp_path / "allowed"
        other = tmp_path / "other"
        _write(allowed / "note.md", "# Note\n\npython programming language")
        _write(other / "note.md", "# Other\n\npython programming language")

        searcher = VaultSearch(tmp_path, allowed_dirs=["allowed"])
        results = searcher.search("python")

        paths = [r.note_path for r in results]
        assert any(p.is_relative_to(allowed) for p in paths)
        assert not any(p.is_relative_to(other) for p in paths)

    def test_returns_empty_when_allowed_dir_missing(self, tmp_path: Path) -> None:
        searcher = VaultSearch(tmp_path, allowed_dirs=["nonexistent"])
        assert searcher.search("anything") == []

    def test_multiple_allowed_dirs(self, tmp_path: Path) -> None:
        _write(tmp_path / "a" / "n1.md", "# N1\n\npython rocks")
        _write(tmp_path / "b" / "n2.md", "# N2\n\npython rocks")
        _write(tmp_path / "c" / "n3.md", "# N3\n\npython rocks")

        searcher = VaultSearch(tmp_path, allowed_dirs=["a", "b"])
        results = searcher.search("python")
        result_dirs = {r.note_path.parent.name for r in results}
        assert "a" in result_dirs
        assert "b" in result_dirs
        assert "c" not in result_dirs


# ---------------------------------------------------------------------------
# VaultSearch - excluded directories
# ---------------------------------------------------------------------------


class TestExcludedDirs:
    def test_excludes_configured_dir(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "good.md", "# Good\n\npython programming")
        _write(tmp_path / "notes" / "private" / "secret.md", "# Secret\n\npython private")

        searcher = VaultSearch(
            tmp_path,
            allowed_dirs=["notes"],
            excluded_dirs=["notes/private"],
        )
        results = searcher.search("python")
        paths = [r.note_path for r in results]
        assert not any("private" in str(p) for p in paths)

    def test_excluded_dir_nested_under_allowed(self, tmp_path: Path) -> None:
        _write(tmp_path / "inbox" / "note.md", "# Note\n\nsearch term here")
        _write(tmp_path / "inbox" / "Needs_Review" / "review.md", "# Review\n\nsearch term sensitive")

        searcher = VaultSearch(
            tmp_path,
            allowed_dirs=["inbox"],
            excluded_dirs=["inbox/Needs_Review"],
        )
        results = searcher.search("search term")
        paths = [r.note_path for r in results]
        assert not any("Needs_Review" in str(p) for p in paths)

    def test_non_excluded_subdir_is_included(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "ok" / "visible.md", "# Visible\n\nkeyword match found")
        _write(tmp_path / "notes" / "hidden" / "secret.md", "# Hidden\n\nkeyword match found")

        searcher = VaultSearch(
            tmp_path,
            allowed_dirs=["notes"],
            excluded_dirs=["notes/hidden"],
        )
        results = searcher.search("keyword match")
        paths = [r.note_path for r in results]
        assert any("visible" in str(p) for p in paths)
        assert not any("secret" in str(p) for p in paths)

    def test_multiple_excluded_dirs(self, tmp_path: Path) -> None:
        _write(tmp_path / "vault" / "ok.md", "# Ok\n\nterm present here")
        _write(tmp_path / "vault" / "priv" / "p.md", "# P\n\nterm present here")
        _write(tmp_path / "vault" / "sens" / "s.md", "# S\n\nterm present here")

        searcher = VaultSearch(
            tmp_path,
            allowed_dirs=["vault"],
            excluded_dirs=["vault/priv", "vault/sens"],
        )
        results = searcher.search("term")
        paths = [r.note_path for r in results]
        assert any("ok.md" in str(p) for p in paths)
        assert not any("priv" in str(p) for p in paths)
        assert not any("sens" in str(p) for p in paths)


# ---------------------------------------------------------------------------
# VaultSearch - search results
# ---------------------------------------------------------------------------


class TestSearchResults:
    def test_returns_search_result_objects(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "note.md", "# Python Note\n\npython is great")
        searcher = VaultSearch(tmp_path, allowed_dirs=["notes"])
        results = searcher.search("python")
        assert len(results) > 0
        r = results[0]
        assert isinstance(r, SearchResult)
        assert isinstance(r.note_path, Path)
        assert isinstance(r.title, str)
        assert isinstance(r.snippet, str)
        assert isinstance(r.score, float)

    def test_title_from_frontmatter(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", _frontmatter_note("My Title", "python example code"))
        searcher = VaultSearch(tmp_path, allowed_dirs=["notes"])
        results = searcher.search("python")
        assert results[0].title == "My Title"

    def test_snippet_contains_query_term(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Note\n\nThe language python is versatile.")
        searcher = VaultSearch(tmp_path, allowed_dirs=["notes"])
        results = searcher.search("python")
        assert "python" in results[0].snippet.lower()

    def test_score_positive_for_matching_note(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Note\n\nmachine learning python")
        searcher = VaultSearch(tmp_path, allowed_dirs=["notes"])
        results = searcher.search("machine learning")
        assert results[0].score > 0.0

    def test_no_results_for_unmatched_query(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Note\n\nsome unrelated content here")
        searcher = VaultSearch(tmp_path, allowed_dirs=["notes"])
        results = searcher.search("zxqvfoo")
        assert results == []

    def test_sorted_by_score_descending(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "high.md", "# High\n\npython python python python python")
        _write(tmp_path / "notes" / "low.md", "# Low\n\npython once")
        searcher = VaultSearch(tmp_path, allowed_dirs=["notes"])
        results = searcher.search("python")
        assert len(results) == 2
        assert results[0].score >= results[1].score

    def test_max_results_respected(self, tmp_path: Path) -> None:
        for i in range(10):
            _write(tmp_path / "notes" / f"n{i}.md", f"# Note {i}\n\npython code")
        searcher = VaultSearch(tmp_path, allowed_dirs=["notes"])
        results = searcher.search("python", max_results=3)
        assert len(results) <= 3

    def test_empty_query_returns_empty(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Note\n\ncontent here")
        searcher = VaultSearch(tmp_path, allowed_dirs=["notes"])
        assert searcher.search("") == []

    def test_whitespace_query_returns_empty(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Note\n\ncontent here")
        searcher = VaultSearch(tmp_path, allowed_dirs=["notes"])
        assert searcher.search("   ") == []


# ---------------------------------------------------------------------------
# CLI search command
# ---------------------------------------------------------------------------


class TestSearchCLI:
    def _config(self, tmp_path: Path, allowed: list[str], excluded: list[str] | None = None) -> dict:
        return {
            "obsidian": {"vault_path": str(tmp_path), "raw_notes_dir": "raw", "summary_notes_dir": "summaries"},
            "importer": {"imports_dir": str(tmp_path / "imports"), "manifest_path": str(tmp_path / ".manifest.json")},
            "search": {"allowed_dirs": allowed, "excluded_dirs": excluded or []},
        }

    def _run_search(self, cfg: dict, query: str, extra_args: list[str] | None = None) -> object:
        import yaml, tempfile, os
        runner = CliRunner()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg, f)
            cfg_path = f.name
        try:
            args = ["--config", cfg_path, "search", query] + (extra_args or [])
            return runner.invoke(main, args, catch_exceptions=False)
        finally:
            os.unlink(cfg_path)

    def test_search_finds_matching_note(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "python.md", "# Python Guide\n\npython programming tutorial")
        cfg = self._config(tmp_path, allowed=["notes"])
        result = self._run_search(cfg, "python")
        assert result.exit_code == 0
        assert "Python Guide" in result.output

    def test_search_no_results_message(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Note\n\nsome content")
        cfg = self._config(tmp_path, allowed=["notes"])
        result = self._run_search(cfg, "zzznomatch")
        assert result.exit_code == 0
        assert "No results found" in result.output

    def test_search_excludes_configured_dir(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "ok.md", "# Ok\n\npython guide")
        _write(tmp_path / "notes" / "hidden" / "secret.md", "# Secret\n\npython secret")
        cfg = self._config(tmp_path, allowed=["notes"], excluded=["notes/hidden"])
        result = self._run_search(cfg, "python")
        assert result.exit_code == 0
        assert "Secret" not in result.output
        assert "Ok" in result.output

    def test_search_shows_path_and_score(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Test Note\n\nmachine learning concepts")
        cfg = self._config(tmp_path, allowed=["notes"])
        result = self._run_search(cfg, "machine learning")
        assert result.exit_code == 0
        assert "Test Note" in result.output
        assert "Path:" in result.output

    def test_search_max_results_option(self, tmp_path: Path) -> None:
        for i in range(5):
            _write(tmp_path / "notes" / f"n{i}.md", f"# Note {i}\n\ndata science python")
        cfg = self._config(tmp_path, allowed=["notes"])
        result = self._run_search(cfg, "data science", ["--max-results", "2"])
        assert result.exit_code == 0
        lines = [l for l in result.output.splitlines() if l.strip().startswith(("1.", "2.", "3.", "4.", "5."))]
        assert len(lines) <= 2
