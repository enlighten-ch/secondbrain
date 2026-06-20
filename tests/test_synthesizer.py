"""Tests for LLM-based knowledge synthesis."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import yaml
from click.testing import CliRunner

from secondbrain_agent.cli import main
from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.synthesizer import (
    KnowledgeSynthesizer,
    SynthesisResult,
    _build_synthesis_prompt,
    _note_excerpt,
    render_synthesis_note,
    write_synthesis_note,
)
from secondbrain_agent.vault_search import SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class MockProvider(LLMProvider):
    def __init__(self, response: str = "Mock synthesis output.") -> None:
        self._response = response
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self._response


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _fake_result(path: Path, title: str = "Test Note", score: float = 0.9) -> SearchResult:
    return SearchResult(note_path=path, title=title, snippet="...", score=score)


def _fixed_dt() -> datetime:
    return datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# _note_excerpt
# ---------------------------------------------------------------------------


class TestNoteExcerpt:
    def test_returns_body_without_frontmatter(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: T\n---\n\nBody content here.")
        result = _note_excerpt(p)
        assert "Body content here." in result
        assert "title: T" not in result

    def test_no_frontmatter_returns_full_content(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "# Heading\n\nSome text.")
        result = _note_excerpt(p)
        assert "Heading" in result

    def test_respects_max_chars(self, tmp_path: Path) -> None:
        long_body = "x" * 5000
        p = _write(tmp_path / "n.md", long_body)
        result = _note_excerpt(p, max_chars=100)
        assert len(result) <= 100

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        result = _note_excerpt(tmp_path / "does_not_exist.md")
        assert result == ""


# ---------------------------------------------------------------------------
# _build_synthesis_prompt
# ---------------------------------------------------------------------------


class TestBuildSynthesisPrompt:
    def test_contains_query(self, tmp_path: Path) -> None:
        p = tmp_path / "n.md"
        prompt = _build_synthesis_prompt("machine learning basics", [("Title", "body", p)])
        assert "machine learning basics" in prompt

    def test_contains_source_title(self, tmp_path: Path) -> None:
        p = tmp_path / "n.md"
        prompt = _build_synthesis_prompt("query", [("Python Guide", "content here", p)])
        assert "Python Guide" in prompt

    def test_contains_source_excerpt(self, tmp_path: Path) -> None:
        p = tmp_path / "n.md"
        prompt = _build_synthesis_prompt("query", [("Title", "unique excerpt content", p)])
        assert "unique excerpt content" in prompt

    def test_multiple_sources_numbered(self, tmp_path: Path) -> None:
        p1 = tmp_path / "n1.md"
        p2 = tmp_path / "n2.md"
        prompt = _build_synthesis_prompt("q", [("T1", "body1", p1), ("T2", "body2", p2)])
        assert "Source 1" in prompt
        assert "Source 2" in prompt


# ---------------------------------------------------------------------------
# KnowledgeSynthesizer
# ---------------------------------------------------------------------------


class TestKnowledgeSynthesizer:
    def test_calls_llm_provider(self, tmp_path: Path) -> None:
        provider = MockProvider("synthesis text")
        p = _write(tmp_path / "n.md", "# Note\n\ncontent about python")
        results = [_fake_result(p, "Note")]
        synth = KnowledgeSynthesizer(provider).synthesize("python", results)
        assert len(provider.calls) == 1

    def test_returns_synthesis_result(self, tmp_path: Path) -> None:
        provider = MockProvider("my synthesis")
        p = _write(tmp_path / "n.md", "# Note\n\ncontent")
        results = [_fake_result(p, "Note")]
        synth = KnowledgeSynthesizer(provider).synthesize("query", results)
        assert isinstance(synth, SynthesisResult)
        assert synth.synthesis == "my synthesis"
        assert synth.query == "query"

    def test_source_links_are_wikilinks(self, tmp_path: Path) -> None:
        provider = MockProvider("text")
        p = _write(tmp_path / "my_note.md", "content")
        results = [_fake_result(p, "My Note")]
        synth = KnowledgeSynthesizer(provider).synthesize("q", results)
        assert "[[my_note]]" in synth.source_links

    def test_max_sources_limits_notes_sent(self, tmp_path: Path) -> None:
        provider = MockProvider("text")
        results = []
        for i in range(10):
            p = _write(tmp_path / f"n{i}.md", f"content about topic {i}")
            results.append(_fake_result(p, f"Note {i}"))
        KnowledgeSynthesizer(provider).synthesize("topic", results, max_sources=3)
        assert len(provider.calls) == 1
        # Only 3 sources in the prompt
        assert provider.calls[0].count("### Source") == 3

    def test_empty_results_returns_no_notes_message(self) -> None:
        provider = MockProvider("text")
        synth = KnowledgeSynthesizer(provider).synthesize("query", [])
        assert "No relevant notes" in synth.synthesis
        assert synth.source_links == []
        assert len(provider.calls) == 0

    def test_source_links_preserved_in_result(self, tmp_path: Path) -> None:
        provider = MockProvider("synthesis")
        p1 = _write(tmp_path / "alpha.md", "alpha content")
        p2 = _write(tmp_path / "beta.md", "beta content")
        results = [_fake_result(p1, "Alpha"), _fake_result(p2, "Beta")]
        synth = KnowledgeSynthesizer(provider).synthesize("q", results)
        assert "[[alpha]]" in synth.source_links
        assert "[[beta]]" in synth.source_links


# ---------------------------------------------------------------------------
# render_synthesis_note
# ---------------------------------------------------------------------------


class TestRenderSynthesisNote:
    def _make_result(self, query: str = "test query", synthesis: str = "some synthesis") -> SynthesisResult:
        return SynthesisResult(
            query=query,
            synthesis=synthesis,
            source_links=["[[note_a]]", "[[note_b]]"],
            created_at=_fixed_dt(),
        )

    def test_has_yaml_frontmatter(self) -> None:
        note = render_synthesis_note(self._make_result())
        assert note.startswith("---\n")
        assert "\n---\n" in note

    def test_frontmatter_type_synthesis(self) -> None:
        note = render_synthesis_note(self._make_result())
        assert "type: synthesis" in note

    def test_frontmatter_contains_query(self) -> None:
        note = render_synthesis_note(self._make_result(query="my query"))
        assert 'query: "my query"' in note

    def test_frontmatter_contains_created(self) -> None:
        note = render_synthesis_note(self._make_result())
        assert "created: 2026-06-01T12:00:00" in note

    def test_frontmatter_sources_wikilinks(self) -> None:
        note = render_synthesis_note(self._make_result())
        assert '"[[note_a]]"' in note
        assert '"[[note_b]]"' in note

    def test_body_contains_synthesis_text(self) -> None:
        note = render_synthesis_note(self._make_result(synthesis="Specific synthesis content here."))
        assert "Specific synthesis content here." in note

    def test_body_contains_source_wikilinks(self) -> None:
        note = render_synthesis_note(self._make_result())
        assert "[[note_a]]" in note
        assert "[[note_b]]" in note

    def test_title_includes_query(self) -> None:
        note = render_synthesis_note(self._make_result(query="example topic"))
        assert "# Synthesis: example topic" in note

    def test_no_source_links_shows_none(self) -> None:
        result = SynthesisResult(
            query="q", synthesis="text", source_links=[], created_at=_fixed_dt()
        )
        note = render_synthesis_note(result)
        assert "sources: []" in note


# ---------------------------------------------------------------------------
# write_synthesis_note
# ---------------------------------------------------------------------------


class TestWriteSynthesisNote:
    def test_writes_file(self, tmp_path: Path) -> None:
        result = SynthesisResult(
            query="python learning", synthesis="body", source_links=[], created_at=_fixed_dt()
        )
        out = write_synthesis_note(result, tmp_path / "out")
        assert out.exists()
        assert out.suffix == ".md"

    def test_file_contains_rendered_note(self, tmp_path: Path) -> None:
        result = SynthesisResult(
            query="q", synthesis="my synthesis body", source_links=[], created_at=_fixed_dt()
        )
        out = write_synthesis_note(result, tmp_path / "out")
        content = out.read_text(encoding="utf-8")
        assert "my synthesis body" in content

    def test_creates_output_dir(self, tmp_path: Path) -> None:
        result = SynthesisResult(
            query="q", synthesis="body", source_links=[], created_at=_fixed_dt()
        )
        out_dir = tmp_path / "a" / "b" / "c"
        assert not out_dir.exists()
        write_synthesis_note(result, out_dir)
        assert out_dir.exists()


# ---------------------------------------------------------------------------
# CLI synthesize command
# ---------------------------------------------------------------------------


class TestSynthesizeCLI:
    def _config(self, tmp_path: Path, allowed: list[str]) -> dict:
        return {
            "obsidian": {
                "vault_path": str(tmp_path),
                "raw_notes_dir": "raw",
                "summary_notes_dir": "summaries",
            },
            "importer": {
                "imports_dir": str(tmp_path / "imports"),
                "manifest_path": str(tmp_path / ".manifest.json"),
            },
            "llm": {"provider": "openai", "model": "gpt-4o-mini", "max_output_tokens": 1024},
            "search": {"allowed_dirs": allowed, "excluded_dirs": []},
            "synthesize": {"syntheses_dir": "30_Resources/Syntheses"},
        }

    def _write_config(self, tmp_path: Path, cfg: dict) -> Path:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump(cfg), encoding="utf-8")
        return config_path

    def _run(
        self,
        tmp_path: Path,
        query: str,
        cfg: dict,
        mock_response: str = "## synthesis\n\nAnswer.",
        extra_args: list[str] | None = None,
    ):
        from unittest.mock import MagicMock, patch

        config_path = self._write_config(tmp_path, cfg)
        args = ["--config", str(config_path), "synthesize", query] + (extra_args or [])
        runner = CliRunner()
        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = mock_response
            MockProvider.return_value = mock_instance
            return runner.invoke(main, args, env={"OPENAI_API_KEY": "test-key"}, catch_exceptions=False)

    def test_synthesize_outputs_synthesis_text(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Python Guide\n\npython programming basics")
        cfg = self._config(tmp_path, allowed=["notes"])
        result = self._run(tmp_path, "python", cfg, mock_response="## 종합 요약\n\nPython is great.")
        assert result.exit_code == 0
        assert "Python is great." in result.output

    def test_synthesize_shows_source_links(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "python_guide.md", "# Python Guide\n\npython programming")
        cfg = self._config(tmp_path, allowed=["notes"])
        result = self._run(tmp_path, "python", cfg)
        assert result.exit_code == 0
        assert "[[python_guide]]" in result.output

    def test_synthesize_no_results(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Note\n\nsome content here")
        cfg = self._config(tmp_path, allowed=["notes"])
        result = self._run(tmp_path, "zxqvfoo_nomatch", cfg)
        assert result.exit_code == 0
        assert "No relevant notes" in result.output

    def test_synthesize_dry_run_no_write(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Note\n\npython content here")
        cfg = self._config(tmp_path, allowed=["notes"])
        syntheses_dir = tmp_path / "30_Resources" / "Syntheses"
        result = self._run(tmp_path, "python", cfg, extra_args=["--dry-run"])
        assert result.exit_code == 0
        assert "[dry-run]" in result.output
        assert not syntheses_dir.exists()

    def test_synthesize_save_writes_note(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "n.md", "# Note\n\npython content here")
        cfg = self._config(tmp_path, allowed=["notes"])
        syntheses_dir = tmp_path / "30_Resources" / "Syntheses"
        result = self._run(
            tmp_path, "python", cfg,
            mock_response="## 종합 요약\n\nAnswer.",
            extra_args=["--save"],
        )
        assert result.exit_code == 0
        assert "Synthesis saved to" in result.output
        assert syntheses_dir.exists()
        md_files = list(syntheses_dir.glob("*.md"))
        assert len(md_files) == 1

    def test_synthesize_save_note_contains_wikilinks(self, tmp_path: Path) -> None:
        _write(tmp_path / "notes" / "python_guide.md", "# Python Guide\n\npython programming")
        cfg = self._config(tmp_path, allowed=["notes"])
        syntheses_dir = tmp_path / "30_Resources" / "Syntheses"
        self._run(
            tmp_path, "python", cfg,
            mock_response="## 종합 요약\n\nAnswer.",
            extra_args=["--save"],
        )
        md_files = list(syntheses_dir.glob("*.md"))
        content = md_files[0].read_text(encoding="utf-8")
        assert "[[python_guide]]" in content
