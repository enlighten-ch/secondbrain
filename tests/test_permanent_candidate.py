"""Tests for permanent note candidate generator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml
from click.testing import CliRunner

from secondbrain_agent.cli import main
from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.permanent_candidate import (
    PermanentCandidateGenerator,
    PermanentCandidateResult,
    _read_note_body,
    _read_note_frontmatter,
    _extract_title,
    is_permanent_candidate,
    render_candidate_note,
    write_candidate_note,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class MockProvider(LLMProvider):
    def __init__(self, response: str = "{}") -> None:
        self._response = response
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self._response


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _fixed_dt() -> datetime:
    return datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _make_result(**kwargs) -> PermanentCandidateResult:
    defaults = dict(
        source_title="My Note",
        source_link="[[my_note]]",
        thesis="This is a one-sentence thesis.",
        core_idea="This is the core idea expanded.",
        open_questions=["What about edge cases?", "How does this scale?"],
        created_at=_fixed_dt(),
    )
    defaults.update(kwargs)
    return PermanentCandidateResult(**defaults)


def _good_json() -> str:
    return (
        '{"thesis": "Declarative code reduces bugs.", '
        '"core_idea": "By expressing intent rather than steps, '
        'declarative code is easier to verify.", '
        '"open_questions": ["When does it hurt performance?"]}'
    )


# ---------------------------------------------------------------------------
# PermanentCandidateResult
# ---------------------------------------------------------------------------


class TestPermanentCandidateResult:
    def test_fields_exist(self) -> None:
        r = _make_result()
        assert r.source_title == "My Note"
        assert r.source_link == "[[my_note]]"
        assert r.thesis == "This is a one-sentence thesis."
        assert r.core_idea == "This is the core idea expanded."
        assert len(r.open_questions) == 2

    def test_default_created_at_is_utc(self) -> None:
        r = PermanentCandidateResult(
            source_title="T", source_link="[[t]]",
            thesis="T", core_idea="C", open_questions=[],
        )
        assert r.created_at.tzinfo is not None


# ---------------------------------------------------------------------------
# _read_note_body / _read_note_frontmatter / _extract_title
# ---------------------------------------------------------------------------


class TestNoteHelpers:
    def test_read_note_body_strips_frontmatter(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: T\n---\n\nBody content.")
        body = _read_note_body(p)
        assert "Body content." in body
        assert "title: T" not in body

    def test_read_note_body_max_chars(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "x" * 5000)
        body = _read_note_body(p, max_chars=100)
        assert len(body) <= 100

    def test_read_note_body_missing_file_returns_empty(self, tmp_path: Path) -> None:
        body = _read_note_body(tmp_path / "missing.md")
        assert body == ""

    def test_read_note_frontmatter_parses_yaml(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: Hello\npermanent_candidate: true\n---\n\nBody.")
        fm = _read_note_frontmatter(p)
        assert fm["title"] == "Hello"
        assert fm["permanent_candidate"] is True

    def test_read_note_frontmatter_missing_returns_empty(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "# No frontmatter here")
        fm = _read_note_frontmatter(p)
        assert fm == {}

    def test_extract_title_from_frontmatter(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", '---\ntitle: "My Title"\n---\n\nBody.')
        assert _extract_title(p) == "My Title"

    def test_extract_title_falls_back_to_stem(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "my_note_stem.md", "# No frontmatter")
        assert _extract_title(p) == "my note stem"


# ---------------------------------------------------------------------------
# is_permanent_candidate
# ---------------------------------------------------------------------------


class TestIsPermanentCandidate:
    def test_returns_true_when_flag_is_true(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\npermanent_candidate: true\n---\n\nBody.")
        assert is_permanent_candidate(p) is True

    def test_returns_false_when_flag_is_false(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\npermanent_candidate: false\n---\n\nBody.")
        assert is_permanent_candidate(p) is False

    def test_returns_false_when_flag_missing(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: T\n---\n\nBody.")
        assert is_permanent_candidate(p) is False

    def test_returns_false_for_missing_file(self, tmp_path: Path) -> None:
        assert is_permanent_candidate(tmp_path / "missing.md") is False


# ---------------------------------------------------------------------------
# PermanentCandidateGenerator
# ---------------------------------------------------------------------------


class TestPermanentCandidateGenerator:
    def test_calls_provider(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: Note\n---\n\nBody text.")
        provider = MockProvider(_good_json())
        PermanentCandidateGenerator(provider).generate(p)
        assert len(provider.calls) == 1

    def test_returns_result_with_thesis(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: Note\n---\n\nBody text.")
        provider = MockProvider(_good_json())
        result = PermanentCandidateGenerator(provider).generate(p)
        assert result.thesis == "Declarative code reduces bugs."

    def test_returns_result_with_core_idea(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: Note\n---\n\nBody.")
        provider = MockProvider(_good_json())
        result = PermanentCandidateGenerator(provider).generate(p)
        assert "declarative" in result.core_idea.lower()

    def test_returns_result_with_open_questions(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: Note\n---\n\nBody.")
        provider = MockProvider(_good_json())
        result = PermanentCandidateGenerator(provider).generate(p)
        assert result.open_questions == ["When does it hurt performance?"]

    def test_source_link_is_wikilink(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "my_summary.md", "---\ntitle: Note\n---\n\nBody.")
        provider = MockProvider(_good_json())
        result = PermanentCandidateGenerator(provider).generate(p)
        assert result.source_link == "[[my_summary]]"

    def test_fallback_on_malformed_json(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: My Note\n---\n\nBody.")
        provider = MockProvider("not valid json")
        result = PermanentCandidateGenerator(provider).generate(p)
        assert isinstance(result, PermanentCandidateResult)
        # Falls back to note title as thesis
        assert result.thesis == "My Note"

    def test_handles_code_fence_wrapped_json(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: Note\n---\n\nBody.")
        json_in_fence = "```json\n" + _good_json() + "\n```"
        provider = MockProvider(json_in_fence)
        result = PermanentCandidateGenerator(provider).generate(p)
        assert result.thesis == "Declarative code reduces bugs."

    def test_prompt_contains_note_body(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "n.md", "---\ntitle: Note\n---\n\nUnique body content 12345.")
        provider = MockProvider(_good_json())
        PermanentCandidateGenerator(provider).generate(p)
        assert "Unique body content 12345" in provider.calls[0]


# ---------------------------------------------------------------------------
# render_candidate_note
# ---------------------------------------------------------------------------


class TestRenderCandidateNote:
    def test_has_yaml_frontmatter(self) -> None:
        note = render_candidate_note(_make_result())
        assert note.startswith("---\n")
        assert "\n---\n" in note

    def test_frontmatter_type_is_permanent_candidate(self) -> None:
        note = render_candidate_note(_make_result())
        assert "type: permanent_candidate" in note

    def test_frontmatter_status_is_candidate(self) -> None:
        note = render_candidate_note(_make_result())
        assert "status: candidate" in note

    def test_frontmatter_source_is_wikilink(self) -> None:
        note = render_candidate_note(_make_result(source_link="[[my_note]]"))
        assert "source: [[my_note]]" in note

    def test_frontmatter_title_is_thesis(self) -> None:
        note = render_candidate_note(_make_result(thesis="Test thesis here."))
        assert 'title: "Test thesis here."' in note

    def test_frontmatter_created_date(self) -> None:
        note = render_candidate_note(_make_result())
        assert "created: 2026-06-01T12:00:00" in note

    def test_body_has_thesis_heading(self) -> None:
        note = render_candidate_note(_make_result(thesis="My thesis statement."))
        assert "# My thesis statement." in note

    def test_body_has_core_idea_section(self) -> None:
        note = render_candidate_note(_make_result(core_idea="The core idea is X."))
        assert "## Core Idea" in note
        assert "The core idea is X." in note

    def test_body_has_supporting_sources(self) -> None:
        note = render_candidate_note(_make_result(source_link="[[note_a]]"))
        assert "## Supporting Sources" in note
        assert "- [[note_a]]" in note

    def test_body_has_open_questions(self) -> None:
        note = render_candidate_note(_make_result(open_questions=["Q1?", "Q2?"]))
        assert "## Open Questions" in note
        assert "- Q1?" in note
        assert "- Q2?" in note

    def test_no_open_questions_shows_placeholder(self) -> None:
        note = render_candidate_note(_make_result(open_questions=[]))
        assert "## Open Questions" in note
        assert "(none identified)" in note

    def test_empty_core_idea_shows_placeholder(self) -> None:
        note = render_candidate_note(_make_result(core_idea=""))
        assert "(core idea not generated)" in note


# ---------------------------------------------------------------------------
# write_candidate_note — path safety
# ---------------------------------------------------------------------------


class TestWriteCandidateNote:
    def test_writes_file_to_candidates_dir(self, tmp_path: Path) -> None:
        candidates_dir = tmp_path / "40_Permanent" / "Candidates"
        out = write_candidate_note(_make_result(), candidates_dir)
        assert out.exists()
        assert out.parent == candidates_dir

    def test_output_is_under_candidates_dir(self, tmp_path: Path) -> None:
        candidates_dir = tmp_path / "40_Permanent" / "Candidates"
        out = write_candidate_note(_make_result(), candidates_dir)
        assert str(out).startswith(str(candidates_dir))

    def test_creates_candidates_dir(self, tmp_path: Path) -> None:
        candidates_dir = tmp_path / "deep" / "nested" / "Candidates"
        assert not candidates_dir.exists()
        write_candidate_note(_make_result(), candidates_dir)
        assert candidates_dir.exists()

    def test_file_is_markdown(self, tmp_path: Path) -> None:
        out = write_candidate_note(_make_result(), tmp_path / "Candidates")
        assert out.suffix == ".md"

    def test_file_contains_status_candidate(self, tmp_path: Path) -> None:
        out = write_candidate_note(_make_result(), tmp_path / "Candidates")
        content = out.read_text(encoding="utf-8")
        assert "status: candidate" in content

    def test_file_contains_thesis(self, tmp_path: Path) -> None:
        result = _make_result(thesis="Unique thesis XYZ.")
        out = write_candidate_note(result, tmp_path / "Candidates")
        content = out.read_text(encoding="utf-8")
        assert "Unique thesis XYZ." in content

    def test_file_contains_source_link(self, tmp_path: Path) -> None:
        result = _make_result(source_link="[[source_note]]")
        out = write_candidate_note(result, tmp_path / "Candidates")
        content = out.read_text(encoding="utf-8")
        assert "[[source_note]]" in content


# ---------------------------------------------------------------------------
# CLI generate-candidate command
# ---------------------------------------------------------------------------


class TestGenerateCandidateCLI:
    def _config(self, tmp_path: Path) -> dict:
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
            "permanent_candidates": {"candidates_dir": "40_Permanent/Candidates"},
        }

    def _write_config(self, tmp_path: Path, cfg: dict) -> Path:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump(cfg), encoding="utf-8")
        return config_path

    def _summary_note(self, tmp_path: Path, name: str = "summary.md", permanent_candidate: bool = True) -> Path:
        flag = "true" if permanent_candidate else "false"
        content = (
            f"---\ntype: summary\npermanent_candidate: {flag}\ntitle: Test Summary\n---\n\n"
            "## 핵심 요약\n\nThis is a test summary."
        )
        return _write(tmp_path / "summaries" / name, content)

    def _run(
        self,
        tmp_path: Path,
        cfg: dict,
        args: list[str],
        mock_response: str = _good_json(),
    ):
        config_path = self._write_config(tmp_path, cfg)
        full_args = ["--config", str(config_path), "generate-candidate"] + args
        runner = CliRunner()
        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProv:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = mock_response
            MockProv.return_value = mock_instance
            return runner.invoke(main, full_args, env={"OPENAI_API_KEY": "test-key"}, catch_exceptions=False)

    def test_generates_candidate_for_eligible_note(self, tmp_path: Path) -> None:
        self._summary_note(tmp_path, permanent_candidate=True)
        cfg = self._config(tmp_path)
        result = self._run(tmp_path, cfg, [])
        assert result.exit_code == 0
        assert "done" in result.output

    def test_skips_note_without_flag(self, tmp_path: Path) -> None:
        self._summary_note(tmp_path, permanent_candidate=False)
        cfg = self._config(tmp_path)
        result = self._run(tmp_path, cfg, [])
        assert result.exit_code == 0
        assert "skip" in result.output

    def test_force_generates_even_without_flag(self, tmp_path: Path) -> None:
        self._summary_note(tmp_path, permanent_candidate=False)
        cfg = self._config(tmp_path)
        result = self._run(tmp_path, cfg, ["--force"])
        assert result.exit_code == 0
        assert "done" in result.output

    def test_dry_run_does_not_write_files(self, tmp_path: Path) -> None:
        self._summary_note(tmp_path, permanent_candidate=True)
        cfg = self._config(tmp_path)
        candidates_dir = tmp_path / "40_Permanent" / "Candidates"
        result = self._run(tmp_path, cfg, ["--dry-run"])
        assert result.exit_code == 0
        assert "dry-run" in result.output
        assert not candidates_dir.exists()

    def test_specific_source_note(self, tmp_path: Path) -> None:
        note = self._summary_note(tmp_path, permanent_candidate=True)
        cfg = self._config(tmp_path)
        result = self._run(tmp_path, cfg, ["--source", str(note)])
        assert result.exit_code == 0
        assert "done" in result.output

    def test_writes_to_candidates_dir(self, tmp_path: Path) -> None:
        self._summary_note(tmp_path, permanent_candidate=True)
        cfg = self._config(tmp_path)
        self._run(tmp_path, cfg, [])
        candidates_dir = tmp_path / "40_Permanent" / "Candidates"
        assert candidates_dir.exists()
        md_files = list(candidates_dir.glob("*.md"))
        assert len(md_files) == 1

    def test_candidate_note_has_status_candidate(self, tmp_path: Path) -> None:
        self._summary_note(tmp_path, permanent_candidate=True)
        cfg = self._config(tmp_path)
        self._run(tmp_path, cfg, [])
        candidates_dir = tmp_path / "40_Permanent" / "Candidates"
        md_files = list(candidates_dir.glob("*.md"))
        content = md_files[0].read_text(encoding="utf-8")
        assert "status: candidate" in content

    def test_no_summary_notes_dir_shows_no_notes(self, tmp_path: Path) -> None:
        cfg = self._config(tmp_path)
        result = self._run(tmp_path, cfg, [])
        assert result.exit_code == 0
        assert "No summary notes found." in result.output

    def test_summary_shows_generated_and_skipped_counts(self, tmp_path: Path) -> None:
        self._summary_note(tmp_path, "a.md", permanent_candidate=True)
        self._summary_note(tmp_path, "b.md", permanent_candidate=False)
        cfg = self._config(tmp_path)
        result = self._run(tmp_path, cfg, [])
        assert result.exit_code == 0
        assert "1 generated" in result.output
        assert "1 skipped" in result.output
