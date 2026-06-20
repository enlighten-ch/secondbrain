"""Tests for the skill registry module."""

from __future__ import annotations

from pathlib import Path

import pytest

from secondbrain_agent.skill_registry import (
    DEFAULT_SKILLS,
    SkillEntry,
    SkillRegistry,
)


# ---------------------------------------------------------------------------
# SkillEntry
# ---------------------------------------------------------------------------


class TestSkillEntry:
    def _make(self, **kwargs) -> SkillEntry:
        defaults = {
            "name": "my_skill",
            "purpose": "Do something useful.",
            "trigger": "When something needs doing.",
            "inputs": ["input A", "input B"],
            "outputs": ["output X"],
            "procedure": ["Step one.", "Step two."],
        }
        defaults.update(kwargs)
        return SkillEntry(**defaults)

    def test_dataclass_fields(self) -> None:
        skill = self._make()
        assert skill.name == "my_skill"
        assert skill.purpose == "Do something useful."
        assert skill.trigger == "When something needs doing."
        assert skill.inputs == ["input A", "input B"]
        assert skill.outputs == ["output X"]
        assert skill.procedure == ["Step one.", "Step two."]

    def test_render_contains_name(self) -> None:
        skill = self._make(name="test_skill")
        assert "test_skill" in skill.render()

    def test_render_contains_purpose(self) -> None:
        skill = self._make(purpose="Do useful things for the user.")
        assert "Do useful things for the user." in skill.render()

    def test_render_contains_trigger(self) -> None:
        skill = self._make(trigger="On specific user request.")
        assert "On specific user request." in skill.render()

    def test_render_contains_inputs(self) -> None:
        skill = self._make(inputs=["query string", "vault path"])
        rendered = skill.render()
        assert "query string" in rendered
        assert "vault path" in rendered

    def test_render_contains_outputs(self) -> None:
        skill = self._make(outputs=["result note", "score list"])
        rendered = skill.render()
        assert "result note" in rendered
        assert "score list" in rendered

    def test_render_contains_procedure_steps(self) -> None:
        skill = self._make(procedure=["First step.", "Second step.", "Third step."])
        rendered = skill.render()
        assert "First step." in rendered
        assert "Second step." in rendered
        assert "Third step." in rendered

    def test_render_has_opening_comment(self) -> None:
        skill = self._make(name="my_skill")
        assert "<!-- skill:my_skill -->" in skill.render()

    def test_render_has_closing_comment(self) -> None:
        skill = self._make(name="my_skill")
        assert "<!-- /skill:my_skill -->" in skill.render()

    def test_render_has_markdown_heading(self) -> None:
        skill = self._make(name="my_skill")
        assert "### my_skill" in skill.render()

    def test_render_inputs_as_list_items(self) -> None:
        skill = self._make(inputs=["alpha", "beta"])
        rendered = skill.render()
        assert "  - alpha" in rendered
        assert "  - beta" in rendered

    def test_render_procedure_numbered(self) -> None:
        skill = self._make(procedure=["Do A.", "Do B."])
        rendered = skill.render()
        assert "  1. Do A." in rendered
        assert "  2. Do B." in rendered

    def test_empty_inputs_and_outputs(self) -> None:
        skill = SkillEntry(
            name="bare",
            purpose="Bare skill with no lists.",
            trigger="Never.",
        )
        rendered = skill.render()
        assert "<!-- skill:bare -->" in rendered
        assert "<!-- /skill:bare -->" in rendered

    def test_default_fields_are_empty_lists(self) -> None:
        skill = SkillEntry(name="x", purpose="p", trigger="t")
        assert skill.inputs == []
        assert skill.outputs == []
        assert skill.procedure == []


# ---------------------------------------------------------------------------
# DEFAULT_SKILLS
# ---------------------------------------------------------------------------


class TestDefaultSkills:
    _EXPECTED_NAMES = {
        "summarize_ai_chat",
        "classify_conversation",
        "extract_action_items",
        "create_permanent_candidate",
        "search_secondbrain",
    }

    def test_has_five_skills(self) -> None:
        assert len(DEFAULT_SKILLS) == 5

    def test_expected_skill_names(self) -> None:
        names = {s.name for s in DEFAULT_SKILLS}
        assert names == self._EXPECTED_NAMES

    def test_each_skill_has_purpose(self) -> None:
        for skill in DEFAULT_SKILLS:
            assert skill.purpose, f"{skill.name} has no purpose"

    def test_each_skill_has_trigger(self) -> None:
        for skill in DEFAULT_SKILLS:
            assert skill.trigger, f"{skill.name} has no trigger"

    def test_each_skill_has_inputs(self) -> None:
        for skill in DEFAULT_SKILLS:
            assert skill.inputs, f"{skill.name} has no inputs"

    def test_each_skill_has_outputs(self) -> None:
        for skill in DEFAULT_SKILLS:
            assert skill.outputs, f"{skill.name} has no outputs"

    def test_each_skill_has_procedure(self) -> None:
        for skill in DEFAULT_SKILLS:
            assert skill.procedure, f"{skill.name} has no procedure"

    def test_each_skill_renders_without_error(self) -> None:
        for skill in DEFAULT_SKILLS:
            rendered = skill.render()
            assert f"<!-- skill:{skill.name} -->" in rendered
            assert f"<!-- /skill:{skill.name} -->" in rendered


# ---------------------------------------------------------------------------
# SkillRegistry.ensure_skills_file
# ---------------------------------------------------------------------------


class TestEnsureSkillsFile:
    def test_creates_file_when_missing(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        result = reg.ensure_skills_file()
        assert result is True
        assert (tmp_path / "agent" / "SKILLS.md").exists()

    def test_file_contains_all_default_skills(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        reg.ensure_skills_file()
        content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        for skill in DEFAULT_SKILLS:
            assert f"<!-- skill:{skill.name} -->" in content

    def test_file_contains_purpose_and_trigger(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        reg.ensure_skills_file()
        content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        for skill in DEFAULT_SKILLS:
            assert skill.purpose in content
            assert skill.trigger in content

    def test_idempotent_returns_false_on_second_call(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        reg.ensure_skills_file()
        result = reg.ensure_skills_file()
        assert result is False

    def test_idempotent_does_not_duplicate_skills(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        reg.ensure_skills_file()
        reg.ensure_skills_file()
        content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        assert content.count("<!-- skill:summarize_ai_chat -->") == 1

    def test_appends_to_existing_file_without_skills(self, tmp_path: Path) -> None:
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        skills_path = agent_dir / "SKILLS.md"
        skills_path.write_text("# Agent Skills\n\n<!-- entries -->\n", encoding="utf-8")

        reg = SkillRegistry(agent_dir)
        result = reg.ensure_skills_file()
        assert result is True
        content = skills_path.read_text(encoding="utf-8")
        assert "<!-- entries -->" in content
        assert "<!-- skill:summarize_ai_chat -->" in content

    def test_does_not_overwrite_existing_custom_content(self, tmp_path: Path) -> None:
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        skills_path = agent_dir / "SKILLS.md"
        skills_path.write_text("custom content here", encoding="utf-8")

        reg = SkillRegistry(agent_dir)
        reg.ensure_skills_file()
        content = skills_path.read_text(encoding="utf-8")
        assert "custom content here" in content

    def test_creates_agent_dir_if_missing(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "_Agent"
        reg = SkillRegistry(nested)
        reg.ensure_skills_file()
        assert nested.is_dir()


# ---------------------------------------------------------------------------
# SkillRegistry.add_or_update
# ---------------------------------------------------------------------------


class TestAddOrUpdate:
    def _reg(self, tmp_path: Path) -> SkillRegistry:
        reg = SkillRegistry(tmp_path / "agent")
        reg.ensure_skills_file()
        return reg

    def _new_skill(self, name: str = "test_workflow") -> SkillEntry:
        return SkillEntry(
            name=name,
            purpose=f"Purpose of {name}.",
            trigger="On demand.",
            inputs=["param A"],
            outputs=["result B"],
            procedure=["Execute the steps.", "Verify the result."],
        )

    def test_adds_new_skill(self, tmp_path: Path) -> None:
        reg = self._reg(tmp_path)
        skill = self._new_skill("brand_new_skill")
        reg.add_or_update(skill)
        content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        assert "<!-- skill:brand_new_skill -->" in content

    def test_new_skill_content_is_correct(self, tmp_path: Path) -> None:
        reg = self._reg(tmp_path)
        skill = self._new_skill("my_test_skill")
        reg.add_or_update(skill)
        content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        assert skill.purpose in content
        assert skill.trigger in content
        assert "param A" in content
        assert "result B" in content

    def test_updates_existing_skill_without_duplicating(self, tmp_path: Path) -> None:
        reg = self._reg(tmp_path)
        original = self._new_skill("update_me")
        reg.add_or_update(original)

        updated = SkillEntry(
            name="update_me",
            purpose="Updated purpose for the skill.",
            trigger="On updated trigger.",
            inputs=["new input"],
            outputs=["new output"],
            procedure=["Updated step one."],
        )
        reg.add_or_update(updated)
        content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        assert content.count("<!-- skill:update_me -->") == 1
        assert "Updated purpose for the skill." in content
        assert "Purpose of update_me." not in content

    def test_update_replaces_old_procedure(self, tmp_path: Path) -> None:
        reg = self._reg(tmp_path)
        reg.add_or_update(self._new_skill("proc_test"))
        updated = SkillEntry(
            name="proc_test",
            purpose="Proc test skill.",
            trigger="On trigger.",
            procedure=["Brand new procedure step."],
        )
        reg.add_or_update(updated)
        content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        assert "Brand new procedure step." in content
        assert "Execute the steps." not in content

    def test_creates_file_if_missing(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        skill = self._new_skill("auto_create")
        reg.add_or_update(skill)
        assert (tmp_path / "agent" / "SKILLS.md").exists()

    def test_does_not_modify_other_skills(self, tmp_path: Path) -> None:
        reg = self._reg(tmp_path)
        reg.add_or_update(self._new_skill("skill_a"))
        reg.add_or_update(self._new_skill("skill_b"))

        updated = SkillEntry(
            name="skill_a",
            purpose="Only updating A.",
            trigger="On A.",
        )
        reg.add_or_update(updated)
        content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        assert "<!-- skill:skill_b -->" in content
        assert "Purpose of skill_b." in content


# ---------------------------------------------------------------------------
# SkillRegistry.list_skill_names
# ---------------------------------------------------------------------------


class TestListSkillNames:
    def test_returns_empty_when_file_missing(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        assert reg.list_skill_names() == []

    def test_returns_default_skill_names(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        reg.ensure_skills_file()
        names = reg.list_skill_names()
        expected = {s.name for s in DEFAULT_SKILLS}
        assert set(names) == expected

    def test_returns_added_skill_name(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        reg.ensure_skills_file()
        reg.add_or_update(
            SkillEntry(
                name="extra_skill",
                purpose="An extra skill for testing.",
                trigger="When needed.",
            )
        )
        assert "extra_skill" in reg.list_skill_names()

    def test_updated_skill_not_duplicated_in_names(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        reg.ensure_skills_file()
        reg.add_or_update(
            SkillEntry(name="summarize_ai_chat", purpose="Updated.", trigger="Always.")
        )
        names = reg.list_skill_names()
        assert names.count("summarize_ai_chat") == 1

    def test_count_matches_number_of_skills(self, tmp_path: Path) -> None:
        reg = SkillRegistry(tmp_path / "agent")
        reg.ensure_skills_file()
        assert len(reg.list_skill_names()) == len(DEFAULT_SKILLS)


# ---------------------------------------------------------------------------
# CLI integration: process command references skill name
# ---------------------------------------------------------------------------


class TestProcessSkillReference:
    _mock_summary = (
        "## 핵심 요약\nTest summary.\n\n"
        "## 중요한 인사이트\n- Insight A\n\n"
        "## 장기 지식 후보\n- Topic A\n\n"
        "## Permanent Note 후보\n없음"
    )

    def test_process_output_references_skill_name(self, tmp_path: Path) -> None:
        import shutil
        import yaml
        from click.testing import CliRunner
        from unittest.mock import MagicMock, patch

        from secondbrain_agent.cli import main

        fixtures = Path(__file__).parent / "fixtures"
        imports_dir = tmp_path / "imports"
        imports_dir.mkdir()
        vault_path = tmp_path / "vault"
        vault_path.mkdir()
        shutil.copy(fixtures / "chatgpt_export.json", imports_dir / "chatgpt_export.json")
        cfg = {
            "obsidian": {
                "vault_path": str(vault_path),
                "raw_notes_dir": "raw",
                "summary_notes_dir": "summaries",
            },
            "importer": {
                "imports_dir": str(imports_dir),
                "manifest_path": str(imports_dir / ".manifest.json"),
            },
            "llm": {"provider": "openai", "model": "gpt-4o-mini", "max_output_tokens": 1024},
        }
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump(cfg), encoding="utf-8")
        import_result = CliRunner().invoke(main, ["--config", str(config_path), "import"])
        assert import_result.exit_code == 0, import_result.output

        with patch("secondbrain_agent.cli.OpenAIProvider") as MockProvider:
            mock_instance = MagicMock()
            mock_instance.complete.return_value = self._mock_summary
            MockProvider.return_value = mock_instance
            result = CliRunner().invoke(
                main,
                ["--config", str(config_path), "process"],
                env={"OPENAI_API_KEY": "test-key"},
            )

        assert result.exit_code == 0, result.output
        assert "summarize_ai_chat" in result.output
