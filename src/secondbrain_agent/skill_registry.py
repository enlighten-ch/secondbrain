"""Skill registry for repeatable Second Brain workflows.

Manages structured skill entries in SKILLS.md under the configured _Agent
directory.  Skills have named blocks that can be added or updated without
duplication.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_SKILL_NAME_RE = re.compile(r"<!-- skill:(\S+?) -->")


def _make_skill_pattern(name: str) -> re.Pattern[str]:
    escaped = re.escape(name)
    return re.compile(
        rf"<!-- skill:{escaped} -->.*?<!-- /skill:{escaped} -->",
        re.DOTALL,
    )


@dataclass
class SkillEntry:
    """A structured, repeatable workflow skill."""

    name: str
    purpose: str
    trigger: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    procedure: list[str] = field(default_factory=list)

    def render(self) -> str:
        """Render skill as a delimited Markdown block."""
        inputs_lines = "\n".join(f"  - {i}" for i in self.inputs)
        outputs_lines = "\n".join(f"  - {o}" for o in self.outputs)
        steps_lines = "\n".join(
            f"  {n + 1}. {s}" for n, s in enumerate(self.procedure)
        )
        return (
            f"<!-- skill:{self.name} -->\n"
            f"### {self.name}\n"
            f"- **Purpose**: {self.purpose}\n"
            f"- **Trigger**: {self.trigger}\n"
            f"- **Inputs**:\n{inputs_lines}\n"
            f"- **Outputs**:\n{outputs_lines}\n"
            f"- **Procedure**:\n{steps_lines}\n"
            f"<!-- /skill:{self.name} -->"
        )


DEFAULT_SKILLS: list[SkillEntry] = [
    SkillEntry(
        name="summarize_ai_chat",
        purpose="Generate a summary note from a raw AI conversation import.",
        trigger="When a new raw note is created from an AI chat export.",
        inputs=["conversation (Conversation object)", "LLM provider"],
        outputs=["summary note written to configured summary_notes_dir"],
        procedure=[
            "Run privacy check on conversation.",
            "If sensitive and skip_if_sensitive=true, route to Needs_Review.",
            "Mask sensitive content and send to LLM for summarization.",
            "Write summary note with YAML frontmatter and Korean section headers.",
            "Update raw note frontmatter with processed status and summary wikilink.",
        ],
    ),
    SkillEntry(
        name="classify_conversation",
        purpose="Classify a conversation by project, area, tags, and note type.",
        trigger="During summarization when classification metadata is needed.",
        inputs=["conversation text", "configured projects, areas, note_types"],
        outputs=[
            "ClassificationResult with project, area, tags, note_type, sensitivity, confidence"
        ],
        procedure=[
            "Build a structured prompt requesting JSON classification.",
            "Send to LLM provider.",
            "Strip markdown code fences and parse JSON response.",
            "Validate fields against configured constraint lists.",
            "Fall back to safe defaults on any parse or validation error.",
        ],
    ),
    SkillEntry(
        name="extract_action_items",
        purpose="Extract actionable tasks from an AI conversation.",
        trigger="During summarization to populate action item checklists.",
        inputs=["conversation text", "LLM provider"],
        outputs=["list of ActionItem objects with text, source, priority, due_date"],
        procedure=[
            "Send conversation to LLM requesting JSON action item list.",
            "Strip code fences and parse JSON.",
            "Validate priority field; default to medium on invalid values.",
            "Return empty list on any failure (never raises).",
        ],
    ),
    SkillEntry(
        name="create_permanent_candidate",
        purpose="Generate a permanent note candidate from a high-value summary.",
        trigger="When permanent_candidate=true in classification result.",
        inputs=["summary note", "source links"],
        outputs=["candidate note in 40_Permanent/Candidates with status: candidate"],
        procedure=[
            "Check permanent_candidate flag in classification.",
            "Generate candidate with thesis, core idea, supporting links, and open questions.",
            "Write to 40_Permanent/Candidates only.",
            "Set frontmatter status: candidate.",
        ],
    ),
    SkillEntry(
        name="search_secondbrain",
        purpose="Search the Obsidian vault using keyword matching over Markdown files.",
        trigger="When the user queries the knowledge base.",
        inputs=["query string", "configured allowed and excluded directories"],
        outputs=["list of results with note path, title, snippet, and score"],
        procedure=[
            "Scan only allowed directories from config.",
            "Exclude configured excluded directories and sensitive folders.",
            "Score notes by keyword frequency in title and content.",
            "Return ranked results with matching snippets.",
        ],
    ),
]


class SkillRegistry:
    """Registry for structured skill entries stored in SKILLS.md.

    Skills are stored as named ``<!-- skill:name --> ... <!-- /skill:name -->``
    blocks.  Adding or updating a skill replaces the existing block rather than
    appending a duplicate.
    """

    def __init__(self, agent_dir: Path) -> None:
        self._dir = agent_dir
        self._path = agent_dir / "SKILLS.md"

    def ensure_skills_file(self) -> bool:
        """Create or extend SKILLS.md with default skills.

        - If the file does not exist: create it with all DEFAULT_SKILLS.
        - If the file exists but contains no skill blocks: append the default
          skills as a new section.
        - If the file already has skill blocks: do nothing.

        Returns ``True`` when the file was created or modified.
        """
        self._dir.mkdir(parents=True, exist_ok=True)

        if not self._path.exists():
            blocks = "\n\n".join(skill.render() for skill in DEFAULT_SKILLS)
            self._path.write_text(
                f"# Agent Skills\n\n## Registered Skills\n\n{blocks}\n",
                encoding="utf-8",
            )
            return True

        content = self._path.read_text(encoding="utf-8")
        if "<!-- skill:" in content:
            return False

        if not content.endswith("\n"):
            content += "\n"
        blocks = "\n\n".join(skill.render() for skill in DEFAULT_SKILLS)
        content += f"\n## Registered Skills\n\n{blocks}\n"
        self._path.write_text(content, encoding="utf-8")
        return True

    def add_or_update(self, skill: SkillEntry) -> None:
        """Add *skill* to SKILLS.md, or replace its block if already present."""
        self._dir.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self.ensure_skills_file()

        content = self._path.read_text(encoding="utf-8")
        rendered = skill.render()
        pattern = _make_skill_pattern(skill.name)

        if pattern.search(content):
            content = pattern.sub(rendered, content)
        else:
            if not content.endswith("\n"):
                content += "\n"
            content += f"\n{rendered}\n"

        self._path.write_text(content, encoding="utf-8")

    def list_skill_names(self) -> list[str]:
        """Return the names of all registered skills in SKILLS.md."""
        if not self._path.exists():
            return []
        content = self._path.read_text(encoding="utf-8")
        return _SKILL_NAME_RE.findall(content)
