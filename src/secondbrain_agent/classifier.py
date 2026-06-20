"""Structured classification model for AI conversation notes.

Sends conversation content to an LLMProvider and parses the response into a
validated ClassificationResult.  Malformed or partial JSON responses fall back
to a safe default classification rather than raising exceptions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from secondbrain_agent.llm import LLMProvider
from secondbrain_agent.models import Conversation
from secondbrain_agent.tags import sanitize_tags

_VALID_SENSITIVITIES = ("low", "medium", "high")
_DEFAULT_NOTE_TYPES = ["summary", "how-to", "reference", "log", "idea", "meeting", "other"]

_PROMPT_TEMPLATE = """\
You are a knowledge classification assistant. Analyse the following AI conversation \
and return a JSON object — nothing else.

CONVERSATION TITLE: {title}

CONVERSATION:
{conversation_text}

Configured projects: {projects}
Configured areas: {areas}
Valid note types: {note_types}
Valid sensitivity levels: low, medium, high
Tag rules: tags must be English lowercase Obsidian-safe values without a
leading #. Use only ASCII letters, numbers, hyphens, underscores, or / for
nested tags. Translate non-English concepts to concise English tags. Do not
use spaces, punctuation, or tags made only of numbers.

Return ONLY valid JSON with exactly these keys:
{{
  "project": "<one of the configured projects, or \\"unknown\\" if none match>",
  "area": "<one of the configured areas, or \\"unknown\\" if none match>",
  "tags": ["<tag1>", "<tag2>"],
  "note_type": "<one of the valid note types>",
  "permanent_candidate": <true or false>,
  "sensitivity": "<low | medium | high>",
  "confidence": <float between 0.0 and 1.0>,
  "rationale": "<one or two sentences explaining the classification>"
}}
"""

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```")


@dataclass
class ClassificationResult:
    project: str
    area: str
    tags: list[str]
    note_type: str
    permanent_candidate: bool
    sensitivity: str
    confidence: float
    rationale: str


class Classifier:
    """Classify a Conversation using a configured LLMProvider."""

    def __init__(
        self,
        provider: LLMProvider,
        projects: list[str] | None = None,
        areas: list[str] | None = None,
        note_types: list[str] | None = None,
    ) -> None:
        self._provider = provider
        self._projects = projects or []
        self._areas = areas or []
        self._note_types = note_types if note_types is not None else list(_DEFAULT_NOTE_TYPES)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, conv: Conversation) -> ClassificationResult:
        """Return a ClassificationResult for *conv*, falling back to defaults on error."""
        prompt = self._build_prompt(conv)
        raw = self._provider.complete(prompt)
        return self._parse_response(raw)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_prompt(self, conv: Conversation) -> str:
        lines = [f"{msg.role.upper()}: {msg.content}" for msg in conv.messages]
        conversation_text = "\n\n".join(lines) or "(empty)"
        projects_str = ", ".join(self._projects) if self._projects else "none configured"
        areas_str = ", ".join(self._areas) if self._areas else "none configured"
        note_types_str = ", ".join(self._note_types)
        return _PROMPT_TEMPLATE.format(
            title=conv.title,
            conversation_text=conversation_text,
            projects=projects_str,
            areas=areas_str,
            note_types=note_types_str,
        )

    def _parse_response(self, raw: str) -> ClassificationResult:
        try:
            data = self._extract_json(raw)
            return self._validate(data)
        except Exception:
            return self._default_classification()

    def _extract_json(self, text: str) -> dict:
        # Strip markdown code fences if present
        match = _JSON_BLOCK_RE.search(text)
        payload = match.group(1) if match else text.strip()
        return json.loads(payload)

    def _validate(self, data: dict) -> ClassificationResult:
        required = {"project", "area", "tags", "note_type", "permanent_candidate", "sensitivity", "confidence", "rationale"}
        if not required.issubset(data.keys()):
            raise ValueError("Missing required classification keys")

        project = str(data["project"])
        if self._projects and project not in self._projects:
            project = "unknown"

        area = str(data["area"])
        if self._areas and area not in self._areas:
            area = "unknown"

        tags = sanitize_tags(data["tags"]) if isinstance(data["tags"], list) else []

        note_type = str(data["note_type"])
        if note_type not in self._note_types:
            note_type = "other"

        permanent_candidate = bool(data["permanent_candidate"])

        sensitivity = str(data["sensitivity"]).lower()
        if sensitivity not in _VALID_SENSITIVITIES:
            sensitivity = "low"

        try:
            confidence = float(data["confidence"])
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        rationale = str(data["rationale"])

        return ClassificationResult(
            project=project,
            area=area,
            tags=tags,
            note_type=note_type,
            permanent_candidate=permanent_candidate,
            sensitivity=sensitivity,
            confidence=confidence,
            rationale=rationale,
        )

    def _default_classification(self) -> ClassificationResult:
        return ClassificationResult(
            project="unknown",
            area="unknown",
            tags=[],
            note_type="other",
            permanent_candidate=False,
            sensitivity="low",
            confidence=0.0,
            rationale="Classification failed: LLM returned malformed or unparseable JSON.",
        )
