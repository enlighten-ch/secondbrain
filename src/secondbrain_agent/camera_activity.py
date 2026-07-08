"""Camera/VLM context fusion.

The VLM receives a fast Context Kernel draft plus one camera frame. It returns
both visual observations and the final activity context for the current moment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Protocol
from urllib import request


ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"

ALLOWED_PRIMARY_LABELS = {
    "away",
    "browsing",
    "break",
    "coding",
    "communication",
    "commuting",
    "cooking",
    "desk_work",
    "eating_or_drinking",
    "entertainment",
    "exercise",
    "gaming",
    "household_chore",
    "learning",
    "writing",
    "reading",
    "meeting",
    "media_consumption",
    "paper_note_taking",
    "personal_care",
    "phone_use",
    "planning",
    "resting",
    "sleeping",
    "socializing",
    "unknown",
}
ALLOWED_ATTENTION_STATES = {"focused", "interrupted", "away", "unknown"}
ALLOWED_POSTURES = {"seated_at_desk", "seated_elsewhere", "standing", "lying_down", "away", "unknown"}
ALLOWED_ENVIRONMENTS = {
    "desk",
    "meeting_room",
    "kitchen",
    "bedroom",
    "living_room",
    "outdoors",
    "transit",
    "unknown",
}
ALLOWED_VISIBILITY = {"person_visible", "no_person_visible", "partial", "unknown"}

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ImageInput:
    media_type: str
    data_base64: str
    sha256: str = ""


@dataclass(frozen=True)
class CameraActivityContext:
    active_app: str = ""
    window_title: str = ""
    active_project: str = ""
    active_area: str = ""
    active_task: str = ""
    current_activity_type: str = ""
    current_context_confidence: float = 0.0
    current_context_importance: float = 0.0
    current_context_encoder: str = ""
    current_evidence_sources: list[str] = field(default_factory=list)
    typing_summary: str = ""
    screen_text_summary: str = ""
    current_context_summary: str = ""
    afk: bool = False
    collection_profile: str = ""
    previous_results: list[dict[str, Any]] = field(default_factory=list)
    context_window_seconds: int = 0


@dataclass(frozen=True)
class CameraActivityResult:
    request_id: str = ""
    provider: str = ""
    model: str = ""
    primary_label: str = "unknown"
    secondary_labels: list[str] = field(default_factory=list)
    confidence: float = 0.0
    visibility: str = "unknown"
    attention_state: str = "unknown"
    posture: str = "unknown"
    environment: str = "unknown"
    rationale: str = ""
    non_sensitive_summary: str = ""
    objects: list[str] = field(default_factory=list)
    contains_multiple_people: bool = False
    sensitive_scene: bool = False
    should_store: bool = False
    should_use_for_context: bool = False
    final_context: dict[str, Any] = field(default_factory=dict)

    def to_event_payload(self, *, image_sha256: str = "") -> dict[str, Any]:
        payload = {
            "request_id": self.request_id,
            "provider": self.provider,
            "model": self.model,
            "primary_label": self.primary_label,
            "secondary_labels": list(self.secondary_labels),
            "confidence": self.confidence,
            "visibility": self.visibility,
            "attention_state": self.attention_state,
            "posture": self.posture,
            "environment": self.environment,
            "rationale": self.rationale,
            "non_sensitive_summary": self.non_sensitive_summary,
            "objects": list(self.objects),
            "contains_multiple_people": self.contains_multiple_people,
            "sensitive_scene": self.sensitive_scene,
            "should_store": self.should_store,
            "should_use_for_context": self.should_use_for_context,
            "image_sha256": image_sha256,
        }
        if self.final_context:
            payload["final_context"] = dict(self.final_context)
        return payload


class CameraVLMProvider(Protocol):
    provider_name: str
    model: str

    def classify_activity(self, image: ImageInput, prompt: str) -> str:
        """Return raw model text for a single image activity classification."""


class CameraActivityClassifier:
    def __init__(self, provider: CameraVLMProvider) -> None:
        self._provider = provider

    def classify(
        self,
        image: ImageInput,
        context: CameraActivityContext,
        *,
        request_id: str = "",
    ) -> CameraActivityResult:
        prompt = build_activity_prompt(context)
        raw = self._provider.classify_activity(image, prompt)
        return parse_camera_activity_response(
            raw,
            request_id=request_id,
            provider=self._provider.provider_name,
            model=self._provider.model,
        )


class OllamaVisionProvider:
    provider_name = "ollama"

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: int = 120,
        max_output_tokens: int = 512,
    ) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_output_tokens = max_output_tokens

    def classify_activity(self, image: ImageInput, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image.data_base64],
            "stream": False,
            "options": {"num_predict": self._max_output_tokens},
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            f"{self._base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=self._timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        return str(data.get("response", ""))


class OpenAICompatibleVisionProvider:
    provider_name = "openai_compatible_vision"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        temperature: float | None = None,
        timeout_seconds: int = 120,
        max_output_tokens: int = 512,
    ) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._temperature = temperature
        self._timeout_seconds = timeout_seconds
        self._max_output_tokens = max_output_tokens

    def classify_activity(self, image: ImageInput, prompt: str) -> str:
        data_url = f"data:{image.media_type};base64,{image.data_base64}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "max_tokens": self._max_output_tokens,
        }
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = request.Request(
            f"{self._base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        with request.urlopen(req, timeout=self._timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        choices = data.get("choices", [])
        if not choices:
            return ""
        message = choices[0].get("message", {})
        return str(message.get("content", ""))


class ClaudeVisionProvider:
    provider_name = "claude"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: int = 60,
        max_output_tokens: int = 1024,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self._timeout_seconds = timeout_seconds
        self._max_output_tokens = max_output_tokens

    def classify_activity(self, image: ImageInput, prompt: str) -> str:
        payload = {
            "model": self.model,
            "max_tokens": self._max_output_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": image.media_type,
                                "data": image.data_base64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            ANTHROPIC_MESSAGES_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with request.urlopen(req, timeout=self._timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        parts = data.get("content", [])
        texts = []
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
        return "\n".join(texts)


def build_activity_prompt(context: CameraActivityContext) -> str:
    previous_context = _previous_results_prompt(context.previous_results)
    window_line = (
        f"- previous_vlm_context_window_seconds: {context.context_window_seconds}"
        if context.context_window_seconds
        else "- previous_vlm_context_window_seconds: 0"
    )
    return f"""You are the final context fusion model for a private Second Brain context system.

You receive:
1. A fast Context Kernel draft made from typing and the active window.
2. One current camera frame.
3. Recent VLM results for temporal stability.

Your job is to output the final current user state. The final_context fields are the authoritative output.

Do not identify the person.
Do not infer age, gender, ethnicity, health, emotion, or sensitive attributes.
Do not describe private text visible in the image unless it is necessary and non-sensitive.
Classify work and everyday-life activity, including coding, writing, planning, communication, reading, resting, sleeping, eating, cooking, exercising, entertainment, and social activity.
Use the fast Context Kernel draft as the semantic prior. Use the image to confirm, correct, or enrich it.
If typing/window evidence and the image conflict, decide which one better explains the current moment and explain the reason in final_context.rationale.
Use previous VLM results only as temporal context to stabilize ambiguous activity labels.
If the latest frame clearly contradicts previous results, prefer the latest frame and explain the change.

Allowed visual primary_label values:
{", ".join(sorted(ALLOWED_PRIMARY_LABELS))}

Return valid JSON only:
{{
  "final_context": {{
    "activity_type": "concise snake_case label",
    "active_project": "project label or unclassified",
    "active_area": "area label or unclassified",
    "active_task": "concise current task",
    "confidence": 0.0,
    "summary": "one sentence final context summary",
    "rationale": "short reason combining typing/window and image evidence",
    "evidence_sources": ["fast_context_draft", "camera_image"],
    "event_boundary_prediction": "same_event | boundary_likely | unknown"
  }},
  "activity": {{
    "primary_label": "one allowed visual label",
    "secondary_labels": ["allowed or concise labels"],
    "confidence": 0.0,
    "visibility": "person_visible | no_person_visible | partial | unknown",
    "attention_state": "focused | interrupted | away | unknown",
    "posture": "seated_at_desk | seated_elsewhere | standing | lying_down | away | unknown",
    "environment": "desk | meeting_room | kitchen | bedroom | living_room | outdoors | transit | unknown",
    "rationale": "short non-sensitive rationale"
  }},
  "evidence": {{
    "non_sensitive_summary": "short summary",
    "objects": ["desk", "monitor"]
  }},
  "safety": {{
    "contains_multiple_people": false,
    "sensitive_scene": false,
    "should_store": false,
    "should_use_for_context": true
  }}
}}

Fast Context Kernel draft:
- active_app: {context.active_app}
- window_title: {context.window_title}
- active_project: {context.active_project}
- active_area: {context.active_area}
- active_task: {context.active_task}
- current_activity_type: {context.current_activity_type}
- current_context_confidence: {context.current_context_confidence}
- current_context_importance: {context.current_context_importance}
- current_context_encoder: {context.current_context_encoder}
- current_evidence_sources: {", ".join(context.current_evidence_sources) if context.current_evidence_sources else "-"}
- typing_summary: {context.typing_summary}
- screen_text_summary: {context.screen_text_summary}
- current_context_summary: {context.current_context_summary}
- afk: {context.afk}
- collection_profile: {context.collection_profile}
{window_line}

Previous VLM activity results:
{previous_context}

If the frame is unclear, keep visual primary_label "unknown" with low confidence, but still produce final_context from the fast Context Kernel draft when it is coherent.
"""


def parse_camera_activity_response(
    raw: str,
    *,
    request_id: str = "",
    provider: str = "",
    model: str = "",
) -> CameraActivityResult:
    data = _load_json_object(raw)
    final_context = _final_context(data.get("final_context"))
    activity = data.get("activity") if isinstance(data.get("activity"), dict) else {}
    evidence = data.get("evidence") if isinstance(data.get("evidence"), dict) else {}
    safety = data.get("safety") if isinstance(data.get("safety"), dict) else {}
    primary_label = _allowed(str(activity.get("primary_label") or "unknown"), ALLOWED_PRIMARY_LABELS)
    confidence = _clamp_float(activity.get("confidence"), 0.0, 1.0)
    sensitive_scene = bool(safety.get("sensitive_scene", False))
    contains_multiple_people = bool(safety.get("contains_multiple_people", False))
    explicit_use = bool(safety.get("should_use_for_context", confidence >= 0.55))
    should_use = explicit_use and not sensitive_scene and confidence >= 0.35 and primary_label != "unknown"
    return CameraActivityResult(
        request_id=request_id or str(data.get("request_id") or ""),
        provider=provider or str(data.get("provider") or ""),
        model=model or str(data.get("model") or ""),
        primary_label=primary_label,
        secondary_labels=_string_list(activity.get("secondary_labels"))[:8],
        confidence=confidence,
        visibility=_allowed(str(activity.get("visibility") or "unknown"), ALLOWED_VISIBILITY),
        attention_state=_allowed(str(activity.get("attention_state") or "unknown"), ALLOWED_ATTENTION_STATES),
        posture=_allowed(str(activity.get("posture") or "unknown"), ALLOWED_POSTURES),
        environment=_allowed(str(activity.get("environment") or "unknown"), ALLOWED_ENVIRONMENTS),
        rationale=str(activity.get("rationale") or "")[:500],
        non_sensitive_summary=str(evidence.get("non_sensitive_summary") or "")[:500],
        objects=_string_list(evidence.get("objects"))[:20],
        contains_multiple_people=contains_multiple_people,
        sensitive_scene=sensitive_scene,
        should_store=bool(safety.get("should_store", False)),
        should_use_for_context=should_use,
        final_context=final_context,
    )


def camera_context_signal(event: dict[str, Any] | None) -> dict[str, Any]:
    if not event or event.get("source") != "camera" or event.get("event_type") != "activity_classification":
        return {}
    label = _allowed(str(event.get("primary_label") or "unknown"), ALLOWED_PRIMARY_LABELS)
    confidence = _clamp_float(event.get("confidence"), 0.0, 1.0)
    if label == "unknown" or confidence < 0.35 or not bool(event.get("should_use_for_context", True)):
        return {}
    return {
        "activity_type": label,
        "confidence": confidence,
        "summary": str(event.get("non_sensitive_summary") or event.get("rationale") or ""),
        "attention_state": _allowed(str(event.get("attention_state") or "unknown"), ALLOWED_ATTENTION_STATES),
        "posture": _allowed(str(event.get("posture") or "unknown"), ALLOWED_POSTURES),
        "visibility": _allowed(str(event.get("visibility") or "unknown"), ALLOWED_VISIBILITY),
        "objects": _string_list(event.get("objects"))[:20],
        "context_window_seconds": event.get("context_window_seconds"),
        "previous_result_count": event.get("previous_result_count"),
    }


def camera_final_context_signal(event: dict[str, Any] | None) -> dict[str, Any]:
    if not event or event.get("source") != "camera" or event.get("event_type") != "activity_classification":
        return {}
    final_context = event.get("final_context")
    if not isinstance(final_context, dict):
        return {}
    confidence = _clamp_float(final_context.get("confidence"), 0.0, 1.0)
    if confidence < 0.35:
        return {}
    return _final_context(final_context)


def _final_context(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    activity_type = _context_activity_label(value.get("activity_type"))
    confidence = _clamp_float(value.get("confidence"), 0.0, 1.0)
    active_project = _context_label(value.get("active_project"), default="unclassified")
    active_area = _context_label(value.get("active_area"), default="unclassified")
    active_task = _context_label(value.get("active_task"), default=activity_type or "unclassified", max_chars=160)
    evidence_sources = _string_list(value.get("evidence_sources"))[:8]
    if not evidence_sources:
        evidence_sources = ["fast_context_draft", "camera_image"]
    boundary = str(value.get("event_boundary_prediction") or "unknown").strip().lower()
    if boundary not in {"same_event", "boundary_likely", "unknown"}:
        boundary = "unknown"
    return {
        "activity_type": activity_type,
        "active_project": active_project,
        "active_area": active_area,
        "active_task": active_task,
        "confidence": confidence,
        "summary": str(value.get("summary") or "")[:500],
        "rationale": str(value.get("rationale") or "")[:500],
        "evidence_sources": evidence_sources,
        "event_boundary_prediction": boundary,
    }


def _load_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        text = match.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _context_activity_label(value: object) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return "unclassified"
    text = re.sub(r"[^a-z0-9_\-\s]+", "", text)
    text = re.sub(r"[\-\s]+", "_", text).strip("_")
    if not text or len(text) > 64:
        return "unclassified"
    return text


def _context_label(value: object, *, default: str, max_chars: int = 120) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    if not text:
        return default
    return text[:max_chars]


def _allowed(value: str, allowed: set[str]) -> str:
    normalized = value.strip().lower()
    return normalized if normalized in allowed else "unknown"


def _clamp_float(value: object, low: float, high: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = low
    return max(low, min(high, parsed))


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _previous_results_prompt(previous_results: list[dict[str, Any]]) -> str:
    if not previous_results:
        return "- none"
    lines: list[str] = []
    for item in previous_results[-3:]:
        label = str(item.get("primary_label") or item.get("activity_type") or "unknown")
        confidence = item.get("confidence", 0)
        summary = str(item.get("non_sensitive_summary") or item.get("summary") or item.get("rationale") or "")
        timestamp = str(item.get("timestamp") or item.get("classified_at") or "")
        lines.append(f"- {timestamp} label={label} confidence={confidence} summary={summary[:180]}")
    return "\n".join(lines)
