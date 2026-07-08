from __future__ import annotations

import json

from secondbrain_agent.camera_activity import (
    CameraActivityClassifier,
    CameraActivityContext,
    ImageInput,
    OpenAICompatibleVisionProvider,
    camera_context_signal,
    camera_final_context_signal,
    parse_camera_activity_response,
)


class FakeVLMProvider:
    provider_name = "fake"
    model = "fake-vision"

    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def classify_activity(self, image: ImageInput, prompt: str) -> str:
        self.prompts.append(prompt)
        assert image.data_base64 == "abc"
        return self.response


def test_parse_camera_activity_response_validates_schema() -> None:
    raw = json.dumps(
        {
            "activity": {
                "primary_label": "phone_use",
                "secondary_labels": ["desk_work"],
                "confidence": 1.5,
                "visibility": "person_visible",
                "attention_state": "focused",
                "posture": "seated_at_desk",
                "environment": "desk",
                "rationale": "Phone visible near the user's hands.",
            },
            "evidence": {
                "non_sensitive_summary": "Phone use at desk.",
                "objects": ["phone", "desk"],
            },
            "safety": {
                "contains_multiple_people": False,
                "sensitive_scene": False,
                "should_store": False,
                "should_use_for_context": True,
            },
            "final_context": {
                "activity_type": "communication",
                "active_project": "Secondbrain",
                "active_area": "Context Kernel",
                "active_task": "checking phone while working",
                "confidence": 0.77,
                "summary": "User appears to be handling communication while at the desk.",
                "rationale": "Typing/window context and phone visibility both support communication.",
                "evidence_sources": ["fast_context_draft", "camera_image"],
                "event_boundary_prediction": "same_event",
            },
        }
    )

    result = parse_camera_activity_response(raw, request_id="req-1", provider="fake", model="m")

    assert result.primary_label == "phone_use"
    assert result.confidence == 1.0
    assert result.should_use_for_context is True
    assert result.final_context["activity_type"] == "communication"
    assert result.final_context["active_project"] == "Secondbrain"
    assert result.to_event_payload(image_sha256="sha")["image_sha256"] == "sha"
    assert result.to_event_payload(image_sha256="sha")["final_context"]["confidence"] == 0.77


def test_parse_camera_activity_response_falls_back_for_invalid_label() -> None:
    result = parse_camera_activity_response(
        '{"activity": {"primary_label": "debugging", "confidence": 0.9}}'
    )

    assert result.primary_label == "unknown"
    assert result.should_use_for_context is False


def test_parse_camera_activity_response_accepts_everyday_life_labels() -> None:
    result = parse_camera_activity_response(
        json.dumps(
            {
                "activity": {
                    "primary_label": "sleeping",
                    "confidence": 0.86,
                    "posture": "lying_down",
                    "environment": "bedroom",
                },
                "safety": {"should_use_for_context": True},
            }
        )
    )

    assert result.primary_label == "sleeping"
    assert result.posture == "lying_down"
    assert result.environment == "bedroom"
    assert result.should_use_for_context is True


def test_sensitive_scene_is_not_used_for_context() -> None:
    result = parse_camera_activity_response(
        json.dumps(
            {
                "activity": {"primary_label": "reading", "confidence": 0.9},
                "safety": {"sensitive_scene": True, "should_use_for_context": True},
            }
        )
    )

    assert result.sensitive_scene is True
    assert result.should_use_for_context is False


def test_classifier_builds_prompt_and_uses_provider() -> None:
    provider = FakeVLMProvider(
        json.dumps(
            {
                "final_context": {
                    "activity_type": "writing",
                    "active_project": "secondbrain",
                    "active_area": "context-kernel",
                    "active_task": "camera monitor context fusion",
                    "confidence": 0.83,
                    "summary": "User is implementing camera/context fusion.",
                    "evidence_sources": ["fast_context_draft", "camera_image"],
                },
                "activity": {"primary_label": "writing", "confidence": 0.7},
                "safety": {"should_use_for_context": True},
            }
        )
    )
    classifier = CameraActivityClassifier(provider)

    result = classifier.classify(
        ImageInput(media_type="image/jpeg", data_base64="abc"),
        CameraActivityContext(
            active_app="Obsidian",
            window_title="Daily.md",
            active_project="secondbrain",
            active_area="context-kernel",
            active_task="camera monitor context fusion",
            current_activity_type="coding",
            current_context_confidence=0.91,
            current_context_importance=0.84,
            current_context_encoder="rule_based",
            current_evidence_sources=["active_window", "typing_context"],
            typing_summary="사용자가 카메라 기반 행동 인식 통합을 구현 중",
            screen_text_summary="camera monitor integration plan",
            current_context_summary="Secondbrain camera activity fusion",
            previous_results=[
                {
                    "timestamp": "2026-07-04T12:00:00+09:00",
                    "primary_label": "reading",
                    "confidence": 0.42,
                    "non_sensitive_summary": "Previous low-confidence reading.",
                }
            ],
            context_window_seconds=15,
        ),
        request_id="req-2",
    )

    assert result.primary_label == "writing"
    assert result.provider == "fake"
    assert "Do not identify the person" in provider.prompts[0]
    assert "final_context" in provider.prompts[0]
    assert "active_app: Obsidian" in provider.prompts[0]
    assert "active_project: secondbrain" in provider.prompts[0]
    assert "active_area: context-kernel" in provider.prompts[0]
    assert "active_task: camera monitor context fusion" in provider.prompts[0]
    assert "current_activity_type: coding" in provider.prompts[0]
    assert "current_context_confidence: 0.91" in provider.prompts[0]
    assert "current_context_importance: 0.84" in provider.prompts[0]
    assert "current_context_encoder: rule_based" in provider.prompts[0]
    assert "current_evidence_sources: active_window, typing_context" in provider.prompts[0]
    assert "typing_summary: 사용자가 카메라 기반 행동 인식 통합을 구현 중" in provider.prompts[0]
    assert "screen_text_summary: camera monitor integration plan" in provider.prompts[0]
    assert "current_context_summary: Secondbrain camera activity fusion" in provider.prompts[0]
    assert "previous_vlm_context_window_seconds: 15" in provider.prompts[0]
    assert "Previous low-confidence reading" in provider.prompts[0]
    assert result.final_context["activity_type"] == "writing"


def test_camera_context_signal_returns_compact_signal_only_when_usable() -> None:
    event = {
        "source": "camera",
        "event_type": "activity_classification",
        "primary_label": "meeting",
        "confidence": 0.8,
        "should_use_for_context": True,
        "non_sensitive_summary": "Person appears to be in a meeting.",
        "objects": ["monitor"],
    }

    signal = camera_context_signal(event)

    assert signal["activity_type"] == "meeting"
    assert signal["confidence"] == 0.8
    assert signal["context_window_seconds"] is None
    assert camera_context_signal({**event, "should_use_for_context": False}) == {}


def test_camera_final_context_signal_returns_vlm_final_judgement() -> None:
    event = {
        "source": "camera",
        "event_type": "activity_classification",
        "final_context": {
            "activity_type": "debugging",
            "active_project": "secondbrain",
            "active_area": "context-kernel",
            "active_task": "fix VLM context fusion",
            "confidence": 0.91,
            "summary": "User is debugging VLM context fusion.",
            "evidence_sources": ["fast_context_draft", "camera_image"],
        },
    }

    signal = camera_final_context_signal(event)

    assert signal["activity_type"] == "debugging"
    assert signal["active_project"] == "secondbrain"
    assert signal["confidence"] == 0.91
    assert camera_final_context_signal({**event, "final_context": {"confidence": 0.1}}) == {}


def test_openai_compatible_vision_provider_sends_image_url_data_uri(monkeypatch) -> None:
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"activity": {"primary_label": "reading"}}'}}]}).encode()

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["auth"] = req.headers.get("Authorization")
        return FakeResponse()

    monkeypatch.setattr("secondbrain_agent.camera_activity.request.urlopen", fake_urlopen)
    provider = OpenAICompatibleVisionProvider(
        model="mistral-small3.2:24b",
        base_url="http://127.0.0.1:11435/v1",
        api_key="test-key",
        temperature=0.1,
        timeout_seconds=33,
        max_output_tokens=99,
    )

    raw = provider.classify_activity(ImageInput("image/jpeg", "abc"), "classify")

    assert "reading" in raw
    assert captured["url"] == "http://127.0.0.1:11435/v1/chat/completions"
    assert captured["timeout"] == 33
    assert captured["auth"] == "Bearer test-key"
    assert captured["body"]["model"] == "mistral-small3.2:24b"
    content = captured["body"]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "classify"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == "data:image/jpeg;base64,abc"
