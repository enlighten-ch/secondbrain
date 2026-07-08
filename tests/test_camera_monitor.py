from __future__ import annotations

import json
from pathlib import Path

from secondbrain_agent.camera_monitor import (
    CameraMonitorState,
    monitor_state_json,
    render_camera_monitor_html,
)


def test_camera_monitor_html_contains_frame_and_state_refresh() -> None:
    html = render_camera_monitor_html()

    assert 'id="frame"' in html
    assert "/frame.jpg" in html
    assert "/state.json" in html
    assert "camera_activity" not in html
    assert "confidence" in html
    assert "Context Fusion" in html
    assert "VLM Final Context" in html
    assert "Live Signals" in html
    assert "Fast Draft" in html
    assert "VLM Input Draft" in html
    assert "VLM Response" in html
    assert "ageLabel" in html
    for field_id in (
        "activeWindow",
        "typing",
        "screenText",
        "draftActivity",
        "draftProject",
        "draftArea",
        "draftTask",
        "draftConfidence",
        "draftEncoder",
        "fastDraftRaw",
        "finalActivity",
        "finalProject",
        "finalArea",
        "finalTask",
        "finalConfidence",
        "finalTime",
        "vlmInputRaw",
        "vlmResponseRaw",
    ):
        assert f'id="{field_id}"' in html
    assert "context_judgement" in html
    assert "last_context_hint" in html
    assert "last_vlm_input_context" in html
    assert "current_activity_type" in html
    assert "active_project" in html
    assert "active_area" in html
    assert "active_task" in html


def test_camera_monitor_state_json_reports_latest_result(tmp_path: Path) -> None:
    state = CameraMonitorState(frame_path=tmp_path / "frame.jpg")
    state.update_frame(tmp_path / "frame.jpg")
    state.start_vlm({"context_judgement": {"activity_type": "coding"}})
    state.update_result(
        {
            "primary_label": "coding",
            "confidence": 0.8,
            "non_sensitive_summary": "User appears to be coding.",
            "final_context": {
                "activity_type": "coding",
                "active_project": "secondbrain",
                "active_area": "context-kernel",
                "active_task": "camera hint UI",
                "confidence": 0.9,
                "summary": "User is implementing the camera hint UI.",
                "evidence_sources": ["fast_context_draft", "camera_image"],
            },
            "classified_at": "2026-07-04T12:00:00+09:00",
        }
    )
    state.update_context_hint(
        {
            "active_app": "Code",
            "window_title": "camera_monitor.py",
            "active_project": "secondbrain",
            "active_area": "context-kernel",
            "active_task": "camera hint UI",
            "current_activity_type": "coding",
            "current_context_confidence": 0.88,
            "current_context_importance": 0.73,
            "current_context_encoder": "rule_based",
            "current_evidence_sources": ["active_window", "typing_context"],
            "context_judgement": {
                "activity_type": "coding",
                "active_project": "secondbrain",
                "active_area": "context-kernel",
                "active_task": "camera hint UI",
                "confidence": 0.88,
                "importance_score": 0.73,
                "encoder": "rule_based",
                "evidence_sources": ["active_window", "typing_context"],
                "summary": "Context Kernel says the user is coding.",
            },
            "typing_summary": "사용자가 힌트 UI를 구현 중",
        }
    )

    data = json.loads(monitor_state_json(state).decode("utf-8"))

    assert data["frame_count"] == 1
    assert data["classify_count"] == 1
    assert data["last_result"]["primary_label"] == "coding"
    assert data["last_result"]["final_context"]["activity_type"] == "coding"
    assert data["last_result"]["final_context"]["confidence"] == 0.9
    assert data["last_result"]["classified_at"] == "2026-07-04T12:00:00+09:00"
    assert data["last_result_updated_at"] == "2026-07-04T12:00:00+09:00"
    assert data["last_vlm_input_context"]["context_judgement"]["activity_type"] == "coding"
    assert data["last_vlm_started_at"]
    assert data["last_vlm_completed_at"] == "2026-07-04T12:00:00+09:00"
    assert data["phase"] == "completed"
    assert data["last_context_hint_updated_at"]
    assert data["last_context_hint"]["active_app"] == "Code"
    assert data["last_context_hint"]["active_project"] == "secondbrain"
    assert data["last_context_hint"]["active_area"] == "context-kernel"
    assert data["last_context_hint"]["active_task"] == "camera hint UI"
    assert data["last_context_hint"]["current_activity_type"] == "coding"
    assert data["last_context_hint"]["current_context_confidence"] == 0.88
    assert data["last_context_hint"]["current_context_importance"] == 0.73
    assert data["last_context_hint"]["current_context_encoder"] == "rule_based"
    assert data["last_context_hint"]["current_evidence_sources"] == ["active_window", "typing_context"]
    assert data["last_context_hint"]["context_judgement"]["activity_type"] == "coding"
    assert data["last_context_hint"]["context_judgement"]["confidence"] == 0.88
    assert data["last_context_hint"]["typing_summary"] == "사용자가 힌트 UI를 구현 중"
