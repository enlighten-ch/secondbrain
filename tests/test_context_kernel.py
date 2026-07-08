from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from secondbrain_agent.context_kernel import (
    ActivityEvent,
    XInputWorkingMemory,
    build_llm_context_payload,
    collect_browser_page_source,
    compose_keyboard_sequence,
    compose_hangul_2beolsik,
    config_from_mapping,
    classify_context_with_kg,
    context_segment_signature,
    encode_current_context,
    enrich_input_activity_with_accessibility,
    extract_html_links,
    extract_html_visible_text,
    logging_allowed,
    persist_context_segment,
    prediction_error,
    read_current_context,
    read_events,
    sanitize_text,
    set_logging_enabled,
    should_close_segment,
    start_context_segment,
    summarize_typing_text,
    now_iso,
    _trim_activitywatch_data,
    _accessibility_text_score,
    _activity_from_camera_text,
    _activity_from_text,
    _clean_accessibility_text,
    _input_method_uses_composition,
    _parse_gdbus_int,
    _parse_gdbus_object_path,
    _parse_gdbus_string,
    _parse_xinput_stdout,
    _sample_xinput,
    HANGUL_MODE_TOGGLE,
    write_events,
)


def _cfg(tmp_path: Path) -> dict:
    return {
        "obsidian": {"vault_path": str(tmp_path / "vault")},
        "context_kernel": {
            "enabled": True,
            "collection_profile": "full_context",
            "storage_dir": "_Agent/Context",
            "retention_days": 90,
            "memory_policy": {
                "raw_event_buffer": {
                    "retention_minutes": 60,
                    "restricted_permissions": True,
                },
                "activity_event": {"retention_days": 7},
                "context_episode": {"retention_days": 3650, "min_importance": 0.35},
                "daily_synthesis": {"enabled": True, "retention_days": 3650},
                "permanent_memory": {
                    "candidate_enabled": True,
                    "min_confidence": 0.92,
                },
            },
            "collectors": {
                "activitywatch": {"enabled": False},
                "browser": {
                    "fetch_page_source": False,
                    "crawl_same_domain": False,
                    "fetch_max_chars": 4000,
                },
                "keyboard": {
                    "enabled": True,
                    "sample_seconds": 0,
                    "collect_typing_context": True,
                    "store_raw_typing": False,
                },
                "mouse": {"enabled": True},
                "camera": {"enabled": False},
                "screen_text": {
                    "enabled": True,
                    "ocr_enabled": False,
                    "max_excerpt_chars": 4000,
                    "store_screenshot": False,
                },
            },
            "privacy": {
                "mask_patterns": ["CUSTOM_SECRET=.*"],
            },
            "encoder": {
                "recent_window_minutes": 30,
                "llm_enabled": False,
            },
            "runtime": {
                "output_interval_seconds": 0.4,
                "output_mode": "multiline",
                "output_detail": "detailed",
                "output_sections": ["identity", "evidence", "reasoning"],
                "output_max_width": 180,
            },
            "profiles": {
                "full_context": {
                    "retention_days": 90,
                    "collect_full_url": True,
                    "collect_visible_text": True,
                    "collect_typing_context": True,
                    "llm_enabled": True,
                }
            },
        },
    }


def test_sanitize_text_masks_credentials() -> None:
    raw = "OPENAI_API_KEY=sk-test Authorization: Bearer abc123 --password=swordfish"

    clean = sanitize_text(raw)

    assert "sk-test" not in clean
    assert "abc123" not in clean
    assert "swordfish" not in clean
    assert "[MASKED]" in clean


def test_logging_can_be_disabled_with_state(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)

    set_logging_enabled(cfg, False)

    assert logging_allowed(cfg) is False
    state = json.loads(cfg.state_path.read_text(encoding="utf-8"))
    assert state["logging_enabled"] is False


def test_write_events_masks_payload_and_encode_current_context(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    event = ActivityEvent(
        now_iso(),
        "desktop",
        "active_window",
        {
            "app": "Code",
            "title": "secondbrain - OPENAI_API_KEY=sk-test",
            "pid": 123,
        },
    )

    write_events(cfg, [event])
    events = read_events(cfg)
    current = encode_current_context(cfg)

    assert "sk-test" not in cfg.events_path.read_text(encoding="utf-8")
    assert "sk-test" not in cfg.raw_buffer_path.read_text(encoding="utf-8")
    assert events[0]["source"] == "desktop"
    assert events[0]["memory_tier"] == "activity_event"
    assert current["activity_type"] == "coding"
    assert current["importance_score"] >= 0.35
    assert current["active_project"] == "unclassified"
    assert read_current_context(cfg)["encoder"] == "rule_based"
    assert cfg.raw_buffer_path.exists()
    assert cfg.context_episodes_path.exists()
    assert (cfg.daily_synthesis_dir / f"{current['timestamp'][:10]}.json").exists()


def test_current_context_uses_kg_for_project_area_task(tmp_path: Path) -> None:
    cfg_data = _cfg(tmp_path)
    cfg_data["secondbrain_browser"] = {"graph_path": "_Agent/Graph/knowledge_graph.json"}
    vault = tmp_path / "vault"
    graph_path = vault / "_Agent/Graph/knowledge_graph.json"
    graph_path.parent.mkdir(parents=True)
    graph_path.write_text(
        json.dumps(
            {
                "nodes": [
                    {
                        "id": "robotics-localization",
                        "path": "30_Resources/AI_Chat_Summaries/Robotics Localization System.md",
                        "title": "Robotics Localization System",
                        "type": "ai-chat-summary",
                        "project": "Mobinn Localization",
                        "area": "Robotics",
                        "tags": ["software", "development", "localization"],
                        "narrative_axis": ["robotics", "localization", "planning"],
                        "salience": "high",
                    }
                ],
                "edges": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cfg = config_from_mapping(cfg_data, base_dir=tmp_path)
    write_events(
        cfg,
        [
            ActivityEvent(
                now_iso(),
                "desktop",
                "active_window",
                {
                    "app": "Code",
                    "title": "Robotics localization planner implementation",
                    "pid": 123,
                },
            ),
            ActivityEvent(
                now_iso(),
                "screen_text",
                "visible_text",
                {
                    "visible_text_summary": "robotics localization planner implementation",
                    "visible_text_excerpt": "robotics localization planner implementation",
                },
            ),
        ],
    )
    current = encode_current_context(cfg)
    kg_match = classify_context_with_kg(
        cfg,
        {
            "title": "Robotics localization planner implementation",
            "app": "Code",
            "concepts": ["robotics", "localization", "planner"],
        },
    )

    assert kg_match is not None
    assert current["active_project"] == "Mobinn Localization"
    assert current["active_area"] == "Robotics"
    assert current["active_task"] == "Robotics Localization System"
    assert current["activity_type"] == "coding"
    assert current["kg_match"]["node_id"] == "robotics-localization"


def test_current_context_infers_general_activity_without_kg(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    write_events(
        cfg,
        [
            ActivityEvent(
                now_iso(),
                "desktop",
                "active_window",
                {
                    "app": "Calendar",
                    "title": "Weekly schedule planning",
                    "pid": 123,
                },
            ),
            ActivityEvent(
                now_iso(),
                "screen_text",
                "visible_text",
                {
                    "visible_text_summary": "plan schedule roadmap next week",
                    "visible_text_excerpt": "plan schedule roadmap next week",
                },
            ),
        ],
    )

    current = encode_current_context(cfg)

    assert current["activity_type"] == "planning"
    assert current["active_project"] == "unclassified"


def test_activity_keyword_matching_uses_english_word_boundaries() -> None:
    assert _activity_from_text("Person seated in a living room facing a screen") == "desktop"
    assert _activity_from_text("User is eating lunch") == "eating_or_drinking"


def test_camera_primary_label_wins_over_object_keywords() -> None:
    text = "entertainment Person seated near kitchen appliances and a screen"
    assert _activity_from_camera_text(text) == "entertainment"


def test_camera_everyday_activity_can_drive_context(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    write_events(
        cfg,
        [
            ActivityEvent(
                now_iso(),
                "desktop",
                "active_window",
                {
                    "app": "Code",
                    "title": "secondbrain",
                    "pid": 123,
                },
            ),
            ActivityEvent(
                now_iso(),
                "camera",
                "activity_classification",
                {
                    "primary_label": "sleeping",
                    "confidence": 0.82,
                    "should_use_for_context": True,
                    "non_sensitive_summary": "User appears to be lying down and asleep.",
                },
            ),
        ],
    )

    current = encode_current_context(cfg)

    assert current["activity_type"] == "sleeping"
    assert current["camera_activity"]["activity_type"] == "sleeping"


def test_recent_typing_updates_activity_before_stale_camera_context(tmp_path: Path) -> None:
    cfg_data = _cfg(tmp_path)
    cfg_data["context_kernel"]["collectors"]["keyboard"]["typing_activity_update_seconds"] = 30
    cfg = config_from_mapping(cfg_data, base_dir=tmp_path)
    write_events(
        cfg,
        [
            ActivityEvent(
                now_iso(),
                "desktop",
                "active_window",
                {
                    "app": "Code",
                    "title": "secondbrain",
                    "pid": 123,
                },
            ),
            ActivityEvent(
                now_iso(),
                "camera",
                "activity_classification",
                {
                    "primary_label": "break",
                    "confidence": 0.91,
                    "should_use_for_context": True,
                    "non_sensitive_summary": "Previous camera frame suggested a break.",
                },
            ),
            ActivityEvent(
                now_iso(),
                "input",
                "typing_block_context",
                {
                    "typing_summary": "planning next week schedule and roadmap",
                    "typing_excerpt": "planning next week schedule and roadmap",
                    "typing_context_collected": True,
                    "attention_active": True,
                    "last_input_age_seconds": 3,
                },
            ),
        ],
    )

    current = encode_current_context(cfg)

    assert current["activity_type"] == "planning"
    assert "typing_context" in current["evidence_sources"]


def test_old_typing_no_longer_overrides_current_window_activity(tmp_path: Path) -> None:
    cfg_data = _cfg(tmp_path)
    cfg_data["context_kernel"]["collectors"]["keyboard"]["typing_activity_update_seconds"] = 30
    cfg = config_from_mapping(cfg_data, base_dir=tmp_path)
    write_events(
        cfg,
        [
            ActivityEvent(
                now_iso(),
                "desktop",
                "active_window",
                {
                    "app": "Code",
                    "title": "secondbrain implementation",
                    "pid": 123,
                },
            ),
            ActivityEvent(
                now_iso(),
                "input",
                "typing_block_context",
                {
                    "typing_summary": "planning next week schedule",
                    "typing_excerpt": "planning next week schedule",
                    "typing_context_collected": True,
                    "attention_active": False,
                    "last_input_age_seconds": 45,
                },
            ),
        ],
    )

    current = encode_current_context(cfg)

    assert current["activity_type"] == "coding"


def test_title_only_does_not_create_kg_match_when_content_evidence_required(tmp_path: Path) -> None:
    cfg_data = _cfg(tmp_path)
    cfg_data["secondbrain_browser"] = {"graph_path": "_Agent/Graph/knowledge_graph.json"}
    vault = tmp_path / "vault"
    graph_path = vault / "_Agent/Graph/knowledge_graph.json"
    graph_path.parent.mkdir(parents=True)
    graph_path.write_text(
        json.dumps(
            {
                "nodes": [
                    {
                        "id": "config-summary",
                        "title": "Config handling in code - Summary",
                        "project": "Old Project",
                        "area": "Deep Learning & PyTorch",
                        "tags": ["config", "code"],
                    }
                ],
                "edges": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cfg = config_from_mapping(cfg_data, base_dir=tmp_path)
    write_events(
        cfg,
        [
            ActivityEvent(
                now_iso(),
                "desktop",
                "active_window",
                {"app": "Code", "title": "config.yaml - secondbrain - Visual Studio Code"},
            )
        ],
    )

    current = encode_current_context(cfg)

    assert current["kg_match"] is None
    assert current["active_project"] == "unclassified"


def test_screen_text_and_typing_context_feed_current_context(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    events = [
        ActivityEvent(
            now_iso(),
            "desktop",
            "active_window",
            {"app": "Code", "title": "Context Kernel visible text implementation"},
        ),
        ActivityEvent(
            now_iso(),
            "screen_text",
            "visible_text",
            {
                "app": "Code",
                "window_title": "desktop-activity-context-kernel-proposal.md",
                "visible_text_summary": "visible text collector and typing context design",
                "visible_text_excerpt": "화면 본문 이해와 typing context를 LLM evidence로 전달한다.",
                "collector": "test",
                "confidence": 0.9,
            },
        ),
        ActivityEvent(
            now_iso(),
            "input",
            "activity_sample",
            {
                "sample_seconds": 0,
                "key_events": 12,
                "typing_context_collected": True,
                "typing_excerpt": "화면 본문 이해가 핵심이며 typing stream도 context 판단에 사용",
                "typing_summary": "visible text와 typing stream을 context 판단에 추가하는 중",
                "char_count": 42,
                "masked_spans_count": 0,
            },
        ),
    ]

    write_events(cfg, events)
    current = encode_current_context(cfg)

    assert "screen_text" in current["evidence_sources"]
    assert "typing_context" in current["evidence_sources"]
    assert current["screen_text_summary"] == "visible text collector and typing context design"
    assert current["typing_summary"] == "visible text와 typing stream을 context 판단에 추가하는 중"
    assert "typing" in current["dominant_concepts"]
    assert current["confidence"] > 0.5


def test_camera_activity_event_feeds_current_context_without_raw_image(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    events = [
        ActivityEvent(
            now_iso(),
            "desktop",
            "active_window",
            {"app": "Zoom", "title": "Team Sync"},
        ),
        ActivityEvent(
            now_iso(),
            "camera",
            "activity_classification",
            {
                "request_id": "camera-1",
                "provider": "fake",
                "model": "fake-vision",
                "primary_label": "meeting",
                "secondary_labels": ["desk_work"],
                "confidence": 0.82,
                "attention_state": "focused",
                "visibility": "person_visible",
                "posture": "seated_at_desk",
                "non_sensitive_summary": "Person appears to be in a video meeting.",
                "objects": ["monitor", "desk"],
                "should_use_for_context": True,
                "image_sha256": "sha",
                "image_base64": "raw-image-should-not-persist",
                "raw_image_path": "/tmp/raw-frame.jpg",
            },
        ),
    ]

    write_events(cfg, events)
    current = encode_current_context(cfg)
    activity_record = json.loads(cfg.events_path.read_text(encoding="utf-8").splitlines()[-1])
    payload = build_llm_context_payload(current, read_events(cfg), cfg)

    assert current["activity_type"] == "meeting"
    assert "camera_activity" in current["evidence_sources"]
    assert current["camera_activity"]["activity_type"] == "meeting"
    assert current["camera"]["activity"]["summary"] == "Person appears to be in a video meeting."
    assert "raw-image-should-not-persist" not in cfg.events_path.read_text(encoding="utf-8")
    assert "image_base64" not in activity_record
    assert "raw_image_path" not in activity_record
    assert payload["camera_activity"]["activity_type"] == "meeting"


def test_vlm_final_context_overrides_fast_draft_and_visual_label(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    write_events(
        cfg,
        [
            ActivityEvent(
                now_iso(),
                "desktop",
                "active_window",
                {"app": "Code", "title": "secondbrain - Visual Studio Code"},
            ),
            ActivityEvent(
                now_iso(),
                "camera",
                "activity_classification",
                {
                    "request_id": "camera-2",
                    "primary_label": "entertainment",
                    "confidence": 0.78,
                    "non_sensitive_summary": "Person is seated near a screen.",
                    "should_use_for_context": True,
                    "final_context": {
                        "activity_type": "debugging",
                        "active_project": "secondbrain",
                        "active_area": "context-kernel",
                        "active_task": "fix VLM final context fusion",
                        "confidence": 0.92,
                        "summary": "User is debugging VLM final context fusion.",
                        "evidence_sources": ["fast_context_draft", "camera_image"],
                        "event_boundary_prediction": "same_event",
                    },
                },
            ),
        ],
    )

    current = encode_current_context(cfg)
    payload = build_llm_context_payload(current, read_events(cfg), cfg)

    assert current["activity_type"] == "debugging"
    assert current["active_project"] == "secondbrain"
    assert current["active_area"] == "context-kernel"
    assert current["active_task"] == "fix VLM final context fusion"
    assert current["camera_activity"]["activity_type"] == "entertainment"
    assert current["vlm_final_context"]["activity_type"] == "debugging"
    assert "vlm_final_context" in current["evidence_sources"]
    assert payload["vlm_final_context"]["activity_type"] == "debugging"


def test_korean_typing_summary_preserves_original_text() -> None:
    text = "화면 본문 이해가 핵심이며 typing stream도 context 판단에 사용"

    assert summarize_typing_text(text) == text


def test_compose_hangul_2beolsik_from_key_sequence() -> None:
    assert compose_hangul_2beolsik("gksrmf") == "한글"
    assert compose_hangul_2beolsik("dkssudgktpdy") == "안녕하세요"


def test_compose_keyboard_sequence_preserves_english_between_hangul_toggles() -> None:
    seq = f"gksrmf {HANGUL_MODE_TOGGLE}secondbrain{HANGUL_MODE_TOGGLE} dlqfur"

    assert compose_keyboard_sequence(seq, default_hangul=True) == "한글 secondbrain 입력"


def test_xinput_sampler_composes_hangul_when_ime_is_active(monkeypatch) -> None:
    class FakeProcess:
        def terminate(self) -> None:
            return None

        def communicate(self, timeout=None):
            lines = []
            for code in [1, 2, 3, 4, 5, 6]:
                lines.append("EVENT type 13 (RawKeyPress)")
                lines.append(f"    detail: {code}")
            return "\n".join(lines), ""

    monkeypatch.setattr("secondbrain_agent.context_kernel._current_input_method", lambda: "hangul")
    monkeypatch.setattr(
        "secondbrain_agent.context_kernel._x_keycode_map",
        lambda: {1: "g", 2: "k", 3: "s", 4: "r", 5: "m", 6: "f"},
    )
    monkeypatch.setattr("secondbrain_agent.context_kernel.subprocess.Popen", lambda *args, **kwargs: FakeProcess())

    result = _sample_xinput(0.01, collect_typing=True)

    assert result["typing_capture_method"] == "xinput_keycode_hangul_2beolsik"
    assert result["typing_excerpt"] == "한글"


def test_xinput_parser_tracks_shift_for_english_and_symbols() -> None:
    stdout = "\n".join(
        [
            "EVENT type 13 (RawKeyPress)",
            "    detail: 50",
            "EVENT type 13 (RawKeyPress)",
            "    detail: 38",
            "EVENT type 14 (RawKeyRelease)",
            "    detail: 50",
            "EVENT type 13 (RawKeyPress)",
            "    detail: 10",
        ]
    )
    keymap = {
        50: ("__shift_shift_l", "__shift_shift_l"),
        38: ("a", "A"),
        10: ("1", "!"),
    }

    counts, typed_chars = _parse_xinput_stdout(stdout, collect_typing=True, keymap=keymap)

    assert counts["key_events"] == 3
    assert "".join(typed_chars) == "A1"


def test_xinput_working_memory_returns_delta_snapshots(monkeypatch) -> None:
    cfg = SimpleNamespace(
        input_collect_typing_context=True,
        input_max_excerpt_chars=2000,
        input_store_raw_typing=False,
        input_attention_hold_seconds=8,
        mask_patterns=[],
    )
    monkeypatch.setattr("secondbrain_agent.context_kernel._x_keycode_map", lambda: {1: ("g", "G"), 2: ("k", "K")})
    monkeypatch.setattr("secondbrain_agent.context_kernel._current_input_method", lambda: "hangul")
    memory = XInputWorkingMemory(cfg)

    memory._handle_line("EVENT type 13 (RawKeyPress)")
    memory._handle_line("    detail: 1")
    memory._handle_line("EVENT type 13 (RawKeyPress)")
    memory._handle_line("    detail: 2")

    first = memory.snapshot()
    second = memory.snapshot()

    assert first["continuous_input_collector"] is True
    assert first["key_events"] == 2
    assert first["typing_key_sequence"] == "gk"
    assert first["typing_excerpt"] == "하"
    assert second["key_events"] == 0
    assert second["typing_key_sequence"] == ""


def test_accessibility_text_overrides_xinput_key_sequence(monkeypatch) -> None:
    cfg = SimpleNamespace(
        input_collect_typing_context=True,
        input_collect_accessibility_text=True,
    )
    monkeypatch.setattr(
        "secondbrain_agent.context_kernel.collect_accessibility_text_context",
        lambda config, active_window: {
            "typing_excerpt": "한글 secondbrain 입력",
            "typing_summary": "한글 secondbrain 입력",
            "typing_context_collected": True,
            "typing_capture_method": "atspi_focused_text",
            "typing_text_status": "text_collected",
        },
    )

    result = enrich_input_activity_with_accessibility(
        cfg,
        {
            "key_events": 10,
            "typing_key_sequence": "gksrmf secondbrain dlqfur",
            "typing_excerpt": "한글 ㄴㄷ채우규먀ㅜ 입력",
        },
    )

    assert result is not None
    assert result["typing_excerpt"] == "한글 secondbrain 입력"
    assert result["typing_capture_method"] == "atspi_focused_text_over_xinput"
    assert result["typing_key_sequence"] == ""
    assert result["xinput_typing_excerpt"] == "한글 ㄴㄷ채우규먀ㅜ 입력"


def test_korean_input_method_is_treated_as_composition() -> None:
    assert _input_method_uses_composition("hangul")
    assert _input_method_uses_composition("ko:hangul")
    assert not _input_method_uses_composition("xkb:us::eng")


def test_accessibility_text_helpers_parse_gdbus_output() -> None:
    assert _parse_gdbus_string("('한글 입력 결과',)") == "한글 입력 결과"
    assert _parse_gdbus_string("(<'.env - secondbrain'>,)") == ".env - secondbrain"
    assert _parse_gdbus_int("(<42>,)") == 42
    assert _parse_gdbus_object_path("((':1.22', objectpath '/org/a11y/atspi/accessible/2'),)") == (
        "/org/a11y/atspi/accessible/2"
    )
    assert _clean_accessibility_text("한글\ufffc 입력\n결과") == "한글 입력 결과"
    assert _accessibility_text_score("한글 입력 결과", "document text") > _accessibility_text_score("OK", "push button")


def test_html_source_extracts_visible_text_and_links() -> None:
    html = """
    <html><head><style>.x{}</style><script>secret()</script></head>
    <body><h1>Main Context</h1><p>Visible browser source text.</p>
    <a href="/next">Next</a><a href="mailto:test@example.com">mail</a></body></html>
    """

    assert extract_html_visible_text(html) == "Main Context Visible browser source text. Next mail"
    assert extract_html_links(html) == ["/next"]


def test_browser_page_source_uses_current_url_and_crawls_same_domain(tmp_path: Path, monkeypatch) -> None:
    cfg_data = _cfg(tmp_path)
    cfg_data["context_kernel"]["collectors"]["browser"] = {
        "fetch_page_source": True,
        "crawl_same_domain": True,
        "crawl_max_links": 1,
        "fetch_max_chars": 4000,
    }
    cfg = config_from_mapping(cfg_data, base_dir=tmp_path)

    def fake_fetch(config, url):
        if url.endswith("/main"):
            return "Main page about transformer attention.", ["/details", "https://other.example/x"]
        if url.endswith("/details"):
            return "Details page with context kernel browser crawling.", []
        return "", []

    monkeypatch.setattr("secondbrain_agent.context_kernel.fetch_browser_page_document", fake_fetch)

    event = collect_browser_page_source(
        cfg,
        [{"url": "https://example.com/main", "title": "Example", "app": "Firefox"}],
    )

    assert event is not None
    assert event["collector"] == "browser_page_source"
    assert event["crawled_links_count"] == 1
    assert "transformer attention" in event["visible_text_excerpt"]
    assert "browser crawling" in event["visible_text_excerpt"]


def test_page_source_fetch_keeps_url_even_when_full_url_logging_disabled(tmp_path: Path) -> None:
    cfg_data = _cfg(tmp_path)
    cfg_data["context_kernel"]["collectors"]["browser"] = {
        "collect_full_url": False,
        "fetch_page_source": True,
    }
    cfg = config_from_mapping(cfg_data, base_dir=tmp_path)

    clean = _trim_activitywatch_data(
        {"url": "https://example.com/path?q=1", "title": "Example"},
        cfg,
    )

    assert clean["url"] == "https://example.com/path?q=1"


def test_typing_excerpt_is_raw_buffer_only_by_default(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    event = ActivityEvent(
        now_iso(),
        "input",
        "activity_sample",
        {
            "typing_excerpt": "ANTHROPIC_API_KEY=secret-key visible context typing",
            "typing_key_sequence": "dkssudgktpdy",
            "typing_summary": "visible context typing",
            "key_events": 10,
        },
    )

    write_events(cfg, [event])

    raw_buffer = cfg.raw_buffer_path.read_text(encoding="utf-8")
    activity_events = cfg.events_path.read_text(encoding="utf-8")
    activity_record = json.loads(activity_events.splitlines()[0])
    assert "secret-key" not in raw_buffer
    assert "ANTHROPIC_API_KEY" not in activity_events
    assert "typing_excerpt" not in activity_record
    assert "typing_key_sequence" not in activity_record
    assert activity_record["typing_excerpt_stored"] is False
    assert "typing_summary" in activity_events


def test_llm_context_payload_uses_masked_evidence_bundle(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    events = [
        {
            "timestamp": now_iso(),
            "source": "desktop",
            "event_type": "active_window",
            "app": "Code",
            "title": "Context Kernel",
        },
        {
            "timestamp": now_iso(),
            "source": "screen_text",
            "event_type": "visible_text",
            "visible_text_summary": "screen text context",
            "visible_text_excerpt": "OPENAI_API_KEY=sk-secret 화면 본문",
        },
        {
            "timestamp": now_iso(),
            "source": "input",
            "event_type": "activity_sample",
            "typing_summary": "typing context",
            "typing_excerpt": "--password swordfish typing content",
            "masked_spans_count": 1,
        },
    ]
    context = {
        "app": "Code",
        "window_title": "Context Kernel",
        "evidence_sources": ["active_window", "screen_text", "typing_context"],
        "kg_match": {"title": "Desktop Activity Context Kernel Proposal"},
    }

    payload = build_llm_context_payload(context, events, cfg)
    encoded = json.dumps(payload, ensure_ascii=False)

    assert "sk-secret" not in encoded
    assert "swordfish" not in encoded
    assert payload["visible_text"]["summary"] == "screen text context"
    assert payload["typing_context"]["summary"] == "typing context"
    assert "events" not in payload
    assert payload["knowledge_graph_candidate"]["title"] == "Desktop Activity Context Kernel Proposal"


def test_encoder_llm_requires_global_encoder_enabled(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)

    assert cfg.collection_profile == "full_context"
    assert cfg.llm_enabled is False
    assert cfg.run_output_interval_seconds == 0.4
    assert cfg.run_output_mode == "multiline"
    assert cfg.run_output_detail == "detailed"
    assert cfg.run_output_sections == ["identity", "evidence", "reasoning"]
    assert cfg.run_output_max_width == 180


def test_prediction_error_closes_context_segment(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    previous = {
        "timestamp": "2026-07-04T12:00:00+09:00",
        "activity_type": "coding",
        "active_project": "secondbrain",
        "app": "Code",
        "window_title": "context kernel",
        "dominant_concepts": ["context", "kernel"],
        "confidence": 0.8,
        "importance_score": 0.6,
    }
    current = {
        "timestamp": "2026-07-04T12:02:00+09:00",
        "activity_type": "research",
        "active_project": "secondbrain",
        "app": "Chrome",
        "window_title": "event segmentation theory",
        "dominant_concepts": ["event", "segmentation"],
        "confidence": 0.8,
        "importance_score": 0.7,
    }
    segment = start_context_segment(previous)
    segment["started_at"] = (datetime.now(timezone.utc).astimezone() - timedelta(seconds=90)).isoformat(
        timespec="seconds"
    )

    error = prediction_error(previous, current)
    should_close, reason, returned_error = should_close_segment(cfg, segment, current)

    assert context_segment_signature(previous) != context_segment_signature(current)
    assert error >= 0.45
    assert should_close is True
    assert reason == "prediction_error"
    assert returned_error == error


def test_persist_context_segment_writes_activity_and_episode(tmp_path: Path) -> None:
    cfg = config_from_mapping(_cfg(tmp_path), base_dir=tmp_path)
    context = {
        "timestamp": "2026-07-04T12:00:00+09:00",
        "collection_profile": "full_context",
        "active_project": "secondbrain",
        "active_area": "Knowledge Management",
        "active_task": "implement real-time context segmentation",
        "activity_type": "coding",
        "app": "Code",
        "window_title": "context kernel",
        "dominant_concepts": ["event-segmentation", "prediction-error"],
        "confidence": 0.93,
        "importance_score": 0.8,
        "encoder": "rule_based",
        "event_count": 4,
    }
    segment = start_context_segment(context)

    persist_context_segment(
        cfg,
        segment,
        boundary_reason="prediction_error",
        prediction_error_score=0.7,
    )

    assert cfg.events_path.exists()
    assert cfg.context_episodes_path.exists()
    assert cfg.permanent_candidates_path.exists()
    assert "context_segment" in cfg.events_path.read_text(encoding="utf-8")
    assert "context_episode" in cfg.context_episodes_path.read_text(encoding="utf-8")
    assert "permanent_memory_candidate" in cfg.permanent_candidates_path.read_text(encoding="utf-8")
