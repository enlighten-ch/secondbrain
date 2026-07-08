"""Desktop activity context kernel.

The kernel stores local, inspectable desktop activity events and compresses them
into a current working context. It deliberately records input activity as
counts/metadata by default, not raw keystrokes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib import error, parse, request

import yaml

from secondbrain_agent.camera_activity import camera_context_signal, camera_final_context_signal
from secondbrain_agent.llm import LLMProvider


DEFAULT_MASK_PATTERNS = [
    r"(?i)(OPENAI_API_KEY|ANTHROPIC_API_KEY|REMOTE_LLM_API_KEY|API_KEY)\s*=\s*[^\s]+",
    r"(?i)(Authorization:\s*Bearer\s+)[A-Za-z0-9._~+/=-]+",
    r"(?i)(--password|--token|--api-key|--secret)(=|\s+)[^\s]+",
    r"(?i)(password|token|secret|api_key)\s*[:=]\s*[^\s]+",
]

TOKEN_REPLACEMENT = "[MASKED]"
HANGUL_MODE_TOGGLE = "<|hangul_toggle|>"


@dataclass(frozen=True)
class ActivityEvent:
    timestamp: str
    source: str
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "source": self.source,
            "event_type": self.event_type,
            **self.payload,
        }


@dataclass(frozen=True)
class ContextKernelConfig:
    enabled: bool
    collection_profile: str
    vault_path: Path
    storage_dir: Path
    knowledge_graph_path: Path
    raw_buffer_path: Path
    events_path: Path
    context_episodes_path: Path
    daily_synthesis_dir: Path
    permanent_candidates_path: Path
    current_context_path: Path
    summary_path: Path
    state_path: Path
    retention_days: int
    raw_buffer_retention_minutes: int
    raw_buffer_debug_retention_minutes: int
    raw_buffer_debug_mode: bool
    raw_buffer_restricted_permissions: bool
    activity_event_retention_days: int
    context_episode_retention_days: int
    daily_synthesis_retention_days: int
    permanent_min_confidence: float
    episode_min_importance: float
    daily_synthesis_enabled: bool
    permanent_candidates_enabled: bool
    run_interval_seconds: float
    run_print_interval_seconds: float
    run_output_interval_seconds: float
    run_signal_sample_seconds: float
    run_output_mode: str
    run_output_detail: str
    run_output_sections: list[str]
    run_output_max_width: int
    segment_max_minutes: int
    segment_min_seconds: int
    kg_context_enabled: bool
    kg_context_min_score: float
    kg_context_require_content_evidence: bool
    activitywatch_enabled: bool
    activitywatch_base_url: str
    browser_collect_full_url: bool
    browser_collect_page_content: bool
    browser_collect_visible_text: bool
    browser_fetch_page_source_enabled: bool
    browser_fetch_timeout_seconds: float
    browser_fetch_max_chars: int
    browser_crawl_same_domain_enabled: bool
    browser_crawl_max_links: int
    screen_text_enabled: bool
    screen_text_ocr_enabled: bool
    screen_text_collect_active_document: bool
    screen_text_max_excerpt_chars: int
    screen_text_store_screenshot: bool
    terminal_collect_command: bool
    terminal_collect_stderr_snippet: bool
    input_enabled: bool
    input_sample_seconds: float
    input_collect_raw_keys: bool
    input_collect_typing_context: bool
    input_typing_buffer_seconds: int
    input_typing_burst_quiet_seconds: float
    input_typing_block_quiet_seconds: float
    input_typing_block_max_seconds: float
    input_typing_block_max_chars: int
    input_typing_tail_chars: int
    input_typing_episode_summary_enabled: bool
    input_typing_episode_summary_interval_seconds: float
    input_typing_activity_update_seconds: float
    input_close_block_on_window_change: bool
    input_close_block_on_submit_like_action: bool
    input_attention_hold_seconds: int
    input_continuous_collector: bool
    input_attention_sampling_enabled: bool
    input_attention_quiet_seconds: float
    input_attention_max_seconds: float
    input_prioritize_typing: bool
    input_skip_context_collectors_when_typing: bool
    input_collect_accessibility_text: bool
    input_accessibility_max_nodes: int
    input_store_raw_typing: bool
    input_max_excerpt_chars: int
    mouse_enabled: bool
    camera_enabled: bool
    camera_store_image: bool
    camera_store_ocr_summary: bool
    llm_enabled: bool
    llm_provider: str
    recent_window_minutes: int
    excluded_apps: list[str]
    excluded_domains: list[str]
    excluded_paths: list[str]
    mask_patterns: list[str]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def config_from_mapping(cfg: dict[str, Any], *, base_dir: Path) -> ContextKernelConfig:
    raw = cfg.get("context_kernel", {}) or {}
    obsidian_cfg = cfg.get("obsidian", {}) or {}
    vault_path = Path(obsidian_cfg.get("vault_path") or base_dir).expanduser()
    storage_dir = _resolve_path(raw.get("storage_dir", "_Agent/Context"), vault_path)
    browser_cfg = cfg.get("secondbrain_browser", {}) or {}
    graph_value = str(browser_cfg.get("graph_path") or "_Agent/Graph/knowledge_graph.json")
    knowledge_graph_path = _resolve_path(graph_value, vault_path)
    profile_name = str(raw.get("collection_profile", "balanced"))
    profile = _resolve_profile(raw, profile_name)
    collectors = raw.get("collectors", {}) or {}
    privacy = raw.get("privacy", {}) or {}
    encoder = raw.get("encoder", {}) or {}
    memory_policy = raw.get("memory_policy", {}) or {}

    activitywatch = collectors.get("activitywatch", {}) or {}
    browser = collectors.get("browser", {}) or {}
    terminal = collectors.get("terminal", {}) or {}
    screen_text = collectors.get("screen_text", {}) or {}
    keyboard = collectors.get("keyboard", collectors.get("input", {}) or {}) or {}
    mouse = collectors.get("mouse", {}) or {}
    camera = collectors.get("camera", {}) or {}

    retention_days = int(profile.get("retention_days", raw.get("retention_days", 14)))
    raw_buffer_cfg = memory_policy.get("raw_event_buffer", {}) or {}
    activity_cfg = memory_policy.get("activity_event", {}) or {}
    episode_cfg = memory_policy.get("context_episode", {}) or {}
    daily_cfg = memory_policy.get("daily_synthesis", {}) or {}
    permanent_cfg = memory_policy.get("permanent_memory", {}) or {}
    runtime_cfg = raw.get("runtime", {}) or {}
    kg_context_cfg = raw.get("kg_context", {}) or {}
    mask_patterns = list(DEFAULT_MASK_PATTERNS)
    mask_patterns.extend(str(p) for p in privacy.get("mask_patterns", []) or [])

    return ContextKernelConfig(
        enabled=_as_bool(raw.get("enabled", True)),
        collection_profile=profile_name,
        vault_path=vault_path,
        storage_dir=storage_dir,
        knowledge_graph_path=knowledge_graph_path,
        raw_buffer_path=storage_dir / str(raw_buffer_cfg.get("path", "raw_event_buffer.jsonl")),
        events_path=storage_dir / str(activity_cfg.get("path", "activity_events.jsonl")),
        context_episodes_path=storage_dir / str(episode_cfg.get("path", "context_episodes.jsonl")),
        daily_synthesis_dir=storage_dir / str(daily_cfg.get("dir", "daily_synthesis")),
        permanent_candidates_path=storage_dir / str(permanent_cfg.get("candidate_path", "permanent_memory_candidates.jsonl")),
        current_context_path=storage_dir / "current_context.json",
        summary_path=storage_dir / "context_summary.json",
        state_path=storage_dir / "state.json",
        retention_days=retention_days,
        raw_buffer_retention_minutes=int(raw_buffer_cfg.get("retention_minutes", 60)),
        raw_buffer_debug_retention_minutes=int(raw_buffer_cfg.get("debug_retention_minutes", 1440)),
        raw_buffer_debug_mode=_as_bool(raw_buffer_cfg.get("debug_mode", False)),
        raw_buffer_restricted_permissions=_as_bool(raw_buffer_cfg.get("restricted_permissions", True)),
        activity_event_retention_days=int(activity_cfg.get("retention_days", min(retention_days, 7))),
        context_episode_retention_days=int(episode_cfg.get("retention_days", 3650)),
        daily_synthesis_retention_days=int(daily_cfg.get("retention_days", 3650)),
        permanent_min_confidence=float(permanent_cfg.get("min_confidence", 0.92)),
        episode_min_importance=float(episode_cfg.get("min_importance", 0.35)),
        daily_synthesis_enabled=_as_bool(daily_cfg.get("enabled", True)),
        permanent_candidates_enabled=_as_bool(permanent_cfg.get("candidate_enabled", True)),
        run_interval_seconds=float(runtime_cfg.get("interval_seconds", 10)),
        run_print_interval_seconds=float(runtime_cfg.get("print_interval_seconds", 30)),
        run_output_interval_seconds=float(runtime_cfg.get("output_interval_seconds", 0.5)),
        run_signal_sample_seconds=float(runtime_cfg.get("signal_sample_seconds", 0.2)),
        run_output_mode=str(runtime_cfg.get("output_mode", "single_line")),
        run_output_detail=str(runtime_cfg.get("output_detail", "standard")),
        run_output_sections=[str(x) for x in runtime_cfg.get("output_sections", []) or []],
        run_output_max_width=int(runtime_cfg.get("output_max_width", 220)),
        segment_max_minutes=int(runtime_cfg.get("segment_max_minutes", 30)),
        segment_min_seconds=int(runtime_cfg.get("segment_min_seconds", 60)),
        kg_context_enabled=_as_bool(kg_context_cfg.get("enabled", True)),
        kg_context_min_score=float(kg_context_cfg.get("min_score", 0.18)),
        kg_context_require_content_evidence=_as_bool(kg_context_cfg.get("require_content_evidence", True)),
        activitywatch_enabled=_as_bool(activitywatch.get("enabled", True)),
        activitywatch_base_url=str(activitywatch.get("base_url", "http://127.0.0.1:5600")).rstrip("/"),
        browser_collect_full_url=_as_bool(profile.get("collect_full_url", browser.get("collect_full_url", False))),
        browser_collect_page_content=_as_bool(
            _boolish_summary_only(profile.get("collect_page_content", browser.get("collect_page_content", False)))
        ),
        browser_collect_visible_text=_as_bool(
            profile.get("collect_visible_text", browser.get("collect_visible_text", False))
        ),
        browser_fetch_page_source_enabled=_as_bool(
            browser.get("fetch_page_source", profile.get("fetch_page_source", False))
        ),
        browser_fetch_timeout_seconds=float(browser.get("fetch_timeout_seconds", 3.0)),
        browser_fetch_max_chars=int(browser.get("fetch_max_chars", 4000)),
        browser_crawl_same_domain_enabled=_as_bool(browser.get("crawl_same_domain", False)),
        browser_crawl_max_links=int(browser.get("crawl_max_links", 2)),
        screen_text_enabled=_as_bool(profile.get("collect_visible_text", screen_text.get("enabled", False))),
        screen_text_ocr_enabled=_as_bool(screen_text.get("ocr_enabled", False)),
        screen_text_collect_active_document=_as_bool(screen_text.get("collect_active_document", True)),
        screen_text_max_excerpt_chars=int(screen_text.get("max_excerpt_chars", 4000)),
        screen_text_store_screenshot=_as_bool(screen_text.get("store_screenshot", False)),
        terminal_collect_command=_as_bool(terminal.get("collect_command", True)),
        terminal_collect_stderr_snippet=_as_bool(
            profile.get("collect_terminal_stderr", terminal.get("collect_stderr_snippet", True))
        ),
        input_enabled=_as_bool(keyboard.get("enabled", True)),
        input_sample_seconds=float(keyboard.get("sample_seconds", 2.0)),
        input_collect_raw_keys=_as_bool(keyboard.get("collect_raw_keys", False)),
        input_collect_typing_context=_as_bool(
            profile.get("collect_typing_context", keyboard.get("collect_typing_context", False))
        ),
        input_typing_buffer_seconds=int(keyboard.get("typing_buffer_seconds", 60)),
        input_typing_burst_quiet_seconds=float(keyboard.get("typing_burst_quiet_seconds", 2.0)),
        input_typing_block_quiet_seconds=float(keyboard.get("typing_block_quiet_seconds", 25.0)),
        input_typing_block_max_seconds=float(keyboard.get("typing_block_max_seconds", 300.0)),
        input_typing_block_max_chars=int(keyboard.get("typing_block_max_chars", 4000)),
        input_typing_tail_chars=int(keyboard.get("typing_tail_chars", 1500)),
        input_typing_episode_summary_enabled=_as_bool(keyboard.get("typing_episode_summary_enabled", True)),
        input_typing_episode_summary_interval_seconds=float(
            keyboard.get("typing_episode_summary_interval_seconds", 60.0)
        ),
        input_typing_activity_update_seconds=float(keyboard.get("typing_activity_update_seconds", 30.0)),
        input_close_block_on_window_change=_as_bool(keyboard.get("close_block_on_window_change", True)),
        input_close_block_on_submit_like_action=_as_bool(
            keyboard.get("close_block_on_submit_like_action", True)
        ),
        input_attention_hold_seconds=int(keyboard.get("attention_hold_seconds", 8)),
        input_continuous_collector=_as_bool(keyboard.get("continuous_collector", True)),
        input_attention_sampling_enabled=_as_bool(keyboard.get("attention_sampling", True)),
        input_attention_quiet_seconds=float(keyboard.get("attention_quiet_seconds", 0.7)),
        input_attention_max_seconds=float(keyboard.get("attention_max_seconds", 3.0)),
        input_prioritize_typing=_as_bool(keyboard.get("prioritize_typing", True)),
        input_skip_context_collectors_when_typing=_as_bool(
            keyboard.get("skip_context_collectors_when_typing", True)
        ),
        input_collect_accessibility_text=_as_bool(keyboard.get("collect_accessibility_text", True)),
        input_accessibility_max_nodes=int(keyboard.get("accessibility_max_nodes", 400)),
        input_store_raw_typing=_as_bool(keyboard.get("store_raw_typing", False)),
        input_max_excerpt_chars=int(keyboard.get("max_excerpt_chars", 2000)),
        mouse_enabled=_as_bool(mouse.get("enabled", True)),
        camera_enabled=_as_bool(camera.get("enabled", True)),
        camera_store_image=_as_bool(camera.get("store_image", False)),
        camera_store_ocr_summary=_as_bool(camera.get("store_ocr_summary", False)),
        llm_enabled=(
            _as_bool(encoder.get("llm_enabled", False))
            and _as_bool(profile.get("llm_enabled", True))
        ),
        llm_provider=str(encoder.get("provider", "remote")),
        recent_window_minutes=int(encoder.get("recent_window_minutes", 30)),
        excluded_apps=[str(x) for x in privacy.get("excluded_apps", []) or []],
        excluded_domains=[str(x) for x in privacy.get("excluded_domains", []) or []],
        excluded_paths=[str(x) for x in privacy.get("excluded_paths", []) or []],
        mask_patterns=mask_patterns,
    )


def _resolve_profile(raw: dict[str, Any], profile_name: str) -> dict[str, Any]:
    profiles = raw.get("profiles", {}) or {}
    profile = profiles.get(profile_name, {}) or {}
    if not isinstance(profile, dict):
        return {}
    return profile


def _boolish_summary_only(value: object) -> object:
    if isinstance(value, str) and value.strip().lower() == "summary_only":
        return True
    return value


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "on", "always", "summary_only"}
    return bool(value)


def _resolve_path(value: object, base_dir: Path) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return base_dir / path


def ensure_storage(config: ContextKernelConfig) -> None:
    config.storage_dir.mkdir(parents=True, exist_ok=True)
    config.daily_synthesis_dir.mkdir(parents=True, exist_ok=True)


def read_state(config: ContextKernelConfig) -> dict[str, Any]:
    if not config.state_path.exists():
        return {"logging_enabled": True, "updated_at": None}
    try:
        data = json.loads(config.state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"logging_enabled": True, "updated_at": None}
    if not isinstance(data, dict):
        return {"logging_enabled": True, "updated_at": None}
    data.setdefault("logging_enabled", True)
    return data


def set_logging_enabled(config: ContextKernelConfig, enabled: bool) -> dict[str, Any]:
    ensure_storage(config)
    state = read_state(config)
    state["logging_enabled"] = enabled
    state["updated_at"] = now_iso()
    config.state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def update_runtime_state(config: ContextKernelConfig, **updates: Any) -> dict[str, Any]:
    ensure_storage(config)
    state = read_state(config)
    state.update(updates)
    state["updated_at"] = now_iso()
    config.state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def logging_allowed(config: ContextKernelConfig) -> bool:
    return bool(config.enabled and read_state(config).get("logging_enabled", True))


def sanitize_text(text: object, mask_patterns: list[str] | None = None) -> str:
    result = "" if text is None else str(text)
    patterns = list(DEFAULT_MASK_PATTERNS)
    if mask_patterns:
        patterns.extend(mask_patterns)
    for pattern in patterns:
        try:
            result = re.sub(pattern, _mask_match, result)
        except re.error:
            continue
    result = re.sub(r"([?&](?:token|key|secret|password|session|auth)=[^&\s]+)", r"\1", result, flags=re.IGNORECASE)
    result = re.sub(
        r"([?&](?:token|key|secret|password|session|auth)=)[^&\s]+",
        rf"\1{TOKEN_REPLACEMENT}",
        result,
        flags=re.IGNORECASE,
    )
    return result


def _mask_match(match: re.Match[str]) -> str:
    if match.lastindex and match.lastindex >= 1:
        prefix = match.group(1)
        separator = match.group(2) if match.lastindex >= 2 and match.group(2) else "="
        if "bearer" in prefix.lower():
            return f"{prefix}{TOKEN_REPLACEMENT}"
        return f"{prefix}{separator}{TOKEN_REPLACEMENT}"
    return TOKEN_REPLACEMENT


def sanitize_payload(payload: dict[str, Any], config: ContextKernelConfig) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, str):
            clean[key] = sanitize_text(value, config.mask_patterns)
        elif isinstance(value, list):
            clean[key] = [
                sanitize_text(v, config.mask_patterns) if isinstance(v, str) else v
                for v in value
            ]
        elif isinstance(value, dict):
            clean[key] = sanitize_payload(value, config)
        else:
            clean[key] = value
    return clean


def write_events(config: ContextKernelConfig, events: list[ActivityEvent]) -> None:
    if not events:
        return
    ensure_storage(config)
    write_raw_event_buffer(config, events)
    with config.events_path.open("a", encoding="utf-8") as f:
        for event in events:
            payload = sanitize_payload(event.as_dict(), config)
            payload = _activity_event_payload(payload, config)
            payload["memory_tier"] = "activity_event"
            payload["importance_score"] = round(_event_importance(payload), 3)
            f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    _restrict_file(config.events_path)
    prune_events(config)


def write_raw_event_buffer(config: ContextKernelConfig, events: list[ActivityEvent]) -> None:
    """Write volatile raw-buffer records.

    The MVP still masks credentials before writing this buffer. The difference
    from activity events is retention and intended usage: this tier is only for
    short debugging/reconstruction windows.
    """
    if not events:
        return
    retention = (
        config.raw_buffer_debug_retention_minutes
        if config.raw_buffer_debug_mode
        else config.raw_buffer_retention_minutes
    )
    if retention <= 0:
        return
    with config.raw_buffer_path.open("a", encoding="utf-8") as f:
        for event in events:
            payload = sanitize_payload(event.as_dict(), config)
            payload["memory_tier"] = "raw_event_buffer"
            payload["importance_score"] = round(_event_importance(payload), 3)
            payload["retention_minutes"] = retention
            f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    if config.raw_buffer_restricted_permissions:
        _restrict_file(config.raw_buffer_path)
    prune_raw_event_buffer(config)


def _activity_event_payload(payload: dict[str, Any], config: ContextKernelConfig) -> dict[str, Any]:
    """Drop high-risk raw content from longer-lived activity events."""
    if payload.get("source") == "input" and not config.input_store_raw_typing:
        payload = dict(payload)
        payload.pop("typing_excerpt", None)
        payload.pop("typing_key_sequence", None)
        payload["typing_excerpt_stored"] = False
    if payload.get("source") == "screen_text" and payload.get("raw_screenshot_path") and not config.screen_text_store_screenshot:
        payload = dict(payload)
        payload.pop("raw_screenshot_path", None)
    if payload.get("source") == "camera":
        payload = dict(payload)
        for key in (
            "image",
            "image_base64",
            "data_base64",
            "raw_image",
            "raw_image_path",
            "frame_path",
            "debug_image_path",
        ):
            payload.pop(key, None)
    return payload


def prune_raw_event_buffer(config: ContextKernelConfig) -> None:
    retention = (
        config.raw_buffer_debug_retention_minutes
        if config.raw_buffer_debug_mode
        else config.raw_buffer_retention_minutes
    )
    _prune_jsonl_by_age(config.raw_buffer_path, timedelta(minutes=retention))


def prune_events(config: ContextKernelConfig) -> None:
    _prune_jsonl_by_age(config.events_path, timedelta(days=config.activity_event_retention_days))


def prune_context_episodes(config: ContextKernelConfig) -> None:
    _prune_jsonl_by_age(config.context_episodes_path, timedelta(days=config.context_episode_retention_days))


def prune_daily_syntheses(config: ContextKernelConfig) -> None:
    if config.daily_synthesis_retention_days <= 0 or not config.daily_synthesis_dir.exists():
        return
    cutoff = datetime.now(timezone.utc).astimezone() - timedelta(days=config.daily_synthesis_retention_days)
    for path in config.daily_synthesis_dir.glob("*.json"):
        try:
            stat = path.stat()
        except OSError:
            continue
        modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).astimezone()
        if modified < cutoff:
            path.unlink(missing_ok=True)


def _prune_jsonl_by_age(path: Path, max_age: timedelta) -> None:
    if not path.exists() or max_age <= timedelta(0):
        return
    cutoff = datetime.now(timezone.utc).astimezone() - max_age
    kept: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        try:
            event = json.loads(line)
            ts = _parse_dt(str(event.get("timestamp", "")))
        except (json.JSONDecodeError, ValueError):
            kept.append(line)
            continue
        if ts >= cutoff:
            kept.append(line)
    path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")


def _restrict_file(path: Path) -> None:
    try:
        path.chmod(0o600)
    except OSError:
        return


def read_events(config: ContextKernelConfig, *, since_minutes: int | None = None) -> list[dict[str, Any]]:
    if not config.events_path.exists():
        return []
    cutoff = None
    if since_minutes is not None:
        cutoff = datetime.now(timezone.utc).astimezone() - timedelta(minutes=since_minutes)
    events: list[dict[str, Any]] = []
    for line in config.events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if cutoff is not None:
            try:
                if _parse_dt(str(event.get("timestamp", ""))) < cutoff:
                    continue
            except ValueError:
                continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _parse_dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone()


def collect_snapshot(
    config: ContextKernelConfig,
    *,
    duration_seconds: float | None = None,
    input_event_override: dict[str, Any] | None = None,
) -> list[ActivityEvent]:
    timestamp = now_iso()
    events: list[ActivityEvent] = []
    window = collect_active_window(config)
    if window:
        if not _is_excluded(window, config):
            events.append(ActivityEvent(timestamp, "desktop", "active_window", window))
    input_event = (
        input_event_override
        if input_event_override is not None
        else collect_input_activity(config, duration_seconds=duration_seconds, active_window=window)
    )
    if input_event_override is not None:
        input_event = enrich_input_activity_with_accessibility(config, input_event, active_window=window)
    if input_event:
        events.append(ActivityEvent(timestamp, "input", "activity_sample", input_event))
    typing_active = _input_event_has_typing(input_event)
    if typing_active and config.input_prioritize_typing and config.input_skip_context_collectors_when_typing:
        camera_event = collect_camera_status(config)
        if camera_event:
            events.append(ActivityEvent(timestamp, "camera", "device_status", camera_event))
        return events
    activitywatch_events = collect_activitywatch(config)
    events.extend(ActivityEvent(timestamp, "activitywatch", "event", event) for event in activitywatch_events)
    screen_text = collect_screen_text(config, window, activitywatch_events)
    if screen_text:
        events.append(ActivityEvent(timestamp, "screen_text", "visible_text", screen_text))
    camera_event = collect_camera_status(config)
    if camera_event:
        events.append(ActivityEvent(timestamp, "camera", "device_status", camera_event))
    return events


def _input_event_has_typing(event: dict[str, Any] | None) -> bool:
    if not event:
        return False
    return bool(
        int(event.get("key_events") or 0) > 0
        or event.get("typing_excerpt")
        or event.get("typing_key_sequence")
        or event.get("typing_context_collected")
    )


def collect_active_window(config: ContextKernelConfig) -> dict[str, Any] | None:
    if shutil.which("xdotool"):
        window_id = _run_text(["xdotool", "getactivewindow"])
        if window_id:
            window_id = window_id.strip()
            title = _run_text(["xdotool", "getwindowname", window_id]) or ""
            pid = _run_text(["xdotool", "getwindowpid", window_id]) or ""
            app = _process_name(pid.strip()) if pid.strip().isdigit() else ""
            wm_class = _run_text(["xprop", "-id", window_id, "WM_CLASS"]) if shutil.which("xprop") else ""
            return {
                "window_id": window_id,
                "title": title.strip(),
                "app": app or _parse_wm_class(wm_class),
                "pid": int(pid.strip()) if pid.strip().isdigit() else None,
                "session": os.environ.get("XDG_SESSION_TYPE"),
            }
    if shutil.which("wmctrl"):
        active = _run_text(["xprop", "-root", "_NET_ACTIVE_WINDOW"]) if shutil.which("xprop") else ""
        match = re.search(r"window id # (0x[0-9a-fA-F]+)", active)
        if match:
            window_id = match.group(1)
            rows = (_run_text(["wmctrl", "-lp"]) or "").splitlines()
            for row in rows:
                if row.startswith(window_id):
                    parts = row.split(None, 4)
                    return {
                        "window_id": window_id,
                        "title": parts[4] if len(parts) >= 5 else "",
                        "app": "",
                        "pid": int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None,
                        "session": os.environ.get("XDG_SESSION_TYPE"),
                    }
    if shutil.which("xprop"):
        active = _run_text(["xprop", "-root", "_NET_ACTIVE_WINDOW"]) or ""
        match = re.search(r"window id # (0x[0-9a-fA-F]+)", active)
        if match:
            window_id = match.group(1)
            props = _run_text(
                ["xprop", "-id", window_id, "WM_NAME", "_NET_WM_NAME", "WM_CLASS", "_NET_WM_PID"]
            ) or ""
            title = _xprop_string(props, "_NET_WM_NAME") or _xprop_string(props, "WM_NAME")
            pid = _xprop_cardinal(props, "_NET_WM_PID")
            app = _process_name(str(pid)) if pid is not None else ""
            return {
                "window_id": window_id,
                "title": title,
                "app": app or _parse_wm_class(_xprop_line(props, "WM_CLASS")),
                "pid": pid,
                "session": os.environ.get("XDG_SESSION_TYPE"),
            }
    return None


def _xprop_line(value: str | None, property_name: str) -> str:
    if not value:
        return ""
    prefix = f"{property_name}("
    for line in value.splitlines():
        if line.startswith(prefix):
            return line
    return ""


def _xprop_string(value: str | None, property_name: str) -> str:
    line = _xprop_line(value, property_name)
    quoted = re.findall(r'"([^"]*)"', line)
    return quoted[-1] if quoted else ""


def _xprop_cardinal(value: str | None, property_name: str) -> int | None:
    line = _xprop_line(value, property_name)
    match = re.search(r"=\s*(\d+)", line)
    return int(match.group(1)) if match else None


def _parse_wm_class(value: str | None) -> str:
    if not value:
        return ""
    quoted = re.findall(r'"([^"]+)"', value)
    return quoted[-1] if quoted else ""


def _process_name(pid: str) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _is_excluded(payload: dict[str, Any], config: ContextKernelConfig) -> bool:
    app = str(payload.get("app") or "").lower()
    title = str(payload.get("title") or "").lower()
    for excluded in config.excluded_apps:
        needle = excluded.lower()
        if needle and (needle in app or needle in title):
            return True
    return False


def collect_activitywatch(config: ContextKernelConfig) -> list[dict[str, Any]]:
    if not config.activitywatch_enabled:
        return []
    try:
        buckets_req = request.Request(f"{config.activitywatch_base_url}/api/0/buckets")
        with request.urlopen(buckets_req, timeout=1.5) as resp:
            buckets = json.loads(resp.read().decode("utf-8"))
    except (OSError, error.URLError, TimeoutError, json.JSONDecodeError):
        return []
    if not isinstance(buckets, dict):
        return []
    events: list[dict[str, Any]] = []
    for bucket_id, bucket in buckets.items():
        if not _interesting_activitywatch_bucket(str(bucket_id), bucket):
            continue
        url = f"{config.activitywatch_base_url}/api/0/buckets/{parse.quote(str(bucket_id), safe='')}/events?limit=1"
        try:
            with request.urlopen(request.Request(url), timeout=1.5) as resp:
                raw_events = json.loads(resp.read().decode("utf-8"))
        except (OSError, error.URLError, TimeoutError, json.JSONDecodeError):
            continue
        if isinstance(raw_events, list) and raw_events:
            event = raw_events[0]
            data = event.get("data") if isinstance(event, dict) else {}
            if isinstance(data, dict):
                clean = _trim_activitywatch_data(data, config)
                if clean:
                    events.append({"bucket": bucket_id, **clean})
    return events


def _interesting_activitywatch_bucket(bucket_id: str, bucket: object) -> bool:
    lowered = bucket_id.lower()
    if any(token in lowered for token in ("window", "browser", "vscode", "afk", "editor")):
        return True
    if isinstance(bucket, dict):
        event_type = str(bucket.get("type", "")).lower()
        return any(token in event_type for token in ("window", "browser", "editor", "afk"))
    return False


def _trim_activitywatch_data(data: dict[str, Any], config: ContextKernelConfig) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ("app", "title", "status", "project", "file", "language"):
        if key in data:
            result[key] = data[key]
    if (config.browser_collect_full_url or config.browser_fetch_page_source_enabled) and "url" in data:
        result["url"] = data["url"]
    elif "url" in data:
        result["url_domain"] = _domain_from_url(str(data["url"]))
    if "url" in data and not config.browser_collect_page_content:
        result.pop("page_content", None)
    if config.browser_collect_visible_text or config.browser_collect_page_content:
        for key in ("visible_text", "page_content", "selected_text", "summary", "text"):
            if key in data and data[key]:
                result[key] = _trim_text(str(data[key]), config.screen_text_max_excerpt_chars)
    else:
        for key in ("visible_text", "page_content", "selected_text", "summary", "text"):
            result.pop(key, None)
    return result


def _domain_from_url(url: str) -> str:
    try:
        return parse.urlparse(url).netloc
    except ValueError:
        return ""


def collect_screen_text(
    config: ContextKernelConfig,
    active_window: dict[str, Any] | None,
    activitywatch_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not config.screen_text_enabled:
        return None
    if active_window and _is_excluded(active_window, config):
        return None
    browser_source = collect_browser_page_source(config, activitywatch_events or [])
    if browser_source:
        return browser_source
    ocr_text = collect_screen_text_ocr(config)
    if not ocr_text:
        return None
    excerpt = _trim_text(sanitize_text(ocr_text, config.mask_patterns), config.screen_text_max_excerpt_chars)
    if not excerpt:
        return None
    return {
        "app": (active_window or {}).get("app", ""),
        "window_title": (active_window or {}).get("title", ""),
        "collector": "ocr",
        "visible_text_excerpt": excerpt,
        "visible_text_summary": summarize_evidence_text(excerpt, max_terms=18),
        "confidence": 0.55,
        "raw_image_stored": False,
    }


def collect_browser_page_source(
    config: ContextKernelConfig,
    activitywatch_events: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not config.browser_fetch_page_source_enabled:
        return None
    for event in reversed(activitywatch_events):
        url = str(event.get("url") or "")
        if not url:
            continue
        if _is_excluded_browser_url(url, config):
            continue
        text, crawled_links = crawl_browser_page_context(config, url)
        if not text:
            continue
        excerpt = _trim_text(sanitize_text(text, config.mask_patterns), config.browser_fetch_max_chars)
        if not excerpt:
            continue
        return {
            "app": str(event.get("app") or ""),
            "window_title": str(event.get("title") or ""),
            "url": url,
            "url_domain": _domain_from_url(url),
            "collector": "browser_page_source",
            "visible_text_excerpt": excerpt,
            "visible_text_summary": summarize_evidence_text(excerpt, max_terms=20),
            "crawled_links_count": len(crawled_links),
            "crawled_links": crawled_links,
            "confidence": 0.72,
            "raw_image_stored": False,
        }
    return None


def crawl_browser_page_context(config: ContextKernelConfig, url: str) -> tuple[str, list[str]]:
    text, links = fetch_browser_page_document(config, url)
    crawled_links: list[str] = []
    if not text or not config.browser_crawl_same_domain_enabled or config.browser_crawl_max_links <= 0:
        return text, crawled_links
    seed_domain = parse.urlparse(url).netloc.lower()
    collected = [text]
    for link in links:
        if len(crawled_links) >= config.browser_crawl_max_links:
            break
        absolute = parse.urljoin(url, link)
        parsed = parse.urlparse(absolute)
        if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() != seed_domain:
            continue
        if _is_excluded_browser_url(absolute, config):
            continue
        linked_text, _ = fetch_browser_page_document(config, absolute)
        if linked_text:
            collected.append(linked_text)
            crawled_links.append(absolute)
    return "\n".join(collected), crawled_links


def fetch_browser_page_text(config: ContextKernelConfig, url: str) -> str:
    text, _ = fetch_browser_page_document(config, url)
    return text


def fetch_browser_page_document(config: ContextKernelConfig, url: str) -> tuple[str, list[str]]:
    parsed = parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "", []
    try:
        req = request.Request(
            url,
            headers={
                "User-Agent": "secondbrain-agent-context-kernel/1.0",
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8,*/*;q=0.1",
            },
        )
        with request.urlopen(req, timeout=config.browser_fetch_timeout_seconds) as resp:
            content_type = str(resp.headers.get("Content-Type", "")).lower()
            raw = resp.read(min(config.browser_fetch_max_chars * 8, 2_000_000))
    except (OSError, error.URLError, TimeoutError, ValueError):
        return "", []
    encoding = "utf-8"
    match = re.search(r"charset=([\w.-]+)", content_type)
    if match:
        encoding = match.group(1)
    text = raw.decode(encoding, errors="replace")
    if "html" in content_type or "<html" in text[:1000].lower():
        return extract_html_visible_text(text), extract_html_links(text)
    return text, []


def _is_excluded_browser_url(url: str, config: ContextKernelConfig) -> bool:
    parsed = parse.urlparse(url)
    domain = parsed.netloc.lower()
    if not domain:
        return True
    for excluded in config.excluded_domains:
        needle = str(excluded).lower()
        if needle and needle in domain:
            return True
    return False


class _VisibleTextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.parts: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            for key, value in attrs:
                if key.lower() == "href" and value:
                    self.links.append(value)
        if tag.lower() in {"script", "style", "noscript", "svg", "canvas"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg", "canvas"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = data.strip()
        if text:
            self.parts.append(text)


def extract_html_visible_text(html: str) -> str:
    parser = _VisibleTextHTMLParser()
    try:
        parser.feed(html)
    except Exception:  # noqa: BLE001 - malformed HTML should not break context collection.
        return ""
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def extract_html_links(html: str) -> list[str]:
    parser = _VisibleTextHTMLParser()
    try:
        parser.feed(html)
    except Exception:  # noqa: BLE001
        return []
    result: list[str] = []
    for link in parser.links:
        if link.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        if link not in result:
            result.append(link)
    return result


def collect_screen_text_ocr(config: ContextKernelConfig) -> str:
    if not config.screen_text_ocr_enabled or not shutil.which("tesseract"):
        return ""
    with tempfile.TemporaryDirectory(prefix="secondbrain-screen-") as tmpdir:
        image_path = Path(tmpdir) / "screen.png"
        if not _capture_screenshot(image_path):
            return ""
        raw = _run_text(["tesseract", str(image_path), "stdout"], timeout=5.0)
        if config.screen_text_store_screenshot:
            # Deliberately no persistence in the MVP path. Raw screenshots need
            # a separate encrypted store before they should survive collection.
            pass
    return raw or ""


def _capture_screenshot(path: Path) -> bool:
    commands = [
        ["gnome-screenshot", "-f", str(path)],
        ["maim", str(path)],
        ["scrot", str(path)],
        ["grim", str(path)],
        ["import", "-window", "root", str(path)],
    ]
    for command in commands:
        if not shutil.which(command[0]):
            continue
        try:
            completed = subprocess.run(
                command,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if completed.returncode == 0 and path.exists() and path.stat().st_size > 0:
            return True
    return False


def collect_input_activity(
    config: ContextKernelConfig,
    *,
    duration_seconds: float | None = None,
    active_window: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not config.input_enabled and not config.mouse_enabled:
        return None
    duration = config.input_sample_seconds if duration_seconds is None else max(0.0, duration_seconds)
    result: dict[str, Any] = {
        "sample_seconds": duration,
        "raw_keys_collected": False,
    }
    idle_ms = _xprintidle()
    if idle_ms is not None:
        result["idle_ms"] = idle_ms
    if duration > 0 and shutil.which("xinput"):
        sampler = _sample_xinput_attention if config.input_attention_sampling_enabled else _sample_xinput
        result.update(
            sampler(
                duration,
                collect_typing=config.input_collect_typing_context,
                max_excerpt_chars=config.input_max_excerpt_chars,
                store_raw_typing=config.input_store_raw_typing,
                mask_patterns=config.mask_patterns,
                quiet_seconds=config.input_attention_quiet_seconds,
                max_seconds=config.input_attention_max_seconds,
            )
        )
    if config.input_collect_typing_context and config.input_collect_accessibility_text:
        result = enrich_input_activity_with_accessibility(config, result, active_window=active_window)
    return result


def enrich_input_activity_with_accessibility(
    config: ContextKernelConfig,
    input_event: dict[str, Any] | None,
    *,
    active_window: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if input_event is None:
        return None
    if not config.input_collect_typing_context or not config.input_collect_accessibility_text:
        return input_event
    should_try_accessibility = (
        int(input_event.get("key_events") or 0) > 0
        or str(input_event.get("typing_text_status") or "").startswith("text_unavailable")
    )
    if not should_try_accessibility:
        return input_event
    accessibility = collect_accessibility_text_context(config, active_window)
    if accessibility.get("typing_excerpt"):
        result = dict(input_event)
        result.update(accessibility)
        result["typing_capture_method"] = "atspi_focused_text_over_xinput"
        result["xinput_typing_key_sequence"] = input_event.get("typing_key_sequence", "")
        result["xinput_typing_excerpt"] = input_event.get("typing_excerpt", "")
        result["typing_key_sequence"] = ""
        return result
    return input_event


def _xprintidle() -> int | None:
    if not shutil.which("xprintidle"):
        return None
    raw = _run_text(["xprintidle"], timeout=1.0)
    if raw and raw.strip().isdigit():
        return int(raw.strip())
    return None


def _xinput_test_command() -> list[str]:
    command = ["xinput", "test-xi2", "--root"]
    if shutil.which("stdbuf"):
        return ["stdbuf", "-oL", *command]
    return command


class XInputWorkingMemory:
    """Continuously collect X input events for real-time context tracking.

    The one-shot sampler intentionally remains available for `context pull`.
    The real-time runner needs a different shape: a persistent listener that
    does not miss keystrokes while a cycle is encoding context or printing UI.
    """

    def __init__(self, config: ContextKernelConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._keymap = _x_keycode_map() if config.input_collect_typing_context else {}
        self._pending_keypress = False
        self._pending_keyrelease = False
        self._shift_active = False
        self._last_input_at: float | None = None
        self._last_snapshot_at = time.monotonic()
        self._last_error = ""
        self._reset_delta()

    def start(self) -> bool:
        if self._thread and self._thread.is_alive():
            return True
        if not shutil.which("xinput"):
            self._last_error = "xinput_not_found"
            return False
        try:
            self._proc = subprocess.Popen(
                _xinput_test_command(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self._last_error = str(exc)
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="secondbrain-xinput", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=0.5)

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        input_method = _current_input_method()
        ime_composition = _input_method_uses_composition(input_method)
        with self._lock:
            counts = dict(self._counts)
            typed_chars = list(self._typed_chars)
            sample_seconds = round(now - self._last_snapshot_at, 3)
            last_input_at = self._last_input_at
            last_error = self._last_error
            self._reset_delta()
            self._last_snapshot_at = now
        result = _finalize_xinput_sample(
            counts,
            typed_chars,
            collect_typing=self.config.input_collect_typing_context,
            max_excerpt_chars=self.config.input_max_excerpt_chars,
            store_raw_typing=self.config.input_store_raw_typing,
            mask_patterns=self.config.mask_patterns,
            input_method=input_method,
            ime_composition=ime_composition,
            sample_seconds=sample_seconds,
            attention_mode=True,
        )
        if last_input_at is None:
            result["attention_active"] = False
        else:
            last_input_age = max(0.0, now - last_input_at)
            result["last_input_age_seconds"] = round(last_input_age, 2)
            result["attention_active"] = last_input_age <= max(1, self.config.input_attention_hold_seconds)
        result["continuous_input_collector"] = True
        if last_error:
            result["collector_warning"] = last_error
        return result

    def _run(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                self._handle_line(line)
        except OSError as exc:
            with self._lock:
                self._last_error = str(exc)

    def _handle_line(self, line: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._handle_xinput_line_locked(line, now)

    def _handle_xinput_line_locked(self, line: str, now: float) -> None:
        if "RawKeyPress" in line:
            self._counts["key_events"] += 1
            self._pending_keypress = self.config.input_collect_typing_context
            self._pending_keyrelease = False
            self._last_input_at = now
        elif "RawKeyRelease" in line:
            self._pending_keyrelease = True
            self._pending_keypress = False
            self._last_input_at = now
        elif "KeyPress" in line:
            self._pending_keypress = False
        elif "ButtonPress" in line or "ButtonRelease" in line:
            self._counts["mouse_button_events"] += 1
            self._last_input_at = now
        elif "Motion" in line:
            self._counts["mouse_motion_events"] += 1
            self._last_input_at = now
        elif "EVENT type" in line:
            self._counts["other_input_events"] += 1
        match = re.search(r"\bdetail:\s*(\d+)", line)
        if not match:
            return
        keycode = int(match.group(1))
        key = _keymap_text(self._keymap, keycode, shift_active=self._shift_active)
        if self._pending_keyrelease:
            if _is_shift_key(self._keymap, keycode):
                self._shift_active = False
            self._pending_keyrelease = False
            return
        if self._pending_keypress:
            if _is_shift_key(self._keymap, keycode):
                self._shift_active = True
            else:
                _apply_key_to_buffer(self._typed_chars, key)
            self._pending_keypress = False

    def _reset_delta(self) -> None:
        self._counts = {
            "key_events": 0,
            "mouse_button_events": 0,
            "mouse_motion_events": 0,
            "other_input_events": 0,
        }
        self._typed_chars: list[str] = []


def _sample_xinput(
    duration: float,
    *,
    collect_typing: bool = False,
    max_excerpt_chars: int = 2000,
    store_raw_typing: bool = False,
    mask_patterns: list[str] | None = None,
    quiet_seconds: float | None = None,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    input_method = _current_input_method()
    ime_composition = _input_method_uses_composition(input_method)
    keymap = _x_keycode_map() if collect_typing else {}
    proc = subprocess.Popen(
        _xinput_test_command(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        time.sleep(min(duration, 10.0))
        proc.terminate()
        stdout, _ = proc.communicate(timeout=1.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, _ = proc.communicate(timeout=1.0)
    counts, typed_chars = _parse_xinput_stdout(stdout, collect_typing=collect_typing, keymap=keymap)
    return _finalize_xinput_sample(
        counts,
        typed_chars,
        collect_typing=collect_typing,
        max_excerpt_chars=max_excerpt_chars,
        store_raw_typing=store_raw_typing,
        mask_patterns=mask_patterns,
        input_method=input_method,
        ime_composition=ime_composition,
        sample_seconds=duration,
        attention_mode=False,
    )


def _sample_xinput_attention(
    duration: float,
    *,
    collect_typing: bool = False,
    max_excerpt_chars: int = 2000,
    store_raw_typing: bool = False,
    mask_patterns: list[str] | None = None,
    quiet_seconds: float | None = None,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    input_method = _current_input_method()
    ime_composition = _input_method_uses_composition(input_method)
    keymap = _x_keycode_map() if collect_typing else {}
    quiet = max(0.2, float(quiet_seconds or 1.2))
    max_window = max(duration, float(max_seconds or max(duration, quiet + 1.0)))
    stdout_lines: list[str] = []
    first_input_at: float | None = None
    last_key_at: float | None = None
    started = time.monotonic()
    proc = subprocess.Popen(
        _xinput_test_command(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
)
    try:
        while True:
            now = time.monotonic()
            elapsed = now - started
            if elapsed >= max_window:
                break
            if first_input_at is None and elapsed >= duration:
                break
            if last_key_at is not None and now - last_key_at >= quiet:
                break
            readable, _, _ = select.select([proc.stdout], [], [], min(0.05, max(0.0, max_window - elapsed)))
            if not readable or proc.stdout is None:
                continue
            line = proc.stdout.readline()
            if not line:
                continue
            stdout_lines.append(line)
            if "RawKeyPress" in line:
                first_input_at = first_input_at or now
                last_key_at = now
    finally:
        proc.terminate()
        try:
            tail, _ = proc.communicate(timeout=0.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            tail, _ = proc.communicate(timeout=0.5)
        if tail:
            stdout_lines.append(tail)
    counts, typed_chars = _parse_xinput_stdout("".join(stdout_lines), collect_typing=collect_typing, keymap=keymap)
    sample_seconds = round(time.monotonic() - started, 3)
    result = _finalize_xinput_sample(
        counts,
        typed_chars,
        collect_typing=collect_typing,
        max_excerpt_chars=max_excerpt_chars,
        store_raw_typing=store_raw_typing,
        mask_patterns=mask_patterns,
        input_method=input_method,
        ime_composition=ime_composition,
        sample_seconds=sample_seconds,
        attention_mode=True,
    )
    result["attention_sample_quiet_seconds"] = quiet
    result["attention_sample_max_seconds"] = max_window
    return result


def _parse_xinput_stdout(
    stdout: str,
    *,
    collect_typing: bool,
    keymap: dict[int, Any],
) -> tuple[dict[str, int], list[str]]:
    counts = {
        "key_events": 0,
        "mouse_button_events": 0,
        "mouse_motion_events": 0,
        "other_input_events": 0,
    }
    typed_chars: list[str] = []
    pending_keypress = False
    pending_keyrelease = False
    shift_active = False
    for line in stdout.splitlines():
        if "RawKeyPress" in line:
            counts["key_events"] += 1
            pending_keypress = collect_typing
            pending_keyrelease = False
        elif "RawKeyRelease" in line:
            pending_keyrelease = collect_typing
            pending_keypress = False
        elif "KeyPress" in line:
            pending_keypress = False
        elif "ButtonPress" in line or "ButtonRelease" in line:
            counts["mouse_button_events"] += 1
        elif "Motion" in line:
            counts["mouse_motion_events"] += 1
        elif "EVENT type" in line:
            counts["other_input_events"] += 1
        match = re.search(r"\bdetail:\s*(\d+)", line)
        if not match:
            continue
        keycode = int(match.group(1))
        if pending_keyrelease:
            if _is_shift_key(keymap, keycode):
                shift_active = False
            pending_keyrelease = False
            continue
        if pending_keypress:
            if _is_shift_key(keymap, keycode):
                shift_active = True
            else:
                key = _keymap_text(keymap, keycode, shift_active=shift_active)
                _apply_key_to_buffer(typed_chars, key)
            pending_keypress = False
    return counts, typed_chars


def _finalize_xinput_sample(
    counts: dict[str, int],
    typed_chars: list[str],
    *,
    collect_typing: bool,
    max_excerpt_chars: int,
    store_raw_typing: bool,
    mask_patterns: list[str] | None,
    input_method: str,
    ime_composition: bool,
    sample_seconds: float,
    attention_mode: bool,
) -> dict[str, Any]:
    counts = dict(counts)
    counts["sample_seconds"] = sample_seconds
    counts["attention_sampling"] = attention_mode
    if not collect_typing:
        return counts
    raw_key_sequence = _trim_text("".join(typed_chars), max_excerpt_chars)
    raw_excerpt = compose_keyboard_sequence(raw_key_sequence, default_hangul=ime_composition)
    excerpt = sanitize_text(raw_excerpt, mask_patterns)
    summary = summarize_typing_text(excerpt)
    if excerpt:
        text_status = "text_collected"
    elif counts["key_events"] <= 0:
        text_status = "no_typing_detected"
    elif ime_composition:
        text_status = "text_unavailable_from_ime_composition"
    else:
        text_status = "text_unavailable_from_keycode"
    counts.update(
        {
            "typing_context_collected": bool(excerpt),
            "raw_keys_collected": True,
            "raw_typing_stored": bool(store_raw_typing),
            "typing_capture_method": "xinput_keycode_hangul_2beolsik" if ime_composition else "xinput_keycode",
            "input_method": input_method,
            "typing_text_status": text_status,
            "typing_key_sequence": raw_key_sequence,
            "typing_excerpt": excerpt if excerpt else "",
            "typing_excerpt_stored": bool(store_raw_typing),
            "typing_summary": summary,
            "dominant_terms": _extract_concepts([summary, excerpt])[:12],
            "char_count": len(excerpt),
            "masked_spans_count": excerpt.count(TOKEN_REPLACEMENT),
        }
    )
    return counts


def _current_input_method() -> str:
    if shutil.which("ibus"):
        raw = _run_text(["ibus", "engine"], timeout=0.5)
        if raw:
            return raw.strip()
    if shutil.which("fcitx5-remote"):
        raw = _run_text(["fcitx5-remote", "-n"], timeout=0.5)
        if raw:
            return raw.strip()
    if shutil.which("fcitx-remote"):
        raw = _run_text(["fcitx-remote", "-n"], timeout=0.5)
        if raw:
            return raw.strip()
    return ""


def _input_method_uses_composition(input_method: str) -> bool:
    lowered = input_method.lower()
    return any(token in lowered for token in ("hangul", "korean", "ko:"))


CHOSEONG = ["ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
JUNGSEONG = ["ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ"]
JONGSEONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]

_DUBEOL_CONSONANTS = {
    "r": "ㄱ", "R": "ㄲ", "s": "ㄴ", "e": "ㄷ", "E": "ㄸ", "f": "ㄹ", "a": "ㅁ", "q": "ㅂ", "Q": "ㅃ",
    "t": "ㅅ", "T": "ㅆ", "d": "ㅇ", "w": "ㅈ", "W": "ㅉ", "c": "ㅊ", "z": "ㅋ", "x": "ㅌ", "v": "ㅍ", "g": "ㅎ",
}
_DUBEOL_VOWELS = {
    "k": "ㅏ", "o": "ㅐ", "i": "ㅑ", "O": "ㅒ", "j": "ㅓ", "p": "ㅔ", "u": "ㅕ", "P": "ㅖ",
    "h": "ㅗ", "y": "ㅛ", "n": "ㅜ", "b": "ㅠ", "m": "ㅡ", "l": "ㅣ",
}
_COMPOUND_VOWELS = {
    ("ㅗ", "ㅏ"): "ㅘ", ("ㅗ", "ㅐ"): "ㅙ", ("ㅗ", "ㅣ"): "ㅚ",
    ("ㅜ", "ㅓ"): "ㅝ", ("ㅜ", "ㅔ"): "ㅞ", ("ㅜ", "ㅣ"): "ㅟ",
    ("ㅡ", "ㅣ"): "ㅢ",
}
_COMPOUND_FINALS = {
    ("ㄱ", "ㅅ"): "ㄳ", ("ㄴ", "ㅈ"): "ㄵ", ("ㄴ", "ㅎ"): "ㄶ",
    ("ㄹ", "ㄱ"): "ㄺ", ("ㄹ", "ㅁ"): "ㄻ", ("ㄹ", "ㅂ"): "ㄼ", ("ㄹ", "ㅅ"): "ㄽ",
    ("ㄹ", "ㅌ"): "ㄾ", ("ㄹ", "ㅍ"): "ㄿ", ("ㄹ", "ㅎ"): "ㅀ", ("ㅂ", "ㅅ"): "ㅄ",
}
_SPLIT_FINALS = {value: key for key, value in _COMPOUND_FINALS.items()}


def compose_keyboard_sequence(value: str, *, default_hangul: bool) -> str:
    if HANGUL_MODE_TOGGLE not in value:
        return compose_hangul_2beolsik(value) if default_hangul else value
    result: list[str] = []
    hangul_mode = default_hangul
    for segment in value.split(HANGUL_MODE_TOGGLE):
        if segment:
            result.append(compose_hangul_2beolsik(segment) if hangul_mode else segment)
        hangul_mode = not hangul_mode
    return "".join(result)


def compose_hangul_2beolsik(value: str) -> str:
    result: list[str] = []
    initial = ""
    medial = ""
    final = ""

    def flush() -> None:
        nonlocal initial, medial, final
        if initial and medial:
            result.append(_compose_hangul_syllable(initial, medial, final))
        elif initial:
            result.append(initial)
        elif medial:
            result.append(medial)
        initial = medial = final = ""

    for ch in value:
        consonant = _DUBEOL_CONSONANTS.get(ch)
        vowel = _DUBEOL_VOWELS.get(ch)
        if consonant:
            if not initial:
                initial = consonant
            elif not medial:
                flush()
                initial = consonant
            elif not final and consonant in JONGSEONG:
                final = consonant
            elif final and (final, consonant) in _COMPOUND_FINALS:
                final = _COMPOUND_FINALS[(final, consonant)]
            else:
                flush()
                initial = consonant
            continue
        if vowel:
            if not initial and not medial:
                medial = vowel
            elif initial and not medial:
                medial = vowel
            elif medial and not final and (medial, vowel) in _COMPOUND_VOWELS:
                medial = _COMPOUND_VOWELS[(medial, vowel)]
            elif final:
                if final in _SPLIT_FINALS:
                    stay, move = _SPLIT_FINALS[final]
                    final = stay
                    flush()
                    initial = move
                else:
                    move = final
                    final = ""
                    flush()
                    initial = move
                medial = vowel
            else:
                flush()
                medial = vowel
            continue
        flush()
        result.append(ch)
    flush()
    return "".join(result)


def _compose_hangul_syllable(initial: str, medial: str, final: str = "") -> str:
    if initial not in CHOSEONG or medial not in JUNGSEONG or final not in JONGSEONG:
        return f"{initial}{medial}{final}"
    code = 0xAC00 + (CHOSEONG.index(initial) * 21 + JUNGSEONG.index(medial)) * 28 + JONGSEONG.index(final)
    return chr(code)


def collect_accessibility_text_context(
    config: ContextKernelConfig,
    active_window: dict[str, Any] | None,
) -> dict[str, Any]:
    if not shutil.which("gdbus"):
        return {}
    address = _atspi_bus_address()
    if not address:
        return {}
    bus_name = _atspi_bus_name_for_active_window(address, active_window)
    if not bus_name:
        return {}
    candidate = _atspi_best_text_candidate(
        address,
        bus_name,
        max_nodes=config.input_accessibility_max_nodes,
        max_chars=config.input_max_excerpt_chars,
    )
    text = sanitize_text(candidate.get("text", ""), config.mask_patterns)
    text = _trim_text(text, config.input_max_excerpt_chars)
    if not text:
        return {}
    return {
        "typing_context_collected": True,
        "raw_keys_collected": True,
        "raw_typing_stored": bool(config.input_store_raw_typing),
        "typing_capture_method": "atspi_focused_text",
        "typing_text_status": "text_collected",
        "typing_excerpt": text,
        "typing_excerpt_stored": bool(config.input_store_raw_typing),
        "typing_summary": summarize_typing_text(text),
        "dominant_terms": _extract_concepts([text])[:12],
        "char_count": len(text),
        "masked_spans_count": text.count(TOKEN_REPLACEMENT),
        "accessibility_role": candidate.get("role", ""),
        "accessibility_path": candidate.get("path", ""),
    }


def _atspi_bus_address() -> str:
    raw = _run_text(
        [
            "gdbus",
            "call",
            "--session",
            "--dest",
            "org.a11y.Bus",
            "--object-path",
            "/org/a11y/bus",
            "--method",
            "org.a11y.Bus.GetAddress",
        ],
        timeout=0.8,
    )
    return _parse_gdbus_string(raw or "")


def _atspi_bus_name_for_active_window(address: str, active_window: dict[str, Any] | None) -> str:
    pid = (active_window or {}).get("pid")
    app = str((active_window or {}).get("app") or "").lower()
    env = {**os.environ, "DBUS_SESSION_BUS_ADDRESS": address}
    raw = _run_text(["busctl", "--user", "list"], timeout=1.0, env=env) if shutil.which("busctl") else None
    if not raw:
        return ""
    best_name = ""
    for line in raw.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 3:
            continue
        name, line_pid, process = parts[0], parts[1], parts[2]
        if pid is not None and str(pid) == line_pid:
            return name
        if not best_name and app and app in process.lower():
            best_name = name
    return best_name


def _atspi_best_text_candidate(
    address: str,
    bus_name: str,
    *,
    max_nodes: int,
    max_chars: int,
) -> dict[str, str]:
    env = {**os.environ, "DBUS_SESSION_BUS_ADDRESS": address}
    queue: list[str] = ["/org/a11y/atspi/accessible/root"]
    seen: set[str] = set()
    best: dict[str, str] = {}
    best_score = 0
    while queue and len(seen) < max_nodes:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        role = _parse_gdbus_string(
            _atspi_call(env, bus_name, path, "org.a11y.atspi.Accessible.GetRoleName") or ""
        )
        interfaces = _atspi_call(env, bus_name, path, "org.a11y.atspi.Accessible.GetInterfaces") or ""
        text = ""
        if "Text" in interfaces:
            text = _clean_accessibility_text(
                _parse_gdbus_string(
                    _atspi_call(env, bus_name, path, "org.a11y.atspi.Text.GetText", ["--", "0", "-1"], timeout=1.0)
                    or ""
                )
            )
        score = _accessibility_text_score(text, role)
        if score > best_score:
            best_score = score
            best = {"text": _trim_text(text, max_chars), "role": role, "path": path}
        child_count = _parse_gdbus_int(
            _atspi_call(
                env,
                bus_name,
                path,
                "org.freedesktop.DBus.Properties.Get",
                ["org.a11y.atspi.Accessible", "ChildCount"],
            )
            or ""
        )
        for index in range(min(child_count, 80)):
            child = _atspi_call(
                env,
                bus_name,
                path,
                "org.a11y.atspi.Accessible.GetChildAtIndex",
                [str(index)],
                timeout=0.5,
            )
            child_path = _parse_gdbus_object_path(child or "")
            if child_path and child_path not in seen:
                queue.append(child_path)
    return best


def _atspi_call(
    env: dict[str, str],
    bus_name: str,
    path: str,
    method: str,
    args: list[str] | None = None,
    *,
    timeout: float = 0.8,
) -> str | None:
    return _run_text(
        [
            "gdbus",
            "call",
            "--session",
            "--dest",
            bus_name,
            "--object-path",
            path,
            "--method",
            method,
            *(args or []),
        ],
        timeout=timeout,
        env=env,
    )


def _clean_accessibility_text(value: str) -> str:
    text = value.replace("\ufffc", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _accessibility_text_score(text: str, role: str) -> int:
    if not text:
        return 0
    clean = _clean_accessibility_text(text)
    if len(clean) < 2:
        return 0
    role_l = role.lower()
    if any(
        token in role_l
        for token in (
            "button",
            "menu",
            "toolbar",
            "statusbar",
            "page tab",
            "heading",
            "notification",
            "static",
        )
    ):
        return 0
    score = min(len(clean), 500)
    if any(token in role_l for token in ("text", "entry", "terminal", "paragraph")):
        score += 200
    elif "document" in role_l and len(clean) >= 80:
        score += 120
    else:
        return 0
    if re.search(r"[가-힣]", clean):
        score += 300
    if len(clean) <= 3 and not re.search(r"[가-힣]", clean):
        score -= 100
    return max(0, score)


def _parse_gdbus_string(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return ""
    match = re.search(r"'((?:\\'|[^'])*)'", raw, re.DOTALL)
    if not match:
        return ""
    return match.group(1).replace("\\'", "'").replace("\\n", "\n").replace("\\t", "\t")


def _parse_gdbus_int(raw: str) -> int:
    match = re.search(r"<(-?\d+)>", raw or "")
    if match:
        return int(match.group(1))
    match = re.search(r"\b(-?\d+)\b", raw or "")
    return int(match.group(1)) if match else 0


def _parse_gdbus_object_path(raw: str) -> str:
    match = re.search(r"objectpath '([^']+)'", raw or "")
    return match.group(1) if match else ""


def _x_keycode_map() -> dict[int, tuple[str, str]]:
    raw = _run_text(["xmodmap", "-pke"], timeout=1.0) if shutil.which("xmodmap") else None
    if not raw:
        return {}
    result: dict[int, tuple[str, str]] = {}
    for line in raw.splitlines():
        match = re.match(r"keycode\s+(\d+)\s+=\s+(.+)$", line.strip())
        if not match:
            continue
        tokens = match.group(2).split()
        if not tokens:
            continue
        lower = _keysym_to_text(tokens[0])
        shifted = _keysym_to_text(tokens[1]) if len(tokens) > 1 else ""
        result[int(match.group(1))] = (lower, shifted)
    return result


def _keymap_text(keymap: dict[int, Any], keycode: int, *, shift_active: bool = False) -> str:
    value = keymap.get(keycode, "")
    if isinstance(value, (tuple, list)):
        lower = str(value[0]) if value else ""
        shifted = str(value[1]) if len(value) > 1 else ""
        return shifted if shift_active and shifted else lower
    return str(value or "")


def _is_shift_key(keymap: dict[int, Any], keycode: int) -> bool:
    value = keymap.get(keycode, "")
    symbols = value if isinstance(value, (tuple, list)) else (value,)
    return any(str(symbol).startswith("__shift") for symbol in symbols)


def _keysym_to_text(keysym: str) -> str:
    if keysym in {"Shift_L", "Shift_R"}:
        return f"__shift_{keysym.lower()}"
    if keysym == "Hangul":
        return HANGUL_MODE_TOGGLE
    special = {
        "space": " ",
        "Return": "\n",
        "Tab": "\t",
        "BackSpace": "\b",
        "Delete": "\b",
        "period": ".",
        "greater": ">",
        "comma": ",",
        "less": "<",
        "slash": "/",
        "question": "?",
        "backslash": "\\",
        "bar": "|",
        "minus": "-",
        "underscore": "_",
        "equal": "=",
        "plus": "+",
        "semicolon": ";",
        "colon": ":",
        "apostrophe": "'",
        "quotedbl": '"',
        "grave": "`",
        "asciitilde": "~",
        "bracketleft": "[",
        "braceleft": "{",
        "bracketright": "]",
        "braceright": "}",
        "exclam": "!",
        "at": "@",
        "numbersign": "#",
        "dollar": "$",
        "percent": "%",
        "asciicircum": "^",
        "ampersand": "&",
        "asterisk": "*",
        "parenleft": "(",
        "parenright": ")",
    }
    if keysym in special:
        return special[keysym]
    if keysym.startswith("KP_"):
        keysym = keysym[3:]
    if len(keysym) == 1:
        return keysym
    if keysym.startswith("U") and len(keysym) > 1:
        try:
            return chr(int(keysym[1:], 16))
        except ValueError:
            return ""
    return ""


def _apply_key_to_buffer(buffer: list[str], key: str) -> None:
    if not key:
        return
    if key == "\b":
        if buffer:
            buffer.pop()
        return
    buffer.append(key)


def collect_camera_status(config: ContextKernelConfig) -> dict[str, Any] | None:
    if not config.camera_enabled:
        return None
    devices = sorted(Path("/dev").glob("video*"))
    camera_devices: list[dict[str, Any]] = []
    for device in devices:
        if not device.name.replace("video", "").isdigit():
            continue
        busy_pids = _device_busy_pids(device)
        camera_devices.append(
            {
                "device": str(device),
                "present": True,
                "busy": bool(busy_pids),
                "busy_pids": busy_pids,
                "image_stored": False,
                "ocr_summary_stored": False,
            }
        )
    return {
        "devices": camera_devices,
        "store_image_enabled": config.camera_store_image,
        "store_ocr_summary_enabled": config.camera_store_ocr_summary,
    }


def _device_busy_pids(device: Path) -> list[int]:
    if not shutil.which("fuser"):
        return []
    raw = _run_text(["fuser", str(device)], timeout=1.0) or ""
    pids: list[int] = []
    for token in raw.split():
        if token.isdigit():
            pids.append(int(token))
    return pids


def encode_current_context(
    config: ContextKernelConfig,
    *,
    provider: LLMProvider | None = None,
) -> dict[str, Any]:
    events = read_events(config, since_minutes=config.recent_window_minutes)
    return infer_current_context(config, events, provider=provider, persist_memory=True)


def infer_current_context(
    config: ContextKernelConfig,
    events: list[dict[str, Any]],
    *,
    provider: LLMProvider | None = None,
    persist_current: bool = True,
    persist_memory: bool = False,
) -> dict[str, Any]:
    context = _rule_based_context(events, config)
    if provider is not None and config.llm_enabled and events:
        llm_context = _llm_refine_context(context, events, config, provider)
        if llm_context:
            context.update(llm_context)
            context["encoder"] = "llm"
    ensure_storage(config)
    context["importance_score"] = round(_context_importance(context), 3)
    if persist_current:
        config.current_context_path.write_text(
            json.dumps(context, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary = {
            "headline": context.get("active_task") or "Current context unavailable",
            "detail": context.get("summary") or "",
            "suggested_actions": context.get("suggested_actions", []),
            "updated_at": context.get("timestamp"),
        }
        config.summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if persist_memory:
        persist_memory_tiers(config, context)
    return context


def read_current_context(config: ContextKernelConfig) -> dict[str, Any] | None:
    if not config.current_context_path.exists():
        return None
    try:
        data = json.loads(config.current_context_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def persist_memory_tiers(config: ContextKernelConfig, context: dict[str, Any]) -> None:
    importance = float(context.get("importance_score") or _context_importance(context))
    if importance >= config.episode_min_importance:
        append_context_episode(config, context, importance)
    if config.daily_synthesis_enabled:
        update_daily_synthesis(config, context, importance)
    if config.permanent_candidates_enabled and float(context.get("confidence") or 0) >= config.permanent_min_confidence:
        append_permanent_candidate(config, context, importance)
    prune_context_episodes(config)
    prune_daily_syntheses(config)


def append_context_episode(config: ContextKernelConfig, context: dict[str, Any], importance: float) -> None:
    record = _memory_record("context_episode", context, importance)
    with config.context_episodes_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    _restrict_file(config.context_episodes_path)


def update_daily_synthesis(config: ContextKernelConfig, context: dict[str, Any], importance: float) -> None:
    day = str(context.get("timestamp", now_iso()))[:10]
    path = config.daily_synthesis_dir / f"{day}.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
    else:
        data = {}
    if not isinstance(data, dict):
        data = {}
    concepts = set(str(c) for c in data.get("dominant_concepts", []) if c)
    concepts.update(str(c) for c in context.get("dominant_concepts", []) if c)
    activities = data.get("activity_counts", {})
    if not isinstance(activities, dict):
        activities = {}
    activity_type = str(context.get("activity_type") or "unknown")
    activities[activity_type] = int(activities.get(activity_type, 0)) + 1
    data.update(
        {
            "memory_tier": "daily_synthesis",
            "date": day,
            "updated_at": now_iso(),
            "context_count": int(data.get("context_count", 0)) + 1,
            "max_importance_score": round(max(float(data.get("max_importance_score", 0)), importance), 3),
            "latest_context": _compact_context(context),
            "dominant_concepts": sorted(concepts)[:50],
            "activity_counts": activities,
        }
    )
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    _restrict_file(path)


def append_permanent_candidate(config: ContextKernelConfig, context: dict[str, Any], importance: float) -> None:
    record = _memory_record("permanent_memory_candidate", context, importance)
    record["approval_status"] = "candidate_auto_high_confidence"
    record["promotion_reason"] = "confidence_above_threshold"
    with config.permanent_candidates_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    _restrict_file(config.permanent_candidates_path)


def context_segment_signature(context: dict[str, Any]) -> str:
    title = _normalize_signature_part(str(context.get("window_title") or ""))
    return "|".join(
        [
            _normalize_signature_part(str(context.get("activity_type") or "unknown")),
            _normalize_signature_part(str(context.get("active_project") or "unknown")),
            _normalize_signature_part(str(context.get("app") or "")),
            title[:80],
        ]
    )


def prediction_error(previous_context: dict[str, Any] | None, current_context: dict[str, Any]) -> float:
    if not previous_context:
        return 0.0
    score = 0.0
    weighted_fields = {
        "activity_type": 0.25,
        "active_project": 0.2,
        "app": 0.2,
        "window_title": 0.2,
        "active_file": 0.15,
    }
    for field, weight in weighted_fields.items():
        if _normalize_signature_part(str(previous_context.get(field) or "")) != _normalize_signature_part(
            str(current_context.get(field) or "")
        ):
            score += weight
    prev_concepts = set(str(x) for x in previous_context.get("dominant_concepts", []) or [])
    cur_concepts = set(str(x) for x in current_context.get("dominant_concepts", []) or [])
    if prev_concepts or cur_concepts:
        overlap = len(prev_concepts & cur_concepts)
        union = len(prev_concepts | cur_concepts)
        score += 0.2 * (1 - (overlap / union if union else 0))
    return round(min(score, 1.0), 3)


def should_close_segment(
    config: ContextKernelConfig,
    segment: dict[str, Any] | None,
    current_context: dict[str, Any],
) -> tuple[bool, str, float]:
    if not segment:
        return False, "new_segment", 0.0
    previous_context = segment.get("representative_context")
    if not isinstance(previous_context, dict):
        previous_context = None
    error_score = prediction_error(previous_context, current_context)
    started_at = str(segment.get("started_at") or now_iso())
    try:
        elapsed = (datetime.now(timezone.utc).astimezone() - _parse_dt(started_at)).total_seconds()
    except ValueError:
        elapsed = 0.0
    if elapsed >= config.segment_max_minutes * 60:
        return True, "max_segment_duration", error_score
    if elapsed >= config.segment_min_seconds and error_score >= 0.45:
        return True, "prediction_error", error_score
    return False, "same_segment", error_score


def start_context_segment(current_context: dict[str, Any]) -> dict[str, Any]:
    return {
        "signature": context_segment_signature(current_context),
        "started_at": current_context.get("timestamp") or now_iso(),
        "updated_at": current_context.get("timestamp") or now_iso(),
        "event_count": int(current_context.get("event_count") or 0),
        "max_importance_score": float(current_context.get("importance_score") or 0),
        "representative_context": _compact_context(current_context),
    }


def update_context_segment(segment: dict[str, Any], current_context: dict[str, Any]) -> dict[str, Any]:
    updated = dict(segment)
    updated["updated_at"] = current_context.get("timestamp") or now_iso()
    updated["event_count"] = int(updated.get("event_count") or 0) + int(current_context.get("event_count") or 0)
    updated["max_importance_score"] = round(
        max(float(updated.get("max_importance_score") or 0), float(current_context.get("importance_score") or 0)),
        3,
    )
    if float(current_context.get("importance_score") or 0) >= float(updated.get("max_importance_score") or 0):
        updated["representative_context"] = _compact_context(current_context)
    return updated


def persist_context_segment(
    config: ContextKernelConfig,
    segment: dict[str, Any],
    *,
    boundary_reason: str,
    prediction_error_score: float,
) -> None:
    ensure_storage(config)
    context = segment.get("representative_context")
    if not isinstance(context, dict):
        return
    context = dict(context)
    context["segment_started_at"] = segment.get("started_at")
    context["segment_ended_at"] = segment.get("updated_at") or now_iso()
    context["segment_event_count"] = segment.get("event_count", 0)
    context["boundary_reason"] = boundary_reason
    context["prediction_error"] = prediction_error_score
    context["importance_score"] = max(
        float(context.get("importance_score") or 0),
        float(segment.get("max_importance_score") or 0),
    )
    activity_record = {
        "timestamp": context["segment_ended_at"],
        "source": "context_kernel",
        "event_type": "context_segment",
        "memory_tier": "activity_event",
        "importance_score": round(float(context.get("importance_score") or 0), 3),
        "boundary_reason": boundary_reason,
        "prediction_error": prediction_error_score,
        "context": _compact_context(context),
    }
    with config.events_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(sanitize_payload(activity_record, config), ensure_ascii=False, sort_keys=True) + "\n")
    _restrict_file(config.events_path)
    persist_memory_tiers(config, context)


def _normalize_signature_part(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _memory_record(tier: str, context: dict[str, Any], importance: float) -> dict[str, Any]:
    return {
        "timestamp": now_iso(),
        "memory_tier": tier,
        "importance_score": round(importance, 3),
        "context": _compact_context(context),
    }


def _compact_context(context: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "timestamp",
        "collection_profile",
        "active_project",
        "active_area",
        "active_task",
        "activity_type",
        "app",
        "window_title",
        "workspace",
        "active_file",
        "dominant_concepts",
        "evidence_sources",
        "screen_text_summary",
        "typing_summary",
        "camera_activity",
        "vlm_final_context",
        "fast_context_draft",
        "interruption_tolerance",
        "confidence",
        "summary",
        "encoder",
        "event_count",
    ]
    return {key: context.get(key) for key in keys if key in context}


def _rule_based_context(events: list[dict[str, Any]], config: ContextKernelConfig) -> dict[str, Any]:
    latest_window = _latest_event(events, "desktop", "active_window")
    latest_aw = _latest_source(events, "activitywatch")
    latest_input = _latest_source(events, "input")
    latest_camera_status = _latest_event(events, "camera", "device_status")
    latest_camera_activity = _latest_event(events, "camera", "activity_classification")
    latest_screen = _latest_source(events, "screen_text")
    camera_signal = camera_context_signal(latest_camera_activity)
    camera_final_context = camera_final_context_signal(latest_camera_activity)

    title = str((latest_window or {}).get("title") or (latest_aw or {}).get("title") or "")
    app = str((latest_window or {}).get("app") or (latest_aw or {}).get("app") or "")
    workspace = str((latest_aw or {}).get("project") or "")
    active_file = str((latest_aw or {}).get("file") or "")
    screen_summary, screen_excerpt = _screen_text_from_events(latest_screen, latest_aw)
    typing_summary = str((latest_input or {}).get("typing_summary") or "")
    typing_excerpt = str((latest_input or {}).get("typing_excerpt") or "")
    typing_recent_for_activity = _input_recent_for_activity(latest_input, config)
    camera_summary = str(camera_signal.get("summary") or "")
    camera_activity_type = str(camera_signal.get("activity_type") or "")
    has_content_evidence = bool(screen_summary or screen_excerpt or typing_summary or typing_excerpt or active_file)
    evidence_values = [
        title,
        app,
        workspace,
        active_file,
        screen_summary,
        screen_excerpt,
        typing_summary,
        typing_excerpt,
        camera_summary,
        camera_activity_type,
    ]
    concepts = _extract_concepts(evidence_values)
    local_activity_type = _infer_activity_type(
        app,
        title,
        active_file,
        screen_text=" ".join([screen_summary, screen_excerpt]),
        typing_text=" ".join([typing_summary, typing_excerpt]),
        camera_text=" ".join(
            [
                camera_activity_type,
                camera_summary,
                " ".join(str(x) for x in camera_signal.get("objects", []) or []),
            ]
        ),
        camera_confidence=float(camera_signal.get("confidence") or 0),
        typing_recent=typing_recent_for_activity,
    )
    kg_match = None
    if has_content_evidence or not config.kg_context_require_content_evidence:
        kg_match = classify_context_with_kg(
            config,
            {
                "title": title,
                "app": app,
                "workspace": workspace,
                "active_file": active_file,
                "concepts": concepts,
                "screen_text": screen_summary,
                "typing_context": typing_summary,
            },
        )
    if kg_match:
        activity_type = _merge_activity_type(local_activity_type, str(kg_match.get("activity") or ""))
        active_project = str(kg_match.get("project") or "unclassified")
        active_area = str(kg_match.get("area") or "unclassified")
        active_task = str(kg_match.get("task") or kg_match.get("title") or "unclassified")
        if concepts:
            concepts = list(dict.fromkeys([*concepts, *kg_match.get("concepts", [])]))
        else:
            concepts = list(kg_match.get("concepts", []))
    else:
        activity_type = local_activity_type if local_activity_type != "desktop" else "unclassified"
        active_project = workspace or _project_from_path(active_file) or "unclassified"
        active_area = "unclassified"
        active_task = title or active_file or typing_summary or screen_summary or "unclassified"
    fast_context_draft = {
        "activity_type": activity_type,
        "active_project": active_project,
        "active_area": active_area,
        "active_task": active_task,
        "confidence": None,
        "evidence_sources": [],
        "summary": "",
    }
    if camera_final_context:
        activity_type = str(camera_final_context.get("activity_type") or activity_type or "unclassified")
        active_project = _prefer_final_context_label(camera_final_context.get("active_project"), active_project)
        active_area = _prefer_final_context_label(camera_final_context.get("active_area"), active_area)
        active_task = _prefer_final_context_label(camera_final_context.get("active_task"), active_task)
    camera_confidence = float(camera_signal.get("confidence") or 0)
    if active_task == "unclassified" and activity_type not in {"unclassified", "desktop"}:
        active_task = title or active_file or typing_summary or screen_summary or camera_summary or activity_type
    idle_ms = (latest_input or {}).get("idle_ms")
    afk = bool(isinstance(idle_ms, int) and idle_ms > 5 * 60 * 1000)

    confidence = 0.35
    if title:
        confidence += 0.25
    if app:
        confidence += 0.15
    if workspace or active_file:
        confidence += 0.15
    if concepts:
        confidence += 0.1
    if screen_summary or screen_excerpt:
        confidence += 0.1
    if typing_summary or typing_excerpt:
        confidence += 0.1
    if bool((latest_input or {}).get("attention_active")):
        confidence += 0.05
    if camera_signal:
        confidence += min(0.12, camera_confidence * 0.12)
    if kg_match:
        confidence = max(confidence, min(0.95, 0.55 + float(kg_match.get("score", 0))))
    if camera_final_context:
        confidence = max(confidence, min(0.98, float(camera_final_context.get("confidence") or 0)))
    fast_context_draft["confidence"] = round(min(confidence, 0.95), 3)

    if app and title:
        summary = f"{app}에서 {title} 작업 중으로 추정됩니다."
    elif title:
        summary = f"{title} 작업 중으로 추정됩니다."
    elif app:
        summary = f"{app} 사용 중으로 추정됩니다."
    else:
        summary = "desktop activity signal만 감지되었습니다."
    if screen_summary:
        summary = f"{summary} 화면 본문: {screen_summary}"
    if typing_summary:
        summary = f"{summary} 입력 맥락: {typing_summary}"
    if camera_summary:
        summary = f"{summary} 카메라 활동 판단: {camera_summary}"
    if camera_final_context.get("summary"):
        summary = str(camera_final_context.get("summary"))
    fast_context_draft["evidence_sources"] = _context_evidence_sources(
        latest_window=latest_window,
        latest_aw=latest_aw,
        latest_screen=latest_screen,
        latest_input=latest_input,
        latest_camera_activity=None,
        kg_match=kg_match,
    )
    fast_context_draft["summary"] = summary
    evidence_sources = _context_evidence_sources(
        latest_window=latest_window,
        latest_aw=latest_aw,
        latest_screen=latest_screen,
        latest_input=latest_input,
        latest_camera_activity=latest_camera_activity,
        kg_match=kg_match,
    )
    if camera_final_context and "vlm_final_context" not in evidence_sources:
        evidence_sources.append("vlm_final_context")

    return {
        "timestamp": now_iso(),
        "collection_profile": config.collection_profile,
        "active_project": active_project,
        "active_area": active_area,
        "active_task": active_task,
        "activity_type": activity_type,
        "app": app,
        "window_title": title,
        "workspace": workspace,
        "active_file": active_file,
        "dominant_concepts": concepts[:12],
        "evidence_sources": evidence_sources,
        "screen_text_summary": screen_summary,
        "typing_summary": typing_summary,
        "camera_activity": camera_signal or None,
        "vlm_final_context": camera_final_context or None,
        "fast_context_draft": fast_context_draft,
        "afk": afk,
        "input_activity": _input_summary(latest_input),
        "camera": _camera_summary(latest_camera_status, latest_camera_activity),
        "interruption_tolerance": "low" if activity_type in {"coding", "writing"} else "medium",
        "confidence": round(min(confidence, 0.95), 3),
        "summary": summary,
        "encoder": "rule_based",
        "event_count": len(events),
        "kg_match": kg_match or None,
        "event_boundary_prediction": camera_final_context.get("event_boundary_prediction") if camera_final_context else None,
    }


def _event_importance(event: dict[str, Any]) -> float:
    source = str(event.get("source") or "")
    event_type = str(event.get("event_type") or "")
    score = 0.15
    if event.get("title") or event.get("app"):
        score += 0.2
    if event.get("project") or event.get("file"):
        score += 0.25
    if source == "input":
        key_events = int(event.get("key_events") or 0)
        mouse_events = int(event.get("mouse_motion_events") or 0) + int(event.get("mouse_button_events") or 0)
        if key_events or mouse_events:
            score += min(0.2, (key_events + mouse_events) / 1000)
        if event.get("typing_summary") or event.get("typing_excerpt"):
            score += 0.25
    if source == "screen_text":
        if event.get("visible_text_summary") or event.get("visible_text_excerpt"):
            score += 0.3
    if source == "camera" and event_type == "device_status":
        score += 0.05
    if source == "camera" and event_type == "activity_classification":
        try:
            camera_confidence = float(event.get("confidence") or 0)
        except (TypeError, ValueError):
            camera_confidence = 0.0
        score += 0.2 + min(0.2, camera_confidence * 0.2)
    if event.get("url") or event.get("url_domain"):
        score += 0.1
    return min(score, 1.0)


def classify_context_with_kg(config: ContextKernelConfig, signal: dict[str, Any]) -> dict[str, Any] | None:
    if not config.kg_context_enabled or not config.knowledge_graph_path.exists():
        return None
    query_values = [
        str(signal.get("title") or ""),
        str(signal.get("app") or ""),
        str(signal.get("workspace") or ""),
        str(signal.get("active_file") or ""),
        str(signal.get("screen_text") or ""),
        str(signal.get("typing_context") or ""),
        " ".join(str(x) for x in signal.get("concepts", []) or []),
    ]
    query_tokens = set(_extract_concepts(query_values))
    if not query_tokens:
        return None
    try:
        graph = json.loads(config.knowledge_graph_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    if not isinstance(nodes, list):
        return None

    best: dict[str, Any] | None = None
    best_score = 0.0
    for node in nodes:
        if not isinstance(node, dict):
            continue
        score, matched = _score_kg_node(query_tokens, node)
        if score > best_score:
            best_score = score
            best = {
                "node_id": node.get("id"),
                "path": node.get("path"),
                "title": node.get("title"),
                "type": node.get("type"),
                "project": _clean_kg_label(node.get("project")),
                "area": _clean_kg_label(node.get("area")),
                "task": node.get("title") or node.get("path"),
                "activity": _activity_from_node(node),
                "concepts": _node_concepts(node),
                "matched_terms": sorted(matched)[:12],
                "score": round(score, 3),
            }
    if not best or best_score < config.kg_context_min_score:
        return None
    return best


def _score_kg_node(query_tokens: set[str], node: dict[str, Any]) -> tuple[float, set[str]]:
    node_tokens = set(_node_concepts(node))
    if not node_tokens:
        return 0.0, set()
    matched = query_tokens & node_tokens
    if not matched:
        return 0.0, set()
    score = len(matched) / max(len(query_tokens), 1)
    title_tokens = set(_extract_concepts([str(node.get("title") or "")]))
    tag_tokens = set(_extract_concepts([str(x) for x in node.get("tags", []) or []]))
    axis_tokens = set(_extract_concepts([str(x) for x in node.get("narrative_axis", []) or []]))
    if matched & title_tokens:
        score += 0.15
    if matched & tag_tokens:
        score += 0.1
    if matched & axis_tokens:
        score += 0.1
    salience = str(node.get("salience") or "").lower()
    if salience == "high":
        score += 0.05
    elif salience == "medium":
        score += 0.025
    return min(score, 1.0), matched


def _node_concepts(node: dict[str, Any]) -> list[str]:
    values: list[str] = [
        str(node.get("title") or ""),
        str(node.get("path") or ""),
        str(node.get("project") or ""),
        str(node.get("area") or ""),
    ]
    values.extend(str(x) for x in node.get("tags", []) or [])
    values.extend(str(x) for x in node.get("narrative_axis", []) or [])
    return _extract_concepts(values)


def _clean_kg_label(value: object) -> str:
    label = str(value or "").strip()
    if not label or label.lower() in {"unknown", "no project", "no area", "none"}:
        return "unclassified"
    return label


def _activity_from_node(node: dict[str, Any]) -> str:
    node_type = str(node.get("type") or "").lower()
    path = str(node.get("path") or "").lower()
    tags = " ".join(str(x).lower() for x in node.get("tags", []) or [])
    if "project" in path or node_type == "project":
        return "project_work"
    if "research" in tags or "paper" in tags:
        return "research"
    if "software" in tags or "development" in tags or "coding" in tags:
        return "coding"
    if "ai-chat-summary" in node_type:
        return "knowledge_review"
    return "knowledge_work"


def _context_importance(context: dict[str, Any]) -> float:
    confidence = float(context.get("confidence") or 0)
    event_count = int(context.get("event_count") or 0)
    concepts = context.get("dominant_concepts") or []
    score = confidence * 0.65
    score += min(event_count / 20, 0.15)
    score += min(len(concepts) / 20, 0.1)
    if context.get("active_project") and context.get("active_project") not in {"unknown", "unclassified"}:
        score += 0.05
    if context.get("activity_type") in {"coding", "writing", "research"}:
        score += 0.05
    return min(score, 1.0)


def _latest_event(events: list[dict[str, Any]], source: str, event_type: str) -> dict[str, Any] | None:
    for event in reversed(events):
        if event.get("source") == source and event.get("event_type") == event_type:
            return event
    return None


def _latest_source(events: list[dict[str, Any]], source: str) -> dict[str, Any] | None:
    for event in reversed(events):
        if event.get("source") == source:
            return event
    return None


def _extract_concepts(values: list[str]) -> list[str]:
    text = " ".join(v for v in values if v)
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}|[가-힣]{2,}", text)
    stop = {"the", "and", "for", "with", "http", "https", "www", "com"}
    result: list[str] = []
    for word in words:
        normalized = word.strip("_-").lower()
        if normalized and normalized not in stop and normalized not in result:
            result.append(normalized)
    return result


GENERAL_ACTIVITY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("sleeping", ("sleep", "asleep", "bedtime", "수면", "잠", "자는")),
    ("resting", ("rest", "relax", "break", "pause", "휴식", "쉬는", "쉼")),
    ("eating_or_drinking", ("eat", "meal", "lunch", "dinner", "breakfast", "coffee", "drink", "식사", "먹", "커피", "음료")),
    ("cooking", ("cook", "recipe", "kitchen", "요리", "레시피", "주방")),
    ("exercise", ("exercise", "workout", "fitness", "running", "stretch", "운동", "헬스", "러닝", "스트레칭")),
    ("personal_care", ("shower", "wash", "brush", "personal care", "샤워", "세면", "양치")),
    ("household_chore", ("cleaning", "laundry", "dishes", "chores", "청소", "빨래", "설거지", "집안일")),
    ("gaming", ("game", "steam", "gaming", "게임")),
    ("media_consumption", ("youtube", "netflix", "video", "movie", "podcast", "watch", "유튜브", "넷플릭스", "영상", "영화")),
    ("socializing", ("social", "party", "friend", "family", "대화", "친구", "가족", "모임")),
    ("meeting", ("zoom", "google meet", "teams", "meeting", "conference", "회의", "미팅")),
    ("communication", ("gmail", "mail", "email", "slack", "discord", "kakao", "telegram", "message", "chat", "메일", "메시지", "채팅")),
    ("testing", ("pytest", "unit test", "test failed", "test pass", "테스트", "검증")),
    ("debugging", ("traceback", "exception", "error", "debug", "bug", "fix", "오류", "에러", "디버그", "수정")),
    ("coding", ("code", "vscode", "visual studio code", ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".cpp", "terminal", "git", "코드", "개발", "구현")),
    ("writing", ("obsidian", ".md", "docs", "document", "markdown", "note", "노트", "문서", "작성", "정리")),
    ("reading", ("pdf", "book", "kindle", "reader", "read", "paper", "책", "독서", "논문")),
    ("research", ("chrome", "firefox", "browser", "google", "search", "scholar", "wikipedia", "검색", "조사", "자료")),
    ("planning", ("calendar", "todo", "plan", "schedule", "roadmap", "계획", "일정", "할일")),
    ("file_management", ("file manager", "nautilus", "explorer", "folder", "download", "파일", "폴더", "다운로드")),
    ("system_configuration", ("settings", "preferences", "config", "configuration", "환경설정", "설정")),
    ("desk_work", ("spreadsheet", "sheet", "slides", "office", "workspace", "업무")),
    ("browsing", ("browser", "chrome", "firefox", "web", "웹")),
]

KG_ACTIVITY_FALLBACKS = {"knowledge_work", "knowledge_review", "project_work", "desktop", "unknown", "unclassified", ""}
LIFESTYLE_CAMERA_ACTIVITIES = {
    "away",
    "break",
    "cooking",
    "eating_or_drinking",
    "entertainment",
    "exercise",
    "gaming",
    "household_chore",
    "media_consumption",
    "personal_care",
    "phone_use",
    "resting",
    "sleeping",
    "socializing",
}


def _infer_activity_type(
    app: str,
    title: str,
    active_file: str,
    *,
    screen_text: str = "",
    typing_text: str = "",
    camera_text: str = "",
    camera_confidence: float = 0.0,
    typing_recent: bool = False,
) -> str:
    typing_activity = _activity_from_text(typing_text)
    if typing_recent and typing_activity != "desktop":
        return typing_activity
    window_activity = _activity_from_text(" ".join([app, title, active_file]))
    camera_activity = _activity_from_camera_text(camera_text)
    if (
        camera_activity in LIFESTYLE_CAMERA_ACTIVITIES
        and camera_confidence >= 0.75
        and not typing_recent
    ):
        return camera_activity
    if window_activity == "coding":
        return window_activity
    screen_activity = _activity_from_text(screen_text)
    if screen_activity != "desktop":
        return screen_activity
    if camera_activity != "desktop" and (
        window_activity in {"desktop", "unknown", "unclassified"}
        or camera_activity in LIFESTYLE_CAMERA_ACTIVITIES
        or camera_confidence >= 0.75
    ):
        return camera_activity
    if window_activity != "desktop":
        return window_activity
    if typing_activity != "desktop":
        return typing_activity
    if camera_activity != "desktop":
        return camera_activity
    return "desktop"


def _activity_from_text(value: str) -> str:
    blob = value.lower()
    if not blob.strip():
        return "desktop"
    best_activity = "desktop"
    best_score = 0
    for activity, keywords in GENERAL_ACTIVITY_KEYWORDS:
        score = sum(1 for keyword in keywords if _keyword_matches(blob, keyword))
        if score > best_score:
            best_score = score
            best_activity = activity
    if best_score > 0:
        return best_activity
    return "desktop"


def _activity_from_camera_text(value: str) -> str:
    text = value.strip().lower()
    if not text:
        return "desktop"
    first_token = text.split(None, 1)[0]
    allowed = {activity for activity, _ in GENERAL_ACTIVITY_KEYWORDS} | LIFESTYLE_CAMERA_ACTIVITIES
    if first_token in allowed:
        return first_token
    return _activity_from_text(value)


def _keyword_matches(blob: str, keyword: str) -> bool:
    kw = keyword.strip().lower()
    if not kw:
        return False
    if any("\uac00" <= ch <= "\ud7a3" for ch in kw):
        return kw in blob
    if kw.startswith("."):
        return kw in blob
    if re.fullmatch(r"[a-z0-9]+(?: [a-z0-9]+)*", kw):
        pattern = r"(?<![a-z0-9])" + re.escape(kw).replace(r"\ ", r"\s+") + r"(?![a-z0-9])"
        return re.search(pattern, blob) is not None
    return kw in blob


def _input_recent_for_activity(event: dict[str, Any] | None, config: ContextKernelConfig) -> bool:
    if not event:
        return False
    if not (event.get("typing_summary") or event.get("typing_excerpt")):
        return False
    if bool(event.get("attention_active")):
        return True
    try:
        age_seconds = float(event.get("last_input_age_seconds"))
    except (TypeError, ValueError):
        return False
    max_age = float(getattr(config, "input_typing_activity_update_seconds", 30.0) or 30.0)
    return age_seconds <= max_age


def _merge_activity_type(local_activity: str, kg_activity: str) -> str:
    local = (local_activity or "").strip() or "desktop"
    kg = (kg_activity or "").strip() or "unclassified"
    if local not in {"desktop", "unknown", "unclassified"}:
        return local
    if kg not in KG_ACTIVITY_FALLBACKS:
        return kg
    if kg in {"knowledge_review", "knowledge_work", "project_work"}:
        return kg
    return "unclassified"


def _prefer_final_context_label(value: object, fallback: str) -> str:
    label = str(value or "").strip()
    if not label or label.lower() in {"unknown", "unclassified", "none", "no project", "no area"}:
        return fallback or "unclassified"
    return label


def _project_from_path(path: str) -> str:
    if not path:
        return ""
    parts = Path(path).parts
    for marker in ("ws", "src"):
        if marker in parts:
            idx = parts.index(marker)
            if idx + 1 < len(parts):
                return parts[idx + 1]
    return ""


def _input_summary(event: dict[str, Any] | None) -> dict[str, Any]:
    if not event:
        return {"available": False}
    keys = [
        "idle_ms",
        "key_events",
        "mouse_button_events",
        "mouse_motion_events",
        "sample_seconds",
        "typing_context_collected",
        "typing_summary",
        "typing_capture_method",
        "typing_text_status",
        "input_method",
        "char_count",
        "masked_spans_count",
        "typing_scope",
        "typing_block_id",
        "typing_block_status",
        "typing_block_summary",
        "typing_episode_summary",
        "typing_tail",
        "typing_burst_count",
        "typing_block_age_seconds",
        "typing_block_idle_seconds",
        "typing_block_char_count",
        "attention_active",
        "continuous_input",
        "last_input_age_seconds",
        "attention_hold_seconds",
    ]
    return {key: event.get(key) for key in keys if key in event} | {"available": True}


def _camera_summary(
    status_event: dict[str, Any] | None,
    activity_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not status_event and not activity_event:
        return {"available": False}
    devices = (status_event or {}).get("devices") or []
    busy = [d for d in devices if isinstance(d, dict) and d.get("busy")]
    summary = {"available": True, "device_count": len(devices), "busy_count": len(busy)}
    camera_activity = camera_context_signal(activity_event)
    if camera_activity:
        summary["activity"] = camera_activity
    return summary


def _screen_text_from_events(
    screen_event: dict[str, Any] | None,
    activitywatch_event: dict[str, Any] | None,
) -> tuple[str, str]:
    candidates = [screen_event or {}, activitywatch_event or {}]
    for event in candidates:
        summary = str(event.get("visible_text_summary") or event.get("summary") or "").strip()
        excerpt = str(
            event.get("visible_text_excerpt")
            or event.get("visible_text")
            or event.get("page_content")
            or event.get("selected_text")
            or event.get("text")
            or ""
        ).strip()
        if summary or excerpt:
            return summary or summarize_evidence_text(excerpt), excerpt
    return "", ""


def _context_evidence_sources(
    *,
    latest_window: dict[str, Any] | None,
    latest_aw: dict[str, Any] | None,
    latest_screen: dict[str, Any] | None,
    latest_input: dict[str, Any] | None,
    latest_camera_activity: dict[str, Any] | None = None,
    kg_match: dict[str, Any] | None,
) -> list[str]:
    sources: list[str] = []
    if latest_window:
        sources.append("active_window")
    if latest_aw:
        sources.append("activitywatch")
    if latest_screen or _screen_text_from_events(None, latest_aw)[0]:
        sources.append("screen_text")
    if latest_input and (latest_input.get("typing_summary") or latest_input.get("typing_excerpt")):
        sources.append("typing_context")
    if latest_input and (
        latest_input.get("attention_active")
        or int(latest_input.get("key_events") or 0) > 0
        or int(latest_input.get("mouse_button_events") or 0) > 0
        or int(latest_input.get("mouse_motion_events") or 0) > 0
    ):
        sources.append("interaction")
    if camera_context_signal(latest_camera_activity):
        sources.append("camera_activity")
    if kg_match:
        sources.append("knowledge_graph")
    return sources


def _trim_text(value: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", value or "").strip()
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def summarize_evidence_text(value: str, *, max_terms: int = 16) -> str:
    text = _trim_text(value, 1000)
    terms = _extract_concepts([text])[:max_terms]
    if not terms:
        return ""
    return " ".join(terms)


def summarize_typing_text(value: str, *, max_chars: int = 180, max_terms: int = 16) -> str:
    text = _trim_text(value, max_chars)
    if not text:
        return ""
    if re.search(r"[가-힣]", text):
        return text
    return summarize_evidence_text(text, max_terms=max_terms)


def _llm_refine_context(
    context: dict[str, Any],
    events: list[dict[str, Any]],
    config: ContextKernelConfig,
    provider: LLMProvider,
) -> dict[str, Any]:
    evidence_payload = build_llm_context_payload(context, events, config)
    prompt = f"""You infer the user's current desktop work context.

Return ONLY compact JSON with these keys:
active_project, active_area, active_task, activity_type, dominant_concepts,
interruption_tolerance, confidence, summary, suggested_actions,
event_boundary_prediction.

Do not include secrets, credentials, raw keys, or private tokens.
Use project/area/task labels from knowledge_graph_candidate when the evidence
supports them. If the evidence is weak, use "unclassified".

Rule-based draft:
{json.dumps(context, ensure_ascii=False, indent=2)}

Masked evidence bundle:
{json.dumps(evidence_payload, ensure_ascii=False, indent=2)}
"""
    raw = provider.complete(prompt)
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return sanitize_payload(data, config)


def build_llm_context_payload(
    context: dict[str, Any],
    events: list[dict[str, Any]],
    config: ContextKernelConfig,
) -> dict[str, Any]:
    latest_window = _latest_event(events, "desktop", "active_window") or {}
    latest_aw = _latest_source(events, "activitywatch") or {}
    latest_input = _latest_source(events, "input") or {}
    latest_screen = _latest_source(events, "screen_text") or {}
    latest_camera_activity = _latest_event(events, "camera", "activity_classification")
    screen_summary, screen_excerpt = _screen_text_from_events(latest_screen, latest_aw)
    typing_excerpt = str(latest_input.get("typing_excerpt") or "")
    typing_summary = str(latest_input.get("typing_summary") or "")
    payload = {
        "current_signal": {
            "app": context.get("app") or latest_window.get("app") or latest_aw.get("app"),
            "window_title": context.get("window_title") or latest_window.get("title") or latest_aw.get("title"),
            "workspace": context.get("workspace") or latest_aw.get("project"),
            "active_file": context.get("active_file") or latest_aw.get("file"),
            "evidence_sources": context.get("evidence_sources") or [],
        },
        "visible_text": {
            "summary": screen_summary,
            "excerpt": _trim_text(screen_excerpt, config.screen_text_max_excerpt_chars),
        },
        "typing_context": {
            "summary": typing_summary,
            "excerpt": _trim_text(typing_excerpt, config.input_max_excerpt_chars),
            "masked_spans_count": latest_input.get("masked_spans_count", 0),
            "raw_typing_stored": bool(latest_input.get("raw_typing_stored", False)),
        },
        "camera_activity": camera_context_signal(latest_camera_activity),
        "vlm_final_context": camera_final_context_signal(latest_camera_activity),
        "knowledge_graph_candidate": context.get("kg_match"),
        "recent_event_types": [
            {
                "source": event.get("source"),
                "event_type": event.get("event_type"),
                "timestamp": event.get("timestamp"),
            }
            for event in events[-20:]
        ],
        "required_output": {
            "activity_type": "string",
            "active_project": "KG project label or unclassified",
            "active_area": "KG area label or unclassified",
            "active_task": "KG node title or concise task",
            "dominant_concepts": "list",
            "confidence": "0..1",
            "event_boundary_prediction": "same_event | boundary_likely",
        },
    }
    return sanitize_payload(payload, config)


def _run_text(args: list[str], *, timeout: float = 1.5, env: dict[str, str] | None = None) -> str | None:
    try:
        completed = subprocess.run(
            args,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 and not completed.stdout:
        return None
    return completed.stdout


def dump_yaml(data: dict[str, Any]) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
