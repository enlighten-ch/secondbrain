"""CLI entry point for secondbrain-agent."""

from __future__ import annotations

import json
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import click
import yaml
from dotenv import load_dotenv

from secondbrain_agent.camera_activity import (
    CameraActivityClassifier,
    CameraActivityContext,
    ClaudeVisionProvider,
    ImageInput,
    OllamaVisionProvider as CameraOllamaVisionProvider,
    OpenAICompatibleVisionProvider,
)
from secondbrain_agent.camera_monitor import (
    CameraMonitorState,
    monitor_state_json,
    render_camera_monitor_html,
)
from secondbrain_agent.event_bus import EventBusConfig, EvaluationEventBus
from secondbrain_agent.action_extractor import ActionItemExtractor
from secondbrain_agent.browser_service import BrowserActionService, BrowserServiceConfig
from secondbrain_agent.classifier import Classifier
from secondbrain_agent.context_kernel import (
    XInputWorkingMemory,
    collect_snapshot as collect_context_snapshot,
    compose_keyboard_sequence,
    config_from_mapping as context_kernel_config_from_mapping,
    context_segment_signature,
    dump_yaml as dump_context_yaml,
    encode_current_context,
    infer_current_context,
    logging_allowed as context_logging_allowed,
    persist_context_segment,
    read_current_context,
    read_events as read_context_events,
    read_state as read_context_state,
    set_logging_enabled as set_context_logging_enabled,
    should_close_segment,
    start_context_segment,
    summarize_typing_text,
    update_runtime_state as update_context_runtime_state,
    update_context_segment,
    write_raw_event_buffer as write_context_raw_buffer,
    write_events as write_context_events,
)
from secondbrain_agent.gmail_export import (
    FetchResult,
    config_from_mapping as gmail_export_config_from_mapping,
    fetch_latest_export,
    open_export_link,
    register_downloaded_zip,
)
from secondbrain_agent.importers import chatgpt as chatgpt_importer
from secondbrain_agent.importers import claude as claude_importer
from secondbrain_agent.llm import (
    AnthropicProvider,
    LLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
)
from secondbrain_agent.link_evaluator import (
    evaluate_edge_deterministic,
    evaluate_edge_with_llm,
    evaluation_progress_events,
    merge_latest_evaluations_into_snapshot,
    read_semantic_edge_events,
    resolve_edge_notes,
    write_evaluation_events,
    write_link_evaluations,
)
from secondbrain_agent.linker import (
    ALLOWED_RELATIONS,
    DEFAULT_EXCLUDED_DIRS as LINKER_DEFAULT_EXCLUDED_DIRS,
    DEFAULT_TARGET_DIRS as LINKER_DEFAULT_TARGET_DIRS,
    RepresentationCache,
    apply_link_feedback as apply_semantic_link_feedback,
    apply_obsidian_links,
    link_note,
    mark_linking_completed,
    note_linking_completed,
    project_graph_links_to_obsidian,
    target_note_paths as linker_target_note_paths,
    write_graph_events,
    write_knowledge_graph_snapshot,
    write_link_candidates,
    write_link_review_dashboard,
)
from secondbrain_agent.domain_linking import (
    apply_feedback as apply_category_feedback,
    apply_link_decision,
    apply_policy as apply_classification_policy,
    backfill_linker_metadata_fields,
    axes_from_config,
    build_domain_catalog,
    candidate_summary_notes,
    classify_note,
    read_note,
    read_feedback_context,
    review_categories as write_category_review,
    review_policy as write_policy_review,
    sync_axis_fields_from_links,
    target_markdown_notes,
    write_category_candidates,
    write_decision_log,
)
from secondbrain_agent.manifest import ImportManifest
from secondbrain_agent.models import Conversation
from secondbrain_agent.obsidian_writer import (
    conversation_filename,
    safe_filename,
    update_raw_note_needs_review,
    update_raw_note_processed,
    write_note,
)
from secondbrain_agent.privacy import PrivacyFilter, write_needs_review_note
from secondbrain_agent.raw_notes import find_unprocessed_raw_chat_notes
from secondbrain_agent.report import ProcessingReport, _default_next_actions, write_report
from secondbrain_agent.skill_registry import SkillRegistry
from secondbrain_agent.summarizer import (
    summarize_conversation_with_metadata,
    summary_note_filename,
    write_summary_note,
)
from secondbrain_agent.secondbrain import (
    config_from_mapping as secondbrain_config_from_mapping,
    is_fetch_due,
    next_fetch_due_at,
    now_iso as secondbrain_now_iso,
    read_status as read_secondbrain_status,
    update_status as update_secondbrain_status,
)
from secondbrain_agent.permanent_candidate import (
    PermanentCandidateGenerator,
    is_permanent_candidate,
    write_candidate_note,
)
from secondbrain_agent.synthesizer import KnowledgeSynthesizer, write_synthesis_note
from secondbrain_agent.vault_search import VaultSearch


class _LazyLLMProvider(LLMProvider):
    def __init__(self, factory) -> None:
        self._factory = factory
        self._provider: LLMProvider | None = None

    def complete(self, prompt: str) -> str:
        if self._provider is None:
            self._provider = self._factory()
        return self._provider.complete(prompt)


@dataclass(frozen=True)
class ProcessTarget:
    conv: Conversation
    raw_note_path: Path | None
    source_file: Path | None


def _load_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise click.ClickException(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_config_path(config_path: str) -> Path:
    path = Path(config_path).expanduser()
    if path.is_absolute():
        return path
    return Path.cwd() / path


def _load_environment(config_path: Path) -> None:
    load_dotenv(dotenv_path=config_path.parent / ".env")
    load_dotenv()


def _detect_format(path: Path) -> Optional[str]:
    """Return 'chatgpt', 'claude', or None for unrecognized files."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, list) or not data:
        return None
    first = data[0]
    if isinstance(first, dict):
        if "mapping" in first:
            return "chatgpt"
        if "chat_messages" in first:
            return "claude"
    return None


def _find_export_files(imports_dir: Path) -> list[tuple[Path, str]]:
    results = []
    for f in sorted(imports_dir.rglob("*.json")):
        if not f.is_file():
            continue
        fmt = _detect_format(f)
        if fmt:
            results.append((f, fmt))
    return results


def _display_export_path(path: Path, imports_dir: Path) -> str:
    try:
        return str(path.relative_to(imports_dir))
    except ValueError:
        return path.name


def _parse_export(path: Path, fmt: str):
    if fmt == "chatgpt":
        return chatgpt_importer.parse_export(path)
    return claude_importer.parse_export(path)


def _find_process_targets(
    raw_notes_dir: Path,
    limit: int | None = None,
) -> list[ProcessTarget]:
    raw_notes = find_unprocessed_raw_chat_notes(raw_notes_dir, limit=limit)
    return [
        ProcessTarget(
            conv=note.conversation,
            raw_note_path=note.path,
            source_file=note.path,
        )
        for note in raw_notes
    ]


def _required(cfg: dict, key: str, context: str):
    if key not in cfg or cfg.get(key) is None:
        raise click.ClickException(
            f"Missing required config value: {context}.{key}. "
            "Add it to config.yaml."
        )
    return cfg[key]


def _required_int(cfg: dict, key: str, context: str) -> int:
    value = _required(cfg, key, context)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(
            f"Invalid integer config value: {context}.{key}={value!r}"
        ) from exc


def _required_float(cfg: dict, key: str, context: str) -> float:
    value = _required(cfg, key, context)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(
            f"Invalid float config value: {context}.{key}={value!r}"
        ) from exc


def _required_list(cfg: dict, key: str, context: str) -> list:
    value = _required(cfg, key, context)
    if not isinstance(value, list):
        raise click.ClickException(
            f"Invalid list config value: {context}.{key} must be a list."
        )
    return value


def _llm_config(cfg: dict) -> dict:
    return cfg.get("llm", {}) or {}


def _llm_provider_name(cfg: dict) -> str:
    return str(_required(_llm_config(cfg), "provider", "llm")).lower()


def _llm_model_name(cfg: dict) -> str:
    llm_cfg = _llm_config(cfg)
    return str(_required(llm_cfg, "model", "llm"))


def _llm_max_output_tokens(llm_cfg: dict) -> int:
    if "max_tokens" in llm_cfg and "max_output_tokens" not in llm_cfg:
        raise click.ClickException(
            "Missing required config value: llm.max_output_tokens. "
            "Rename llm.max_tokens to llm.max_output_tokens in config.yaml."
        )
    return _required_int(llm_cfg, "max_output_tokens", "llm")


def _build_llm_provider(cfg: dict) -> LLMProvider:
    llm_cfg = _llm_config(cfg)
    return _build_llm_provider_from_config(llm_cfg, "llm")


def _build_llm_provider_from_config(llm_cfg: dict, context: str) -> LLMProvider:
    provider_name = str(_required(llm_cfg, "provider", context)).lower()
    max_output_tokens = _llm_max_output_tokens(llm_cfg)
    if provider_name == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise click.ClickException("OPENAI_API_KEY not set. Add it to .env or environment.")
        return OpenAIProvider(
            api_key=api_key,
            model=str(_required(llm_cfg, "model", context)),
            max_output_tokens=max_output_tokens,
        )

    if provider_name == "ollama":
        return OllamaProvider(
            model=str(_required(llm_cfg, "model", context)),
            base_url=str(_required(llm_cfg, "base_url", context)),
            temperature=_required_float(llm_cfg, "temperature", context),
            num_ctx=_required_int(llm_cfg, "num_ctx", context),
            timeout_seconds=_required_int(llm_cfg, "timeout_seconds", context),
            max_output_tokens=max_output_tokens,
        )

    if provider_name in ("remote", "openai-compatible", "openai_compatible"):
        api_key = (
            os.environ.get("REMOTE_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or None
        )
        return OpenAICompatibleProvider(
            model=str(_required(llm_cfg, "model", context)),
            base_url=str(_required(llm_cfg, "base_url", context)),
            api_key=api_key,
            temperature=_required_float(llm_cfg, "temperature", context),
            timeout_seconds=_required_int(llm_cfg, "timeout_seconds", context),
            max_output_tokens=max_output_tokens,
        )

    raise click.ClickException(f"Unsupported LLM provider: {provider_name}")


def _build_anthropic_provider(cfg: dict) -> LLMProvider:
    classification_cfg = cfg.get("classification", {}) or {}
    escalation_cfg = _required(classification_cfg, "escalation", "classification")
    if not isinstance(escalation_cfg, dict):
        raise click.ClickException("Invalid config value: classification.escalation must be a map.")
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise click.ClickException(
            "ANTHROPIC_API_KEY not set. Add it to .env or environment."
        )
    return AnthropicProvider(
        api_key=api_key,
        model=str(_required(escalation_cfg, "model", "classification.escalation")),
        timeout_seconds=_required_int(
            escalation_cfg,
            "timeout_seconds",
            "classification.escalation",
        ),
        max_output_tokens=_required_int(
            escalation_cfg,
            "max_output_tokens",
            "classification.escalation",
        ),
    )


def _build_camera_vlm_provider_from_llm_config(cfg: dict):
    """Build image-capable provider from the existing llm config.

    The user's remote Mistral setup is OpenAI-compatible, so image input is sent
    through the same base_url/model with multimodal chat-completions content.
    """
    llm_cfg = _llm_config(cfg)
    provider_name = str(_required(llm_cfg, "provider", "llm")).lower()
    max_output_tokens = _llm_max_output_tokens(llm_cfg)
    if provider_name in ("remote", "openai-compatible", "openai_compatible"):
        api_key = (
            os.environ.get("REMOTE_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or None
        )
        return OpenAICompatibleVisionProvider(
            model=str(_required(llm_cfg, "model", "llm")),
            base_url=str(_required(llm_cfg, "base_url", "llm")),
            api_key=api_key,
            temperature=_required_float(llm_cfg, "temperature", "llm"),
            timeout_seconds=_required_int(llm_cfg, "timeout_seconds", "llm"),
            max_output_tokens=max_output_tokens,
        )
    if provider_name == "ollama":
        return CameraOllamaVisionProvider(
            model=str(_required(llm_cfg, "model", "llm")),
            base_url=str(_required(llm_cfg, "base_url", "llm")),
            timeout_seconds=_required_int(llm_cfg, "timeout_seconds", "llm"),
            max_output_tokens=max_output_tokens,
        )
    raise click.ClickException(
        "camera-classify-once requires llm.provider to be remote/openai_compatible "
        "or ollama with a vision-capable model."
    )


def _classification_paths(cfg: dict) -> tuple[Path, dict, Path, Path]:
    vault_path = Path(cfg["obsidian"]["vault_path"])
    classification_cfg = cfg.get("classification", {}) or {}
    classification_dir = vault_path / str(
        _required(classification_cfg, "classification_dir", "classification")
    )
    candidates_dir = vault_path / str(
        _required(classification_cfg, "category_candidates_dir", "classification")
    )
    return vault_path, classification_cfg, classification_dir, candidates_dir


def _classification_thresholds(classification_cfg: dict) -> dict:
    thresholds = _required(classification_cfg, "thresholds", "classification")
    if not isinstance(thresholds, dict):
        raise click.ClickException("Invalid config value: classification.thresholds must be a map.")
    return {
        "remote_auto_link": _required_float(thresholds, "remote_auto_link", "classification.thresholds"),
        "remote_escalate_min": _required_float(thresholds, "remote_escalate_min", "classification.thresholds"),
        "claude_auto_link": _required_float(thresholds, "claude_auto_link", "classification.thresholds"),
        "claude_candidate": _required_float(thresholds, "claude_candidate", "classification.thresholds"),
    }


def _print_run_settings(
    ctx: click.Context,
    command_name: str,
    settings: dict[str, object],
) -> None:
    lines = [
        "Settings:",
        f"  command: {command_name}",
        f"  config: {ctx.obj.get('config_path', 'config.yaml')}",
    ]
    for key, value in settings.items():
        lines.append(f"  {key}: {value}")
    click.echo("\n".join(lines))
    click.echo()


def _llm_settings(cfg: dict) -> dict[str, object]:
    llm_cfg = _llm_config(cfg)
    settings: dict[str, object] = {
        "llm.provider": llm_cfg.get("provider", "(unset)"),
        "llm.model": llm_cfg.get("model", "(unset)"),
    }
    for key in ("base_url", "temperature", "timeout_seconds", "max_output_tokens"):
        if key in llm_cfg:
            settings[f"llm.{key}"] = llm_cfg.get(key)
    return settings


def _classification_settings(classification_cfg: dict) -> dict[str, object]:
    settings: dict[str, object] = {
        "classification.axes": ", ".join(
            axis.key for axis in axes_from_config(classification_cfg)
        ),
    }
    thresholds = classification_cfg.get("thresholds")
    if isinstance(thresholds, dict):
        settings["classification.thresholds"] = ", ".join(
            f"{key}={value}" for key, value in sorted(thresholds.items())
        )
    return settings


def _classification_escalation_settings(classification_cfg: dict) -> dict[str, object]:
    escalation = classification_cfg.get("escalation")
    if not isinstance(escalation, dict):
        return {}
    return {
        "classification.escalation": (
            f"enabled={escalation.get('enabled')}, "
            f"provider={escalation.get('provider', 'claude')}, "
            f"model={escalation.get('model', '(unset)')}"
        )
    }


def _linker_config(cfg: dict) -> dict:
    linker_cfg = cfg.get("linker", {}) or {}
    if not isinstance(linker_cfg, dict):
        raise click.ClickException("Invalid config value: linker must be a map.")
    return linker_cfg


def _linker_paths(cfg: dict) -> tuple[Path, dict, Path, Path, Path]:
    vault_path = Path(cfg["obsidian"]["vault_path"])
    linker_cfg = _linker_config(cfg)
    graph_dir = vault_path / str(linker_cfg.get("graph_dir", "_Agent/Graph"))
    candidates_dir = vault_path / str(
        linker_cfg.get("link_candidates_dir", "00_Inbox/Link_Candidates")
    )
    reviews_dir = vault_path / str(linker_cfg.get("reviews_dir", "_Agent/Reviews"))
    return vault_path, linker_cfg, graph_dir, candidates_dir, reviews_dir


def _linker_thresholds(linker_cfg: dict) -> dict[str, float]:
    thresholds = linker_cfg.get("thresholds") or {}
    if not isinstance(thresholds, dict):
        raise click.ClickException("Invalid config value: linker.thresholds must be a map.")
    return {
        "auto_link_threshold": float(thresholds.get("auto_link", 0.82)),
        "candidate_threshold": float(thresholds.get("candidate", 0.60)),
    }


def _linker_target_dirs(cfg: dict, linker_cfg: dict) -> list[str]:
    values = linker_cfg.get("target_dirs")
    if values is None:
        classification = cfg.get("classification", {}) or {}
        values = classification.get("target_dirs") or LINKER_DEFAULT_TARGET_DIRS
        classification_axes = classification.get("axes") or []
        if isinstance(classification_axes, list):
            axis_dirs = [
                str(axis.get("target_dir") or "")
                for axis in classification_axes
                if isinstance(axis, dict) and axis.get("target_dir")
            ]
            values = [*values, *axis_dirs]
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise click.ClickException("Invalid config value: linker.target_dirs must be a list.")
    return list(dict.fromkeys(str(value) for value in values if str(value).strip()))


def _linker_excluded_dirs(linker_cfg: dict) -> list[str]:
    values = linker_cfg.get("excluded_dirs", LINKER_DEFAULT_EXCLUDED_DIRS)
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise click.ClickException("Invalid config value: linker.excluded_dirs must be a list.")
    return [str(value) for value in values]


def _linker_allowed_relations(linker_cfg: dict) -> list[str]:
    values = linker_cfg.get("allowed_relations", sorted(ALLOWED_RELATIONS))
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise click.ClickException("Invalid config value: linker.allowed_relations must be a list.")
    return [str(value) for value in values]


def _linker_cache_max_bytes(linker_cfg: dict) -> int:
    value = linker_cfg.get("representation_cache_max_mb", 64)
    try:
        mb = float(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(
            "Invalid config value: linker.representation_cache_max_mb must be a number."
        ) from exc
    if mb <= 0:
        return 0
    return int(mb * 1024 * 1024)


def _linker_max_prompt_chars(linker_cfg: dict) -> int | None:
    value = linker_cfg.get("max_prompt_chars")
    if value in (None, ""):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(
            "Invalid config value: linker.max_prompt_chars must be an integer."
        ) from exc
    return parsed if parsed > 0 else None


def _linker_write_obsidian(linker_cfg: dict) -> bool:
    value = linker_cfg.get("write_obsidian", False)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1", "on"}:
            return True
        if normalized in {"false", "no", "0", "off"}:
            return False
    raise click.ClickException("Invalid config value: linker.write_obsidian must be a boolean.")


def _linker_relation_auto_link_thresholds(linker_cfg: dict) -> dict[str, float]:
    values = linker_cfg.get("relation_auto_link_thresholds", {"supports_concept": 0.60})
    if values in (None, ""):
        return {}
    if not isinstance(values, dict):
        raise click.ClickException(
            "Invalid config value: linker.relation_auto_link_thresholds must be a map."
        )
    thresholds: dict[str, float] = {}
    for relation, threshold in values.items():
        try:
            thresholds[str(relation).strip()] = float(threshold)
        except (TypeError, ValueError) as exc:
            raise click.ClickException(
                "Invalid config value: linker.relation_auto_link_thresholds values must be numbers."
            ) from exc
    return thresholds


def _linker_relation_auto_link_default_threshold(linker_cfg: dict) -> float | None:
    value = linker_cfg.get("relation_auto_link_default_threshold")
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(
            "Invalid config value: linker.relation_auto_link_default_threshold must be a number."
        ) from exc


def _linker_relation_auto_link_excluded(linker_cfg: dict) -> list[str]:
    values = linker_cfg.get("relation_auto_link_excluded", ["weak_semantic_similarity"])
    if values in (None, ""):
        return []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise click.ClickException(
            "Invalid config value: linker.relation_auto_link_excluded must be a list."
        )
    return [str(value) for value in values if str(value).strip()]


def _linker_candidates_enabled(linker_cfg: dict) -> bool:
    candidates = linker_cfg.get("candidates") or {}
    if not isinstance(candidates, dict):
        raise click.ClickException("Invalid config value: linker.candidates must be a map.")
    value = candidates.get("enabled", False)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1", "on"}:
            return True
        if normalized in {"false", "no", "0", "off"}:
            return False
    raise click.ClickException("Invalid config value: linker.candidates.enabled must be a boolean.")


def _linker_escalation_config(linker_cfg: dict) -> dict[str, object]:
    escalation = linker_cfg.get("escalation") or {}
    if not isinstance(escalation, dict):
        raise click.ClickException("Invalid config value: linker.escalation must be a map.")
    modes = escalation.get(
        "high_value_linker_modes",
        ["architecture_linking", "decision_chain", "research_synthesis"],
    )
    salience = escalation.get("high_value_salience", ["high", "critical"])
    if isinstance(modes, str):
        modes = [modes]
    if isinstance(salience, str):
        salience = [salience]
    if not isinstance(modes, list):
        raise click.ClickException(
            "Invalid config value: linker.escalation.high_value_linker_modes must be a list."
        )
    if not isinstance(salience, list):
        raise click.ClickException(
            "Invalid config value: linker.escalation.high_value_salience must be a list."
        )
    return {
        "enabled": bool(escalation.get("enabled", False)),
        "on_candidate": bool(escalation.get("on_candidate", True)),
        "candidate_requires_high_value": bool(
            escalation.get("candidate_requires_high_value", False)
        ),
        "on_high_value_no_links": bool(escalation.get("on_high_value_no_links", True)),
        "high_value_linker_modes": [str(value) for value in modes if str(value).strip()],
        "high_value_salience": [str(value) for value in salience if str(value).strip()],
    }


def _linker_settings(linker_cfg: dict) -> dict[str, object]:
    thresholds = _linker_thresholds(linker_cfg)
    cache_max_bytes = _linker_cache_max_bytes(linker_cfg)
    escalation = _linker_escalation_config(linker_cfg)
    relation_thresholds = _linker_relation_auto_link_thresholds(linker_cfg)
    relation_default = _linker_relation_auto_link_default_threshold(linker_cfg)
    relation_excluded = _linker_relation_auto_link_excluded(linker_cfg)
    return {
        "linker.graph_dir": linker_cfg.get("graph_dir", "_Agent/Graph"),
        "linker.link_candidates_dir": linker_cfg.get(
            "link_candidates_dir",
            "00_Inbox/Link_Candidates",
        ),
        "linker.max_candidates": linker_cfg.get("max_candidates", 25),
        "linker.max_prompt_chars": _linker_max_prompt_chars(linker_cfg) or "(none)",
        "linker.representation_cache_max_mb": round(cache_max_bytes / 1024 / 1024, 2),
        "linker.write_obsidian": _linker_write_obsidian(linker_cfg),
        "linker.candidates.enabled": _linker_candidates_enabled(linker_cfg),
        "linker.relation_auto_link_thresholds": ", ".join(
            f"{key}={value:g}" for key, value in relation_thresholds.items()
        ) or "(none)",
        "linker.relation_auto_link_default_threshold": (
            f"{relation_default:g}" if relation_default is not None else "(none)"
        ),
        "linker.relation_auto_link_excluded": ", ".join(relation_excluded) or "(none)",
        "linker.escalation": (
            f"enabled={escalation['enabled']}, "
            f"on_candidate={escalation['on_candidate']}, "
            f"candidate_requires_high_value={escalation['candidate_requires_high_value']}, "
            f"on_high_value_no_links={escalation['on_high_value_no_links']}"
        ),
        "linker.thresholds": ", ".join(
            f"{key}={value}" for key, value in thresholds.items()
        ),
    }


def _evaluator_config(cfg: dict) -> dict:
    evaluator_cfg = cfg.get("evaluator", {}) or {}
    if not isinstance(evaluator_cfg, dict):
        raise click.ClickException("Invalid config value: evaluator must be a map.")
    return evaluator_cfg


def _evaluator_graph_dir(cfg: dict, linker_cfg: dict, evaluator_cfg: dict) -> Path:
    vault_path = Path(cfg["obsidian"]["vault_path"])
    graph_dir = evaluator_cfg.get("graph_dir") or linker_cfg.get("graph_dir", "_Agent/Graph")
    return vault_path / str(graph_dir)


def _evaluator_use_llm(evaluator_cfg: dict) -> bool:
    return _optional_bool(evaluator_cfg.get("use_llm", True), "evaluator.use_llm")


def _evaluator_only_suspicious(evaluator_cfg: dict) -> bool:
    return _optional_bool(evaluator_cfg.get("only_suspicious", False), "evaluator.only_suspicious")


def _evaluator_write_events(evaluator_cfg: dict) -> bool:
    return _optional_bool(evaluator_cfg.get("write_events", True), "evaluator.write_events")


def _evaluator_merge_snapshot(evaluator_cfg: dict) -> bool:
    return _optional_bool(evaluator_cfg.get("merge_snapshot", True), "evaluator.merge_snapshot")


def _evaluator_event_bus_config(evaluator_cfg: dict) -> EventBusConfig:
    event_bus = evaluator_cfg.get("event_bus", {}) or {}
    if not isinstance(event_bus, dict):
        raise click.ClickException("Invalid config value: evaluator.event_bus must be a map.")
    return EventBusConfig(
        enabled=_optional_bool(event_bus.get("enabled", True), "evaluator.event_bus.enabled"),
        host=str(event_bus.get("host", "127.0.0.1")),
        port=int(event_bus.get("port", 8765)),
        topic_path=str(event_bus.get("topic_path", "/events")),
        state_path=str(event_bus.get("state_path", "/state")),
        health_path=str(event_bus.get("health_path", "/health")),
    )


def _evaluator_max_edges(evaluator_cfg: dict) -> int | None:
    value = evaluator_cfg.get("max_edges_per_run")
    if value in (None, ""):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(
            "Invalid config value: evaluator.max_edges_per_run must be an integer."
        ) from exc
    return parsed if parsed > 0 else None


def _evaluator_llm_config(cfg: dict, evaluator_cfg: dict) -> dict:
    override = evaluator_cfg.get("llm")
    if override in (None, ""):
        return dict(_llm_config(cfg))
    if not isinstance(override, dict):
        raise click.ClickException("Invalid config value: evaluator.llm must be a map.")
    merged = dict(_llm_config(cfg))
    merged.update(override)
    return merged


def _build_evaluator_llm_provider(cfg: dict, evaluator_cfg: dict) -> LLMProvider:
    return _build_llm_provider_from_config(
        _evaluator_llm_config(cfg, evaluator_cfg),
        "evaluator.llm",
    )


def _evaluator_settings(cfg: dict, linker_cfg: dict, evaluator_cfg: dict) -> dict[str, object]:
    llm_cfg = _evaluator_llm_config(cfg, evaluator_cfg)
    event_bus = _evaluator_event_bus_config(evaluator_cfg)
    settings: dict[str, object] = {
        "evaluator.graph_dir": str(_evaluator_graph_dir(cfg, linker_cfg, evaluator_cfg)),
        "evaluator.use_llm": _evaluator_use_llm(evaluator_cfg),
        "evaluator.only_suspicious": _evaluator_only_suspicious(evaluator_cfg),
        "evaluator.write_events": _evaluator_write_events(evaluator_cfg),
        "evaluator.merge_snapshot": _evaluator_merge_snapshot(evaluator_cfg),
        "evaluator.max_edges_per_run": _evaluator_max_edges(evaluator_cfg) or "(none)",
        "evaluator.event_bus": (
            f"enabled={event_bus.enabled}, "
            f"url=http://{event_bus.host}:{event_bus.port}{event_bus.topic_path}"
        ),
        "evaluator.llm.provider": llm_cfg.get("provider", "(unset)"),
        "evaluator.llm.model": llm_cfg.get("model", "(unset)"),
    }
    for key in ("base_url", "temperature", "timeout_seconds", "max_output_tokens"):
        if key in llm_cfg:
            settings[f"evaluator.llm.{key}"] = llm_cfg.get(key)
    return settings


def _optional_bool(value: object, context: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1", "on"}:
            return True
        if normalized in {"false", "no", "0", "off"}:
            return False
    raise click.ClickException(f"Invalid config value: {context} must be a boolean.")


def _image_input_from_path(path: Path) -> ImageInput:
    if not path.exists():
        raise click.ClickException(f"Image file not found: {path}")
    data = path.read_bytes()
    if not data:
        raise click.ClickException(f"Image file is empty: {path}")
    media_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    if media_type not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
        raise click.ClickException(
            f"Unsupported image media type for {path}: {media_type}. "
            "Use JPEG, PNG, WEBP, or GIF."
        )
    return ImageInput(
        media_type=media_type,
        data_base64=base64.b64encode(data).decode("ascii"),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def _capture_camera_frame(context_cfg, *, device: str, output_path: Path) -> Path:
    if not shutil.which("fswebcam"):
        raise click.ClickException(
            "fswebcam is required when --image is omitted. Install it or pass --image /path/to/frame.jpg."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "fswebcam",
        "--device",
        device,
        "-r",
        "640x480",
        "--jpeg",
        "70",
        str(output_path),
    ]
    completed = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if completed.returncode != 0:
        raise click.ClickException(f"Camera capture failed: {completed.stderr.strip() or completed.stdout.strip()}")
    if not output_path.exists():
        raise click.ClickException("Camera capture did not create an image file.")
    return output_path


def _camera_context_hint(context_cfg, *, provider: LLMProvider | None = None) -> CameraActivityContext:
    try:
        snapshot_events = collect_context_snapshot(context_cfg, duration_seconds=0)
    except Exception:  # noqa: BLE001 - hint collection must not block image classification.
        snapshot_events = []
    event_payloads = [event.as_dict() for event in snapshot_events]
    recent_events = read_context_events(context_cfg, since_minutes=getattr(context_cfg, "recent_window_minutes", 30))
    latest_recent_by_source: dict[str, dict] = {}
    for event in reversed(recent_events):
        source = str(event.get("source") or "")
        if source in {"input", "screen_text", "activitywatch"} and source not in latest_recent_by_source:
            latest_recent_by_source[source] = event
        if {"input", "screen_text", "activitywatch"} <= set(latest_recent_by_source):
            break
    draft_payloads = [
        payload
        for payload in [*event_payloads, *latest_recent_by_source.values()]
        if not (payload.get("source") == "camera" and payload.get("event_type") == "activity_classification")
    ]
    try:
        fast_context = infer_current_context(
            context_cfg,
            draft_payloads,
            provider=provider,
            persist_current=False,
            persist_memory=False,
        )
    except Exception:  # noqa: BLE001 - VLM input should still get a rule-based draft.
        fast_context = infer_current_context(
            context_cfg,
            draft_payloads,
            provider=None,
            persist_current=False,
            persist_memory=False,
        )
    previous_context = read_current_context(context_cfg) or {}
    app = str(fast_context.get("app") or "")
    title = str(fast_context.get("window_title") or "")
    screen_summary = ""
    typing_summary = ""
    for payload in draft_payloads:
        if payload.get("source") == "desktop" and payload.get("event_type") == "active_window":
            app = app or str(payload.get("app") or "")
            title = title or str(payload.get("title") or "")
        if payload.get("source") == "screen_text" and not screen_summary:
            screen_summary = str(payload.get("visible_text_summary") or "")
        if payload.get("source") == "input" and not typing_summary:
            typing_summary = str(payload.get("typing_summary") or payload.get("typing_excerpt") or "")
    return CameraActivityContext(
        active_app=app,
        window_title=title,
        active_project=_hint_label_with_previous(fast_context.get("active_project"), previous_context.get("active_project")),
        active_area=_hint_label_with_previous(fast_context.get("active_area"), previous_context.get("active_area")),
        active_task=_hint_label_with_previous(fast_context.get("active_task"), previous_context.get("active_task")),
        current_activity_type=str(fast_context.get("activity_type") or ""),
        current_context_confidence=float(fast_context.get("confidence") or 0),
        current_context_importance=float(fast_context.get("importance_score") or 0),
        current_context_encoder=str(fast_context.get("encoder") or "fast_rule_based"),
        current_evidence_sources=[str(x) for x in fast_context.get("evidence_sources", []) or []],
        typing_summary=typing_summary or str(fast_context.get("typing_summary") or ""),
        screen_text_summary=screen_summary or str(fast_context.get("screen_text_summary") or ""),
        current_context_summary=str(fast_context.get("summary") or fast_context.get("active_task") or ""),
        afk=bool(fast_context.get("afk", False)),
        collection_profile=context_cfg.collection_profile,
    )


def _camera_context_hint_with_history(
    context_cfg,
    *,
    previous_results: list[dict],
    context_window_seconds: int,
    provider: LLMProvider | None = None,
) -> CameraActivityContext:
    base = _camera_context_hint(context_cfg, provider=provider)
    return CameraActivityContext(
        active_app=base.active_app,
        window_title=base.window_title,
        active_project=base.active_project,
        active_area=base.active_area,
        active_task=base.active_task,
        current_activity_type=base.current_activity_type,
        current_context_confidence=base.current_context_confidence,
        current_context_importance=base.current_context_importance,
        current_context_encoder=base.current_context_encoder,
        current_evidence_sources=list(base.current_evidence_sources),
        typing_summary=base.typing_summary,
        screen_text_summary=base.screen_text_summary,
        current_context_summary=base.current_context_summary,
        afk=base.afk,
        collection_profile=base.collection_profile,
        previous_results=list(previous_results),
        context_window_seconds=context_window_seconds,
    )


def _hint_label_with_previous(value: object, previous: object) -> str:
    label = str(value or "").strip()
    if label and label.lower() not in {"unknown", "unclassified", "none"}:
        return label
    fallback = str(previous or "").strip()
    return fallback if fallback else label


def _camera_context_hint_payload(hint: CameraActivityContext) -> dict:
    return {
        "active_app": hint.active_app,
        "window_title": hint.window_title,
        "active_project": hint.active_project,
        "active_area": hint.active_area,
        "active_task": hint.active_task,
        "current_activity_type": hint.current_activity_type,
        "current_context_confidence": hint.current_context_confidence,
        "current_context_importance": hint.current_context_importance,
        "current_context_encoder": hint.current_context_encoder,
        "current_evidence_sources": list(hint.current_evidence_sources),
        "context_judgement": {
            "activity_type": hint.current_activity_type,
            "active_project": hint.active_project,
            "active_area": hint.active_area,
            "active_task": hint.active_task,
            "confidence": hint.current_context_confidence,
            "importance_score": hint.current_context_importance,
            "encoder": hint.current_context_encoder,
            "evidence_sources": list(hint.current_evidence_sources),
            "summary": hint.current_context_summary,
        },
        "typing_summary": hint.typing_summary,
        "screen_text_summary": hint.screen_text_summary,
        "current_context_summary": hint.current_context_summary,
        "afk": hint.afk,
        "collection_profile": hint.collection_profile,
        "context_window_seconds": hint.context_window_seconds,
        "previous_result_count": len(hint.previous_results),
    }


@click.group()
@click.option(
    "--config", "config_path", default="config.yaml", show_default=True,
    help="Path to config.yaml",
)
@click.pass_context
def main(ctx: click.Context, config_path: str) -> None:
    """Secondbrain Agent: import AI conversations into Obsidian."""
    resolved_config_path = _resolve_config_path(config_path)
    _load_environment(resolved_config_path)
    cfg = _load_config(resolved_config_path)
    ctx.ensure_object(dict)
    ctx.obj["cfg"] = cfg
    ctx.obj["config_path"] = str(resolved_config_path)


@main.command(name="camera-classify-once")
@click.option(
    "--image",
    "image_path",
    type=click.Path(path_type=Path, exists=False),
    default=None,
    help="Image file to classify. If omitted, capture one frame with fswebcam.",
)
@click.option("--device", default="/dev/video0", show_default=True, help="Camera device used when --image is omitted.")
@click.option("--no-write", is_flag=True, help="Print the result without writing a Context Kernel event.")
@click.option("--no-update-context", is_flag=True, help="Do not refresh current_context.json after writing the event.")
@click.option("--keep-capture", is_flag=True, help="Keep the temporary captured frame when --image is omitted.")
@click.pass_context
def camera_classify_once(
    ctx: click.Context,
    image_path: Path | None,
    device: str,
    no_write: bool,
    no_update_context: bool,
    keep_capture: bool,
) -> None:
    """Classify current camera/image activity with the configured remote vision LLM."""
    cfg = ctx.obj["cfg"]
    config_path = Path(ctx.obj["config_path"])
    context_cfg = context_kernel_config_from_mapping(cfg, base_dir=config_path.parent)
    provider = _build_camera_vlm_provider_from_llm_config(cfg)
    draft_provider = _optional_context_provider(ctx, context_cfg)

    captured_path: Path | None = None
    if image_path is None:
        captured_path = context_cfg.storage_dir / "camera_capture_buffer.jpg"
        image_path = _capture_camera_frame(context_cfg, device=device, output_path=captured_path)
    previous_results = _recent_camera_activity_history(context_cfg)
    context_window_seconds = _adaptive_camera_context_window_seconds(previous_results)
    history = _usable_camera_history_payloads(previous_results) if context_window_seconds else []
    payload = _classify_camera_frame(
        provider=provider,
        context_cfg=context_cfg,
        frame_path=image_path,
        previous_results=history,
        context_window_seconds=context_window_seconds,
        context_hint=_camera_context_hint_with_history(
            context_cfg,
            previous_results=history,
            context_window_seconds=context_window_seconds,
            provider=draft_provider,
        ),
    )

    click.echo(json.dumps(payload, ensure_ascii=False, indent=2))

    if not no_write:
        if not context_logging_allowed(context_cfg):
            click.echo("Context logging is disabled. Run `secondbrain-agent context on` or use --no-write.")
        else:
            write_context_events(
                context_cfg,
                [context_kernel_event(payload)],
            )
            click.echo(f"wrote_event: {context_cfg.events_path}")
            if not no_update_context:
                current = encode_current_context(context_cfg, provider=None)
                click.echo(f"updated_context: {context_cfg.current_context_path}")
                click.echo(f"activity_type: {current.get('activity_type')}")
    if captured_path is not None and not keep_capture:
        captured_path.unlink(missing_ok=True)


def context_kernel_event(payload: dict) -> object:
    from secondbrain_agent.context_kernel import ActivityEvent, now_iso

    return ActivityEvent(now_iso(), "camera", "activity_classification", payload)


def _camera_monitor_handler(state: CameraMonitorState):
    class CameraMonitorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature.
            return None

        def do_GET(self) -> None:  # noqa: N802 - stdlib callback.
            path = self.path.split("?", 1)[0]
            if path in {"/", "/index.html"}:
                _send_response(self, "text/html; charset=utf-8", render_camera_monitor_html().encode("utf-8"))
                return
            if path == "/state.json":
                _send_response(self, "application/json; charset=utf-8", monitor_state_json(state))
                return
            if path == "/frame.jpg":
                try:
                    data = state.frame_path.read_bytes()
                except OSError:
                    self.send_error(404, "No frame available yet")
                    return
                _send_response(self, "image/jpeg", data)
                return
            self.send_error(404)

    return CameraMonitorHandler


def _send_response(handler: BaseHTTPRequestHandler, content_type: str, body: bytes) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _classify_camera_frame(
    *,
    provider,
    context_cfg,
    frame_path: Path,
    previous_results: list[dict] | None = None,
    context_window_seconds: int = 0,
    context_hint: CameraActivityContext | None = None,
) -> dict:
    image = _image_input_from_path(frame_path)
    resolved_context_hint = context_hint or _camera_context_hint_with_history(
        context_cfg,
        previous_results=previous_results or [],
        context_window_seconds=context_window_seconds,
    )
    request_id = f"camera-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{image.sha256[:16]}"
    result = CameraActivityClassifier(provider).classify(image, resolved_context_hint, request_id=request_id)
    payload = result.to_event_payload(image_sha256=image.sha256)
    payload["classified_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    payload["context_window_seconds"] = context_window_seconds
    payload["previous_result_count"] = len(previous_results or [])
    return payload


def _adaptive_camera_context_window_seconds(previous_results: list[dict]) -> int:
    if not previous_results:
        return 0
    try:
        confidence = float(previous_results[-1].get("confidence") or 0)
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence < 0.45:
        return 0
    if confidence < 0.65:
        return 15
    return 30


def _history_for_camera_context(previous_results: list[dict], *, window_seconds: int) -> list[dict]:
    if window_seconds <= 0:
        return []
    now_monotonic = time.monotonic()
    filtered: list[dict] = []
    for item in previous_results:
        try:
            confidence = float(item.get("confidence") or 0)
            age_seconds = now_monotonic - float(item.get("_monotonic", now_monotonic))
        except (TypeError, ValueError):
            continue
        label = str(item.get("primary_label") or item.get("activity_type") or "unknown")
        if age_seconds <= window_seconds and confidence >= 0.45 and label != "unknown":
            filtered.append(item)
    return [{key: value for key, value in item.items() if key != "_monotonic"} for item in filtered[-3:]]


def _usable_camera_history_payloads(previous_results: list[dict]) -> list[dict]:
    usable: list[dict] = []
    for item in previous_results:
        try:
            confidence = float(item.get("confidence") or 0)
        except (TypeError, ValueError):
            continue
        label = str(item.get("primary_label") or item.get("activity_type") or "unknown")
        if confidence >= 0.45 and label != "unknown":
            usable.append(item)
    return usable[-3:]


def _recent_camera_activity_history(context_cfg, *, limit: int = 10) -> list[dict]:
    events = [
        event
        for event in read_context_events(context_cfg, since_minutes=getattr(context_cfg, "recent_window_minutes", 30))
        if event.get("source") == "camera" and event.get("event_type") == "activity_classification"
    ]
    return events[-limit:]


@dataclass
class CameraFusionRuntime:
    url: str
    state: CameraMonitorState
    server: ThreadingHTTPServer
    stop_event: threading.Event
    threads: list[threading.Thread]

    def stop(self) -> None:
        self.stop_event.set()
        for thread in self.threads:
            thread.join(timeout=2.0)
        self.server.shutdown()
        self.server.server_close()


def _camera_fusion_settings(cfg: dict) -> dict[str, Any]:
    context_kernel_cfg = cfg.get("context_kernel", {}) or {}
    collectors = context_kernel_cfg.get("collectors", {}) or {}
    camera_cfg = collectors.get("camera", {}) or {}
    fusion_cfg = camera_cfg.get("fusion", {}) or {}
    if not isinstance(fusion_cfg, dict):
        raise click.ClickException("Invalid config value: context_kernel.collectors.camera.fusion must be a map.")
    enabled_default = bool(camera_cfg.get("enabled", False)) and bool(fusion_cfg.get("enabled", False))
    return {
        "enabled": _optional_bool(fusion_cfg.get("enabled", enabled_default), "context_kernel.collectors.camera.fusion.enabled"),
        "ui_enabled": _optional_bool(
            fusion_cfg.get("ui_enabled", fusion_cfg.get("enabled", enabled_default)),
            "context_kernel.collectors.camera.fusion.ui_enabled",
        ),
        "host": str(fusion_cfg.get("host", "127.0.0.1")),
        "port": int(fusion_cfg.get("port", 8791)),
        "device": str(fusion_cfg.get("device", camera_cfg.get("device", "/dev/video0"))),
        "frame_interval": float(fusion_cfg.get("frame_interval_seconds", 1.0)),
        "classify_interval": float(fusion_cfg.get("classify_interval_seconds", 5.0)),
        "write_events": _optional_bool(
            fusion_cfg.get("write_events", True),
            "context_kernel.collectors.camera.fusion.write_events",
        ),
    }


def _start_camera_fusion_runtime(
    ctx: click.Context,
    *,
    context_cfg,
    host: str,
    port: int,
    device: str,
    frame_interval: float,
    classify_interval: float,
    write_events_enabled: bool,
) -> CameraFusionRuntime:
    cfg = ctx.obj["cfg"]
    provider = _build_camera_vlm_provider_from_llm_config(cfg)
    draft_provider = _optional_context_provider(ctx, context_cfg)
    frame_path = context_cfg.storage_dir / "camera_monitor_frame.jpg"
    state = CameraMonitorState(frame_path=frame_path)
    server = ThreadingHTTPServer((host, port), _camera_monitor_handler(state))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    previous_results: list[dict] = []
    previous_results_lock = threading.Lock()
    stop_event = threading.Event()
    frame_ready = threading.Event()
    last_classified = {"value": 0.0}

    def capture_loop() -> None:
        temp_frame_path = frame_path.with_name(f"{frame_path.stem}.next{frame_path.suffix}")
        while not stop_event.is_set():
            cycle_started = time.monotonic()
            try:
                state.update_phase("capturing", f"capturing {device}")
                _capture_camera_frame(context_cfg, device=device, output_path=temp_frame_path)
                temp_frame_path.replace(frame_path)
                state.update_frame(frame_path)
                frame_ready.set()
            except Exception as exc:  # noqa: BLE001 - monitor should keep serving latest state.
                state.update_error(str(exc))
                click.echo(f"[camera-fusion:capture] {exc}")
            elapsed = time.monotonic() - cycle_started
            stop_event.wait(max(0.0, frame_interval - elapsed))

    def current_history() -> tuple[list[dict], int]:
        with previous_results_lock:
            history_source = list(previous_results)
        context_window_seconds = _adaptive_camera_context_window_seconds(history_source)
        return _history_for_camera_context(history_source, window_seconds=context_window_seconds), context_window_seconds

    def context_hint_loop() -> None:
        while not stop_event.is_set():
            try:
                history, context_window_seconds = current_history()
                context_hint = _camera_context_hint_with_history(
                    context_cfg,
                    previous_results=history,
                    context_window_seconds=context_window_seconds,
                    provider=draft_provider,
                )
                state.update_context_hint(_camera_context_hint_payload(context_hint))
                if state.phase not in {"vlm_waiting", "error"}:
                    state.update_phase("observing", "fast draft refreshed")
            except Exception as exc:  # noqa: BLE001 - context hint UI must not block VLM loop.
                state.update_error(str(exc))
                click.echo(f"[camera-fusion:context] {exc}")
            stop_event.wait(1.0)

    def classify_loop() -> None:
        while not stop_event.is_set():
            if not frame_ready.wait(timeout=max(0.1, min(1.0, frame_interval))):
                continue
            try:
                now_monotonic = time.monotonic()
                if now_monotonic - last_classified["value"] < max(0.1, classify_interval):
                    stop_event.wait(max(0.0, min(0.25, classify_interval)))
                    continue
                history, context_window_seconds = current_history()
                context_hint = _camera_context_hint_with_history(
                    context_cfg,
                    previous_results=history,
                    context_window_seconds=context_window_seconds,
                    provider=draft_provider,
                )
                hint_payload = _camera_context_hint_payload(context_hint)
                state.update_context_hint(hint_payload)
                state.start_vlm(hint_payload)
                payload = _classify_camera_frame(
                    provider=provider,
                    context_cfg=context_cfg,
                    frame_path=frame_path,
                    previous_results=history,
                    context_window_seconds=context_window_seconds,
                    context_hint=context_hint,
                )
                state.update_result(payload)
                click.echo(_format_camera_monitor_judgement({**payload, "context_hint": hint_payload}))
                with previous_results_lock:
                    previous_results.append(
                        {
                            **payload,
                            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                            "_monotonic": now_monotonic,
                        }
                    )
                    del previous_results[:-60]
                last_classified["value"] = now_monotonic
                if write_events_enabled and context_logging_allowed(context_cfg):
                    write_context_events(context_cfg, [context_kernel_event(payload)])
                    encode_current_context(context_cfg, provider=None)
            except Exception as exc:  # noqa: BLE001 - monitor should keep serving latest state.
                state.update_error(str(exc))
                click.echo(f"[camera-fusion] {exc}")
            stop_event.wait(max(0.0, min(0.25, classify_interval)))

    threads = [
        server_thread,
        threading.Thread(target=capture_loop, daemon=True),
        threading.Thread(target=context_hint_loop, daemon=True),
        threading.Thread(target=classify_loop, daemon=True),
    ]
    for thread in threads[1:]:
        thread.start()
    return CameraFusionRuntime(
        url=f"http://{host}:{port}",
        state=state,
        server=server,
        stop_event=stop_event,
        threads=threads,
    )


@main.command(name="camera-monitor")
@click.option("--host", default="127.0.0.1", show_default=True, help="Host for the local camera monitor web UI.")
@click.option("--port", default=8791, show_default=True, type=int, help="Port for the local camera monitor web UI.")
@click.option("--device", default="/dev/video0", show_default=True, help="Camera device to capture.")
@click.option("--frame-interval", default=1.0, show_default=True, type=float, help="Seconds between frame captures.")
@click.option("--classify-interval", default=5.0, show_default=True, type=float, help="Seconds between VLM classifications.")
@click.option("--no-write", is_flag=True, help="Do not write camera activity events to Context Kernel.")
@click.pass_context
def camera_monitor(
    ctx: click.Context,
    host: str,
    port: int,
    device: str,
    frame_interval: float,
    classify_interval: float,
    no_write: bool,
) -> None:
    """Continuously show camera frames with VLM activity overlay."""
    cfg = ctx.obj["cfg"]
    config_path = Path(ctx.obj["config_path"])
    context_cfg = context_kernel_config_from_mapping(cfg, base_dir=config_path.parent)
    runtime = _start_camera_fusion_runtime(
        ctx,
        context_cfg=context_cfg,
        host=host,
        port=port,
        device=device,
        frame_interval=max(0.1, frame_interval),
        classify_interval=max(0.1, classify_interval),
        write_events_enabled=not no_write,
    )
    click.echo(f"camera_monitor_url: {runtime.url}")
    click.echo("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        click.echo("\nCamera monitor stopped.")
    finally:
        runtime.stop()


@main.command(name="import")
@click.option("--dry-run", is_flag=True, help="Preview imports without writing files.")
@click.pass_context
def import_cmd(ctx: click.Context, dry_run: bool) -> None:
    """Import conversations from export files into Obsidian raw notes."""
    cfg = ctx.obj["cfg"]
    imports_dir = Path(cfg["importer"]["imports_dir"])
    manifest_path = Path(cfg["importer"]["manifest_path"])
    raw_notes_dir = Path(cfg["obsidian"]["vault_path"]) / cfg["obsidian"]["raw_notes_dir"]
    _print_run_settings(
        ctx,
        "import",
        {
            "dry_run": dry_run,
            "imports_dir": imports_dir,
            "manifest_path": manifest_path,
            "raw_notes_dir": raw_notes_dir,
        },
    )

    if not imports_dir.exists():
        raise click.ClickException(f"Imports directory not found: {imports_dir}")

    manifest = ImportManifest(manifest_path)
    export_files = _find_export_files(imports_dir)

    if not export_files:
        click.echo("No recognized export files found.")
        return

    total = 0
    skipped = 0
    written = 0

    for path, fmt in export_files:
        click.echo(f"Found {fmt} export: {_display_export_path(path, imports_dir)}")
        for conv in _parse_export(path, fmt):
            total += 1
            if manifest.is_imported(conv):
                skipped += 1
                click.echo(f"  [skip] {conv.title!r}")
                continue
            if dry_run:
                click.echo(f"  [would import] {conv.title!r}")
            else:
                out_path = write_note(conv, raw_notes_dir)
                manifest.record(conv, out_path)
                click.echo(f"  [imported] {conv.title!r} → {out_path.name}")
            written += 1

    if not dry_run:
        manifest.save()

    verb = "would import" if dry_run else "imported"
    click.echo(f"\nDone: {written} {verb}, {skipped} skipped (of {total} total).")


def _run_fetch_chatgpt_export(
    ctx: click.Context,
    *,
    dry_run: bool,
    newer_than_days: int | None,
    limit: int,
    force: bool,
    open_link: bool,
    register_zip: Path | None,
) -> FetchResult | None:
    cfg = ctx.obj["cfg"]
    gmail_cfg = cfg.get("gmail_export", {}) or {}
    if not bool(gmail_cfg.get("enabled", True)):
        click.echo("[Gmail Export] disabled by config: gmail_export.enabled=false")
        return None
    base_dir = Path(ctx.obj["config_path"]).parent
    settings = gmail_export_config_from_mapping(gmail_cfg, base_dir=base_dir)
    _print_run_settings(
        ctx,
        "fetch-chatgpt-export",
        {
            "dry_run": dry_run,
            "newer_than_days": newer_than_days if newer_than_days is not None else settings.newer_than_days,
            "limit": limit,
            "force": force,
            "download_dir": settings.download_dir,
            "manifest_path": settings.manifest_path,
            "download_strategy": settings.download_strategy,
            "user_download.downloads_dir": settings.user_download.downloads_dir,
            "user_download.open_command": settings.user_download.open_command,
            "user_download.auto_register_latest_zip": settings.user_download.auto_register_latest_zip,
        },
    )
    result = fetch_latest_export(
        settings,
        dry_run=True if (open_link or register_zip) else dry_run,
        force=force,
        limit=limit,
        newer_than_days=newer_than_days,
    )
    if open_link:
        if not result.message:
            raise click.ClickException(result.reason or "No ChatGPT export link found.")
        if dry_run:
            result = FetchResult(
                result.message,
                "would_open_link",
                planned_path=result.planned_path,
                user_action_required=result.user_action_required,
                download_url_hash=result.download_url_hash,
                dry_run=True,
            )
        else:
            open_export_link(settings, result.message)
            result = FetchResult(
                result.message,
                "opened_link",
                planned_path=result.planned_path,
                user_action_required="download_chatgpt_export",
                download_url_hash=result.message.download_url_hash,
                reason="Opened the export link in the system browser.",
            )
    if register_zip:
        if not result.message:
            raise click.ClickException(result.reason or "No ChatGPT export email found for this zip registration.")
        result = register_downloaded_zip(settings, register_zip, result.message, dry_run=dry_run, force=force)
    _update_export_status_from_result(ctx, result, dry_run=dry_run)
    click.echo(_format_gmail_export_result(result))
    return result


@main.command(name="fetch-chatgpt-export")
@click.option("--dry-run", is_flag=True, help="Find the latest export email without writing status or registering files.")
@click.option("--newer-than-days", type=int, default=None, help="Override Gmail newer_than window.")
@click.option("--limit", type=int, default=5, show_default=True, help="Maximum Gmail messages to inspect.")
@click.option("--force", is_flag=True, help="Re-register even if manifest already has the export.")
@click.option("--open-link", is_flag=True, help="Open the latest export link in the system browser.")
@click.option(
    "--register-zip",
    type=click.Path(path_type=Path, dir_okay=False, exists=False),
    default=None,
    help="Register a manually downloaded ChatGPT export zip.",
)
@click.pass_context
def fetch_chatgpt_export(
    ctx: click.Context,
    dry_run: bool,
    newer_than_days: int | None,
    limit: int,
    force: bool,
    open_link: bool,
    register_zip: Path | None,
) -> None:
    """Detect the latest ChatGPT data export email and request/register user download."""
    _run_fetch_chatgpt_export(
        ctx,
        dry_run=dry_run,
        newer_than_days=newer_than_days,
        limit=limit,
        force=force,
        open_link=open_link,
        register_zip=register_zip,
    )


def _format_gmail_export_result(result: FetchResult) -> str:
    lines = ["[Gmail Export]", f"status: {result.status}"]
    if result.message:
        lines.extend(
            [
                f"subject: {result.message.subject}",
                f"received: {result.message.received_at}",
                f"message_id: {result.message.message_id}",
                "download_link: found",
            ]
        )
    else:
        lines.append("download_link: not_found")
    if result.planned_path:
        lines.append(f"planned_path: {result.planned_path}")
    if result.user_action_required:
        lines.append(f"user_action_required: {result.user_action_required}")
    if result.download_url_hash:
        lines.append(f"download_url_hash: {result.download_url_hash}")
    if result.downloaded_path:
        lines.append(f"downloaded_path: {result.downloaded_path}")
    if result.extracted_dir:
        lines.append(f"extracted_dir: {result.extracted_dir}")
    if result.suggested_filename:
        lines.append(f"suggested_filename: {result.suggested_filename}")
    if result.sha256:
        lines.append(f"sha256: {result.sha256}")
    if result.reason:
        lines.append(f"reason: {result.reason}")
    return "\n".join(lines)


def _update_export_status_from_result(ctx: click.Context, result: FetchResult, *, dry_run: bool) -> None:
    if dry_run:
        return
    cfg = ctx.obj["cfg"]
    vault_path = Path(cfg["obsidian"]["vault_path"])
    sb_cfg = secondbrain_config_from_mapping(cfg, vault_path=vault_path)
    if result.status in {"download_required", "opened_link"} and result.message:
        update_secondbrain_status(
            sb_cfg.state_path,
            status="waiting_for_user",
            current_cycle="idle",
            current_step="waiting_for_user_download",
            user_action_required="download_chatgpt_export",
            notification={
                "severity": "action_required",
                "title": "새 ChatGPT data export가 준비되었습니다",
                "message": "일반 브라우저에서 OpenAI export 파일을 다운로드한 뒤 zip 파일을 등록하세요.",
                "action_label": "다운로드 링크 열기",
                "secondary_action_label": "zip 파일 등록",
            },
            last_gpt_export_fetch_status=result.status,
            last_gpt_export_fetch_completed_at=datetime.now(timezone.utc).isoformat(),
            chatgpt_export={
                "ready": True,
                "message_id": result.message.message_id,
                "subject": result.message.subject,
                "received_at": result.message.received_at,
                "download_url_hash": result.message.download_url_hash,
                "planned_path": str(result.planned_path or ""),
            },
        )
    elif result.status == "registered" and result.message:
        update_secondbrain_status(
            sb_cfg.state_path,
            status="export_registered",
            current_step="",
            user_action_required="",
            notification={
                "severity": "success",
                "title": "ChatGPT data export zip이 등록되었습니다",
                "message": str(result.downloaded_path or "등록된 zip 파일을 확인했습니다."),
            },
            last_gpt_export_fetch_status=result.status,
            last_gpt_export_fetch_completed_at=datetime.now(timezone.utc).isoformat(),
            chatgpt_export={
                "ready": False,
                "message_id": result.message.message_id,
                "subject": result.message.subject,
                "received_at": result.message.received_at,
                "download_url_hash": result.message.download_url_hash,
                "registered_zip_path": str(result.downloaded_path or ""),
                "sha256": result.sha256,
            },
        )
    else:
        notification = _gmail_export_notification(result)
        update_secondbrain_status(
            sb_cfg.state_path,
            status="idle",
            current_cycle="idle",
            current_step="gmail_export_checked",
            user_action_required="",
            notification=notification,
            last_gpt_export_fetch_status=result.status,
            last_gpt_export_fetch_completed_at=datetime.now(timezone.utc).isoformat(),
            chatgpt_export={
                "ready": False,
                "message_id": result.message.message_id if result.message else "",
                "subject": result.message.subject if result.message else "",
                "received_at": result.message.received_at if result.message else "",
                "download_url_hash": result.download_url_hash,
                "planned_path": str(result.planned_path or ""),
            },
        )


def _gmail_export_notification(result: FetchResult) -> dict[str, str]:
    if result.status == "no_email":
        return {
            "severity": "info",
            "title": "새 ChatGPT data export 메일이 없습니다",
            "message": result.reason or "설정된 Gmail 검색 기간 안에서 export ready 메일을 찾지 못했습니다.",
        }
    if result.status == "already_registered":
        return {
            "severity": "success",
            "title": "ChatGPT data export가 이미 등록되어 있습니다",
            "message": result.reason or "가장 최근 export가 manifest에 이미 기록되어 있습니다.",
        }
    if result.status == "no_link":
        return {
            "severity": "warning",
            "title": "ChatGPT export 메일에서 다운로드 링크를 찾지 못했습니다",
            "message": result.reason or "메일 본문에 Download data export 링크가 없습니다.",
        }
    return {
        "severity": "info",
        "title": f"Gmail export 체크 완료: {result.status}",
        "message": result.reason or "Gmail export 체크가 완료되었습니다.",
    }


@main.command(name="secondbrain")
@click.option("--dry-run", is_flag=True, help="Plan one secondbrain cycle without writing files or calling LLMs.")
@click.option("--once", is_flag=True, help="Run one cycle even when secondbrain.scheduler.enabled is true.")
@click.option("--skip-fetch", is_flag=True, help="Skip GPT export fetch for this run.")
@click.option("--skip-evaluate", is_flag=True, help="Skip link evaluation for this run.")
@click.option("--process-limit", type=int, default=None, help="Override secondbrain.update.process_limit.")
@click.option("--classify-limit", type=int, default=None, help="Override secondbrain.update.classify_limit.")
@click.option("--link-limit", type=int, default=None, help="Override secondbrain.update.link_limit.")
@click.pass_context
def secondbrain(
    ctx: click.Context,
    dry_run: bool,
    once: bool,
    skip_fetch: bool,
    skip_evaluate: bool,
    process_limit: int | None,
    classify_limit: int | None,
    link_limit: int | None,
) -> None:
    """Operate the whole Secondbrain update cycle from one command."""
    cfg = ctx.obj["cfg"]
    vault_path = Path(cfg["obsidian"]["vault_path"])
    sb_cfg = secondbrain_config_from_mapping(cfg, vault_path=vault_path)
    if not sb_cfg.enabled:
        click.echo("Secondbrain operation is disabled by config: secondbrain.enabled=false")
        return
    _print_run_settings(
        ctx,
        "secondbrain",
        {
            "dry_run": dry_run,
            "once": once,
            "state_path": sb_cfg.state_path,
            "scheduler.enabled": sb_cfg.scheduler_enabled,
            "scheduler.tick_seconds": sb_cfg.tick_seconds,
            "gpt_export_fetch.interval_minutes": sb_cfg.fetch_interval_minutes,
            "skip_fetch": skip_fetch,
            "skip_evaluate": skip_evaluate,
        },
    )

    while True:
        _run_secondbrain_cycle(
            ctx,
            sb_cfg=sb_cfg,
            dry_run=dry_run,
            skip_fetch=skip_fetch,
            skip_evaluate=skip_evaluate,
            process_limit=process_limit,
            classify_limit=classify_limit,
            link_limit=link_limit,
        )
        if once or dry_run or not sb_cfg.scheduler_enabled:
            break
        time.sleep(max(1, sb_cfg.tick_seconds))


@main.command(name="browser-service")
@click.option("--host", default="127.0.0.1", show_default=True, help="Host for the local browser action service.")
@click.option("--port", default=8766, show_default=True, type=int, help="Port for the local browser action service.")
@click.pass_context
def browser_service(ctx: click.Context, host: str, port: int) -> None:
    """Run a localhost action service for Secondbrain Browser buttons."""
    config_path = Path(ctx.obj["config_path"])
    service = BrowserActionService(
        BrowserServiceConfig(
            host=host,
            port=port,
            config_path=config_path,
            workdir=config_path.parent,
        )
    )
    click.echo(f"[Secondbrain Browser Service] {service.url}")
    click.echo("Allowed actions are available at /actions. Press Ctrl+C to stop.")
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        click.echo("\nBrowser service stopped.")


@main.group(name="context")
@click.pass_context
def context_cmd(ctx: click.Context) -> None:
    """Capture desktop activity signals and infer the current work context."""
    cfg = ctx.obj["cfg"]
    config_path = Path(ctx.obj["config_path"])
    context_cfg = context_kernel_config_from_mapping(cfg, base_dir=config_path.parent)
    ctx.obj["context_cfg"] = context_cfg


def _set_context_logging(ctx: click.Context, enabled: bool) -> None:
    context_cfg = ctx.obj["context_cfg"]
    state = set_context_logging_enabled(context_cfg, enabled)
    click.echo(f"[Context Kernel] logging {'enabled' if enabled else 'disabled'}")
    click.echo(f"state_path: {context_cfg.state_path}")
    click.echo(f"updated_at: {state.get('updated_at')}")


@context_cmd.command(name="off")
@click.pass_context
def context_off(ctx: click.Context) -> None:
    """Disable context logging with one command."""
    _set_context_logging(ctx, False)


@context_cmd.command(name="on")
@click.pass_context
def context_on(ctx: click.Context) -> None:
    """Enable context logging."""
    _set_context_logging(ctx, True)


@context_cmd.command(name="pause")
@click.pass_context
def context_pause(ctx: click.Context) -> None:
    """Alias for context off."""
    _set_context_logging(ctx, False)


@context_cmd.command(name="resume")
@click.pass_context
def context_resume(ctx: click.Context) -> None:
    """Alias for context on."""
    _set_context_logging(ctx, True)


@context_cmd.command(name="status")
@click.pass_context
def context_status(ctx: click.Context) -> None:
    """Show context logging state and storage paths."""
    context_cfg = ctx.obj["context_cfg"]
    state = read_context_state(context_cfg)
    click.echo("[Context Kernel]")
    click.echo(f"enabled: {context_cfg.enabled}")
    click.echo(f"logging_enabled: {state.get('logging_enabled', True)}")
    click.echo(f"collection_profile: {context_cfg.collection_profile}")
    click.echo(f"storage_dir: {context_cfg.storage_dir}")
    click.echo(f"raw_buffer_path: {context_cfg.raw_buffer_path}")
    click.echo(f"events_path: {context_cfg.events_path}")
    click.echo(f"context_episodes_path: {context_cfg.context_episodes_path}")
    click.echo(f"daily_synthesis_dir: {context_cfg.daily_synthesis_dir}")
    click.echo(f"permanent_candidates_path: {context_cfg.permanent_candidates_path}")
    click.echo(f"current_context_path: {context_cfg.current_context_path}")
    click.echo(f"runtime.interval_seconds: {context_cfg.run_interval_seconds}")
    click.echo(f"runner_status: {state.get('runner_status', 'stopped')}")
    if state.get("runner_pid"):
        click.echo(f"runner_pid: {state.get('runner_pid')}")
    if state.get("last_runner_pid"):
        click.echo(f"last_runner_pid: {state.get('last_runner_pid')}")
    if state.get("last_context_at"):
        click.echo(f"last_context_at: {state.get('last_context_at')}")
    if state.get("last_context_task"):
        click.echo(f"last_context_task: {state.get('last_context_task')}")


@context_cmd.command(name="pull")
@click.option("--dry-run", is_flag=True, help="Collect and print events without writing files.")
@click.option(
    "--duration",
    type=float,
    default=None,
    help="Input activity sample duration in seconds. Defaults to context_kernel.collectors.keyboard.sample_seconds.",
)
@click.option("--no-llm", is_flag=True, help="Do not call an LLM even if context_kernel.encoder.llm_enabled=true.")
@click.pass_context
def context_pull(ctx: click.Context, dry_run: bool, duration: float | None, no_llm: bool) -> None:
    """Collect one desktop context snapshot and print the inferred context."""
    cfg = ctx.obj["cfg"]
    context_cfg = ctx.obj["context_cfg"]
    _print_run_settings(
        ctx,
        "context pull",
        {
            "dry_run": dry_run,
            "collection_profile": context_cfg.collection_profile,
            "logging_enabled": context_logging_allowed(context_cfg),
            "storage_dir": context_cfg.storage_dir,
            "activitywatch.enabled": context_cfg.activitywatch_enabled,
            "input.enabled": context_cfg.input_enabled,
            "mouse.enabled": context_cfg.mouse_enabled,
            "camera.enabled": context_cfg.camera_enabled,
            "llm.enabled": context_cfg.llm_enabled and not no_llm,
        },
    )
    if not context_logging_allowed(context_cfg) and not dry_run:
        click.echo("Context logging is disabled. Run `secondbrain-agent context on` to enable it.")
        return
    if dry_run:
        events = collect_context_snapshot(context_cfg, duration_seconds=duration)
        click.echo(dump_context_yaml({"events": [event.as_dict() for event in events]}).rstrip())
        return
    current = _run_context_cycle(ctx, duration=duration, no_llm=no_llm)
    _print_context(current)


@context_cmd.command(name="run")
@click.option(
    "--interval",
    type=float,
    default=None,
    help="Seconds between real-time context cycles. Defaults to context_kernel.runtime.interval_seconds.",
)
@click.option("--once", is_flag=True, help="Run one real-time cycle and exit. Useful for service tests.")
@click.option("--no-llm", is_flag=True, help="Do not call an LLM even if context_kernel.encoder.llm_enabled=true.")
@click.option("--quiet", is_flag=True, help="Update files and state without printing every cycle.")
@click.option(
    "--camera-ui/--no-camera-ui",
    default=None,
    help="Start the integrated camera/VLM fusion browser UI with this context runner.",
)
@click.pass_context
def context_run(
    ctx: click.Context,
    interval: float | None,
    once: bool,
    no_llm: bool,
    quiet: bool,
    camera_ui: bool | None,
) -> None:
    """Continuously monitor desktop signals and update the current context."""
    context_cfg = ctx.obj["context_cfg"]
    effective_interval = max(0.2, interval if interval is not None else context_cfg.run_interval_seconds)
    output_interval = max(0.1, min(context_cfg.run_output_interval_seconds, 0.9))
    camera_settings = _camera_fusion_settings(ctx.obj["cfg"])
    camera_ui_enabled = bool(camera_ui) if camera_ui is not None else bool(camera_settings["enabled"] and camera_settings["ui_enabled"])
    _print_run_settings(
        ctx,
        "context run",
        {
            "interval_seconds": effective_interval,
            "output_interval_seconds": output_interval,
            "output_mode": context_cfg.run_output_mode,
            "output_detail": context_cfg.run_output_detail,
            "output_sections": ", ".join(context_cfg.run_output_sections) if context_cfg.run_output_sections else "default",
            "signal_sample_seconds": context_cfg.run_signal_sample_seconds,
            "once": once,
            "collection_profile": context_cfg.collection_profile,
            "logging_enabled": context_logging_allowed(context_cfg),
            "storage_dir": context_cfg.storage_dir,
            "input.collector": (
                "xinput_working_memory"
                if (
                    context_cfg.input_enabled
                    and context_cfg.input_collect_typing_context
                    and context_cfg.input_continuous_collector
                    and shutil.which("xinput")
                )
                else "cycle_sample"
            ),
            "llm.enabled": context_cfg.llm_enabled and not no_llm,
            "camera_fusion.enabled": camera_ui_enabled and not once,
            "camera_fusion.url": f"http://{camera_settings['host']}:{camera_settings['port']}",
        },
    )
    if not context_cfg.enabled:
        click.echo("Context Kernel is disabled by config: context_kernel.enabled=false")
        return

    update_context_runtime_state(
        context_cfg,
        runner_status="running",
        runner_pid=os.getpid(),
        runner_started_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        run_interval_seconds=effective_interval,
        cycle_count=0,
        last_error=None,
    )
    cycle_count = 0
    last_live_output = 0.0
    latest_context: dict | None = None
    latest_boundary: dict = {}
    typing_buffer: list[dict] = []
    typing_state: dict[str, Any] = {}
    camera_runtime: CameraFusionRuntime | None = None
    state = read_context_state(context_cfg)
    current_segment = state.get("current_segment")
    if not isinstance(current_segment, dict):
        current_segment = None
    input_memory: XInputWorkingMemory | None = None
    if camera_ui_enabled and not once:
        try:
            camera_runtime = _start_camera_fusion_runtime(
                ctx,
                context_cfg=context_cfg,
                host=str(camera_settings["host"]),
                port=int(camera_settings["port"]),
                device=str(camera_settings["device"]),
                frame_interval=max(0.1, float(camera_settings["frame_interval"])),
                classify_interval=max(0.1, float(camera_settings["classify_interval"])),
                write_events_enabled=bool(camera_settings["write_events"]),
            )
            if not quiet:
                click.echo(f"[Context Kernel] camera fusion UI: {camera_runtime.url}")
        except Exception as exc:  # noqa: BLE001 - context runner should still work without camera UI.
            camera_runtime = None
            click.echo(f"[Context Kernel] camera fusion disabled after startup failure: {exc}")
    if (
        context_cfg.input_enabled
        and context_cfg.input_collect_typing_context
        and context_cfg.input_continuous_collector
        and shutil.which("xinput")
    ):
        candidate_memory = XInputWorkingMemory(context_cfg)
        if candidate_memory.start():
            input_memory = candidate_memory
            update_context_runtime_state(
                context_cfg,
                input_collector="xinput_working_memory",
                input_collector_status="running",
            )
        else:
            update_context_runtime_state(
                context_cfg,
                input_collector="cycle_sample",
                input_collector_status="fallback",
            )
    try:
        while True:
            cycle_started = time.monotonic()
            if not context_logging_allowed(context_cfg):
                update_context_runtime_state(
                    context_cfg,
                    runner_status="paused",
                    runner_pid=os.getpid(),
                    last_skip_reason="logging_disabled",
                )
                if not quiet:
                    click.echo("[Context Kernel] paused: logging disabled")
            else:
                try:
                    current, current_segment, boundary = _run_context_realtime_cycle(
                        ctx,
                        current_segment=current_segment,
                        typing_buffer=typing_buffer,
                        typing_state=typing_state,
                        input_memory=input_memory,
                        no_llm=no_llm,
                    )
                    latest_context = current
                    latest_boundary = boundary
                    cycle_count += 1
                    update_context_runtime_state(
                        context_cfg,
                        runner_status="running",
                        runner_pid=os.getpid(),
                        cycle_count=cycle_count,
                        last_context_at=current.get("timestamp"),
                        last_context_task=current.get("active_task"),
                        last_context_confidence=current.get("confidence"),
                        last_context_importance=current.get("importance_score"),
                        last_boundary_reason=boundary.get("reason"),
                        last_prediction_error=boundary.get("prediction_error"),
                        current_segment=current_segment,
                        last_error=None,
                    )
                    if not quiet and once:
                        _print_context(current)
                except Exception as exc:  # noqa: BLE001 - real-time runner should record failures.
                    update_context_runtime_state(
                        context_cfg,
                        runner_status="error",
                        runner_pid=os.getpid(),
                        last_error=str(exc),
                    )
                    if not quiet:
                        click.echo(f"[Context Kernel] cycle error: {exc}")
            if once:
                break
            elapsed = time.monotonic() - cycle_started
            remaining = max(0.0, effective_interval - elapsed)
            sleep_started = time.monotonic()
            while True:
                now_monotonic = time.monotonic()
                if not quiet and latest_context is not None and (
                    last_live_output == 0.0 or now_monotonic - last_live_output >= output_interval
                ):
                    _print_live_context(latest_context, latest_boundary, cycle_count, context_cfg)
                    last_live_output = now_monotonic
                if now_monotonic - sleep_started >= remaining:
                    break
                time.sleep(min(output_interval, max(0.0, remaining - (now_monotonic - sleep_started))))
    except KeyboardInterrupt:
        click.echo("\nContext runner stopped.")
    finally:
        if camera_runtime is not None:
            camera_runtime.stop()
        if input_memory is not None:
            input_memory.stop()
        state = read_context_state(context_cfg)
        final_segment = state.get("current_segment")
        if isinstance(final_segment, dict):
            persist_context_segment(
                context_cfg,
                final_segment,
                boundary_reason="runner_stopped",
                prediction_error_score=0.0,
            )
        update_context_runtime_state(
            context_cfg,
            runner_status="stopped",
            runner_pid=None,
            last_runner_pid=os.getpid(),
            runner_stopped_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            current_segment=None,
        )


def _context_provider(ctx: click.Context, context_cfg, *, no_llm: bool) -> LLMProvider | None:
    if context_cfg.llm_enabled and not no_llm:
        return _build_llm_provider(ctx.obj["cfg"])
    return None


def _optional_context_provider(ctx: click.Context, context_cfg) -> LLMProvider | None:
    try:
        return _context_provider(ctx, context_cfg, no_llm=False)
    except Exception as exc:  # noqa: BLE001 - fast draft must fall back to rule-based.
        click.echo(f"[Context Kernel] fast draft LLM unavailable, using rule-based draft: {exc}")
        return None


def _run_context_cycle(
    ctx: click.Context,
    *,
    duration: float | None,
    no_llm: bool,
) -> dict:
    context_cfg = ctx.obj["context_cfg"]
    events = collect_context_snapshot(context_cfg, duration_seconds=duration)
    write_context_events(context_cfg, events)
    provider = _context_provider(ctx, context_cfg, no_llm=no_llm)
    try:
        return encode_current_context(context_cfg, provider=provider)
    except Exception as exc:  # noqa: BLE001 - fallback keeps local logging useful.
        click.echo(f"[Context Kernel] LLM/context encoding failed, retrying rule-based: {exc}")
        return encode_current_context(context_cfg, provider=None)


def _run_context_realtime_cycle(
    ctx: click.Context,
    *,
    current_segment: dict | None,
    typing_buffer: list[dict],
    typing_state: dict[str, Any],
    input_memory: XInputWorkingMemory | None = None,
    no_llm: bool,
) -> tuple[dict, dict, dict]:
    context_cfg = ctx.obj["context_cfg"]
    if input_memory is not None:
        input_event = input_memory.snapshot()
        events = collect_context_snapshot(
            context_cfg,
            duration_seconds=0.0,
            input_event_override=input_event,
        )
    else:
        sample_seconds = _context_realtime_sample_seconds(context_cfg)
        events = collect_context_snapshot(context_cfg, duration_seconds=sample_seconds)
    write_context_raw_buffer(context_cfg, events)
    event_payloads = [event.as_dict() for event in events]
    event_payloads.extend(_recent_camera_activity_history(context_cfg, limit=3))
    _update_typing_buffer(typing_buffer, event_payloads, context_cfg)
    rolling_typing = _rolling_typing_event(typing_buffer, context_cfg)
    if rolling_typing:
        event_payloads.append(rolling_typing)
    typing_block = _update_typing_blocks(typing_state, typing_buffer, event_payloads, context_cfg)
    if typing_block:
        event_payloads.append(typing_block)
    provider = _context_provider(ctx, context_cfg, no_llm=no_llm)
    try:
        current = infer_current_context(
            context_cfg,
            event_payloads,
            provider=provider,
            persist_current=True,
            persist_memory=False,
        )
    except Exception as exc:  # noqa: BLE001
        click.echo(f"[Context Kernel] LLM/context encoding failed, retrying rule-based: {exc}")
        current = infer_current_context(
            context_cfg,
            event_payloads,
            provider=None,
            persist_current=True,
            persist_memory=False,
        )
    _attach_live_typing_display(current, event_payloads)

    should_close, reason, error_score = should_close_segment(context_cfg, current_segment, current)
    boundary = {
        "reason": reason,
        "prediction_error": error_score,
        "signature": context_segment_signature(current),
    }
    if current_segment is None:
        return current, start_context_segment(current), boundary
    if should_close:
        persist_context_segment(
            context_cfg,
            current_segment,
            boundary_reason=reason,
            prediction_error_score=error_score,
        )
        return current, start_context_segment(current), boundary
    return current, update_context_segment(current_segment, current), boundary


def _context_realtime_sample_seconds(context_cfg) -> float:
    sample_seconds = float(getattr(context_cfg, "run_signal_sample_seconds", 0.2) or 0.2)
    if getattr(context_cfg, "input_collect_typing_context", False):
        sample_seconds = max(
            sample_seconds,
            float(getattr(context_cfg, "run_interval_seconds", 1.0) or 1.0),
            float(getattr(context_cfg, "input_sample_seconds", 2.0) or 2.0),
        )
    return sample_seconds


@context_cmd.command(name="current")
@click.option("--json", "json_output", is_flag=True, help="Print machine-readable JSON.")
@click.pass_context
def context_current(ctx: click.Context, json_output: bool) -> None:
    """Print the latest inferred current context."""
    context_cfg = ctx.obj["context_cfg"]
    current = read_current_context(context_cfg)
    if current is None:
        click.echo("No current context found. Run `secondbrain-agent context pull` first.")
        return
    if json_output:
        click.echo(json.dumps(current, ensure_ascii=False, indent=2))
        return
    _print_context(current)


@context_cmd.command(name="events")
@click.option("--last", "last_minutes", default=30, show_default=True, type=int, help="Recent window in minutes.")
@click.option("--limit", default=20, show_default=True, type=int, help="Maximum events to print.")
@click.option("--json", "json_output", is_flag=True, help="Print machine-readable JSON.")
@click.pass_context
def context_events(ctx: click.Context, last_minutes: int, limit: int, json_output: bool) -> None:
    """Print recent desktop activity events."""
    context_cfg = ctx.obj["context_cfg"]
    events = read_context_events(context_cfg, since_minutes=last_minutes)[-limit:]
    if json_output:
        click.echo(json.dumps(events, ensure_ascii=False, indent=2))
        return
    click.echo(f"[Context Events] last={last_minutes}m count={len(events)}")
    for event in events:
        ts = event.get("timestamp", "")
        source = event.get("source", "")
        event_type = event.get("event_type", "")
        title = event.get("title") or event.get("active_task") or event.get("app") or ""
        click.echo(f"- {ts} [{source}:{event_type}] {title}")


def _update_typing_buffer(typing_buffer: list[dict], event_payloads: list[dict], context_cfg) -> None:
    now = time.monotonic()
    window_context = _typing_window_context(event_payloads)
    for event in event_payloads:
        if event.get("source") != "input":
            continue
        excerpt = str(event.get("typing_excerpt") or "")
        summary = str(event.get("typing_summary") or "")
        key_events = int(event.get("key_events") or 0)
        mouse_button_events = int(event.get("mouse_button_events") or 0)
        mouse_motion_events = int(event.get("mouse_motion_events") or 0)
        if not excerpt and not summary and key_events <= 0 and mouse_button_events <= 0 and mouse_motion_events <= 0:
            continue
        typing_buffer.append(
            {
                "monotonic": now,
                "timestamp": event.get("timestamp"),
                "excerpt": excerpt,
                "summary": summary,
                "key_events": key_events,
                "mouse_button_events": mouse_button_events,
                "mouse_motion_events": mouse_motion_events,
                "char_count": int(event.get("char_count") or len(excerpt)),
                "masked_spans_count": int(event.get("masked_spans_count") or 0),
                "typing_capture_method": event.get("typing_capture_method"),
                "typing_text_status": event.get("typing_text_status"),
                "typing_key_sequence": event.get("typing_key_sequence"),
                "input_method": event.get("input_method"),
                "window_signature": window_context.get("signature"),
                "window_title": window_context.get("title"),
                "app": window_context.get("app"),
            }
        )
    max_age = max(1, int(getattr(context_cfg, "input_typing_buffer_seconds", 60) or 60))
    cutoff = now - max_age
    typing_buffer[:] = [item for item in typing_buffer if float(item.get("monotonic") or 0) >= cutoff]


def _typing_window_context(event_payloads: list[dict]) -> dict[str, str]:
    for event in reversed(event_payloads):
        if event.get("source") == "desktop" and event.get("event_type") == "active_window":
            app = str(event.get("app") or "")
            title = str(event.get("title") or "")
            window_id = str(event.get("window_id") or "")
            signature = "|".join([app.lower(), window_id, title.lower()])
            return {"signature": signature, "app": app, "title": title}
    return {"signature": "", "app": "", "title": ""}


def _rolling_typing_event(typing_buffer: list[dict], context_cfg) -> dict | None:
    if not typing_buffer:
        return None
    excerpts = [str(item.get("excerpt") or "") for item in typing_buffer if item.get("excerpt")]
    summaries = [str(item.get("summary") or "") for item in typing_buffer if item.get("summary")]
    key_sequences = [str(item.get("typing_key_sequence") or "") for item in typing_buffer if item.get("typing_key_sequence")]
    source_methods = [str(item.get("typing_capture_method") or "") for item in typing_buffer]
    source_input_methods = [str(item.get("input_method") or "") for item in typing_buffer]
    max_chars = int(getattr(context_cfg, "input_max_excerpt_chars", 2000) or 2000)
    prefer_excerpts = any("atspi" in method for method in source_methods)
    should_compose_hangul = any("hangul_2beolsik" in method for method in source_methods) or any(
        str(method).lower() in {"hangul", "ko:hangul"} or "hangul" in str(method).lower()
        for method in source_input_methods
    )
    if key_sequences and not prefer_excerpts and (
        should_compose_hangul or any("<|hangul_toggle|>" in seq for seq in key_sequences)
    ):
        raw_key_sequence = "".join(key_sequences)
        excerpt = compose_keyboard_sequence(raw_key_sequence, default_hangul=should_compose_hangul)
    else:
        raw_key_sequence = ""
        excerpt = " ".join(excerpts).strip()
    if len(excerpt) > max_chars:
        excerpt = excerpt[-max_chars:]
    summary = summarize_typing_text(excerpt) if excerpt else " ".join(summaries).strip()
    if not summary:
        summary = _summarize_typing_terms(excerpt)
    key_events = sum(int(item.get("key_events") or 0) for item in typing_buffer)
    mouse_button_events = sum(int(item.get("mouse_button_events") or 0) for item in typing_buffer)
    mouse_motion_events = sum(int(item.get("mouse_motion_events") or 0) for item in typing_buffer)
    char_count = sum(int(item.get("char_count") or 0) for item in typing_buffer)
    masked_spans = sum(int(item.get("masked_spans_count") or 0) for item in typing_buffer)
    now = time.monotonic()
    last_input_age = max(0.0, now - float(typing_buffer[-1].get("monotonic") or now))
    attention_hold = max(1, int(getattr(context_cfg, "input_attention_hold_seconds", 8) or 8))
    attention_active = last_input_age <= attention_hold
    source_statuses = [str(item.get("typing_text_status") or "") for item in typing_buffer]
    text_status = "text_collected" if excerpt or summary else "text_unavailable_from_keycode"
    if not excerpt and not summary:
        for status in reversed(source_statuses):
            if status.startswith("text_unavailable"):
                text_status = status
                break
    capture_method = next((method for method in reversed(source_methods) if method), "rolling_xinput_keycode")
    input_method = next((method for method in reversed(source_input_methods) if method), "")
    return {
        "timestamp": typing_buffer[-1].get("timestamp"),
        "source": "input",
        "event_type": "interaction_context_rolling",
        "sample_seconds": int(getattr(context_cfg, "input_typing_buffer_seconds", 60) or 60),
        "attention_active": attention_active,
        "attention_hold_seconds": attention_hold,
        "last_input_age_seconds": round(last_input_age, 2),
        "continuous_input": len(typing_buffer) >= 2,
        "typing_context_collected": bool(excerpt or summary),
        "typing_capture_method": capture_method,
        "input_method": input_method,
        "typing_text_status": text_status,
        "typing_key_sequence": raw_key_sequence,
        "typing_excerpt": excerpt,
        "typing_summary": summary,
        "raw_typing_stored": False,
        "typing_excerpt_stored": False,
        "key_events": key_events,
        "mouse_button_events": mouse_button_events,
        "mouse_motion_events": mouse_motion_events,
        "char_count": char_count,
        "masked_spans_count": masked_spans,
    }


def _update_typing_blocks(
    typing_state: dict[str, Any],
    typing_buffer: list[dict],
    event_payloads: list[dict],
    context_cfg,
) -> dict | None:
    now = time.monotonic()
    last_seen = float(typing_state.get("last_seen_monotonic") or 0)
    new_items = [item for item in typing_buffer if float(item.get("monotonic") or 0) > last_seen]
    current = typing_state.get("current_block")
    if isinstance(current, dict) and _typing_block_should_close_without_new_input(current, now, context_cfg):
        typing_state["last_closed_block"] = _finalize_typing_block(current, typing_state, context_cfg, status="closed")
        typing_state["current_block"] = None
        current = None
    for item in new_items:
        item_time = float(item.get("monotonic") or now)
        current = typing_state.get("current_block")
        if not isinstance(current, dict):
            current = _start_typing_block(item, typing_state)
            typing_state["current_block"] = current
        elif _typing_block_should_close_before_item(current, item, context_cfg):
            typing_state["last_closed_block"] = _finalize_typing_block(current, typing_state, context_cfg, status="closed")
            current = _start_typing_block(item, typing_state)
            typing_state["current_block"] = current
        current.setdefault("items", []).append(item)
        current["updated_monotonic"] = item_time
        current["updated_at"] = item.get("timestamp")
        current["window_signature"] = item.get("window_signature", "")
        current["window_title"] = item.get("window_title", "")
        current["app"] = item.get("app", "")
        if _typing_item_is_submit_like(item, context_cfg):
            typing_state["last_closed_block"] = _finalize_typing_block(current, typing_state, context_cfg, status="closed")
            typing_state["current_block"] = None
            current = None
    if new_items:
        typing_state["last_seen_monotonic"] = max(float(item.get("monotonic") or 0) for item in new_items)
    current = typing_state.get("current_block")
    if isinstance(current, dict):
        return _typing_block_event(current, typing_state, context_cfg, status="active", now=now)
    closed = typing_state.get("last_closed_block")
    if isinstance(closed, dict) and closed.get("id") != typing_state.get("last_emitted_closed_block_id"):
        typing_state["last_emitted_closed_block_id"] = closed.get("id")
        return closed
    return None


def _start_typing_block(item: dict, typing_state: dict[str, Any]) -> dict[str, Any]:
    next_index = int(typing_state.get("next_block_index") or 1)
    typing_state["next_block_index"] = next_index + 1
    started = float(item.get("monotonic") or time.monotonic())
    return {
        "id": f"typing-block-{next_index}",
        "started_monotonic": started,
        "updated_monotonic": started,
        "started_at": item.get("timestamp"),
        "updated_at": item.get("timestamp"),
        "window_signature": item.get("window_signature", ""),
        "window_title": item.get("window_title", ""),
        "app": item.get("app", ""),
        "items": [],
    }


def _typing_block_should_close_without_new_input(block: dict, now: float, context_cfg) -> bool:
    quiet_seconds = float(getattr(context_cfg, "input_typing_block_quiet_seconds", 25.0) or 25.0)
    last_input = float(block.get("updated_monotonic") or now)
    return now - last_input >= quiet_seconds


def _typing_block_should_close_before_item(block: dict, item: dict, context_cfg) -> bool:
    item_time = float(item.get("monotonic") or time.monotonic())
    last_input = float(block.get("updated_monotonic") or item_time)
    started = float(block.get("started_monotonic") or item_time)
    quiet_seconds = float(getattr(context_cfg, "input_typing_block_quiet_seconds", 25.0) or 25.0)
    max_seconds = float(getattr(context_cfg, "input_typing_block_max_seconds", 300.0) or 300.0)
    max_chars = int(getattr(context_cfg, "input_typing_block_max_chars", 4000) or 4000)
    if item_time - last_input >= quiet_seconds:
        return True
    if item_time - started >= max_seconds:
        return True
    if len(_typing_text_from_items(block.get("items", []), context_cfg, max_chars=max_chars + 1)) >= max_chars:
        return True
    if getattr(context_cfg, "input_close_block_on_window_change", True):
        previous_window = str(block.get("window_signature") or "")
        next_window = str(item.get("window_signature") or "")
        if previous_window and next_window and previous_window != next_window:
            return True
    return False


def _typing_item_is_submit_like(item: dict, context_cfg) -> bool:
    if not getattr(context_cfg, "input_close_block_on_submit_like_action", True):
        return False
    text = str(item.get("excerpt") or "")
    key_sequence = str(item.get("typing_key_sequence") or "")
    return "\n\n" in text or "\n\n" in key_sequence


def _finalize_typing_block(
    block: dict,
    typing_state: dict[str, Any],
    context_cfg,
    *,
    status: str,
) -> dict:
    event = _typing_block_event(block, typing_state, context_cfg, status=status, now=time.monotonic())
    _update_typing_episode_summary(typing_state, event, context_cfg)
    return event


def _typing_block_event(
    block: dict,
    typing_state: dict[str, Any],
    context_cfg,
    *,
    status: str,
    now: float,
) -> dict:
    items = list(block.get("items", []) or [])
    max_chars = int(getattr(context_cfg, "input_typing_block_max_chars", 4000) or 4000)
    tail_chars = int(getattr(context_cfg, "input_typing_tail_chars", 1500) or 1500)
    full_text = _typing_text_from_items(items, context_cfg, max_chars=max_chars)
    tail = full_text[-tail_chars:] if len(full_text) > tail_chars else full_text
    summary = summarize_typing_text(full_text, max_chars=280, max_terms=28)
    if not summary:
        summaries = [str(item.get("summary") or "") for item in items if item.get("summary")]
        summary = " ".join(summaries)[-280:].strip()
    key_events = sum(int(item.get("key_events") or 0) for item in items)
    mouse_button_events = sum(int(item.get("mouse_button_events") or 0) for item in items)
    mouse_motion_events = sum(int(item.get("mouse_motion_events") or 0) for item in items)
    last_input = float(block.get("updated_monotonic") or now)
    started = float(block.get("started_monotonic") or now)
    attention_hold = max(1, int(getattr(context_cfg, "input_attention_hold_seconds", 8) or 8))
    last_input_age = max(0.0, now - last_input)
    episode_summary = str(typing_state.get("typing_episode_summary") or "")
    return {
        "timestamp": block.get("updated_at"),
        "source": "input",
        "event_type": "typing_block_context",
        "typing_scope": "typing_block",
        "typing_block_id": block.get("id"),
        "typing_block_status": status,
        "typing_block_started_at": block.get("started_at"),
        "typing_block_updated_at": block.get("updated_at"),
        "typing_block_age_seconds": round(max(0.0, last_input - started), 2),
        "typing_block_idle_seconds": round(last_input_age, 2),
        "typing_block_window_title": block.get("window_title", ""),
        "typing_block_app": block.get("app", ""),
        "typing_burst_count": _typing_burst_count(items, context_cfg),
        "typing_context_collected": bool(tail or summary or episode_summary),
        "typing_capture_method": "typing_block_state",
        "typing_text_status": "text_collected" if tail or summary else "no_typing_detected",
        "typing_excerpt": tail,
        "typing_tail": tail,
        "typing_summary": summary or episode_summary,
        "typing_block_summary": summary,
        "typing_episode_summary": episode_summary,
        "typing_excerpt_stored": False,
        "raw_typing_stored": False,
        "attention_active": last_input_age <= attention_hold,
        "attention_hold_seconds": attention_hold,
        "continuous_input": len(items) >= 2,
        "last_input_age_seconds": round(last_input_age, 2),
        "sample_seconds": round(max(0.0, now - started), 2),
        "key_events": key_events,
        "mouse_button_events": mouse_button_events,
        "mouse_motion_events": mouse_motion_events,
        "char_count": len(full_text),
        "typing_block_char_count": len(full_text),
        "masked_spans_count": sum(int(item.get("masked_spans_count") or 0) for item in items),
    }


def _typing_text_from_items(items: list[dict], context_cfg, *, max_chars: int) -> str:
    if not items:
        return ""
    atspi_excerpts = [
        str(item.get("excerpt") or "")
        for item in items
        if "atspi" in str(item.get("typing_capture_method") or "") and item.get("excerpt")
    ]
    if atspi_excerpts:
        return atspi_excerpts[-1][-max_chars:]
    key_sequences = [str(item.get("typing_key_sequence") or "") for item in items if item.get("typing_key_sequence")]
    source_methods = [str(item.get("typing_capture_method") or "") for item in items]
    source_input_methods = [str(item.get("input_method") or "") for item in items]
    should_compose_hangul = any("hangul_2beolsik" in method for method in source_methods) or any(
        str(method).lower() in {"hangul", "ko:hangul"} or "hangul" in str(method).lower()
        for method in source_input_methods
    )
    if key_sequences and (
        should_compose_hangul or any("<|hangul_toggle|>" in seq for seq in key_sequences)
    ):
        raw_key_sequence = "".join(key_sequences)
        return compose_keyboard_sequence(raw_key_sequence, default_hangul=should_compose_hangul)[-max_chars:]
    excerpts = [str(item.get("excerpt") or "") for item in items if item.get("excerpt")]
    return " ".join(excerpts).strip()[-max_chars:]


def _typing_burst_count(items: list[dict], context_cfg) -> int:
    if not items:
        return 0
    quiet_seconds = float(getattr(context_cfg, "input_typing_burst_quiet_seconds", 2.0) or 2.0)
    count = 1
    previous = float(items[0].get("monotonic") or 0)
    previous_window = str(items[0].get("window_signature") or "")
    for item in items[1:]:
        current = float(item.get("monotonic") or previous)
        current_window = str(item.get("window_signature") or "")
        if current - previous >= quiet_seconds or (
            previous_window and current_window and previous_window != current_window
        ):
            count += 1
        previous = current
        previous_window = current_window
    return count


def _update_typing_episode_summary(typing_state: dict[str, Any], block_event: dict, context_cfg) -> None:
    if not getattr(context_cfg, "input_typing_episode_summary_enabled", True):
        return
    block_summary = str(block_event.get("typing_block_summary") or block_event.get("typing_summary") or "").strip()
    if not block_summary:
        return
    previous = str(typing_state.get("typing_episode_summary") or "").strip()
    combined = f"{previous} {block_summary}".strip()
    typing_state["typing_episode_summary"] = summarize_typing_text(combined, max_chars=600, max_terms=40)
    typing_state["last_episode_summary_monotonic"] = time.monotonic()


def _summarize_typing_terms(excerpt: str) -> str:
    if re.search(r"[가-힣]", excerpt or ""):
        return summarize_typing_text(excerpt)
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}|[가-힣]{2,}", excerpt)
    seen: list[str] = []
    for word in words:
        normalized = word.lower()
        if normalized not in seen:
            seen.append(normalized)
        if len(seen) >= 12:
            break
    return " ".join(seen)


def _attach_live_typing_display(current: dict, event_payloads: list[dict]) -> None:
    for event in reversed(event_payloads):
        if event.get("source") != "input":
            continue
        excerpt = str(event.get("typing_excerpt") or "").strip()
        summary = str(event.get("typing_summary") or "").strip()
        status = str(event.get("typing_text_status") or "").strip()
        method = str(event.get("typing_capture_method") or "").strip()
        unavailable = status.startswith("text_unavailable")
        if excerpt:
            current["typing_display"] = excerpt
        elif summary:
            current["typing_display"] = summary
        elif unavailable:
            current["typing_display"] = ""
        if unavailable or status == "text_collected":
            current["typing_text_status"] = status
        if method:
            current["typing_capture_method"] = method
        if excerpt or summary or unavailable:
            return


def _print_context(current: dict) -> None:
    click.echo("[Current Context]")
    click.echo(f"judgement: {_context_judgement_line(current)}")
    click.echo(f"activity: {current.get('activity_type', 'unknown')}")
    click.echo(f"project: {current.get('active_project', 'unknown')}")
    click.echo(f"area: {current.get('active_area', 'unknown')}")
    click.echo(f"task: {current.get('active_task', 'unknown')}")
    kg_match = current.get("kg_match") or {}
    if isinstance(kg_match, dict) and kg_match:
        click.echo(
            "kg_match: "
            f"{kg_match.get('title', '(untitled)')} "
            f"score={kg_match.get('score', 0)}"
        )
    if current.get("app"):
        click.echo(f"app: {current.get('app')}")
    if current.get("window_title"):
        click.echo(f"window: {current.get('window_title')}")
    if current.get("active_file"):
        click.echo(f"file: {current.get('active_file')}")
    concepts = current.get("dominant_concepts") or []
    if concepts:
        click.echo(f"concepts: {', '.join(str(c) for c in concepts[:12])}")
    evidence_sources = current.get("evidence_sources") or []
    if evidence_sources:
        click.echo(f"evidence: {', '.join(str(s) for s in evidence_sources[:8])}")
    if current.get("screen_text_summary"):
        click.echo(f"screen_text: {str(current.get('screen_text_summary'))[:180]}")
    typing_text = _current_typing_text(current)
    if typing_text:
        click.echo(f"typing: {typing_text[:180]}")
    elif _typing_text_unavailable(current):
        click.echo(f"typing: {_typing_status_message(current)}")
    input_activity = current.get("input_activity") or {}
    if input_activity.get("available"):
        input_parts = [
            f"{key}={input_activity[key]}"
            for key in ("idle_ms", "key_events", "mouse_button_events", "mouse_motion_events")
            if key in input_activity and input_activity[key] is not None
        ]
        click.echo(f"input: {', '.join(input_parts) if input_parts else 'available'}")
    camera = current.get("camera") or {}
    if camera.get("available"):
        click.echo(
            f"camera: devices={camera.get('device_count', 0)}, busy={camera.get('busy_count', 0)}"
        )
    camera_activity = _current_camera_activity(current)
    if camera_activity:
        context_bits = _camera_activity_context_bits(camera_activity)
        click.echo(
            "camera_activity: "
            f"{camera_activity.get('activity_type', 'unknown')} "
            f"conf={camera_activity.get('confidence', 0)} "
            f"{context_bits} "
            f"{_short_context_text(camera_activity.get('summary'), 140)}"
        )
    click.echo(f"confidence: {current.get('confidence', 0)}")
    click.echo(f"encoder: {current.get('encoder', 'unknown')}")
    reasoning = _context_understanding_lines(
        current,
        boundary=None,
        detail="detailed",
        sections=["identity", "signals", "evidence", "kg", "reasoning"],
    )
    if reasoning:
        click.echo("\n[Understanding]")
        for line in reasoning:
            click.echo(line)


def _print_live_context(current: dict, boundary: dict, cycle_count: int, context_cfg) -> None:
    mode = str(getattr(context_cfg, "run_output_mode", "single_line") or "single_line").lower()
    detail = str(getattr(context_cfg, "run_output_detail", "standard") or "standard").lower()
    sections = list(getattr(context_cfg, "run_output_sections", []) or [])
    max_width = int(getattr(context_cfg, "run_output_max_width", 220) or 220)
    if mode in {"multiline", "multi_line", "block"}:
        click.echo("")
        click.echo(f"[Context live] #{cycle_count} {current.get('timestamp', '')}")
        click.echo(f"judgement: {_context_judgement_line(current)}")
        for line in _context_understanding_lines(current, boundary=boundary, detail=detail, sections=sections):
            click.echo(line)
        return
    activity = str(current.get("activity_type") or "unclassified")[:24]
    project = str(current.get("active_project") or "unclassified")[:28]
    task = str(current.get("active_task") or "unclassified")[:46]
    confidence = current.get("confidence", 0)
    importance = current.get("importance_score", 0)
    reason = str(boundary.get("reason") or "same_segment")[:18]
    prediction = boundary.get("prediction_error", 0)
    kg_match = current.get("kg_match") or {}
    kg_score = kg_match.get("score") if isinstance(kg_match, dict) else None
    kg_text = f" kg={kg_score}" if kg_score is not None else " kg=-"
    line = (
        f"\r[Context live] #{cycle_count} "
        f"judgement={_context_judgement_compact(current)} "
        f"activity={activity} project={project} task={task} "
        f"conf={confidence} imp={importance} boundary={reason}:{prediction}{kg_text}"
    )
    if detail in {"standard", "detailed", "debug"}:
        evidence = ",".join(str(x) for x in (current.get("evidence_sources") or [])[:4]) or "-"
        because = _context_because(current)
        line = f"{line} evidence={evidence} because={because}"
    if detail in {"detailed", "debug"} and current.get("screen_text_summary"):
        line = f"{line} screen={str(current.get('screen_text_summary'))[:50]}"
    typing_text = _current_typing_text(current)
    if detail in {"detailed", "debug"} and typing_text:
        line = f"{line} typing={typing_text[:50]}"
    elif detail in {"detailed", "debug"} and _typing_text_unavailable(current):
        line = f"{line} typing={_typing_status_label(current)}"
    camera_activity = _current_camera_activity(current)
    if detail in {"detailed", "debug"} and camera_activity:
        line = (
            f"{line} camera={camera_activity.get('activity_type', 'unknown')}"
            f":{camera_activity.get('confidence', 0)}"
            f"{_camera_activity_context_bits(camera_activity, compact=True)}"
        )
    click.echo(line[:max_width].ljust(max_width), nl=False)


def _context_understanding_lines(
    current: dict,
    *,
    boundary: dict | None,
    detail: str,
    sections: list[str],
) -> list[str]:
    selected = set(sections or _default_context_sections(detail))
    lines: list[str] = []
    typing_text = _current_typing_text(current)
    input_activity = current.get("input_activity") or {}
    if typing_text and (
        input_activity.get("attention_active")
        or input_activity.get("typing_context_collected")
        or int(input_activity.get("key_events") or 0) > 0
    ):
        lines.append(f"typing_focus: {_short_context_text(typing_text, 220)}")
    if "identity" in selected:
        lines.append(
            "identity: "
            f"activity={current.get('activity_type', 'unclassified')} | "
            f"project={current.get('active_project', 'unclassified')} | "
            f"area={current.get('active_area', 'unclassified')} | "
            f"task={current.get('active_task', 'unclassified')}"
        )
    if "signals" in selected:
        signal_parts = [
            f"app={current.get('app') or '-'}",
            f"window={_short_context_text(current.get('window_title'), 80)}",
        ]
        if current.get("active_file"):
            signal_parts.append(f"file={_short_context_text(current.get('active_file'), 80)}")
        input_activity = current.get("input_activity") or {}
        if input_activity.get("available"):
            signal_parts.append(
                "input="
                f"keys={input_activity.get('key_events', 0)},"
                f"mouse={input_activity.get('mouse_button_events', 0)}/"
                f"{input_activity.get('mouse_motion_events', 0)},"
                f"typing={bool(input_activity.get('typing_context_collected'))}"
            )
        camera = current.get("camera") or {}
        if camera.get("available"):
            signal_parts.append(
                "camera="
                f"devices={camera.get('device_count', 0)},"
                f"busy={camera.get('busy_count', 0)}"
            )
        lines.append("signals: " + " | ".join(signal_parts))
    if "evidence" in selected:
        evidence = ", ".join(str(x) for x in current.get("evidence_sources") or []) or "-"
        lines.append(f"evidence: {evidence}")
        if detail in {"detailed", "debug"}:
            if current.get("screen_text_summary"):
                lines.append(f"screen_text: {_short_context_text(current.get('screen_text_summary'), 160)}")
            typing_text = _current_typing_text(current)
            if typing_text:
                lines.append(f"typing: {_short_context_text(typing_text, 160)}")
            elif _typing_text_unavailable(current):
                lines.append(f"typing: {_typing_status_message(current)}")
            camera_activity = _current_camera_activity(current)
            if camera_activity:
                lines.append(
                    "camera_activity: "
                    f"{camera_activity.get('activity_type', 'unknown')} | "
                    f"confidence={camera_activity.get('confidence', 0)} | "
                    f"{_camera_activity_context_bits(camera_activity)} | "
                    f"{_short_context_text(camera_activity.get('summary'), 160)}"
                )
    if "kg" in selected:
        kg_match = current.get("kg_match") or {}
        if isinstance(kg_match, dict) and kg_match:
            lines.append(
                "kg: "
                f"node={_short_context_text(kg_match.get('title'), 100)} | "
                f"score={kg_match.get('score', 0)} | "
                f"matched={', '.join(str(x) for x in kg_match.get('matched_terms', [])[:8])}"
            )
        else:
            lines.append("kg: no confident KG match")
    if "reasoning" in selected:
        concepts = ", ".join(str(x) for x in (current.get("dominant_concepts") or [])[:10]) or "-"
        lines.append(
            "reasoning: "
            f"{_context_because(current)} | concepts={concepts} | "
            f"confidence={current.get('confidence', 0)} | importance={current.get('importance_score', 0)} | "
            f"encoder={current.get('encoder', 'unknown')}"
        )
    if "boundary" in selected and boundary is not None:
        lines.append(
            "boundary: "
            f"{boundary.get('reason', 'same_segment')} | "
            f"prediction_error={boundary.get('prediction_error', 0)} | "
            f"signature={_short_context_text(boundary.get('signature'), 100)}"
        )
    return lines


def _default_context_sections(detail: str) -> list[str]:
    if detail == "compact":
        return ["identity", "boundary"]
    if detail == "debug":
        return ["identity", "signals", "evidence", "kg", "reasoning", "boundary"]
    return ["identity", "signals", "evidence", "kg", "reasoning", "boundary"]


def _context_because(current: dict) -> str:
    reasons: list[str] = []
    if current.get("kg_match"):
        reasons.append("KG match")
    if _current_camera_activity(current):
        reasons.append("camera activity")
    if current.get("screen_text_summary"):
        reasons.append("screen text")
    if _current_typing_text(current) or current.get("typing_text_status"):
        reasons.append("typing")
    if current.get("window_title"):
        reasons.append("window title")
    if current.get("active_file"):
        reasons.append("active file")
    if not reasons:
        reasons.append("desktop/input metadata")
    return "+".join(reasons)


def _current_camera_activity(current: dict) -> dict:
    camera_activity = current.get("camera_activity")
    if isinstance(camera_activity, dict) and camera_activity:
        return camera_activity
    camera = current.get("camera")
    if isinstance(camera, dict):
        nested = camera.get("activity")
        if isinstance(nested, dict) and nested:
            return nested
    return {}


def _camera_activity_context_bits(camera_activity: dict, *, compact: bool = False) -> str:
    window = camera_activity.get("context_window_seconds")
    previous = camera_activity.get("previous_result_count")
    parts: list[str] = []
    if window not in {None, ""}:
        parts.append(f"ctx={window}s" if compact else f"context_window={window}s")
    if previous not in {None, ""}:
        parts.append(f"prev={previous}" if compact else f"previous_results={previous}")
    if compact:
        return (":" + ",".join(parts)) if parts else ""
    return " ".join(parts)


def _context_judgement_line(current: dict) -> str:
    evidence = ",".join(str(x) for x in (current.get("evidence_sources") or [])[:6]) or "-"
    return (
        f"activity={current.get('activity_type', 'unclassified')} | "
        f"project={current.get('active_project', 'unclassified')} | "
        f"area={current.get('active_area', 'unclassified')} | "
        f"task={_short_context_text(current.get('active_task'), 100)} | "
        f"confidence={current.get('confidence', 0)} | "
        f"evidence={evidence}"
    )


def _context_judgement_compact(current: dict) -> str:
    activity = str(current.get("activity_type") or "unclassified")[:18]
    project = str(current.get("active_project") or "unclassified")[:18]
    task = str(current.get("active_task") or "unclassified")[:24]
    confidence = current.get("confidence", 0)
    return f"{activity}/{project}/{task}@{confidence}"


def _format_camera_monitor_judgement(payload: dict) -> str:
    hint = payload.get("context_hint") if isinstance(payload.get("context_hint"), dict) else {}
    judgement = hint.get("context_judgement") if isinstance(hint.get("context_judgement"), dict) else hint
    final_context = payload.get("final_context") if isinstance(payload.get("final_context"), dict) else {}
    label = str(payload.get("primary_label") or "unknown")
    confidence = payload.get("confidence", 0)
    final_activity = final_context.get("activity_type") or "-"
    final_project = final_context.get("active_project") or "-"
    final_area = final_context.get("active_area") or "-"
    final_task = _short_context_text(final_context.get("active_task"), 80)
    final_confidence = final_context.get("confidence", 0)
    return (
        "[camera-monitor:judgement] "
        f"visual={label}@{confidence} | "
        f"final="
        f"activity={final_activity}, project={final_project}, area={final_area}, "
        f"task={final_task}, confidence={final_confidence} | "
        f"draft="
        f"activity={judgement.get('activity_type') or '-'}, "
        f"project={judgement.get('active_project') or '-'}, "
        f"area={judgement.get('active_area') or '-'}, "
        f"task={_short_context_text(judgement.get('active_task'), 80)}, "
        f"confidence={judgement.get('confidence', 0)}, "
        f"encoder={judgement.get('encoder') or '-'}"
    )


def _current_typing_text(current: dict) -> str:
    return str(current.get("typing_display") or current.get("typing_summary") or "").strip()


def _typing_text_unavailable(current: dict) -> bool:
    return str(current.get("typing_text_status") or "").startswith("text_unavailable")


def _typing_status_label(current: dict) -> str:
    status = str(current.get("typing_text_status") or "")
    if status == "text_unavailable_from_ime_composition":
        return "text-unavailable-ime"
    if status == "text_unavailable_from_keycode":
        return "text-unavailable-keycode"
    return "text-unavailable"


def _typing_status_message(current: dict) -> str:
    status = str(current.get("typing_text_status") or "")
    method = str(current.get("typing_capture_method") or "input collector")
    if status == "text_unavailable_from_ime_composition":
        return f"key events detected, composed IME text unavailable from {method}"
    if status == "text_unavailable_from_keycode":
        return f"key events detected, text unavailable from {method}"
    return "key events detected, text unavailable"


def _short_context_text(value: object, limit: int) -> str:
    text = str(value or "-").replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _run_secondbrain_cycle(
    ctx: click.Context,
    *,
    sb_cfg,
    dry_run: bool,
    skip_fetch: bool,
    skip_evaluate: bool,
    process_limit: int | None,
    classify_limit: int | None,
    link_limit: int | None,
) -> None:
    status = read_secondbrain_status(sb_cfg.state_path)
    fetch_due = is_fetch_due(sb_cfg, status)
    update_secondbrain_status(
        sb_cfg.state_path,
        status="running",
        current_cycle="running",
        current_step="check",
        cycle_started_at=secondbrain_now_iso(),
        fetch_due=fetch_due,
        next_fetch_due_at=next_fetch_due_at(sb_cfg, status),
    )
    plan = {
        "fetch_export": "skipped" if skip_fetch else "due" if fetch_due else "not_due",
        "import": sb_cfg.run_import,
        "process": sb_cfg.run_process,
        "classify-notes": sb_cfg.run_classify,
        "link-notes": sb_cfg.run_link,
        "refresh-knowledge-graph": sb_cfg.run_refresh_graph,
        "evaluate-links": sb_cfg.run_evaluate and not skip_evaluate,
    }
    click.echo("[Secondbrain Plan]")
    for key, value in plan.items():
        click.echo(f"{key}: {value}")
    if dry_run:
        update_secondbrain_status(
            sb_cfg.state_path,
            status="dry_run_completed",
            current_cycle="idle",
            current_step="",
            last_update_status="dry_run_completed",
            last_update_completed_at=secondbrain_now_iso(),
        )
        return

    try:
        if fetch_due and not skip_fetch:
            update_secondbrain_status(sb_cfg.state_path, current_step="fetch-chatgpt-export")
            result = _run_fetch_chatgpt_export(
                ctx,
                dry_run=False,
                newer_than_days=sb_cfg.fetch_newer_than_days,
                limit=5,
                force=False,
                open_link=False,
                register_zip=None,
            )
            update_secondbrain_status(
                sb_cfg.state_path,
                last_gpt_export_fetch_completed_at=secondbrain_now_iso(),
                last_gpt_export_fetch_status=result.status if result else "skipped",
            )
            if result and result.user_action_required:
                update_secondbrain_status(
                    sb_cfg.state_path,
                    status="waiting_for_user",
                    current_cycle="idle",
                    current_step="waiting_for_user_download",
                    last_update_status="waiting_for_user",
                    last_update_completed_at=secondbrain_now_iso(),
                )
                click.echo("[Secondbrain] waiting_for_user: download_chatgpt_export")
                return
        if sb_cfg.run_import:
            update_secondbrain_status(sb_cfg.state_path, current_step="import")
            ctx.invoke(import_cmd, dry_run=False)
        if sb_cfg.run_process:
            update_secondbrain_status(sb_cfg.state_path, current_step="process")
            ctx.invoke(process, dry_run=False, limit=process_limit if process_limit is not None else sb_cfg.process_limit)
        if sb_cfg.run_classify:
            update_secondbrain_status(sb_cfg.state_path, current_step="classify-notes")
            ctx.invoke(classify_notes, dry_run=False, limit=classify_limit if classify_limit is not None else sb_cfg.classify_limit)
        if sb_cfg.run_link:
            update_secondbrain_status(sb_cfg.state_path, current_step="link-notes")
            ctx.invoke(
                link_notes,
                note_path=None,
                limit=link_limit if link_limit is not None else sb_cfg.link_limit,
                dry_run=False,
                json_report=False,
                include_sensitive=False,
                force=False,
            )
        if sb_cfg.run_refresh_graph:
            update_secondbrain_status(sb_cfg.state_path, current_step="refresh-knowledge-graph")
            ctx.invoke(refresh_knowledge_graph)
        if sb_cfg.run_evaluate and not skip_evaluate:
            update_secondbrain_status(sb_cfg.state_path, current_step="evaluate-links")
            ctx.invoke(
                evaluate_links,
                limit=sb_cfg.evaluate_limit,
                dry_run=False,
                use_llm=None,
                only_suspicious=None,
                write_events=None,
                merge_snapshot=None,
                json_report=False,
            )
        update_secondbrain_status(
            sb_cfg.state_path,
            status="completed",
            current_cycle="idle",
            current_step="",
            last_update_status="completed",
            last_update_completed_at=secondbrain_now_iso(),
        )
    except Exception as exc:
        update_secondbrain_status(
            sb_cfg.state_path,
            status="failed",
            current_cycle="idle",
            current_step="failed",
            last_update_status="failed",
            last_error=str(exc),
            last_update_completed_at=secondbrain_now_iso(),
        )
        if sb_cfg.stop_on_error:
            raise
        click.echo(f"[secondbrain error] {exc}")


@main.command()
@click.option("--dry-run", is_flag=True, help="Preview what would be processed without writing files.")
@click.option("--limit", type=int, default=None, help="Maximum number of unprocessed raw notes to process.")
@click.pass_context
def process(ctx: click.Context, dry_run: bool, limit: int | None) -> None:
    """Generate LLM summaries for unprocessed raw AI chat notes."""
    cfg = ctx.obj["cfg"]
    vault_path = Path(cfg["obsidian"]["vault_path"])
    raw_notes_dir = vault_path / cfg["obsidian"]["raw_notes_dir"]
    summary_notes_dir = vault_path / cfg["obsidian"]["summary_notes_dir"]
    privacy_cfg = cfg.get("privacy", {}) or {}
    needs_review_dir = vault_path / privacy_cfg.get(
        "needs_review_dir", "00_Inbox/AI_Chats/Needs_Review"
    )
    privacy_filter = PrivacyFilter(
        sensitive_keywords=privacy_cfg.get("sensitive_keywords", []) or []
    )
    skip_if_sensitive = bool(privacy_cfg.get("skip_if_sensitive", False))
    _print_run_settings(
        ctx,
        "process",
        {
            "dry_run": dry_run,
            "limit": limit if limit is not None else "(none)",
            "raw_notes_dir": raw_notes_dir,
            "summary_notes_dir": summary_notes_dir,
            "needs_review_dir": needs_review_dir,
            "privacy.skip_if_sensitive": skip_if_sensitive,
            **_llm_settings(cfg),
        },
    )

    model = _llm_model_name(cfg)
    provider_name = _llm_provider_name(cfg)

    if not dry_run:
        provider = _build_llm_provider(cfg)
    else:
        provider = None  # type: ignore[assignment]

    logs_cfg = cfg.get("logs", {}) or {}
    agent_cfg = cfg.get("agent", {}) or {}
    agent_dir = agent_cfg.get("agent_dir", "_Agent")
    default_logs_dir = str(vault_path / agent_dir / "logs")
    logs_dir = Path(logs_cfg.get("logs_dir", default_logs_dir))

    targets = _find_process_targets(raw_notes_dir, limit=limit)
    if not targets:
        click.echo("No unprocessed raw chat notes found.")
        return

    if dry_run:
        click.echo("[dry-run] Previewing process from raw notes — no files will be written.\n")

    started_at = datetime.now(tz=timezone.utc)
    total = 0
    summarized = 0
    skipped = 0
    failed = 0
    review_required = 0
    output_paths: list[str] = []
    errors: list[str] = []

    classifier_cfg = cfg.get("classification", {}) or {}
    total_targets = len(targets)
    progress_started_at = time.monotonic()

    for target_index, target in enumerate(targets):
        conv = target.conv
        total += 1
        raw_note_path = target.raw_note_path or raw_notes_dir / conversation_filename(conv)
        summary_path = summary_notes_dir / summary_note_filename(conv)
        review_stem = safe_filename(f"{conv.source}_{conv.source_id}_needs_review")
        planned_review_path = needs_review_dir / f"{review_stem}.md"

        def progress(stage: str, percent: int, *, item_path: Path = raw_note_path, item_index: int = target_index) -> None:
            if dry_run:
                return
            click.echo(
                _format_operation_progress(
                    "요약진행",
                    item_path.relative_to(vault_path) if item_path.is_relative_to(vault_path) else item_path,
                    stage,
                    percent,
                    item_index=item_index,
                    total_items=total_targets,
                    elapsed_seconds=time.monotonic() - progress_started_at,
                    item_label="노트",
                )
            )

        progress("raw note import", 5)
        sensitivity = privacy_filter.check_conversation(conv)
        sensitivity_label = "high" if sensitivity.is_sensitive else "low"
        progress("분석 중", 15)

        if skip_if_sensitive and sensitivity.is_sensitive:
            review_required += 1
            output_paths.append(str(planned_review_path))
            if dry_run:
                click.echo(
                    f"  [would review] {conv.title!r} "
                    f"(sensitivity: {sensitivity_label}) "
                    f"→ {planned_review_path.name}"
                )
            else:
                actual_review_path = write_needs_review_note(
                    conv,
                    sensitivity.reasons,
                    needs_review_dir,
                    source_file=str(target.source_file or raw_note_path),
                    detected_sensitivity=sensitivity_label,
                )
                if raw_note_path.exists():
                    update_raw_note_needs_review(
                        raw_note_path,
                        actual_review_path,
                        sensitivity=sensitivity_label,
                    )
                output_paths[-1] = str(actual_review_path)
                click.echo(f"  [needs review] {conv.title!r} → {actual_review_path.name}")
                progress("review note 저장 완료", 100)
            continue

        if summary_path.exists():
            if not dry_run and raw_note_path.exists():
                update_raw_note_processed(raw_note_path, summary_path)
            skipped += 1
            click.echo(f"  [skip] {conv.title!r} (summary exists)")
            progress("기존 summary 확인 완료", 100)
            continue

        if dry_run:
            source_hint = f" [{raw_note_path.name}]" if target.raw_note_path else ""
            click.echo(
                f"  [would summarize] {conv.title!r}{source_hint} "
                f"(sensitivity: {sensitivity_label}) "
                f"→ {summary_path.name}"
            )
            summarized += 1
            output_paths.append(str(summary_path))
            continue

        try:
            click.echo(f"  [summarizing] {conv.title!r} [skill: summarize_ai_chat] …")
            assert provider is not None
            llm_conv = (
                privacy_filter.mask_conversation(conv)
                if sensitivity.is_sensitive
                else conv
            )
            progress("summary LLM 처리중", 35)
            summary_result = summarize_conversation_with_metadata(llm_conv, provider)
            progress("action item 추출중", 55)
            action_items = ActionItemExtractor(provider).extract(llm_conv)
            progress("local classification 처리중", 70)
            classification = Classifier(
                provider,
                projects=classifier_cfg.get("projects") or [],
                areas=classifier_cfg.get("areas") or [],
            ).classify(llm_conv)
            progress("summary note 저장중", 90)
            written_summary_path = write_summary_note(
                conv,
                summary_result.markdown_summary,
                summary_notes_dir,
                action_items=action_items,
                classification=classification,
                raw_note_path=raw_note_path.stem,
                linker_metadata=summary_result.linker_metadata,
            )
            if raw_note_path.exists():
                update_raw_note_processed(
                    raw_note_path,
                    written_summary_path,
                    sensitivity=sensitivity_label,
                )
            click.echo(f"  [done] {conv.title!r}")
            progress("저장/로그 완료", 100)
            summarized += 1
            output_paths.append(str(written_summary_path))
        except Exception as exc:
            failed += 1
            error_msg = f"{conv.title!r}: {exc}"
            errors.append(error_msg)
            review_path = write_needs_review_note(
                conv,
                [f"Processing failed: {exc}"],
                needs_review_dir,
                source_file=str(target.source_file or raw_note_path),
                detected_sensitivity=sensitivity_label,
            )
            if raw_note_path.exists():
                update_raw_note_needs_review(
                    raw_note_path,
                    review_path,
                    sensitivity=sensitivity_label,
                )
            output_paths.append(str(review_path))
            click.echo(f"  [failed] {conv.title!r} → {review_path.name}")
            progress("실패 review note 저장 완료", 100)

    if dry_run:
        click.echo(
            f"\n[dry-run] {summarized} would summarize, "
            f"{skipped} skipped, "
            f"{review_required} would review "
            f"(of {total} total). No files written."
        )
        return

    finished_at = datetime.now(tz=timezone.utc)
    report = ProcessingReport(
        command="process",
        started_at=started_at,
        finished_at=finished_at,
        model=model,
        provider=provider_name,
        processed_count=summarized,
        skipped_count=skipped,
        failed_count=failed,
        review_required_count=review_required,
        output_paths=output_paths,
        errors=errors,
    )
    report.next_actions = _default_next_actions(report)
    report_path = write_report(report, logs_dir)

    click.echo(
        "\nDone: "
        f"{summarized} summarized, "
        f"{skipped} skipped, "
        f"{failed} failed, "
        f"{review_required} review-required "
        f"(of {total} total)."
    )
    click.echo(f"Report written to: {report_path}")


@main.command()
@click.argument("query")
@click.option("--max-results", default=10, show_default=True, help="Maximum results to return.")
@click.pass_context
def search(ctx: click.Context, query: str, max_results: int) -> None:
    """Search the Obsidian vault with a keyword query."""
    cfg = ctx.obj["cfg"]
    vault_path = Path(cfg["obsidian"]["vault_path"])
    search_cfg = cfg.get("search", {}) or {}
    allowed_dirs = search_cfg.get("allowed_dirs") or ["."]
    excluded_dirs = search_cfg.get("excluded_dirs") or []
    _print_run_settings(
        ctx,
        "search",
        {
            "query": query,
            "max_results": max_results,
            "vault_path": vault_path,
            "search.allowed_dirs": allowed_dirs,
            "search.excluded_dirs": excluded_dirs,
        },
    )

    searcher = VaultSearch(vault_path, allowed_dirs=allowed_dirs, excluded_dirs=excluded_dirs)
    results = searcher.search(query, max_results=max_results)

    if not results:
        click.echo("No results found.")
        return

    click.echo(f"Found {len(results)} result(s) for {query!r}:\n")
    for i, r in enumerate(results, 1):
        try:
            rel = r.note_path.relative_to(vault_path)
        except ValueError:
            rel = r.note_path
        click.echo(f"{i}. [{r.score:.2f}] {r.title}")
        click.echo(f"   Path: {rel}")
        click.echo(f"   {r.snippet}")
        click.echo()


@main.command()
@click.argument("query")
@click.option("--max-sources", default=5, show_default=True, help="Maximum source notes to include.")
@click.option("--save", "save_note", is_flag=True, default=False, help="Write synthesis to syntheses_dir.")
@click.option("--dry-run", is_flag=True, help="Preview synthesis without writing files.")
@click.pass_context
def synthesize(ctx: click.Context, query: str, max_sources: int, save_note: bool, dry_run: bool) -> None:
    """Search the vault and synthesize an LLM answer grounded in your notes."""
    cfg = ctx.obj["cfg"]
    vault_path = Path(cfg["obsidian"]["vault_path"])
    search_cfg = cfg.get("search", {}) or {}
    allowed_dirs = search_cfg.get("allowed_dirs") or ["."]
    excluded_dirs = search_cfg.get("excluded_dirs") or []

    synth_cfg = cfg.get("synthesize", {}) or {}
    syntheses_dir = vault_path / synth_cfg.get("syntheses_dir", "30_Resources/Syntheses")
    _print_run_settings(
        ctx,
        "synthesize",
        {
            "query": query,
            "dry_run": dry_run,
            "save": save_note,
            "max_sources": max_sources,
            "vault_path": vault_path,
            "search.allowed_dirs": allowed_dirs,
            "search.excluded_dirs": excluded_dirs,
            "syntheses_dir": syntheses_dir,
            **_llm_settings(cfg),
        },
    )

    searcher = VaultSearch(vault_path, allowed_dirs=allowed_dirs, excluded_dirs=excluded_dirs)
    results = searcher.search(query, max_results=max_sources)

    if not results:
        click.echo("No relevant notes found for query.")
        return

    click.echo(f"Found {len(results)} source note(s) for synthesis.\n")
    for i, r in enumerate(results, 1):
        try:
            rel = r.note_path.relative_to(vault_path)
        except ValueError:
            rel = r.note_path
        click.echo(f"  {i}. [{r.score:.2f}] {r.title} — {rel}")

    if dry_run:
        click.echo(f"\n[dry-run] Would write synthesis to: {syntheses_dir / 'synthesis_<timestamp>_<query>.md'}")
        return

    provider = _build_llm_provider(cfg)

    synthesizer = KnowledgeSynthesizer(provider)
    synthesis_result = synthesizer.synthesize(query, results, max_sources=max_sources)

    click.echo(f"\n{synthesis_result.synthesis.strip()}\n")
    click.echo("Source wikilinks:")
    for link in synthesis_result.source_links:
        click.echo(f"  {link}")

    if save_note:
        out_path = write_synthesis_note(synthesis_result, syntheses_dir)
        click.echo(f"\nSynthesis saved to: {out_path}")


@main.command(name="generate-candidate")
@click.option(
    "--source", "source_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to a specific summary note. Scans summary_notes_dir when omitted.",
)
@click.option("--force", is_flag=True, help="Generate even if permanent_candidate is not set.")
@click.option("--dry-run", is_flag=True, help="Preview candidates without writing files.")
@click.pass_context
def generate_candidate(
    ctx: click.Context,
    source_path: Optional[Path],
    force: bool,
    dry_run: bool,
) -> None:
    """Generate permanent note candidates from eligible summary notes."""
    cfg = ctx.obj["cfg"]
    vault_path = Path(cfg["obsidian"]["vault_path"])
    summary_notes_dir = vault_path / cfg["obsidian"]["summary_notes_dir"]
    candidates_cfg = cfg.get("permanent_candidates", {}) or {}
    candidates_dir = vault_path / candidates_cfg.get("candidates_dir", "40_Permanent/Candidates")
    _print_run_settings(
        ctx,
        "generate-candidate",
        {
            "dry_run": dry_run,
            "force": force,
            "source": source_path if source_path is not None else "(summary_notes_dir)",
            "summary_notes_dir": summary_notes_dir,
            "candidates_dir": candidates_dir,
            **_llm_settings(cfg),
        },
    )

    if source_path is not None:
        candidates = [source_path]
    elif summary_notes_dir.exists():
        candidates = sorted(summary_notes_dir.glob("*.md"))
    else:
        candidates = []

    if not candidates:
        click.echo("No summary notes found.")
        return

    provider = _build_llm_provider(cfg) if not dry_run else None
    generator = PermanentCandidateGenerator(provider) if provider else None  # type: ignore[arg-type]

    generated = 0
    skipped = 0

    for note_path in candidates:
        eligible = force or is_permanent_candidate(note_path)
        if not eligible:
            skipped += 1
            click.echo(f"  [skip] {note_path.name} (permanent_candidate not set)")
            continue

        if dry_run:
            click.echo(
                f"  [dry-run] Would generate candidate for {note_path.name}"
                f" → {candidates_dir / ('candidate_*.md')}"
            )
            generated += 1
            continue

        assert generator is not None
        result = generator.generate(note_path)
        out_path = write_candidate_note(result, candidates_dir)
        click.echo(f"  [done] {note_path.name} → {out_path.name}")
        generated += 1

    verb = "would generate" if dry_run else "generated"
    click.echo(f"\nDone: {generated} {verb}, {skipped} skipped.")


@main.command(name="classify-notes")
@click.option("--dry-run", is_flag=True, help="Preview note linking without writing files.")
@click.option("--limit", type=int, default=None, help="Maximum number of notes to classify.")
@click.pass_context
def classify_notes(ctx: click.Context, dry_run: bool, limit: int | None) -> None:
    """Classify summary notes into Project/Area links and category candidates."""
    cfg = ctx.obj["cfg"]
    vault_path, classification_cfg, classification_dir, candidates_dir = _classification_paths(cfg)
    target_dirs = _required_list(classification_cfg, "target_dirs", "classification")
    excluded_dirs = _required_list(classification_cfg, "excluded_dirs", "classification")
    classification_axes = axes_from_config(classification_cfg)
    thresholds = _classification_thresholds(classification_cfg)
    _print_run_settings(
        ctx,
        "classify-notes",
        {
            "dry_run": dry_run,
            "limit": limit if limit is not None else "(none)",
            "target_dirs": target_dirs,
            "excluded_dirs": excluded_dirs,
            "classification_dir": classification_dir,
            "category_candidates_dir": candidates_dir,
            **_llm_settings(cfg),
            **_classification_settings(classification_cfg),
            **_classification_escalation_settings(classification_cfg),
        },
    )

    catalog = build_domain_catalog(vault_path, axes=classification_axes)
    target_notes = target_markdown_notes(vault_path, target_dirs, excluded_dirs)
    sync_updates: list[tuple[Path, dict[str, str]]] = []
    metadata_updates: list[tuple[Path, list[str]]] = []
    for note_path in target_notes:
        updates = sync_axis_fields_from_links(
            note_path,
            catalog,
            axes=classification_axes,
            dry_run=dry_run,
        )
        if updates:
            sync_updates.append((note_path, updates))
        fields = backfill_linker_metadata_fields(note_path, dry_run=dry_run)
        if fields:
            metadata_updates.append((note_path, fields))

    for note_path, updates in sync_updates:
        rel = note_path.relative_to(vault_path)
        update_text = ", ".join(f"{key}={value}" for key, value in updates.items())
        prefix = "[would sync]" if dry_run else "[sync]"
        click.echo(f"  {prefix} {rel} {update_text}")

    for note_path, fields in metadata_updates:
        rel = note_path.relative_to(vault_path)
        prefix = "[would backfill]" if dry_run else "[backfill]"
        click.echo(f"  {prefix} {rel} {', '.join(fields)}")

    notes = candidate_summary_notes(
        vault_path,
        target_dirs=target_dirs,
        excluded_dirs=excluded_dirs,
        limit=limit,
    )
    if not notes:
        if sync_updates:
            changed = "would sync" if dry_run else "synced"
            click.echo(
                f"\nDone: {len(sync_updates)} note(s) {changed}; "
                f"{len(metadata_updates)} note(s) metadata backfilled; "
                "no notes found for classification."
            )
            return
        if metadata_updates:
            changed = "would backfill" if dry_run else "backfilled"
            click.echo(
                f"\nDone: {len(metadata_updates)} note(s) {changed}; "
                "no notes found for classification."
            )
            return
        click.echo("No notes found for classification.")
        return

    if dry_run:
        click.echo("[dry-run] Previewing classification — no files will be written.\n")

    if dry_run:
        for note_path in notes:
            click.echo(f"  [would classify] {note_path.relative_to(vault_path)}")
        click.echo(
            f"\n[dry-run] {len(notes)} note(s) would be classified "
            f"against {len(catalog.domains)} Project/Area domain(s)."
        )
        return

    primary_provider = _build_llm_provider(cfg)
    escalation_cfg = _required(classification_cfg, "escalation", "classification")
    if not isinstance(escalation_cfg, dict):
        raise click.ClickException("Invalid config value: classification.escalation must be a map.")
    claude_provider = (
        _build_anthropic_provider(cfg)
        if bool(_required(escalation_cfg, "enabled", "classification.escalation"))
        else None
    )
    feedback_context = read_feedback_context(
        classification_dir,
        max_lines=_required_int(
            escalation_cfg,
            "max_feedback_examples",
            "classification.escalation",
        ),
    )

    linked = 0
    candidates = 0
    review = 0
    total_notes = len(notes)
    started_at = time.monotonic()
    for index, note_path in enumerate(notes):
        rel = note_path.relative_to(vault_path)

        def progress(stage: str, percent: int, *, rel_path: Path = rel, note_index: int = index) -> None:
            click.echo(
                _format_classification_progress(
                    rel_path,
                    stage,
                    percent,
                    note_index=note_index,
                    total_notes=total_notes,
                    elapsed_seconds=time.monotonic() - started_at,
                )
            )

        decision = classify_note(
            note_path,
            catalog,
            primary_provider,
            axes=classification_axes,
            claude_provider=claude_provider,
            feedback_context=feedback_context,
            progress_callback=progress,
            **thresholds,
        )
        if decision.status == "linked":
            links = apply_link_decision(
                note_path,
                decision,
                catalog,
                axes=classification_axes,
                vault_path=vault_path,
                dry_run=dry_run,
            )
            linked += 1
            click.echo(
                _format_classification_result(
                    decision,
                    rel,
                    axes=classification_axes,
                    outputs=links,
                )
            )
        elif decision.status == "candidate":
            paths = write_category_candidates(
                vault_path,
                candidates_dir,
                note_path,
                decision,
                axes=classification_axes,
                dry_run=dry_run,
            )
            if not dry_run:
                apply_link_decision(
                    note_path,
                    decision,
                    catalog,
                    axes=classification_axes,
                    vault_path=vault_path,
                    dry_run=False,
            )
            candidates += 1
            outputs = [p.name for p in paths] if paths else ["(none)"]
            click.echo(
                _format_classification_result(
                    decision,
                    rel,
                    axes=classification_axes,
                    outputs=outputs,
                )
            )
        else:
            if not dry_run:
                apply_link_decision(
                    note_path,
                    decision,
                    catalog,
                    axes=classification_axes,
                    vault_path=vault_path,
                    dry_run=False,
                )
            review += 1
            click.echo(_format_classification_result(decision, rel, axes=classification_axes))

        if not dry_run:
            write_decision_log(
                classification_dir,
                {
                    "note": str(rel),
                    "status": decision.status,
                    "method": decision.method,
                    "confidence": decision.confidence,
                    "matches": [m.__dict__ for m in decision.matches],
                    "new_categories": [c.__dict__ for c in decision.new_categories],
                    "linker_strategy": (
                        decision.linker_strategy.to_frontmatter()
                        if decision.linker_strategy
                        else None
                    ),
                    "classification_gate": (
                        decision.classification_gate.to_frontmatter()
                        if decision.classification_gate
                        else None
                    ),
                    "rationale": decision.rationale,
                },
            )
        progress("저장/로그 완료", 100)

    verb = "would classify" if dry_run else "classified"
    click.echo(
        f"\nDone: {len(notes)} {verb}; "
        f"{linked} linked, {candidates} candidate, {review} needs_review."
    )


def _format_classification_result(
    decision,
    note_path: Path,
    *,
    axes=None,
    outputs: list[str] | None = None,
) -> str:
    lines = [
        "[분류결과]",
        f"노트: {note_path}",
        f"상태: {decision.status}",
        f"방법: {decision.method}",
        "분류 축:",
    ]
    axis_keys = [axis.key for axis in axes] if axes is not None else []
    match_by_axis = {match.kind: match for match in decision.matches}
    proposal_by_axis = {proposal.kind: proposal for proposal in decision.new_categories}
    if axis_keys:
        for axis_key in axis_keys:
            match = match_by_axis.get(axis_key)
            proposal = proposal_by_axis.get(axis_key)
            if match:
                lines.append(
                    f"  - {match.kind}: {match.title} "
                    f"(existing, confidence={match.confidence:.2f})"
                )
            elif proposal:
                lines.append(
                    f"  - {proposal.kind}: {proposal.title} "
                    f"(new, confidence={proposal.confidence:.2f})"
                )
            else:
                lines.append(f"  - {axis_key}: (unclassified, confidence=0.00)")
    else:
        for match in decision.matches:
            lines.append(
                f"  - {match.kind}: {match.title} "
                f"(existing, confidence={match.confidence:.2f})"
            )
        for proposal in decision.new_categories:
            lines.append(
                f"  - {proposal.kind}: {proposal.title} "
                f"(new, confidence={proposal.confidence:.2f})"
            )
    if not axis_keys and not decision.matches and not decision.new_categories:
        lines.append("  - (none)")
    strategy = getattr(decision, "linker_strategy", None)
    if strategy is not None:
        lines.extend(
            [
                "Linker strategy:",
                f"  - abstraction_level: {strategy.abstraction_level}",
                f"  - knowledge_role: {strategy.knowledge_role}",
                f"  - salience: {strategy.salience}",
                f"  - linker_mode: {strategy.linker_mode}",
                f"  - semantic_density: {strategy.semantic_density}",
                "  - relation_priors: "
                + (", ".join(strategy.relation_priors) if strategy.relation_priors else "(none)"),
            ]
        )
    gate = getattr(decision, "classification_gate", None)
    if gate is not None:
        lines.extend(
            [
                "Classification gate:",
                f"  - complexity: {gate.complexity}",
                f"  - importance: {gate.importance}",
                f"  - depth: {gate.depth}",
                f"  - ambiguity: {gate.ambiguity_level}",
                f"  - escalate_to_claude: {gate.escalate_to_claude}",
            ]
        )
    if outputs:
        lines.extend(["결과:", *[f"  - {output}" for output in outputs if output]])
    lines.append("Rationale:")
    axis_rationales = [
        (item.kind, item.rationale)
        for item in [*decision.matches, *decision.new_categories]
        if item.rationale
    ]
    if axis_rationales:
        for kind, rationale in axis_rationales:
            lines.append(f"  - {kind}: {' '.join(str(rationale).split())}")
    if decision.rationale:
        lines.append(f"  - overall: {' '.join(str(decision.rationale).split())}")
    if not axis_rationales and not decision.rationale:
        lines.append("  - (none)")
    return "\n".join(lines) + "\n"


def _format_classification_progress(
    note_path: Path,
    stage: str,
    note_percent: int,
    *,
    note_index: int,
    total_notes: int,
    elapsed_seconds: float | None = None,
) -> str:
    return _format_operation_progress(
        "분류진행",
        note_path,
        stage,
        note_percent,
        item_index=note_index,
        total_items=total_notes,
        elapsed_seconds=elapsed_seconds,
        item_label="노트",
    )


def _format_operation_progress(
    label: str,
    item_path: Path,
    stage: str,
    item_percent: int,
    *,
    item_index: int,
    total_items: int,
    elapsed_seconds: float | None = None,
    item_label: str = "항목",
) -> str:
    clamped_note = max(0, min(100, int(item_percent)))
    safe_total = max(1, int(total_items))
    completed_notes = max(0, min(item_index, safe_total))
    overall_percent = int(((completed_notes + clamped_note / 100) / safe_total) * 100)
    overall_percent = max(0, min(100, overall_percent))
    eta = _progress_eta(overall_percent, elapsed_seconds)
    return (
        f"[{label}] "
        f"전체 {_progress_bar(overall_percent)} {overall_percent:3d}% "
        f"({min(item_index + 1, safe_total)}/{safe_total}) "
        f"남은시간 {eta} | "
        f"{item_label} {_progress_bar(clamped_note)} {clamped_note:3d}% "
        f"{stage} | {item_path}"
    )


def _progress_bar(percent: int, *, width: int = 20) -> str:
    clamped = max(0, min(100, int(percent)))
    filled = int(round(width * clamped / 100))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _progress_eta(overall_percent: int, elapsed_seconds: float | None) -> str:
    if elapsed_seconds is None or elapsed_seconds < 0 or overall_percent <= 0:
        return "--:--"
    if overall_percent >= 100:
        return "00:00"
    estimated_total = elapsed_seconds / (overall_percent / 100)
    remaining = max(0, int(round(estimated_total - elapsed_seconds)))
    return _format_duration(remaining)


def _format_duration(seconds: int) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


@main.command(name="link-notes")
@click.option("--note", "note_path", default=None, help="Specific note path to link.")
@click.option("--limit", type=int, default=None, help="Maximum source notes to process.")
@click.option("--dry-run", is_flag=True, help="Preview links without writing files.")
@click.option("--json-report", is_flag=True, help="Print a machine-readable JSON report.")
@click.option("--include-sensitive", is_flag=True, help="Include sensitivity: high notes.")
@click.option("--force", is_flag=True, help="Re-link notes even when linking_status is completed.")
@click.pass_context
def link_notes(
    ctx: click.Context,
    note_path: str | None,
    limit: int | None,
    dry_run: bool,
    json_report: bool,
    include_sensitive: bool,
    force: bool,
) -> None:
    """Create semantic note-to-note links and graph exports."""
    cfg = ctx.obj["cfg"]
    vault_path, linker_cfg, graph_dir, candidates_dir, _ = _linker_paths(cfg)
    target_dirs = _linker_target_dirs(cfg, linker_cfg)
    excluded_dirs = _linker_excluded_dirs(linker_cfg)
    allowed_relations = _linker_allowed_relations(linker_cfg)
    thresholds = _linker_thresholds(linker_cfg)
    escalation_cfg = _linker_escalation_config(linker_cfg)
    write_obsidian = _linker_write_obsidian(linker_cfg)
    link_candidates_enabled = _linker_candidates_enabled(linker_cfg)
    relation_auto_link_thresholds = _linker_relation_auto_link_thresholds(linker_cfg)
    relation_auto_link_default_threshold = _linker_relation_auto_link_default_threshold(linker_cfg)
    relation_auto_link_excluded = _linker_relation_auto_link_excluded(linker_cfg)
    max_prompt_chars = _linker_max_prompt_chars(linker_cfg)
    max_candidates = _required_int(
        linker_cfg,
        "max_candidates",
        "linker",
    ) if "max_candidates" in linker_cfg else 25
    cache_max_bytes = _linker_cache_max_bytes(linker_cfg)
    _print_run_settings(
        ctx,
        "link-notes",
        {
            "dry_run": dry_run,
            "limit": limit if limit is not None else "(none)",
            "note": note_path or "(all eligible)",
            "include_sensitive": include_sensitive,
            "force": force,
            "target_dirs": ", ".join(target_dirs),
            "excluded_dirs": ", ".join(excluded_dirs),
            **_linker_settings(linker_cfg),
            **_llm_settings(cfg),
        },
    )

    all_notes = linker_target_note_paths(
        vault_path,
        target_dirs=target_dirs,
        excluded_dirs=excluded_dirs,
        include_sensitive=include_sensitive,
    )
    if note_path:
        source = _resolve_vault_note(vault_path, note_path)
        source_notes = [source] if source.exists() else []
        if source.exists() and source not in all_notes:
            all_notes.append(source)
    else:
        source_notes = all_notes[: limit if limit is not None else None]
    if not source_notes:
        click.echo("No eligible notes found for linking.")
        if not dry_run:
            snapshot = write_knowledge_graph_snapshot(vault_path, graph_dir, all_notes)
            click.echo(f"Knowledge graph snapshot updated: {snapshot}")
        return
    skipped_completed: list[Path] = []
    if not force:
        pending_notes = []
        for source in source_notes:
            if note_linking_completed(source):
                skipped_completed.append(source)
            else:
                pending_notes.append(source)
        source_notes = pending_notes
        for skipped in skipped_completed:
            click.echo(f"  [skip linked] {skipped.relative_to(vault_path)} (linking_status=completed)")
    if not source_notes:
        click.echo(f"Done: 0 note(s) linked; {len(skipped_completed)} skipped_completed.")
        if not dry_run:
            snapshot = write_knowledge_graph_snapshot(vault_path, graph_dir, all_notes)
            click.echo(f"Knowledge graph snapshot updated: {snapshot}")
        return

    provider = _build_llm_provider(cfg)
    claude_provider = (
        _LazyLLMProvider(lambda: _build_anthropic_provider(cfg))
        if bool(escalation_cfg["enabled"])
        else None
    )
    report = {
        "scanned_notes": len(all_notes),
        "skipped_completed": [str(path.relative_to(vault_path)) for path in skipped_completed],
        "processed_notes": [],
        "linked": 0,
        "candidate": 0,
        "graph_only": 0,
    }
    all_links = []
    if dry_run:
        click.echo("Linker dry-run\n")

    total_sources = len(source_notes)
    link_started_at = time.monotonic()
    representation_cache = (
        RepresentationCache(cache_max_bytes)
        if cache_max_bytes > 0
        else None
    )
    for source_index, source in enumerate(source_notes):
        rel_source = source.relative_to(vault_path)

        def progress(stage: str, percent: int, *, rel_path: Path = rel_source, item_index: int = source_index) -> None:
            click.echo(
                _format_operation_progress(
                    "링크진행",
                    rel_path,
                    stage,
                    percent,
                    item_index=item_index,
                    total_items=total_sources,
                    elapsed_seconds=time.monotonic() - link_started_at,
                    item_label="노트",
                )
            )

        result = link_note(
            source,
            vault_path,
            provider,
            note_paths=all_notes,
            max_candidates=max_candidates,
            auto_link_threshold=thresholds["auto_link_threshold"],
            candidate_threshold=thresholds["candidate_threshold"],
            write_obsidian=write_obsidian,
            allowed_relations=allowed_relations,
            progress_callback=progress,
            representation_cache=representation_cache,
            claude_provider=claude_provider,
            escalation_enabled=bool(escalation_cfg["enabled"]),
            escalate_on_candidate=bool(escalation_cfg["on_candidate"]),
            candidate_requires_high_value=bool(escalation_cfg["candidate_requires_high_value"]),
            escalate_on_high_value_no_links=bool(escalation_cfg["on_high_value_no_links"]),
            high_value_linker_modes=escalation_cfg["high_value_linker_modes"],
            high_value_salience=escalation_cfg["high_value_salience"],
            link_candidates_enabled=link_candidates_enabled,
            max_prompt_chars=max_prompt_chars,
            relation_auto_link_thresholds=relation_auto_link_thresholds,
            relation_auto_link_default_threshold=relation_auto_link_default_threshold,
            relation_auto_link_excluded=relation_auto_link_excluded,
        )
        all_links.extend(result.links)
        obsidian_related_links = []
        if not dry_run:
            progress("graph/candidate 저장중", 97)
            write_graph_events(graph_dir, result.links)
            apply_obsidian_links(
                source,
                result.links,
                dry_run=not write_obsidian,
                relation_auto_link_thresholds=relation_auto_link_thresholds,
                relation_auto_link_default_threshold=relation_auto_link_default_threshold,
                relation_auto_link_excluded=relation_auto_link_excluded,
            )
            if write_obsidian:
                obsidian_related_links = _read_note_related_links(source)
            if link_candidates_enabled:
                write_link_candidates(vault_path, candidates_dir, result.links)
            mark_linking_completed(source, result)
        else:
            obsidian_related_links = _unique_output_strings(
                link.target for link in result.links if link.write_to_obsidian
            )
        counts = {
            "linked": len(result.linked),
            "candidate": len(result.candidate_links),
            "graph_only": len([link for link in result.links if link.status == "graph_only"]),
        }
        report["linked"] += counts["linked"]
        report["candidate"] += counts["candidate"]
        report["graph_only"] += counts["graph_only"]
        report["processed_notes"].append(
            {
                "source": str(source.relative_to(vault_path)),
                "candidate_count": len(result.candidates),
                "prompt_chars": result.prompt_chars,
                "candidates_trimmed": result.candidates_trimmed,
                "escalated": result.escalated,
                "escalation_reason": result.escalation_reason,
                "links": [link.to_event() for link in result.links],
                "obsidian_related_links": obsidian_related_links,
                "rejected_candidates": result.rejected_candidates,
            }
        )
        click.echo(
            _format_linker_result(
                result,
                source.relative_to(vault_path),
                dry_run=dry_run,
                obsidian_related_links=obsidian_related_links,
            )
        )
        progress("저장/로그 완료", 100)

    if not dry_run:
        snapshot = write_knowledge_graph_snapshot(vault_path, graph_dir, all_notes, all_links)
        click.echo(f"Knowledge graph snapshot updated: {snapshot}")

    click.echo(
        f"Done: {len(source_notes)} note(s) linked; "
        f"{len(skipped_completed)} skipped_completed; "
        f"{report['linked']} linked, {report['candidate']} candidate, "
        f"{report['graph_only']} graph_only."
    )
    if json_report:
        click.echo(json.dumps(report, ensure_ascii=False, indent=2))


def _resolve_vault_note(vault_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    if path.suffix != ".md":
        path = path.with_suffix(".md")
    return vault_path / path


def _format_linker_result(
    result,
    note_path: Path,
    *,
    dry_run: bool,
    obsidian_related_links: list[str] | None = None,
) -> str:
    lines = [
        "[링크결과]",
        f"노트: {note_path}",
        f"후보 수: {len(result.candidates)}",
        f"prompt chars: {result.prompt_chars}",
        f"trimmed candidates: {result.candidates_trimmed}",
        f"Claude escalation: {'yes' if result.escalated else 'no'}",
    ]
    if result.escalation_reason:
        lines.append(f"Escalation reason: {result.escalation_reason}")
    related_links = obsidian_related_links or []
    lines.append("Obsidian related_links:")
    if related_links:
        for link in related_links:
            lines.append(f"  - {link}")
    else:
        lines.append("  - (none)")
    if not result.links:
        lines.append("Graph links: (none)")
        return "\n".join(lines) + "\n"
    lines.append("Graph links:")
    for link in result.links:
        action = {
            "linked": "would_write_obsidian" if dry_run and link.write_to_obsidian else "write_obsidian" if link.write_to_obsidian else "graph_linked",
            "candidate": "would_create_candidate" if dry_run else "create_candidate",
            "graph_only": "graph_only",
        }.get(link.status, link.status)
        lines.extend(
            [
                f"  - {link.target_path}",
                f"    relation: {link.relation}",
                f"    confidence: {link.confidence:.2f}",
                f"    status: {link.status}",
                f"    action: {action}",
                f"    rationale: {' '.join(link.rationale.split())}",
            ]
        )
    return "\n".join(lines) + "\n"


def _read_note_related_links(path: Path) -> list[str]:
    fm, _ = read_note(path)
    return _unique_output_strings(_list_output_strings(fm.get("related_links")))


def _list_output_strings(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return []


def _unique_output_strings(values) -> list[str]:
    seen = set()
    result = []
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


@main.command(name="review-links")
@click.pass_context
def review_links(ctx: click.Context) -> None:
    """Write an Obsidian dashboard for pending semantic link candidates."""
    cfg = ctx.obj["cfg"]
    vault_path, linker_cfg, _, candidates_dir, reviews_dir = _linker_paths(cfg)
    review_path = reviews_dir / "Link Review.md"
    _print_run_settings(
        ctx,
        "review-links",
        {
            "link_candidates_dir": candidates_dir,
            "review_path": review_path,
            **_linker_settings(linker_cfg),
        },
    )
    out_path = write_link_review_dashboard(vault_path, candidates_dir, review_path)
    click.echo(f"Link review written to: {out_path}")


@main.command(name="sync-obsidian-links")
@click.option("--dry-run", is_flag=True, help="Preview graph link projection without writing notes.")
@click.pass_context
def sync_obsidian_links(ctx: click.Context, dry_run: bool) -> None:
    """Project existing semantic graph links into source Obsidian notes."""
    cfg = ctx.obj["cfg"]
    vault_path, linker_cfg, graph_dir, _, _ = _linker_paths(cfg)
    _print_run_settings(
        ctx,
        "sync-obsidian-links",
        {
            "dry_run": dry_run,
            "graph_dir": graph_dir,
            "write_fields": "semantic_links, related_links, ## 관련 노트",
            **_linker_settings(linker_cfg),
        },
    )
    if not _linker_write_obsidian(linker_cfg):
        click.echo("Done: 0 link(s) projected into 0 source note(s).")
        click.echo("Obsidian projection is disabled by config: linker.write_obsidian=false.")
        return
    result = project_graph_links_to_obsidian(
        vault_path,
        graph_dir,
        dry_run=dry_run,
        relation_auto_link_thresholds=_linker_relation_auto_link_thresholds(linker_cfg),
        relation_auto_link_default_threshold=_linker_relation_auto_link_default_threshold(linker_cfg),
        relation_auto_link_excluded=_linker_relation_auto_link_excluded(linker_cfg),
    )
    action = "would project" if dry_run else "projected"
    click.echo(
        f"Done: {result['projected_links']} link(s) {action} "
        f"into {result['source_notes']} source note(s)."
    )
    if not dry_run:
        note_paths = linker_target_note_paths(
            vault_path,
            target_dirs=_linker_target_dirs(cfg, linker_cfg),
            excluded_dirs=_linker_excluded_dirs(linker_cfg),
        )
        snapshot = write_knowledge_graph_snapshot(vault_path, graph_dir, note_paths)
        click.echo(f"Knowledge graph snapshot updated: {snapshot}")


@main.command(name="refresh-knowledge-graph")
@click.pass_context
def refresh_knowledge_graph(ctx: click.Context) -> None:
    """Rebuild the machine-readable knowledge graph snapshot without editing notes."""
    cfg = ctx.obj["cfg"]
    vault_path, linker_cfg, graph_dir, _, _ = _linker_paths(cfg)
    _print_run_settings(
        ctx,
        "refresh-knowledge-graph",
        {
            "graph_dir": graph_dir,
            "read_from": graph_dir / "semantic_edges.jsonl",
            "write_to": graph_dir / "knowledge_graph.json",
            "writes_obsidian_notes": False,
            **_linker_settings(linker_cfg),
        },
    )
    note_paths = linker_target_note_paths(
        vault_path,
        target_dirs=_linker_target_dirs(cfg, linker_cfg),
        excluded_dirs=_linker_excluded_dirs(linker_cfg),
    )
    snapshot = write_knowledge_graph_snapshot(vault_path, graph_dir, note_paths)
    click.echo(f"Knowledge graph snapshot updated: {snapshot}")
    click.echo("Obsidian notes were not modified.")


@main.command(name="evaluate-links")
@click.option("--limit", type=int, default=None, help="Maximum semantic edges to evaluate.")
@click.option("--dry-run", is_flag=True, help="Preview evaluations without writing graph files.")
@click.option(
    "--use-llm/--no-llm",
    default=None,
    help="Override evaluator.use_llm for this run.",
)
@click.option(
    "--only-suspicious/--all-links",
    default=None,
    help="Evaluate only edges flagged by deterministic precheck.",
)
@click.option(
    "--write-events/--no-write-events",
    default=None,
    help="Write evaluation_events.jsonl for visualizer replay.",
)
@click.option(
    "--merge-snapshot/--no-merge-snapshot",
    default=None,
    help="Merge latest evaluation metadata into knowledge_graph.json.",
)
@click.option("--json-report", is_flag=True, help="Print a machine-readable JSON report.")
@click.pass_context
def evaluate_links(
    ctx: click.Context,
    limit: int | None,
    dry_run: bool,
    use_llm: bool | None,
    only_suspicious: bool | None,
    write_events: bool | None,
    merge_snapshot: bool | None,
    json_report: bool,
) -> None:
    """Evaluate semantic link quality without editing Obsidian notes."""
    cfg = ctx.obj["cfg"]
    vault_path, linker_cfg, _, _, _ = _linker_paths(cfg)
    evaluator_cfg = _evaluator_config(cfg)
    graph_dir = _evaluator_graph_dir(cfg, linker_cfg, evaluator_cfg)
    effective_use_llm = _evaluator_use_llm(evaluator_cfg) if use_llm is None else use_llm
    effective_only_suspicious = (
        _evaluator_only_suspicious(evaluator_cfg)
        if only_suspicious is None
        else only_suspicious
    )
    effective_write_events = (
        _evaluator_write_events(evaluator_cfg)
        if write_events is None
        else write_events
    )
    effective_merge_snapshot = (
        _evaluator_merge_snapshot(evaluator_cfg)
        if merge_snapshot is None
        else merge_snapshot
    )
    event_bus_cfg = _evaluator_event_bus_config(evaluator_cfg)
    effective_limit = limit if limit is not None else _evaluator_max_edges(evaluator_cfg)
    _print_run_settings(
        ctx,
        "evaluate-links",
        {
            "dry_run": dry_run,
            "writes_obsidian_notes": False,
            "effective.limit": effective_limit if effective_limit is not None else "(none)",
            **_evaluator_settings(cfg, linker_cfg, evaluator_cfg),
            "effective.use_llm": effective_use_llm,
            "effective.only_suspicious": effective_only_suspicious,
            "effective.write_events": effective_write_events,
            "effective.merge_snapshot": effective_merge_snapshot,
        },
    )
    edge_events = read_semantic_edge_events(graph_dir)
    if not edge_events:
        click.echo("No semantic edge events found. Run link-notes first.")
        return

    event_bus = EvaluationEventBus(event_bus_cfg) if event_bus_cfg.enabled else None
    if event_bus is not None:
        event_bus.start()
        click.echo(f"Evaluation event bus listening: {event_bus.url}")

    provider = _build_evaluator_llm_provider(cfg, evaluator_cfg) if effective_use_llm else None
    evaluations = []
    skipped = 0
    missing_notes = 0
    started_at = time.monotonic()
    total_candidates = len(edge_events)
    try:
        for edge_index, edge in enumerate(edge_events):
            if effective_limit is not None and len(evaluations) >= effective_limit:
                break
            resolved = resolve_edge_notes(edge, vault_path)
            if resolved is None:
                missing_notes += 1
                continue
            source_rep, target_rep = resolved
            _publish_evaluation_bus_event(
                event_bus,
                "select_source",
                edge,
                progress=0.05,
                edge_index=edge_index,
                total_edges=total_candidates,
            )
            _publish_evaluation_bus_event(
                event_bus,
                "scan_candidate",
                edge,
                progress=0.20,
                edge_index=edge_index,
                total_edges=total_candidates,
            )
            deterministic = evaluate_edge_deterministic(edge, source_rep, target_rep)
            if effective_only_suspicious and deterministic.precheck_status != "suspicious":
                skipped += 1
                continue
            click.echo(
                _format_operation_progress(
                    "평가진행",
                    Path(str(edge.get("source") or "")),
                    "LLM 평가중" if effective_use_llm else "deterministic 평가중",
                    min(99, int((edge_index + 1) / max(total_candidates, 1) * 100)),
                    item_index=edge_index,
                    total_items=total_candidates,
                    elapsed_seconds=time.monotonic() - started_at,
                    item_label="edge",
                )
            )
            _publish_evaluation_bus_event(
                event_bus,
                "evaluate_relation",
                edge,
                progress=0.45,
                edge_index=edge_index,
                total_edges=total_candidates,
                stage="llm_waiting" if provider is not None and deterministic.precheck_status != "skip" else "deterministic",
            )
            if provider is not None and deterministic.precheck_status != "skip":
                evaluation = evaluate_edge_with_llm(edge, source_rep, target_rep, provider)
            else:
                evaluation = deterministic
            evaluations.append(evaluation)
            if event_bus is not None:
                for event in evaluation_progress_events(evaluation):
                    event_bus.publish({
                        **event,
                        "edge_index": edge_index,
                        "total_edges": total_candidates,
                    })
            if not dry_run:
                write_link_evaluations(graph_dir, [evaluation])
                if effective_write_events:
                    write_evaluation_events(graph_dir, [evaluation])
            click.echo(_format_link_evaluation_result(evaluation))
    finally:
        if event_bus is not None:
            event_bus.publish(
                {
                    "event": "run_complete",
                    "progress": 1.0,
                    "evaluated": len(evaluations),
                    "skipped_by_filter": skipped,
                    "missing_note_pair": missing_notes,
                }
            )
            event_bus.stop()

    if not dry_run:
        if effective_merge_snapshot:
            merge_latest_evaluations_into_snapshot(graph_dir)
        click.echo(f"Link evaluations written to: {graph_dir / 'link_evaluations.jsonl'}")
        if effective_write_events:
            click.echo(f"Evaluation events written to: {graph_dir / 'evaluation_events.jsonl'}")
        if effective_merge_snapshot:
            click.echo(f"Knowledge graph evaluation metadata updated: {graph_dir / 'knowledge_graph.json'}")
    else:
        click.echo("Dry-run: graph evaluation files were not written.")
    click.echo(
        f"Done: {len(evaluations)} edge(s) evaluated; "
        f"{skipped} skipped_by_filter; {missing_notes} missing_note_pair."
    )
    if json_report:
        click.echo(
            json.dumps(
                {
                    "evaluated": [evaluation.to_event() for evaluation in evaluations],
                    "skipped_by_filter": skipped,
                    "missing_note_pair": missing_notes,
                    "dry_run": dry_run,
                    "use_llm": effective_use_llm,
                },
                ensure_ascii=False,
                indent=2,
            )
        )


def _format_link_evaluation_result(evaluation) -> str:
    lines = [
        "[링크평가]",
        f"source: {evaluation.source}",
        f"target: {evaluation.target}",
        f"relation: {evaluation.relation}",
        f"link confidence: {evaluation.link_confidence:.2f}",
        f"overall quality: {evaluation.overall_quality:.2f}",
        f"verdict: {evaluation.verdict}",
        f"precheck: {evaluation.precheck_status}",
    ]
    if evaluation.precheck_reasons:
        lines.append("precheck reasons:")
        for reason in evaluation.precheck_reasons:
            lines.append(f"  - {reason}")
    lines.extend(
        [
            "scores:",
            f"  - semantic_relatedness: {evaluation.semantic_relatedness:.2f}",
            f"  - reasonableness: {evaluation.reasonableness:.2f}",
            f"  - knowledge_utility: {evaluation.knowledge_utility:.2f}",
            f"  - relation_precision: {evaluation.relation_precision:.2f}",
            f"  - evidence_grounding: {evaluation.evidence_grounding:.2f}",
            f"rationale: {' '.join(evaluation.rationale.split())}",
        ]
    )
    return "\n".join(lines) + "\n"


def _publish_evaluation_bus_event(
    event_bus: EvaluationEventBus | None,
    event_name: str,
    edge: dict,
    *,
    progress: float,
    edge_index: int,
    total_edges: int,
    stage: str | None = None,
) -> None:
    if event_bus is None:
        return
    payload = {
        "event": event_name,
        "source": str(edge.get("source") or ""),
        "target": str(edge.get("target") or ""),
        "relation": str(edge.get("relation") or ""),
        "confidence": edge.get("confidence") or edge.get("strength"),
        "progress": progress,
        "edge_index": edge_index,
        "total_edges": total_edges,
    }
    if stage:
        payload["stage"] = stage
    event_bus.publish(payload)


@main.command(name="apply-link-feedback")
@click.option("--dry-run", is_flag=True, help="Preview feedback application without writing files.")
@click.pass_context
def apply_link_feedback(ctx: click.Context, dry_run: bool) -> None:
    """Apply approve/reject/correct decisions from link candidate notes."""
    cfg = ctx.obj["cfg"]
    vault_path, linker_cfg, graph_dir, candidates_dir, _ = _linker_paths(cfg)
    target_dirs = _linker_target_dirs(cfg, linker_cfg)
    excluded_dirs = _linker_excluded_dirs(linker_cfg)
    _print_run_settings(
        ctx,
        "apply-link-feedback",
        {
            "dry_run": dry_run,
            "link_candidates_dir": candidates_dir,
            "graph_dir": graph_dir,
            **_linker_settings(linker_cfg),
        },
    )
    actions = apply_semantic_link_feedback(
        vault_path,
        candidates_dir,
        graph_dir,
        dry_run=dry_run,
    )
    if not dry_run and actions:
        notes = linker_target_note_paths(
            vault_path,
            target_dirs=target_dirs,
            excluded_dirs=excluded_dirs,
        )
        write_knowledge_graph_snapshot(vault_path, graph_dir, notes)
    if actions:
        for action in actions:
            click.echo(action)
    else:
        click.echo("No link feedback actions found.")


@main.command(name="review-categories")
@click.pass_context
def review_categories(ctx: click.Context) -> None:
    """Write an Obsidian dashboard for pending category candidates."""
    cfg = ctx.obj["cfg"]
    vault_path, classification_cfg, _, candidates_dir = _classification_paths(cfg)
    reviews_dir = vault_path / str(_required(classification_cfg, "reviews_dir", "classification"))
    review_path = reviews_dir / "Category Review.md"
    _print_run_settings(
        ctx,
        "review-categories",
        {
            "category_candidates_dir": candidates_dir,
            "review_path": review_path,
            **_classification_settings(classification_cfg),
        },
    )
    out_path = write_category_review(
        vault_path,
        candidates_dir,
        review_path,
        axes=axes_from_config(classification_cfg),
    )
    click.echo(f"Category review written to: {out_path}")


@main.command(name="apply-feedback")
@click.option("--dry-run", is_flag=True, help="Preview feedback application without writing files.")
@click.pass_context
def apply_feedback(ctx: click.Context, dry_run: bool) -> None:
    """Apply approve/reject/correct decisions from category candidate notes."""
    cfg = ctx.obj["cfg"]
    vault_path, classification_cfg, classification_dir, candidates_dir = _classification_paths(cfg)
    _print_run_settings(
        ctx,
        "apply-feedback",
        {
            "dry_run": dry_run,
            "classification_dir": classification_dir,
            "category_candidates_dir": candidates_dir,
            **_classification_settings(classification_cfg),
        },
    )
    catalog = build_domain_catalog(
        vault_path,
        axes=axes_from_config(classification_cfg),
    )
    actions = apply_category_feedback(
        vault_path,
        candidates_dir,
        classification_dir,
        catalog,
        axes=axes_from_config(classification_cfg),
        dry_run=dry_run,
    )
    if not actions:
        click.echo("No category feedback decisions to apply.")
        return
    for action in actions:
        prefix = "[dry-run] " if dry_run else ""
        click.echo(f"  {prefix}{action}")
    click.echo(f"\nDone: {len(actions)} feedback decision(s) {'would apply' if dry_run else 'applied'}.")


@main.command(name="review-policy")
@click.option("--dry-run", is_flag=True, help="Preview the planned policy review path.")
@click.pass_context
def review_policy(ctx: click.Context, dry_run: bool) -> None:
    """Ask Claude to review accumulated classification policy and feedback."""
    cfg = ctx.obj["cfg"]
    _, classification_cfg, classification_dir, _ = _classification_paths(cfg)
    _print_run_settings(
        ctx,
        "review-policy",
        {
            "dry_run": dry_run,
            "classification_dir": classification_dir,
            **_classification_settings(classification_cfg),
            **_classification_escalation_settings(classification_cfg),
        },
    )
    provider = _build_anthropic_provider(cfg)
    current_policy = {
        "thresholds": _classification_thresholds(classification_cfg),
        "policy_version": classification_cfg.get("policy_version", "v1"),
        "axes": [axis.prompt_payload() for axis in axes_from_config(classification_cfg)],
    }
    out_path = write_policy_review(
        provider,
        classification_dir,
        current_policy,
        dry_run=dry_run,
    )
    if dry_run:
        click.echo(f"[dry-run] Would write policy review to: {out_path}")
    else:
        click.echo(f"Policy review written to: {out_path}")


@main.command(name="apply-policy")
@click.option("--dry-run", is_flag=True, help="Preview policy application without writing files.")
@click.pass_context
def apply_policy(ctx: click.Context, dry_run: bool) -> None:
    """Apply approved classification policy review notes."""
    cfg = ctx.obj["cfg"]
    _, _, classification_dir, _ = _classification_paths(cfg)
    _print_run_settings(
        ctx,
        "apply-policy",
        {
            "dry_run": dry_run,
            "classification_dir": classification_dir,
        },
    )
    actions = apply_classification_policy(classification_dir, dry_run=dry_run)
    if not actions:
        click.echo("No approved policy reviews to apply.")
        return
    for action in actions:
        prefix = "[dry-run] " if dry_run else ""
        click.echo(f"  {prefix}{action}")
    click.echo(f"\nDone: {len(actions)} policy review(s) {'would apply' if dry_run else 'applied'}.")


@main.command()
@click.pass_context
def scan(ctx: click.Context) -> None:
    """Scan the imports directory for recognized export files."""
    cfg = ctx.obj["cfg"]
    imports_dir = Path(cfg["importer"]["imports_dir"])
    _print_run_settings(
        ctx,
        "scan",
        {
            "imports_dir": imports_dir,
        },
    )

    if not imports_dir.exists():
        raise click.ClickException(f"Imports directory not found: {imports_dir}")

    export_files = _find_export_files(imports_dir)

    if not export_files:
        click.echo("No recognized export files found.")
        return

    click.echo(f"Found {len(export_files)} export file(s) in {imports_dir}:")
    for path, fmt in export_files:
        conversations = _parse_export(path, fmt)
        click.echo(
            f"  [{fmt}] {_display_export_path(path, imports_dir)} "
            f"— {len(conversations)} conversation(s)"
        )


if __name__ == "__main__":
    main()
