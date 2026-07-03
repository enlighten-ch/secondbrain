"""CLI entry point for secondbrain-agent."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import click
import yaml
from dotenv import load_dotenv

from secondbrain_agent.event_bus import EventBusConfig, EvaluationEventBus
from secondbrain_agent.action_extractor import ActionItemExtractor
from secondbrain_agent.browser_service import BrowserActionService, BrowserServiceConfig
from secondbrain_agent.classifier import Classifier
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
