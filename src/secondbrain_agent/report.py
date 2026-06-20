"""Processing report writer for secondbrain-agent CLI runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class ProcessingReport:
    command: str
    started_at: datetime
    finished_at: datetime
    model: str
    provider: str
    processed_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    review_required_count: int = 0
    output_paths: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)

    @property
    def total_count(self) -> int:
        return (
            self.processed_count
            + self.skipped_count
            + self.failed_count
            + self.review_required_count
        )

    @property
    def duration_seconds(self) -> float:
        return (self.finished_at - self.started_at).total_seconds()

    def run_id(self) -> str:
        return self.started_at.strftime("%Y%m%dT%H%M%S")


def render_report(report: ProcessingReport) -> str:
    """Render a ProcessingReport as a Markdown note with YAML frontmatter."""
    started = report.started_at.isoformat()
    finished = report.finished_at.isoformat()
    run_id = report.run_id()

    lines = [
        "---",
        f"type: processing_report",
        f"command: {report.command}",
        f"run_id: {run_id}",
        f"started_at: {started}",
        f"finished_at: {finished}",
        f"duration_seconds: {report.duration_seconds:.1f}",
        f"provider: {report.provider}",
        f"model: {report.model}",
        f"processed_count: {report.processed_count}",
        f"skipped_count: {report.skipped_count}",
        f"failed_count: {report.failed_count}",
        f"review_required_count: {report.review_required_count}",
        f"total_count: {report.total_count}",
        "---",
        "",
        f"# Processing Report — {run_id}",
        "",
        "## Summary",
        "",
        f"- **Command:** `secondbrain {report.command}`",
        f"- **Provider:** {report.provider}",
        f"- **Model:** {report.model}",
        f"- **Duration:** {report.duration_seconds:.1f}s",
        "",
        "## Counts",
        "",
        f"| Status | Count |",
        f"|--------|-------|",
        f"| Processed | {report.processed_count} |",
        f"| Skipped | {report.skipped_count} |",
        f"| Failed | {report.failed_count} |",
        f"| Review Required | {report.review_required_count} |",
        f"| **Total** | **{report.total_count}** |",
        "",
    ]

    if report.output_paths:
        lines.append("## Output Files")
        lines.append("")
        for p in report.output_paths:
            lines.append(f"- `{p}`")
        lines.append("")

    if report.errors:
        lines.append("## Errors")
        lines.append("")
        for e in report.errors:
            lines.append(f"- {e}")
        lines.append("")

    if report.next_actions:
        lines.append("## Recommended Next Actions")
        lines.append("")
        for a in report.next_actions:
            lines.append(f"- {a}")
        lines.append("")

    return "\n".join(lines)


def write_report(report: ProcessingReport, logs_dir: Path) -> Path:
    """Write a processing report to logs_dir and return its path."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    filename = f"report_{report.run_id()}_{report.command}.md"
    out_path = logs_dir / filename
    out_path.write_text(render_report(report), encoding="utf-8")
    return out_path


def _default_next_actions(report: ProcessingReport) -> list[str]:
    """Return recommended next actions based on report counters."""
    actions: list[str] = []
    if report.review_required_count:
        actions.append(
            f"Review {report.review_required_count} note(s) in Needs_Review folder before re-processing."
        )
    if report.failed_count:
        actions.append(
            f"Investigate {report.failed_count} failed conversation(s) listed in errors above."
        )
    if report.processed_count:
        actions.append("Run `secondbrain generate-candidate` to identify permanent note candidates.")
    if not actions:
        actions.append("No further action required.")
    return actions
