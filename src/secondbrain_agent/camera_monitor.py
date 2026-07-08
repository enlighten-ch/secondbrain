"""Local camera activity monitor web UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any


def now_display() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass
class CameraMonitorState:
    frame_path: Path
    started_at: str = field(default_factory=now_display)
    updated_at: str = field(default_factory=now_display)
    frame_count: int = 0
    classify_count: int = 0
    last_result: dict[str, Any] = field(default_factory=dict)
    last_result_updated_at: str = ""
    last_context_hint: dict[str, Any] = field(default_factory=dict)
    last_context_hint_updated_at: str = ""
    last_vlm_input_context: dict[str, Any] = field(default_factory=dict)
    last_vlm_started_at: str = ""
    last_vlm_completed_at: str = ""
    phase: str = "starting"
    phase_detail: str = ""
    last_error: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)

    def update_frame(self, frame_path: Path) -> None:
        with self.lock:
            self.frame_path = frame_path
            self.frame_count += 1
            if self.phase in {"starting", "capturing"}:
                self.phase = "observing"
            self.updated_at = now_display()

    def update_result(self, result: dict[str, Any]) -> None:
        with self.lock:
            self.last_result = dict(result)
            self.last_result_updated_at = str(result.get("classified_at") or now_display())
            self.last_vlm_completed_at = self.last_result_updated_at
            self.phase = "completed"
            self.phase_detail = "VLM final_context received"
            self.classify_count += 1
            self.last_error = ""
            self.updated_at = now_display()

    def update_context_hint(self, hint: dict[str, Any]) -> None:
        with self.lock:
            self.last_context_hint = dict(hint)
            self.last_context_hint_updated_at = now_display()
            self.updated_at = now_display()

    def start_vlm(self, hint: dict[str, Any]) -> None:
        with self.lock:
            self.last_vlm_input_context = dict(hint)
            self.last_vlm_started_at = now_display()
            self.phase = "vlm_waiting"
            self.phase_detail = "waiting for VLM response"
            self.updated_at = now_display()

    def update_phase(self, phase: str, detail: str = "") -> None:
        with self.lock:
            self.phase = phase
            self.phase_detail = detail
            self.updated_at = now_display()

    def update_error(self, error: str) -> None:
        with self.lock:
            self.last_error = error
            self.phase = "error"
            self.phase_detail = error
            self.updated_at = now_display()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "started_at": self.started_at,
                "updated_at": self.updated_at,
                "frame_count": self.frame_count,
                "classify_count": self.classify_count,
                "last_result": dict(self.last_result),
                "last_result_updated_at": self.last_result_updated_at,
                "last_context_hint": dict(self.last_context_hint),
                "last_context_hint_updated_at": self.last_context_hint_updated_at,
                "last_vlm_input_context": dict(self.last_vlm_input_context),
                "last_vlm_started_at": self.last_vlm_started_at,
                "last_vlm_completed_at": self.last_vlm_completed_at,
                "phase": self.phase,
                "phase_detail": self.phase_detail,
                "last_error": self.last_error,
            }


def render_camera_monitor_html(*, state_path: str = "/state.json", frame_path: str = "/frame.jpg") -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Secondbrain Context Fusion</title>
  <style>
    :root {{
      color: #e7edf8;
      background: #070a10;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-synthesis: none;
      text-rendering: optimizeLegibility;
      -webkit-font-smoothing: antialiased;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{ margin: 0; width: 100%; height: 100%; overflow: hidden; }}
    body {{
      background:
        radial-gradient(circle at 48% 35%, rgba(95, 132, 180, 0.14), transparent 32%),
        linear-gradient(135deg, #070a10 0%, #111722 56%, #090c12 100%);
    }}
    .app-shell {{
      display: grid;
      grid-template-columns: minmax(300px, 360px) minmax(0, 1fr) minmax(330px, 410px);
      height: 100vh;
      min-width: 900px;
    }}
    .panel {{
      min-width: 0;
      overflow: auto;
      padding: 20px;
      border-color: rgba(160, 180, 215, 0.14);
      background: rgba(9, 13, 20, 0.82);
      backdrop-filter: blur(16px);
    }}
    .left-panel {{ border-right: 1px solid rgba(160, 180, 215, 0.14); }}
    .right-panel {{ border-left: 1px solid rgba(160, 180, 215, 0.14); }}
    .center-stage {{
      position: relative;
      display: grid;
      grid-template-rows: minmax(0, 1fr) auto;
      min-width: 0;
      background: rgba(4, 7, 12, 0.66);
    }}
    .brand-block {{ margin-bottom: 18px; }}
    .eyebrow {{
      display: block;
      margin-bottom: 7px;
      color: #8bd3ff;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0;
      text-transform: uppercase;
    }}
    h1, h2, h3, p {{ margin-top: 0; }}
    h1 {{ margin-bottom: 0; color: #f3f7ff; font-size: 1.42rem; line-height: 1.12; }}
    h2 {{ margin-bottom: 12px; color: #f3f7ff; font-size: 0.92rem; }}
    .muted {{ color: #91a2b9; font-size: 0.76rem; line-height: 1.4; }}
    .status-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-bottom: 14px; }}
    .status-pair, .card {{
      min-width: 0;
      border: 1px solid rgba(160, 180, 215, 0.13);
      border-radius: 7px;
      background: rgba(14, 20, 31, 0.58);
    }}
    .status-pair {{ padding: 8px; }}
    .status-pair span, .status-pair strong {{
      display: block;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .status-pair span {{ color: #8f9db3; font-size: 0.68rem; text-transform: uppercase; }}
    .status-pair strong {{ margin-top: 4px; color: #e7edf8; font-size: 0.76rem; }}
    .card {{ display: grid; gap: 8px; margin-bottom: 12px; padding: 12px; }}
    .kv {{ display: grid; grid-template-columns: 86px minmax(0, 1fr); gap: 5px 10px; color: #d9e4f6; font-size: 0.76rem; line-height: 1.35; }}
    .kv span {{ color: #8f9db3; text-transform: uppercase; }}
    .value, .summary, pre {{ overflow-wrap: anywhere; }}
    .summary {{ color: #d9e4f6; font-size: 0.84rem; line-height: 1.45; }}
    pre {{
      max-height: 230px;
      margin: 0;
      overflow: auto;
      padding: 9px;
      border: 1px solid rgba(160, 180, 215, 0.13);
      border-radius: 7px;
      background: rgba(5, 8, 13, 0.75);
      color: #c9d3d8;
      font-size: 0.72rem;
      line-height: 1.38;
      white-space: pre-wrap;
    }}
    .frame-wrap {{ position: relative; display: grid; place-items: center; min-width: 0; min-height: 0; }}
    #frame {{ width: 100%; height: 100%; object-fit: contain; background: #050607; }}
    .phase-ribbon {{
      position: absolute;
      top: 18px;
      left: 18px;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 12px;
      border: 1px solid rgba(139, 211, 255, 0.28);
      border-radius: 8px;
      background: rgba(9, 13, 20, 0.78);
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.34);
    }}
    .pulse {{ width: 10px; height: 10px; border-radius: 999px; background: #8bd3ff; box-shadow: 0 0 18px rgba(139, 211, 255, 0.88); }}
    .phase-ribbon strong {{ display: block; color: #f5f8ff; font-size: 0.82rem; }}
    .phase-ribbon span {{ display: block; color: #91a2b9; font-size: 0.7rem; }}
    .bottom-strip {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; padding: 14px; border-top: 1px solid rgba(160, 180, 215, 0.14); background: rgba(9, 13, 20, 0.86); }}
    .step {{ min-width: 0; padding: 10px; border: 1px solid rgba(160, 180, 215, 0.13); border-radius: 7px; background: rgba(14, 20, 31, 0.58); }}
    .step.done {{ border-color: rgba(110, 220, 165, 0.42); background: rgba(21, 71, 46, 0.34); }}
    .step.waiting {{ border-color: rgba(255, 204, 112, 0.55); background: rgba(91, 67, 18, 0.32); }}
    .step strong {{ display: block; color: #f5f8ff; font-size: 0.78rem; }}
    .step span {{ display: block; margin-top: 4px; color: #91a2b9; font-size: 0.68rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    .final-headline {{ margin-bottom: 12px; color: #f3f7ff; font-size: 1.55rem; line-height: 1.14; overflow-wrap: anywhere; }}
    .confidence-meter {{ height: 8px; overflow: hidden; border-radius: 999px; background: rgba(160, 180, 215, 0.13); }}
    #confidenceFill {{ width: 0%; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #8bd3ff, #8ad7c1); transition: width 180ms ease; }}
    .error {{ color: #ffb4a8; font-size: 0.78rem; line-height: 1.35; }}
  </style>
</head>
<body>
  <main class="app-shell">
    <aside class="panel left-panel">
      <div class="brand-block">
        <span class="eyebrow">Secondbrain</span>
        <h1>Context Fusion</h1>
        <p class="muted">Typing, active window, fast draft, and camera/VLM state in one live view.</p>
      </div>
      <section class="status-grid">
        <div class="status-pair"><span>phase</span><strong id="phase">starting</strong></div>
        <div class="status-pair"><span>frames</span><strong id="frames">0</strong></div>
        <div class="status-pair"><span>classifications</span><strong id="classifications">0</strong></div>
        <div class="status-pair"><span>last judgement</span><strong id="judgementAge">never</strong></div>
      </section>
      <section class="card">
        <h2>Live Signals</h2>
        <div class="kv">
          <span>active window</span><div id="activeWindow" class="value">-</div>
          <span>typing</span><div id="typing" class="value">-</div>
          <span>screen text</span><div id="screenText" class="value">-</div>
        </div>
      </section>
      <section class="card">
        <h2>Fast Draft</h2>
        <div class="kv">
          <span>activity</span><div id="draftActivity" class="value">-</div>
          <span>project</span><div id="draftProject" class="value">-</div>
          <span>area</span><div id="draftArea" class="value">-</div>
          <span>task</span><div id="draftTask" class="value">-</div>
          <span>confidence</span><div id="draftConfidence" class="value">-</div>
          <span>encoder</span><div id="draftEncoder" class="value">-</div>
        </div>
        <pre id="fastDraftRaw"></pre>
      </section>
    </aside>
    <section class="center-stage">
      <div class="frame-wrap">
        <img id="frame" src="{frame_path}" alt="Current camera frame">
        <div class="phase-ribbon">
          <div class="pulse"></div>
          <div><strong id="phaseTitle">starting</strong><span id="phaseDetail">initializing context fusion</span></div>
        </div>
      </div>
      <section class="bottom-strip">
        <div id="stepCapture" class="step"><strong>1. Camera</strong><span id="captureStatus">waiting</span></div>
        <div id="stepDraft" class="step"><strong>2. Fast Draft</strong><span id="draftStatus">waiting</span></div>
        <div id="stepVlm" class="step"><strong>3. VLM Fusion</strong><span id="vlmStatus">waiting</span></div>
        <div id="stepFinal" class="step"><strong>4. Final State</strong><span id="finalStatus">waiting</span></div>
      </section>
    </section>
    <aside class="panel right-panel">
      <div class="brand-block"><span class="eyebrow">VLM Final Context</span><h1 id="finalHeadline">waiting</h1></div>
      <section class="card">
        <h2>Judgement</h2>
        <div class="kv">
          <span>activity</span><div id="finalActivity" class="value">-</div>
          <span>project</span><div id="finalProject" class="value">-</div>
          <span>area</span><div id="finalArea" class="value">-</div>
          <span>task</span><div id="finalTask" class="value">-</div>
          <span>confidence</span><div id="finalConfidence" class="value">-</div>
          <span>decided at</span><div id="finalTime" class="value">-</div>
        </div>
        <div class="confidence-meter"><div id="confidenceFill"></div></div>
      </section>
      <section class="card"><h2>Reasoning</h2><div id="finalSummary" class="summary">-</div><div id="finalRationale" class="summary muted">-</div></section>
      <section class="card">
        <h2>Visual Observation</h2>
        <div class="kv">
          <span>label</span><div id="visualLabel" class="value">-</div>
          <span>confidence</span><div id="visualConfidence" class="value">-</div>
          <span>summary</span><div id="visualSummary" class="value">-</div>
        </div>
      </section>
      <section class="card"><h2>VLM Input Draft</h2><pre id="vlmInputRaw"></pre></section>
      <section class="card"><h2>VLM Response</h2><pre id="vlmResponseRaw"></pre></section>
      <div id="error" class="error"></div>
    </aside>
  </main>
  <script>
    const frame = document.getElementById('frame');
    const ids = [
      'phase', 'frames', 'classifications', 'judgementAge', 'activeWindow',
      'typing', 'screenText', 'draftActivity', 'draftProject', 'draftArea',
      'draftTask', 'draftConfidence', 'draftEncoder', 'fastDraftRaw',
      'phaseTitle', 'phaseDetail', 'captureStatus', 'draftStatus', 'vlmStatus',
      'finalStatus', 'finalHeadline', 'finalActivity', 'finalProject',
      'finalArea', 'finalTask', 'finalConfidence', 'finalTime', 'finalSummary',
      'finalRationale', 'visualLabel', 'visualConfidence', 'visualSummary',
      'vlmInputRaw', 'vlmResponseRaw', 'confidenceFill'
    ];
    const ui = Object.fromEntries(ids.map((id) => [id, document.getElementById(id)]));
    const error = document.getElementById('error');

    function setText(id, value) {{
      ui[id].textContent = value === undefined || value === null || value === '' ? '-' : String(value);
    }}
    function setStep(id, done, waiting = false) {{
      const el = document.getElementById(id);
      el.classList.toggle('done', Boolean(done));
      el.classList.toggle('waiting', Boolean(waiting));
    }}
    async function refreshState() {{
      try {{
        const response = await fetch('{state_path}?t=' + Date.now());
        const state = await response.json();
        const result = state.last_result || {{}};
        const finalContext = result.final_context || {{}};
        const contextHint = state.last_context_hint || {{}};
        const draft = contextHint.context_judgement || {{}};
        const phase = state.phase || 'observing';
        const finalConfidenceValue = Number(finalContext.confidence || 0);
        setText('phase', phase);
        setText('phaseTitle', phase);
        setText('phaseDetail', state.phase_detail || (phase === 'vlm_waiting' ? 'waiting for VLM response' : 'observing context'));
        setText('frames', state.frame_count || 0);
        setText('classifications', state.classify_count || 0);
        setText('judgementAge', ageLabel(state.last_result_updated_at || result.classified_at));
        setText('activeWindow', [contextHint.active_app, contextHint.window_title].filter(Boolean).join(' · '));
        setText('typing', contextHint.typing_summary || '-');
        setText('screenText', contextHint.screen_text_summary || '-');
        setText('draftActivity', draft.activity_type || contextHint.current_activity_type || '-');
        setText('draftProject', draft.active_project || contextHint.active_project || '-');
        setText('draftArea', draft.active_area || contextHint.active_area || '-');
        setText('draftTask', draft.active_task || contextHint.active_task || '-');
        setText('draftConfidence', draft.confidence ?? contextHint.current_context_confidence ?? '-');
        setText('draftEncoder', draft.encoder || contextHint.current_context_encoder || '-');
        ui.fastDraftRaw.textContent = JSON.stringify(contextHint, null, 2);
        setText('finalHeadline', finalContext.activity_type ? `${{finalContext.activity_type}} / ${{finalContext.active_project || 'unclassified'}}` : 'waiting');
        setText('finalActivity', finalContext.activity_type || '-');
        setText('finalProject', finalContext.active_project || '-');
        setText('finalArea', finalContext.active_area || '-');
        setText('finalTask', finalContext.active_task || '-');
        setText('finalConfidence', finalContext.confidence ?? '-');
        setText('finalTime', state.last_result_updated_at || result.classified_at || '-');
        setText('finalSummary', finalContext.summary || '-');
        setText('finalRationale', finalContext.rationale || '-');
        setText('visualLabel', result.primary_label || '-');
        setText('visualConfidence', result.confidence ?? '-');
        setText('visualSummary', result.non_sensitive_summary || result.rationale || '-');
        ui.vlmInputRaw.textContent = JSON.stringify(state.last_vlm_input_context || {{}}, null, 2);
        ui.vlmResponseRaw.textContent = JSON.stringify(result || {{}}, null, 2);
        ui.confidenceFill.style.width = `${{Math.max(0, Math.min(1, finalConfidenceValue)) * 100}}%`;
        setText('captureStatus', state.frame_count ? `${{state.frame_count}} frames` : 'waiting');
        setText('draftStatus', state.last_context_hint_updated_at ? ageLabel(state.last_context_hint_updated_at) : 'waiting');
        setText('vlmStatus', phase === 'vlm_waiting' ? `waiting since ${{ageLabel(state.last_vlm_started_at)}}` : ageLabel(state.last_vlm_completed_at || state.last_result_updated_at));
        setText('finalStatus', finalContext.activity_type ? `${{finalContext.activity_type}} @ ${{finalContext.confidence ?? '-'}}` : 'waiting');
        setStep('stepCapture', Boolean(state.frame_count));
        setStep('stepDraft', Boolean(state.last_context_hint_updated_at));
        setStep('stepVlm', Boolean(state.last_vlm_completed_at), phase === 'vlm_waiting');
        setStep('stepFinal', Boolean(finalContext.activity_type), false);
        error.textContent = state.last_error || '';
      }} catch (err) {{
        error.textContent = String(err);
      }}
    }}
    function refreshFrame() {{ frame.src = '{frame_path}?t=' + Date.now(); }}
    function ageLabel(isoValue) {{
      if (!isoValue) return 'never';
      const parsed = Date.parse(isoValue);
      if (Number.isNaN(parsed)) return isoValue;
      const seconds = Math.max(0, Math.floor((Date.now() - parsed) / 1000));
      if (seconds < 5) return 'just now';
      if (seconds < 60) return `${{seconds}}s ago`;
      const minutes = Math.floor(seconds / 60);
      if (minutes < 60) return `${{minutes}}m ago`;
      const hours = Math.floor(minutes / 60);
      return `${{hours}}h ago`;
    }}
    setInterval(refreshFrame, 750);
    setInterval(refreshState, 1000);
    refreshFrame();
    refreshState();
  </script>
</body>
</html>
"""


def monitor_state_json(state: CameraMonitorState) -> bytes:
    return json.dumps(state.snapshot(), ensure_ascii=False, indent=2).encode("utf-8")
