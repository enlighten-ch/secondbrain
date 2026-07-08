---
title: Desktop Activity Context Kernel Proposal
type: proposal
status: draft
created: 2026-07-04
tags:
  - secondbrain
  - context-kernel
  - desktop-activity
  - activitywatch
  - privacy
---

# Desktop Activity Context Kernel Proposal

## 1. 목표

사용자의 데스크톱 활동을 추적하는 목적은 감시가 아니라, Secondbrain이 현재 작업 맥락을 이해하고 적절한 note recall, 작업 재개, 관련 지식 추천을 수행하게 만드는 것이다.

따라서 기본 설계 원칙은 다음과 같다.

- 기본값은 화면 녹화, 키로깅, 클립보드 상시 수집을 하지 않는 보수적 모드로 둔다.
- 다만 개인용 Secondbrain의 핵심 성능은 화면 본문과 typing stream 이해에서 나오므로, `full_context` 이상에서는 visible text와 typing context를 명시적으로 켤 수 있어야 한다.
- 앱, 창 제목, 작업공간, 현재 파일, 브라우저 문서 제목/도메인, 터미널 명령 결과처럼 최소 신호에서 시작한다.
- 사용자의 목적과 선호에 따라 수집 레벨을 크게 변경할 수 있어야 한다.
- 모든 데이터는 기본적으로 로컬에 저장한다.
- 사용자가 pause, resume, inspect, delete, exclude를 직접 제어할 수 있어야 한다.
- raw event는 오래 보관하지 않고, 현재 맥락을 표현하는 압축된 state를 핵심 입력으로 사용한다.

이 모듈의 작업명은 `Context Kernel`로 둔다. 역할은 데스크톱 활동 신호를 받아 현재 작업 상태로 압축하고, 이를 Secondbrain Browser와 recall/link/evaluate/dreaming pipeline에 전달하는 것이다.

개인용 Secondbrain처럼 사용자가 본인의 생활과 생각을 정돈하기 위해 직접 운영하는 환경에서는 privacy risk보다 context completeness가 더 중요할 수 있다. 그러므로 시스템은 하나의 고정된 privacy 정책이 아니라, 사용자가 선택하는 `collection_profile`에 따라 수집 범위와 보관 정책을 바꾸는 구조가 되어야 한다.

## 2. 비목표

어떤 수집 레벨에서도 기본적으로 피할 것:

- API key, password, session token, SSH private key, recovery code를 평문 저장
- 사용자가 모르는 원격 전송
- password manager, banking, government, hospital 같은 고위험 영역을 기본 포함
- 시스템 권한 상승이나 보안 우회로 앱/브라우저 내용을 강제로 수집
- 사용자가 pause한 상태에서 계속 수집

다만 `full_context` 또는 `lifelog` 모드에서는 사용자의 명시적 선택에 따라 브라우저 full URL, 문서 제목, 선택 텍스트, terminal stderr, 화면 OCR summary, accessibility visible text, 일부 앱의 본문 snippet, typing context까지 수집할 수 있다. 이때도 credential masking과 local-only 원칙은 유지한다. 여기서 credential 보호는 프라이버시가 아니라 계정 탈취와 보안 사고를 막기 위한 최소 안전장치다.

## 3. 권장 MVP 방향

처음부터 OS별 active window API, 브라우저 확장, IDE 확장, shell hook을 모두 직접 구현하지 않는다. MVP는 ActivityWatch를 기반으로 시작한다.

ActivityWatch는 로컬 중심의 오픈소스 activity tracker이며, active window, AFK, browser, editor watcher를 사용할 수 있다. Secondbrain은 ActivityWatch가 수집한 최소 이벤트를 읽고, 자체 context state로 변환한다.

권장 MVP:

```text
ActivityWatch
  active window / AFK / browser / editor signals
    ↓
secondbrain-agent context pull
    ↓
_Agent/Context/activity_events.jsonl
    ↓
secondbrain-agent context encode
    ↓
_Agent/Context/current_context.json
    ↓
secondbrain-agent recall-now
    ↓
secondbrain-browser notification / recall panel
```

현재 구현된 metadata-only MVP는 시작점일 뿐이다. 다음 핵심 개발 목표는 `Visible Text Context Layer`를 추가해 화면에 실제로 표시된 본문과 사용자가 입력 중인 내용을 context encoder의 주 입력으로 사용하는 것이다.

## 4. 수집 신호

초기 수집 대상:

- 현재 활성 앱
- 현재 창 제목
- 현재 화면의 visible text summary
- 현재 활성 창의 accessibility text 또는 OCR text
- 브라우저 현재 탭 title, domain, 검색어
- 브라우저 현재 탭 visible text 또는 page summary
- VSCode workspace, active file, language, git branch
- VSCode active editor visible range 또는 active buffer summary
- 터미널 cwd, 최근 명령, exit code, error snippet
- 사용자의 typing stream, 단 raw 장기 저장이 아니라 짧은 buffer와 masked typing summary 중심
- Git branch, changed files, commit message
- Calendar 현재/다음 일정
- AFK 여부

민감도가 높은 필드는 저장 전에 반드시 sanitize한다.

예:

- command 안의 `OPENAI_API_KEY=...`
- `Authorization: Bearer ...`
- `--password=...`
- `.env`, `secrets`, `.ssh` 경로
- URL query 안의 token/session 값
- typing stream 안의 password/API key/token 형태

### 4.1 화면 본문 이해 계층

화면 본문 이해는 Context Kernel의 핵심 기능으로 승격한다. 단일 방식에 의존하지 않고 정확도와 비용에 따라 여러 collector를 계층화한다.

```text
Active app/window
  ↓
app-specific collector
  - browser extension visible text
  - VSCode extension active editor text
  - terminal hook command/output snippet
  - accessibility API visible text
  - screenshot OCR fallback
  ↓
screen_text_evidence
  ↓ masking / compression
  ↓ LLM context payload
  ↓ current_context.json
```

우선순위:

1. 앱별 구조화 collector
   - Browser extension: 현재 tab title, URL, selected text, visible text, page summary
   - VSCode extension: workspace, active file, visible editor range, diagnostics, symbol, git diff summary
   - Terminal hook: cwd, command, exit code, stderr/stdout snippet
2. Active-context crawler
   - 브라우저 watcher가 현재 URL을 제공하면 해당 URL의 HTML source를 직접 읽어 visible text를 추출한다.
   - 필요 시 같은 도메인의 일부 링크만 제한적으로 따라가 현재 작업 문맥을 보강한다.
   - 이는 broad crawler가 아니라 “사용자가 지금 보고 있는 페이지”에서 시작하는 bounded crawler다.
   - 로그인, SPA, 동적 렌더링, 쿠키가 필요한 페이지는 HTTP source fetch만으로 한계가 있으므로 browser extension으로 보완한다.
3. OS accessibility API
   - 활성 창에서 접근 가능한 text node 수집
   - 앱별 collector가 없을 때 사용
4. Screenshot OCR fallback
   - 마지막 수단
   - raw screenshot은 기본 저장하지 않고 OCR text와 confidence만 저장
   - debug mode에서만 짧은 raw buffer에 image hash 또는 임시 image를 보관

LLM에 전달하는 것은 raw screenshot이 아니라 다음 형태의 masked evidence다.

```json
{
  "source": "screen_text",
  "app": "Code",
  "window_title": "desktop-activity-context-kernel-proposal.md",
  "visible_text_summary": "Context Kernel 설계 문서에서 화면 본문 이해와 keyboard typing collector를 추가하는 중",
  "visible_text_excerpt": "화면 본문 이해는 Context Kernel의 핵심 기능으로 승격한다...",
  "confidence": 0.86,
  "collector": "vscode_extension"
}
```

### 4.2 Keyboard Typing Context Layer

typing 기록은 context 판단에 매우 강력한 신호이므로 별도 계층으로 다룬다. 목표는 keylogger식 영구 저장이 아니라, 사용자가 지금 작성하는 생각과 작업 목적을 실시간으로 파악하는 것이다.

정책:

- `minimal`, `balanced`: raw typing 미수집, key/mouse count만 사용
- `full_context`: typing buffer를 짧게 유지하고 LLM context 판단에 사용
- `lifelog`: 사용자가 명시적으로 켠 경우에만 더 긴 typing episode 저장 가능
- password field, excluded app/domain/path에서는 즉시 수집 중지
- `context off` 실행 시 typing collector도 즉시 중지

typing data flow:

```text
keyboard events
  ↓
short typing buffer, 30 seconds to 5 minutes
  ↓
mask credentials / detect password-like spans
  ↓
typing intent summary
  ↓
LLM context payload
  ↓
event boundary 시 context_episode에 압축 반영
```

저장 원칙:

- raw keystroke sequence는 기본적으로 `raw_event_buffer`에만 짧게 보관한다.
- `activity_events.jsonl`에는 raw key가 아니라 `typing_summary`, `dominant_terms`, `char_count`, `language`, `masked_spans_count`를 저장한다.
- `context_episode`에는 typing으로부터 추론한 task/intent/concepts만 저장한다.
- LLM 호출 payload에는 masking 이후의 typing excerpt 또는 summary만 포함한다.

## 5. 수집 레벨

수집 정책은 `collection_profile`로 관리한다. 사용자는 본인 목적에 따라 이 값을 바꿀 수 있다.

### 5.1 `minimal`

가장 보수적인 모드다. 외부 배포, 협업 환경, 타인과 함께 쓰는 PC에 적합하다.

- active app
- window title
- AFK 상태
- VSCode workspace와 active file path
- browser domain과 title
- terminal cwd와 exit code
- command 본문은 저장하지 않음
- full URL, page content, clipboard, screenshots 미수집

### 5.2 `balanced`

기본 권장 모드다. 충분한 context를 얻되 민감한 본문 수집은 피한다.

- `minimal` 포함
- browser search query
- git branch, changed files
- terminal command와 error terms
- calendar busy/free와 일정 제목
- selected text는 사용자가 명시적으로 저장할 때만 수집

### 5.3 `full_context`

개인용 Secondbrain 운영에 적합하다. 사용자가 본인의 생활과 생각을 정리하는 목적이라면 이 모드가 실제 성능은 가장 좋을 수 있다.

- `balanced` 포함
- browser full URL
- browser visible text summary
- terminal stderr snippet
- shell command 전체, sanitizer 적용
- VSCode diagnostics, symbol, git diff summary
- 문서/브라우저 selected text
- 사용자가 허용한 앱의 본문 snippet과 active editor visible range
- short typing buffer와 typing summary
- screen OCR summary optional
- longer retention
- context encoder에서 LLM 사용 가능

### 5.4 `lifelog`

가장 강한 개인 기록 모드다. 별도 승인과 명확한 UI 표시가 필요하다.

- `full_context` 포함
- 주기적 screenshot 또는 OCR summary 후보
- clipboard event, 단 기본은 hash/metadata만 저장
- browser page summary 후보
- active document summary 후보
- longer typing episode 후보
- 긴 retention 또는 archival storage

`lifelog`는 raw data의 retention을 길게 가져가는 모드다. 구현하더라도 raw screenshot, raw typing, clipboard content의 장기 저장은 별도 암호화 저장소와 Browser UI 경고를 갖춘 뒤에만 켠다.

### 5.5 항상 적용되는 안전장치

수집 레벨이 높아져도 다음은 항상 적용한다.

- credential masking
- excluded app/domain/path
- pause/resume
- local-first storage
- retention policy
- user inspect/delete
- collection profile visible in Secondbrain Browser

### 5.6 중요도 기반 메모리 계층

Context Kernel은 수집된 정보를 모두 같은 무게로 저장하지 않는다. 정보의 원시성, 민감도, 재사용 가능성에 따라 다른 tier로 분리한다.

```text
Raw event buffer
  - 목적: 아주 짧은 디버깅/최근 상태 재구성
  - 보관: 5분~1시간, debug mode에서만 연장
  - 저장: restricted local temp, credential masking
  - 예: active window snapshot, input activity count, camera busy status

Activity event
  - 목적: 최근 작업 흐름 파악
  - 보관: 1~7일
  - 저장: 민감 필드 제거 후 JSONL
  - 예: sanitized active window, browser title/domain, input count

Context episode
  - 목적: 의미 있는 작업 단위의 장기 기억
  - 보관: 장기
  - 저장: raw event가 아니라 압축된 current context
  - 예: active_task, project, area, concepts, confidence

Daily synthesis
  - 목적: 하루 단위 사고/작업 요약
  - 보관: 장기
  - 저장: context episode를 누적 요약
  - 예: daily dominant concepts, activity counts, latest context

Permanent memory
  - 목적: Secondbrain의 장기 지식/자기 모델에 반영
  - 보관: 영구 후보
  - gate: 명시 승인 또는 high-confidence 이상일 때만 후보 생성
```

현재 구현에서는 raw key 문자열, screenshot image, clipboard content를 저장하지 않는다. 다음 확장에서는 화면 본문과 typing buffer를 context 판단에 사용하되, raw content는 짧은 buffer에만 두고 `activity_event`와 `context_episode`에는 summary/intent/concepts 중심으로 압축 저장한다. raw content를 길게 저장하려면 암호화 저장소를 먼저 구현해야 한다.

## 6. 데이터 모델

### 6.1 Activity Event

모든 수집 신호는 먼저 표준 event로 저장한다.

저장 위치:

```text
_Agent/Context/activity_events.jsonl
```

VSCode event 예:

```json
{
  "timestamp": "2026-07-04T14:20:00+09:00",
  "source": "vscode",
  "event_type": "active_file",
  "workspace": "secondbrain",
  "file": "src/secondbrain_agent/linker.py",
  "git_branch": "main",
  "language": "python"
}
```

Browser event 예:

```json
{
  "timestamp": "2026-07-04T14:21:00+09:00",
  "source": "browser",
  "event_type": "active_tab",
  "title": "ActivityWatch watcher browser documentation",
  "url_domain": "docs.activitywatch.net",
  "query": null,
  "private": false
}
```

Terminal event 예:

```json
{
  "timestamp": "2026-07-04T14:23:00+09:00",
  "source": "terminal",
  "event_type": "command",
  "cwd": "/home/enlighten/ws/secondbrain",
  "command": "pytest tests/test_linker.py",
  "exit_code": 1,
  "error_terms": [
    "AssertionError",
    "semantic_edges"
  ]
}
```

Screen text event 예:

```json
{
  "timestamp": "2026-07-04T14:24:00+09:00",
  "source": "screen_text",
  "event_type": "visible_text",
  "app": "Code",
  "window_title": "desktop-activity-context-kernel-proposal.md",
  "collector": "vscode_extension",
  "visible_text_excerpt": "화면 본문 이해는 Context Kernel의 핵심 기능으로 승격한다...",
  "visible_text_summary": "Context Kernel 문서에서 화면 본문 이해와 typing collector 설계를 추가하는 중",
  "confidence": 0.86,
  "raw_image_stored": false
}
```

Typing event 예:

```json
{
  "timestamp": "2026-07-04T14:24:03+09:00",
  "source": "keyboard",
  "event_type": "typing_context",
  "app": "Code",
  "raw_keys_stored": false,
  "typing_excerpt": "화면 본문 이해가 핵심임. 이 기능을 추가하려면...",
  "typing_summary": "사용자는 Context Kernel이 화면 본문과 키보드 입력을 함께 이해하도록 요구하고 있다.",
  "dominant_terms": [
    "화면 본문",
    "context kernel",
    "typing",
    "LLM"
  ],
  "char_count": 87,
  "masked_spans_count": 0
}
```

### 6.2 Current Context State

Raw event를 그대로 recall에 사용하지 않는다. 최근 이벤트를 하나의 현재 상태로 압축한다.

저장 위치:

```text
_Agent/Context/current_context.json
```

예:

```json
{
  "timestamp": "2026-07-04T14:25:00+09:00",
  "active_project": "secondbrain",
  "active_area": "Knowledge Management",
  "active_task": "debugging semantic linker and browser graph status",
  "activity_type": "coding",
  "workspace": "secondbrain",
  "active_file": "src/secondbrain_agent/linker.py",
  "git_branch": "main",
  "dominant_concepts": [
    "semantic-linking",
    "knowledge-graph",
    "browser-service",
    "context-kernel",
    "visible-text",
    "typing-context"
  ],
  "evidence_sources": [
    "active_window",
    "screen_text",
    "typing_context",
    "knowledge_graph"
  ],
  "interruption_tolerance": "low",
  "confidence": 0.82
}
```

### 6.3 LLM Context Payload

LLM에는 raw event 전체를 보내지 않고, context 판단에 필요한 masked evidence bundle만 보낸다.

```json
{
  "current_signal": {
    "app": "Code",
    "window_title": "desktop-activity-context-kernel-proposal.md",
    "active_file": "docs/desktop-activity-context-kernel-proposal.md"
  },
  "visible_text": {
    "summary": "화면 본문 이해와 keyboard typing collector를 Context Kernel 핵심 기능으로 추가하는 설계 문서 작성 중",
    "excerpt": "화면 본문 이해는 Context Kernel의 핵심 기능으로 승격한다..."
  },
  "typing_context": {
    "summary": "사용자는 화면 본문과 typing stream을 LLM context 판단에 활용하길 원한다.",
    "excerpt": "화면 본문 이해가 핵심임...",
    "masked_spans_count": 0
  },
  "kg_candidates": [
    {
      "title": "Desktop Activity Context Kernel Proposal",
      "project": "Secondbrain",
      "area": "Personal Knowledge OS",
      "score": 0.78
    }
  ],
  "required_output": {
    "activity_type": "string",
    "active_project": "KG project label or unclassified",
    "active_area": "KG area label or unclassified",
    "active_task": "KG node title or concise task",
    "dominant_concepts": "list",
    "confidence": "0..1",
    "event_boundary_prediction": "same_event | boundary_likely"
  }
}
```

이 payload는 `context_kernel.encoder.llm_enabled: true`이고, `screen_text` 또는 `typing_context` collector가 활성화된 경우에만 생성한다.

### 6.4 Context Summary

Secondbrain Browser와 recall UI에는 더 짧은 summary도 제공한다.

저장 위치:

```text
_Agent/Context/context_summary.json
```

예:

```json
{
  "headline": "secondbrain linker/browser 작업 중",
  "detail": "semantic edge와 browser graph 상태를 점검하며 Context Kernel 설계를 진행 중입니다.",
  "suggested_actions": [
    "관련 설계 문서 recall",
    "최근 실패한 test 확인",
    "현재 작업 note에 context 기록"
  ]
}
```

## 7. 시스템 구조

```text
Desktop Signals
  ↓
Collectors / Watchers
  ↓
Context Ingest API
  ↓
Activity Events
  ↓
Context Encoder
  ↓
Current Context State
  ↓
Memory Activator
  ↓
Attention Gate
  ↓
Secondbrain Browser
```

각 모듈 역할:

- `Collectors / Watchers`: ActivityWatch, VSCode extension, browser extension, terminal hook, git hook.
- `Context Ingest API`: local endpoint 또는 CLI로 event를 받아 sanitize 후 저장.
- `Activity Events`: raw signal의 최소 이벤트 로그.
- `Context Encoder`: 이벤트를 현재 작업 상태로 압축.
- `Memory Activator`: 현재 context와 관련 있는 note/node 검색.
- `Attention Gate`: 지금 사용자에게 보여줄지, 조용히 상태만 갱신할지 결정.
- `Secondbrain Browser`: context, recall, 작업 상태, 알림을 시각화.

## 8. CLI 설계

초기 CLI:

```bash
secondbrain-agent context run
secondbrain-agent context pull
secondbrain-agent context current
secondbrain-agent context events --last 30m
secondbrain-agent context encode
secondbrain-agent context pause
secondbrain-agent context resume
secondbrain-agent recall-now
```

`context run`이 실제 운영용 실시간 모듈이다. camera/VLM fusion과 browser UI도 `context_kernel.collectors.camera.fusion.enabled: true`이면 이 명령 안에서 함께 시작한다. `context pull`은 단발성 디버그/snapshot 명령으로만 사용한다.

실시간 운영의 의미:

- 매 cycle마다 현재 activity signal을 읽고 `current_context.json`을 갱신한다.
- terminal에는 기본 0.5초 주기로 `[Context live]` 한 줄 상태를 갱신해 현재 파악 중인 activity/project/task를 즉시 보여준다.
- 모든 cycle을 장기 event로 저장하지 않는다.
- 짧은 `raw_event_buffer`에 최근 신호를 유지한다.
- 현재 context model과 새 신호 사이의 prediction error를 계산한다.
- prediction error가 충분히 크거나 segment 최대 시간이 지나면 event boundary로 판단한다.
- boundary가 생길 때 이전 segment를 하나의 `context_episode`와 `activity_event`로 압축 저장한다.
- `activity`, `project`, `area`, `task`는 임의의 모호한 label이 아니라 기존 `knowledge_graph.json`의 node title, project, area, tags, narrative axis와 매칭해 정규화한다.

즉, 이 모듈은 continuous logger가 아니라 실시간 event segmentation engine이다.

예상 출력:

```text
[Context live] #42 activity=coding project=Mobinn Localization task=Robotics Localization System conf=0.88 imp=0.72 boundary=same_segment:0.12 kg=0.76
```

`recall-now` 예상 출력:

```text
[Recall Now]
1. [[Secondbrain Browser Operations Plan]]
2. [[Linker LLM Output and Development Plan]]
3. [[Classification Direction Summary]]
```

## 9. Config 설계

`config.yaml`에 다음 섹션을 추가한다.

```yaml
context_kernel:
  enabled: true
  collection_profile: "balanced"  # minimal | balanced | full_context | lifelog
  storage_dir: "_Agent/Context"
  retention_days: 14
  memory_policy:
    raw_event_buffer:
      path: "raw_event_buffer.jsonl"
      retention_minutes: 60
      debug_mode: false
      debug_retention_minutes: 1440
      restricted_permissions: true
    activity_event:
      path: "activity_events.jsonl"
      retention_days: 7
      strip_sensitive_fields: true
    context_episode:
      path: "context_episodes.jsonl"
      retention_days: 3650
      min_importance: 0.35
    daily_synthesis:
      enabled: true
      dir: "daily_synthesis"
      retention_days: 3650
    permanent_memory:
      candidate_enabled: true
      candidate_path: "permanent_memory_candidates.jsonl"
      min_confidence: 0.92
      require_explicit_approval_below_confidence: true

  collectors:
    activitywatch:
      enabled: true
      base_url: "http://127.0.0.1:5600"
      window_bucket: "aw-watcher-window"
      afk_bucket: "aw-watcher-afk"
      browser_buckets: []
      editor_buckets: []

    vscode:
      enabled: false
      ingest_url: "http://127.0.0.1:8766/context/events"

    browser:
      enabled: false
      collect_domain: true
      collect_title: true
      collect_query: true
      collect_full_url: false
      collect_page_content: false
      collect_selected_text: "explicit_only"  # never | explicit_only | always
      collect_visible_text: false
      fetch_page_source: false
      fetch_timeout_seconds: 3
      fetch_max_chars: 6000
      crawl_same_domain: false
      crawl_max_links: 2
      visible_text_max_chars: 4000

    terminal:
      enabled: false
      collect_command: true
      collect_stderr_snippet: true
      max_error_lines: 5

    screen_text:
      enabled: false
      preferred_collectors:
        - "app_specific"
        - "accessibility"
        - "ocr"
      ocr_enabled: false
      interval_seconds: 1
      max_excerpt_chars: 4000
      store_screenshot: false
      raw_image_buffer_seconds: 0

    keyboard:
      enabled: true
      collect_raw_keys: false
      collect_typing_context: false
      collect_accessibility_text: true
      accessibility_max_nodes: 400
      typing_buffer_seconds: 60
      typing_summary_interval_seconds: 5
      attention_sampling: true
      attention_quiet_seconds: 0.7
      attention_max_seconds: 3
      prioritize_typing: true
      skip_context_collectors_when_typing: true
      store_raw_typing: false
      max_excerpt_chars: 2000
      sample_seconds: 2
      attention_hold_seconds: 8

    clipboard:
      enabled: false
      collect_content: false
      collect_hash_only: true

    screenshot:
      enabled: false
      interval_seconds: 0
      store_image: false
      store_ocr_summary: false

  privacy:
    credential_masking_always_on: true
    pause_on_start: false
    excluded_apps:
      - "Signal"
      - "KakaoTalk"
      - "1Password"
    excluded_domains:
      - "bank"
      - "hospital"
      - "government"
    excluded_paths:
      - "~/.ssh"
      - "~/.config"
      - "**/.env"
      - "**/secrets/**"
    mask_patterns:
      - "OPENAI_API_KEY=.*"
      - "ANTHROPIC_API_KEY=.*"
      - "Authorization: Bearer .*"

  encoder:
    interval_seconds: 60
    recent_window_minutes: 30
    min_confidence_for_recall: 0.65
    llm_enabled: false
    provider: "remote"
  runtime:
    interval_seconds: 10
    print_interval_seconds: 30
    segment_min_seconds: 60
    segment_max_minutes: 30

  profiles:
    minimal:
      retention_days: 7
      collect_full_url: false
      collect_page_content: false
      collect_clipboard: false
      collect_screenshot: false
      llm_enabled: false
    balanced:
      retention_days: 14
      collect_full_url: false
      collect_page_content: false
      collect_clipboard: false
      collect_screenshot: false
      llm_enabled: false
    full_context:
      retention_days: 90
      collect_full_url: true
      collect_page_content: false
      collect_visible_text: true
      collect_selected_text: "explicit_only"
      collect_terminal_stderr: true
      collect_typing_context: true
      collect_raw_keys: false
      collect_clipboard: false
      collect_screenshot: "ocr_summary_only"
      llm_enabled: true
    lifelog:
      retention_days: 365
      collect_full_url: true
      collect_page_content: "summary_only"
      collect_visible_text: true
      collect_selected_text: true
      collect_terminal_stderr: true
      collect_typing_context: true
      collect_clipboard: "metadata_only"
      collect_screenshot: "summary_only"
      llm_enabled: true

  attention_gate:
    enabled: true
    suppress_when_afk: true
    suppress_during_focus: true
    min_relevance: 0.7
```

`collection_profile`은 상위 preset이고, 세부 collector 설정은 필요 시 override한다. 예를 들어 개인 개발용 PC에서는 `full_context`를 선택하되 screenshot과 clipboard는 계속 끌 수 있다.

## 10. Secondbrain Browser 연동

Secondbrain Browser에는 다음 패널을 추가한다.

- Current Context
- Activity Status: active / afk / paused
- Collection Profile: minimal / balanced / full_context / lifelog
- Recent Signals: 최근 이벤트 요약
- Recall Now: 현재 context 기반 관련 note
- Privacy Controls: pause, resume, delete recent events
- Exclusion Status: 현재 앱/도메인이 제외 상태인지 표시

알림 예:

```text
현재 작업 맥락이 감지되었습니다
secondbrain browser graph/linker 작업 중으로 추정됩니다.
관련 노트 3개를 recall했습니다.
```

사용자가 원하지 않으면 `dismiss`, `pause context`, `exclude this app/domain`을 즉시 선택할 수 있어야 한다.

수집 레벨은 Browser에서 바로 확인되고 변경 가능해야 한다. 단, `lifelog`처럼 강한 모드로 변경할 때는 현재 수집되는 데이터 예시와 저장 위치를 명확히 보여준 뒤 적용한다.

## 11. 구현 단계

### Phase 1: 설계와 저장소 골격

- `context_kernel` config schema 추가
- `collection_profile` preset과 override resolver 구현
- `_Agent/Context` 저장 경로 정의
- event JSONL writer 구현
- sanitizer 구현
- pause/resume state 구현
- `context current`, `context events` CLI 추가

### Phase 2: ActivityWatch Pull

- ActivityWatch API client 구현
- window, AFK, browser, editor bucket 탐색
- 최근 이벤트를 표준 `Activity Event`로 변환
- excluded app/domain/path 적용
- dry-run 출력 추가

### Phase 3: Context Encoder

- 최근 30분 이벤트 fusion
- active project, activity type, task, concepts 추론
- 초기 버전은 rule-based로 구현
- 충분한 event가 쌓인 뒤 remote LLM 기반 encoder를 optional로 추가

### Phase 4: Recall Now

- `current_context.json`을 입력으로 KG node 검색
- project/area/concepts/path/title 기반 local scoring
- 관련 node를 Secondbrain Browser에서 highlight
- 사용자 feedback: useful / dismiss

### Phase 5: Visible Text Context Layer

- Browser extension collector
  - active tab title/full URL/selected text/visible text/page summary 수집
  - excluded domains와 private/incognito 상태 처리
- Active-context crawler
  - ActivityWatch/browser watcher가 current URL을 제공하면 HTML source를 fetch해 visible text 추출
  - 설정 시 같은 도메인의 일부 링크만 제한적으로 crawl
  - broad crawling이 아니라 현재 사용자가 보는 페이지에서 출발하는 bounded crawl
  - 로그인/동적 페이지 한계는 Browser extension으로 보완
- VSCode extension collector
  - active editor visible range, diagnostics, symbol, git diff summary 수집
  - `.env`, `secrets`, `.ssh` 경로 제외
- Terminal collector
  - command, cwd, exit code, stdout/stderr snippet 수집
  - secret masking과 command allow/deny list 적용
- Accessibility collector
  - 앱별 collector가 없을 때 활성 창 visible text를 fallback으로 수집
- OCR fallback
  - screenshot을 OCR text로 변환
  - raw screenshot은 기본 저장하지 않음
  - OCR confidence와 source region metadata 기록

### Phase 6: Keyboard Typing Context Layer

- OS별 keyboard event collector 구현
- `typing_buffer_seconds` 동안만 raw typing buffer 유지
- password field/excluded app/domain 감지 시 즉시 suppress
- `typing_excerpt`와 `typing_summary` 생성
- raw key 저장 여부는 `store_raw_typing`으로 별도 제어, 기본 false
- LLM payload에는 masking된 typing excerpt/summary만 전달
- event boundary가 생기면 typing summary를 context episode에 반영

### Phase 7: LLM Context Encoder v2

- active window metadata, visible text, typing summary, KG candidates를 하나의 evidence bundle로 구성
- remote LLM 또는 Claude에 masking된 payload 전달
- LLM output schema를 강제해 `activity/project/area/task/concepts/confidence/event_boundary_prediction` 수신
- KG와 충분히 일치하는 project/area/task만 확정하고, 애매하면 `unclassified` 또는 `needs_review`로 유지
- LLM 결과와 rule-based 결과가 충돌할 경우 confidence와 evidence source를 함께 기록

- VSCode extension 또는 lightweight hook
- browser extension 또는 ActivityWatch browser watcher 연동
- shell hook으로 command/exit code 수집
- secret masking 테스트 강화

### Phase 8: Attention Gate

- AFK, focus, meeting, active coding 상태에 따라 알림 억제
- 긴급도 낮은 recall은 digest로 보류
- 사용자가 useful/dismiss 피드백을 주면 gate policy 조정

### Phase 9: High-context mode

- `full_context` profile 구현
- full URL, stderr snippet, selected text, visible text, typing context 처리
- stronger sanitizer test 추가
- Browser에서 profile 변경 UI 추가
- retention과 deletion 검증

## 12. 테스트 계획

Unit test:

- sanitizer가 token/password/env 값을 mask하는지 확인
- excluded app/domain/path가 저장 전에 차단되는지 확인
- `collection_profile`별 수집 허용 필드가 정확히 달라지는지 확인
- ActivityWatch fixture를 표준 event로 변환하는지 확인
- context encoder가 복수 이벤트를 하나의 context로 압축하는지 확인
- visible text event가 current context의 task/concepts에 반영되는지 확인
- typing buffer가 raw 장기 저장 없이 typing summary로 압축되는지 확인
- password/API key/token 형태 typing이 masking되는지 확인
- excluded app/domain/path에서 screen text와 typing collection이 중지되는지 확인
- LLM payload가 raw event 전체가 아니라 masked evidence bundle만 포함하는지 확인
- pause 상태에서 event가 저장되지 않는지 확인

Integration test:

- fake ActivityWatch API server에서 window/browser/afk bucket 읽기
- temporary vault에 `_Agent/Context` 생성
- `context pull -> context encode -> recall-now` 순서 검증
- fake browser extension event에서 visible text 수집 검증
- fake VSCode event에서 active editor visible range 수집 검증
- fake keyboard collector에서 typing summary 생성 검증
- fake OCR collector에서 raw screenshot 저장 없이 OCR summary만 저장되는지 검증
- Secondbrain Browser service `/status` 또는 `/context` endpoint에서 context 확인

Manual test:

```bash
secondbrain-agent context run --once --no-llm
secondbrain-agent context run --no-llm
secondbrain-agent context current
secondbrain-agent context events
secondbrain-agent recall-now
```

성공 기준:

- 민감 정보가 저장되지 않는다.
- 현재 작업 앱/파일/브라우저 제목이 최소 정보로 반영된다.
- 선택한 `collection_profile`에 따라 수집 범위가 실제로 달라진다.
- `current_context.json`이 생성된다.
- recall 결과가 현재 작업과 의미적으로 관련 있다.
- browser UI에서 현재 context와 recall node가 표시된다.
- 화면 visible text와 typing summary가 LLM context 판단에 반영된다.
- event boundary가 생길 때 raw log가 아니라 compressed context episode가 저장된다.

## 13. 운영 원칙

이 기능은 사용자의 trust boundary 안에서만 동작해야 한다.

- 기본 로컬 저장
- 명시적 config 기반 수집
- 사용자가 선택한 수집 레벨 존중
- credential masking은 항상 적용
- 민감 source는 기본 제외하되 사용자가 개인용 환경에서 override 가능
- 사용자가 언제든 중지 가능
- raw event는 짧은 retention
- context state는 inspect 가능
- recall 또는 dreaming에 사용된 context source를 설명 가능하게 유지

최종적으로 Context Kernel은 Secondbrain의 “현재 의식 상태”에 해당한다. 기본값은 최소 신호를 안전하게 모아 현재 작업 맥락만 추론하는 방향이 맞다. 그러나 사용자가 자기 생활과 사고를 정돈하기 위해 더 강한 기록을 원한다면, `full_context` 같은 고수집 모드를 제공하고 그 선택이 실제 recall과 dreaming 품질 향상으로 이어지도록 설계한다.

## 14. 뇌과학 기반 실시간 처리 모델

실시간 context 파악은 모든 데이터를 실시간 수준으로 장기 저장한다는 뜻이 아니다. 핵심은 인간 기억처럼 연속 경험을 의미 있는 event로 나누고, event가 전환될 때만 압축된 episode를 저장하는 것이다.

적용 원리:

1. Event Segmentation Theory
   - 사람은 연속 경험을 의미 있는 event 단위로 나눠 기억한다.
   - `context run`은 매 cycle의 activity signal을 보되, 장기 저장은 event 단위로 수행한다.

2. Prediction error 기반 event boundary
   - 현재 event model이 새 신호를 설명하지 못하면 boundary가 생긴다.
   - 구현에서는 activity type, project, app, window title, active file, concepts 변화로 prediction error를 계산한다.

3. Hippocampal indexing
   - 경험 전체가 아니라 episode를 재활성화할 수 있는 index를 저장한다.
   - `context_episode`는 raw log가 아니라 task, project, concepts, confidence, boundary reason을 가진 index다.

4. Memory consolidation
   - raw episode는 시간이 지나며 semantic memory로 통합된다.
   - `daily_synthesis`와 `permanent_memory_candidates`가 이 consolidation 계층이다.

운영 흐름:

```text
Realtime activity signals
  ↓
short raw_event_buffer
  ↓
current event model / current_context.json
  ↓
prediction error check
  ↓
event boundary detected
  ↓
context_episode + activity_event
  ↓
daily_synthesis
  ↓
permanent_memory_candidate, high-confidence or explicit approval
```

## 15. 현재 구현 상태

1차 MVP로 다음 기능을 구현한다.

```bash
secondbrain-agent context run
secondbrain-agent context run --once
secondbrain-agent context run --camera-ui
secondbrain-agent context status
secondbrain-agent context pull
secondbrain-agent context pull --dry-run --duration 0
secondbrain-agent context current
secondbrain-agent context events
secondbrain-agent context off
secondbrain-agent context on
```

`context off`는 사용자가 단순한 한 줄 명령으로 즉시 로깅을 금지하기 위한 명령이다. 상태는 `_Agent/Context/state.json`에 저장되므로 process가 종료되어도 유지된다.

`context run`은 장기 실행되는 실시간 runner다. 이 명령은 매 cycle마다 `current_context.json`을 갱신하고, 같은 process 안에서 camera frame capture, fast draft, VLM final context, browser UI를 함께 운영할 수 있다. 장기 memory tier는 prediction error나 segment duration에 의해 event boundary가 생길 때만 갱신한다.

KG 기반 context 정규화:

```yaml
context_kernel:
  kg_context:
    enabled: true
    min_score: 0.18
    require_content_evidence: true
  runtime:
    interval_seconds: 1
    output_interval_seconds: 0.5
    output_mode: "multiline"       # single_line | multiline
    output_detail: "detailed"      # compact | standard | detailed | debug
    output_sections:
      - "identity"
      - "signals"
      - "evidence"
      - "kg"
      - "reasoning"
      - "boundary"
    output_max_width: 240
    signal_sample_seconds: 0.8
```

- `secondbrain_browser.graph_path`가 가리키는 `_Agent/Graph/knowledge_graph.json`을 참고한다.
- 현재 window title, app, workspace, active file, concepts를 KG node와 비교한다.
- 충분히 일치하면 KG node의 `project`, `area`, `title`을 현재 `active_project`, `active_area`, `active_task`로 사용한다.
- 일치하지 않으면 `unclassified`로 남겨서 모호한 임의 project/task 생성을 피한다.
- terminal 출력은 `runtime.output_interval_seconds`, `output_mode`, `output_detail`, `output_sections`로 제어한다.

현재 수집하는 이벤트:

- active window: `xdotool`/`wmctrl` 사용 가능 시 현재 창 제목, app, pid
- ActivityWatch: 실행 중이면 window/browser/editor/afk bucket의 최신 event
- keyboard/mouse input: raw key가 아니라 key/mouse event count와 idle metadata
- camera input: `/dev/video*` 장치 존재와 busy 상태, image 저장 없음

현재 구현된 본문/typing 경로:

- ActivityWatch/browser watcher가 `visible_text`, `page_content`, `selected_text`, `summary`, `text` 필드를 제공하면 이를 context evidence로 사용한다.
- ActivityWatch/browser watcher가 current URL을 제공하면 `fetch_page_source` 설정에 따라 HTML source를 직접 읽고 visible text를 context evidence로 사용한다.
- `fetch_page_source`가 켜진 경우 current URL은 fetch seed로 필요하므로, `collect_full_url`이 꺼져 있어도 해당 cycle의 source fetch에는 URL을 사용한다.
- `crawl_same_domain`이 켜져 있으면 현재 URL에서 발견한 같은 도메인의 일부 링크만 제한적으로 따라간다.
- `screen_text` collector가 추가되었고, `ocr_enabled: true`이면 `tesseract`와 사용 가능한 screenshot 명령을 통해 OCR summary를 생성한다.
- `keyboard.collect_typing_context: true`이면 `xinput` 샘플에서 typing excerpt와 typing summary를 생성한다.
- 입력 context는 sampling cycle마다 끊지 않는다. `context run`에서는 `continuous_collector: true`일 때 하나의 `xinput` listener를 계속 유지하고, 각 context cycle은 그동안 쌓인 delta snapshot만 읽는다. 이 방식은 cycle 사이 또는 context 추론/terminal 출력 중 발생한 keystroke가 누락되는 문제를 줄인다.
- `typing_buffer_seconds` 동안 rolling buffer를 유지하고, 마지막 keyboard/mouse signal 이후 `attention_hold_seconds` 동안 `attention_active` 상태를 유지한다.
- typing은 단일 raw stream으로 무한 누적하지 않는다. `live keystroke buffer -> typing_burst -> typing_block -> episode summary`의 계층으로 관리한다.
- `typing_burst_quiet_seconds`는 짧은 연속 입력 묶음의 기준이다. 기본값 2초이며, 이보다 긴 침묵이 있으면 같은 block 안에서도 새 burst로 센다.
- `typing_block_quiet_seconds`는 현재 작성 단위 종료 기준이다. 기본값 25초이며, 이 시간 이상 입력이 없으면 현재 typing block을 닫고 block summary를 episode summary에 반영한다.
- `typing_block_max_seconds`와 `typing_block_max_chars`는 너무 긴 입력이 LLM/context evidence에 그대로 들어가지 않도록 하는 상한이다. 오래된 내용은 summary로 압축하고 최근 `typing_tail_chars`만 raw tail로 유지한다.
- `typing_activity_update_seconds`는 최근 typing이 최종 activity 판단에 우선 반영되는 시간이다. 기본값은 30초이며, 이 안에서는 오래된 window title이나 camera 결과보다 typing-derived activity를 우선한다.
- window가 바뀌면 작업 변경 가능성이 높으므로 `close_block_on_window_change: true`일 때 현재 typing block을 닫고 다음 입력을 새 block의 첫 burst로 시작한다.
- 연속 입력 또는 마우스 조작이 감지되면 현재 event model이 살아 있다고 보고, event boundary가 생기기 전까지 현재 작업 맥락의 evidence로 계속 사용한다.
- 한글처럼 IME 조합이 필요한 입력은 `xinput` keycode를 그대로 출력하지 않는다. IBus Hangul이 감지되면 영문 key sequence를 두벌식 조합기로 변환한다. 예를 들어 `gksrmf`는 `한글`로 표시된다.
- 한글 조합은 sample별 결과가 아니라 `typing_buffer_seconds` 동안 유지되는 rolling key sequence 전체에 대해 다시 수행한다. 따라서 `gks`와 `rmf`가 서로 다른 sample에 나뉘어 들어와도 terminal에는 `한글`처럼 하나의 입력 내용으로 표시된다.
- 사용자의 입력이 감지되면 terminal 출력은 `typing_focus`를 먼저 보여준다. 이 구간에서는 context identity보다 “지금 무엇을 입력하고 있는가”를 우선 이해 대상으로 삼는다.
- realtime runner는 고정 시간 샘플링만 사용하지 않는다. 기본 경로는 지속형 `xinput` working-memory collector이고, `continuous_collector: false`로 되돌린 경우에만 `attention_sampling: true`가 입력 시작 후 `attention_quiet_seconds` 동안 조용해질 때까지 같은 working-memory window에서 수집한다.
- `attention_max_seconds`는 입력 stream이 너무 오래 blocking되지 않도록 하는 상한이다. 긴 입력은 여러 working-memory window로 나뉘지만, rolling key sequence와 `typing_buffer_seconds`를 통해 같은 입력 episode로 이어진다.
- 이 구조의 목적은 인간 두뇌의 작업기억공간처럼 “현재 쓰고 있는 내용”을 우선 유지하는 것이다. context identity, KG match, browser/OCR evidence는 입력이 멈춘 뒤 업데이트해도 된다.
- typing capture mechanism은 `xinput test-xi2 --root` 이벤트의 physical keycode를 `xmodmap`으로 key symbol로 바꾼 뒤 rolling key sequence에 저장하는 방식이다. IBus Hangul이 감지되면 rolling sequence를 두벌식 조합기로 변환한다.
- 한글 입력 중 `Hangul` 한/영 전환 key가 감지되면 segment를 나눠 한글 segment만 조합하고 영어 segment는 그대로 유지한다. 예: `gksrmf + Hangul + secondbrain + Hangul + dlqfur`는 `한글 secondbrain 입력`으로 표시된다.
- 지속형 collector에서는 terminal 출력이 입력 window 종료를 기다리지 않고 다음 context cycle에서 현재 rolling typing을 표시한다. 단발 sampler fallback에서는 입력 window가 끝난 뒤 갱신되므로 너무 긴 `attention_max_seconds`가 출력 지연처럼 보일 수 있다. 기본값은 반응성을 위해 3초로 둔다.
- `prioritize_typing: true`와 `skip_context_collectors_when_typing: true`가 켜져 있으면 입력이 감지된 cycle에서는 browser source/OCR 같은 무거운 context collector를 건너뛰고 typing buffer 갱신을 먼저 완료한다.
- Shift 상태를 추적해 대문자, 한글 쌍자음, 일부 shifted punctuation도 physical key sequence에 반영한다.
- `collect_accessibility_text: true`이면 AT-SPI/gdbus focused text도 fallback으로 사용한다. 단, 버튼/menu/static label 같은 UI text는 typing 결과로 오인하지 않도록 제외한다.
- camera image 분석은 Context Kernel과 분리된 보조 라벨러가 아니라 최종 context fusion 단계로 사용한다.
- Context Kernel은 먼저 typing 결과와 활성창 정보를 이용해 빠른 `fast_context_draft`를 만든다. 가능하면 이 draft도 remote LLM encoder를 호출해 보강한다.
- fast draft의 remote LLM 호출은 실패하거나 지연될 수 있으므로 hard dependency가 아니다. 호출 실패 시 rule-based draft로 즉시 fallback하고, VLM에는 사용 가능한 최선의 draft를 전달한다.
- VLM은 `fast_context_draft`와 camera image를 함께 보고 최종 `activity/project/area/task/confidence/summary`를 판단한다.
- 최종 `current_context.json`에는 VLM이 반환한 `final_context`를 우선 반영한다. 단, VLM이 낮은 confidence이거나 final context를 반환하지 못하면 Context Kernel의 빠른 draft로 fallback한다.
- camera event에는 visual observation과 VLM final context를 함께 저장한다. raw image는 저장하지 않고 image hash와 non-sensitive visual summary만 남긴다.
- UI는 별도 `camera-monitor` 명령을 요구하지 않는다. 기본 운영은 `secondbrain-agent context run` 하나이며, UI에는 active window, typing summary, screen text, fast draft, VLM input draft, VLM 대기 상태, 최종 판단 시각과 confidence가 표시된다.
- raw typing excerpt는 짧은 `raw_event_buffer`에만 남기고, 장기 `activity_events.jsonl`에는 기본적으로 저장하지 않는다.
- LLM context encoder는 raw event dump 대신 masked evidence bundle을 전달한다.
- KG match는 기본적으로 창 제목만으로 확정하지 않고, 화면 본문/typing/active file 같은 content evidence가 있을 때 신뢰한다.

현재 구현의 한계:

- Browser extension과 VSCode extension은 아직 별도 구현되지 않았다.
- accessibility API collector는 아직 구현되지 않았다.
- OCR fallback은 `tesseract`와 `gnome-screenshot`/`maim`/`scrot`/`grim`/`import` 중 하나가 설치되어 있을 때만 동작한다.
- typing collector는 X11 `xinput`/`xmodmap` 기반이므로 Wayland 환경에서는 제한될 수 있다.

다음 개발 목표:

1. Browser extension
   - 현재 tab의 DOM visible text와 page summary를 안정적으로 push한다.
2. VSCode extension
   - active editor visible range, selected text, diagnostics, symbol, git diff summary를 push한다.
3. Accessibility collector
   - 앱별 collector가 없을 때 활성 창의 접근성 text node를 fallback으로 읽는다.
4. Wayland typing/screen support
   - X11 명령에 의존하지 않는 입력/화면 수집 경로를 추가한다.

현재 저장 파일:

```text
_Agent/Context/raw_event_buffer.jsonl
_Agent/Context/activity_events.jsonl
_Agent/Context/context_episodes.jsonl
_Agent/Context/daily_synthesis/YYYY-MM-DD.json
_Agent/Context/permanent_memory_candidates.jsonl
_Agent/Context/current_context.json
_Agent/Context/context_summary.json
_Agent/Context/state.json
```

LLM context encoding은 `context_kernel.encoder.llm_enabled: true`일 때만 수행한다. `collection_profile`이 `full_context`여도 global encoder 설정이 false이면 LLM을 호출하지 않는다. LLM으로 보내는 payload는 credential masking을 적용한 뒤 전달한다. 현재 LLM payload는 raw event dump가 아니라 masked evidence bundle 형식으로 구성한다.

아직 구현되지 않았지만 다음 phase에서 핵심으로 추가할 것:

- VSCode active editor visible range collector
- Browser visible text/page summary collector
- accessibility text fallback

clipboard content와 camera image 저장은 여전히 후순위다. 화면 본문 이해를 위해 먼저 필요한 것은 screenshot image 자체가 아니라 visible text/OCR summary와 typing summary다. `full_context`와 `lifelog` profile에서 위 항목을 개별 opt-in으로 열되, Browser UI에서 현재 수집 범위와 저장 위치를 명확하게 표시해야 한다.
