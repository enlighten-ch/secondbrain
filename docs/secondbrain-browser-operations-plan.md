---
title: Secondbrain Browser Operations Plan
type: development-plan
status: draft
created: 2026-06-27
tags:
  - secondbrain
  - secondbrain-browser
  - visualizer
  - operations-ui
  - knowledge-graph
---

# Secondbrain Browser Operations Plan

## 1. 목표

기존 `visualizer`는 Knowledge Graph를 보는 3D 시각화 도구였다. 앞으로는 이름과 역할을 `secondbrain-browser`로 확장한다.

`secondbrain-browser`는 단순 graph viewer가 아니라 다음을 담당하는 통합 운영 UI다.

- Knowledge Graph 3D 탐색
- secondbrain 상태 실시간 표시
- ChatGPT export ready 알림
- data import / summarize / classification / linking / KG refresh 진행률 표시
- 각 자동화 단계가 자동으로 수행되지 않을 때 수동 실행 버튼 제공
- recall 대상 node 탐색 및 시야 이동
- graph 연결성 평가, 재검토, 강화, 제거 작업의 상태 표시
- 향후 dreaming 작업의 진행 상태와 결과 검토

## 2. 명칭 변경

현재:

```text
visualizer/
Secondbrain 3D Graph Visualizer
```

목표:

```text
secondbrain-browser/
Secondbrain Browser
```

초기 구현에서는 디렉터리 rename까지 즉시 수행하지 않아도 된다. 먼저 UI title, README, package name, route terminology를 `Secondbrain Browser`로 바꾸고, 충분히 안정화된 뒤 디렉터리 rename을 수행한다.

## 3. 운영 구조

```text
secondbrain-agent secondbrain
  ↓
_Agent/Secondbrain/status.json
  ↓
secondbrain-browser
  ↓
사용자 알림 / 수동 실행 / KG 탐색
```

별도 live event bus가 있으면 browser는 SSE로 즉시 반응한다.

```text
secondbrain-agent event bus
  GET /events
  GET /state
  GET /health
```

초기 구현은 파일 기반 polling을 기본으로 한다.

```text
public/status.json 또는 사용자가 업로드한 status.json
```

장기적으로는 `secondbrain-agent secondbrain`이 local HTTP/SSE status service를 제공하고 browser가 이를 구독한다.

## 4. ChatGPT Export Ready 알림

Gmail에서 data export ready 메일이 감지되면 자동 다운로드하지 않는다. OpenAI/Cloudflare 보안 확인은 사용자가 일반 브라우저에서 직접 처리해야 한다.

secondbrain status file 예:

```json
{
  "status": "waiting_for_user",
  "user_action_required": "download_chatgpt_export",
  "notification": {
    "severity": "action_required",
    "title": "새 ChatGPT data export가 준비되었습니다",
    "message": "일반 브라우저에서 OpenAI export 파일을 다운로드한 뒤 zip 파일을 등록하세요.",
    "action_label": "다운로드 링크 열기",
    "secondary_action_label": "zip 파일 등록"
  },
  "chatgpt_export": {
    "ready": true,
    "message_id": "gmail-message-id",
    "subject": "ChatGPT - Your data export is ready",
    "received_at": "2026-06-27T10:00:00+09:00",
    "download_url_hash": "sha256..."
  }
}
```

browser UI:

- 상단 notification banner 표시
- `Open download link` 버튼
- `Register downloaded zip` 버튼
- 등록 후 `secondbrain-agent fetch-chatgpt-export --register-zip ...` 실행 안내 또는 추후 local service call

browser는 보안상 로컬 파일을 직접 복사하지 않는다. 사용자가 zip 경로를 입력하면 `secondbrain-agent browser-service`가 allowlist된 `register_chatgpt_export` action을 실행한다.

## 5. 상태 대시보드

브라우저 첫 화면은 graph만이 아니라 운영 상태를 함께 보여야 한다.

필수 패널:

- Current Status
- Required User Action
- Pipeline Progress
- Recent Runs
- Knowledge Graph Stats
- Notifications

Pipeline stage 예:

```text
export_check
waiting_for_user_download
import
summarize
classification
linking
refresh_knowledge_graph
evaluate_links
dreaming
idle
failed
```

각 stage 표시:

- 상태: pending / running / completed / skipped / failed / waiting_for_user
- 시작 시각
- 종료 시각
- 현재 처리 note
- 전체 progress
- 실패 원인
- 다음 action

## 6. 수동 실행 UI

자동화가 막히거나 사용자가 직접 개입해야 할 때 버튼을 제공한다.

초기 버튼:

- Check Gmail export
- Open ChatGPT export download
- Register downloaded zip
- Run import
- Run summarize
- Run classify
- Run link
- Refresh KG
- Evaluate links

초기 구현은 버튼 클릭 시 명령어를 복사/표시한다.

예:

```bash
secondbrain-agent fetch-chatgpt-export --open-link
secondbrain-agent fetch-chatgpt-export --register-zip /path/to/file.zip
secondbrain-agent secondbrain --once
secondbrain-agent process --limit 20
secondbrain-agent classify-notes --limit 50
secondbrain-agent link-notes --limit 50
secondbrain-agent refresh-knowledge-graph
```

향후 local service를 추가하면 버튼이 직접 service call을 수행한다.

## 7. Recall UI

현재 visualizer의 recall search는 node title/path 검색 중심이다. secondbrain-browser에서는 recall을 운영 기능으로 확장한다.

Recall 기능:

- query 입력
- 관련 node highlight
- 중심 node로 카메라 이동
- 관련 link activation
- 관련 Project/Area/semantic link 요약
- Obsidian note open
- recall result를 기반으로 추가 linking/dreaming 요청

초기 recall은 graph JSON 기반 local search로 유지한다. 이후 LLM recall service와 연결한다.

## 8. Dreaming / Graph Re-evaluation

dreaming은 Knowledge Graph 전체를 주기적으로 재검토하는 고수준 작업이다.

목표:

- 연결성이 약한 node 탐색
- 과도하게 연결된 noisy edge 탐색
- missing bridge 후보 탐색
- duplicate/near-duplicate note 탐색
- outdated decision chain 탐색
- relation confidence 재평가
- 연결 강화 또는 제거 후보 생성

browser에서 보여줄 것:

- dreaming run status
- 현재 평가 중인 node/edge highlight
- 제안된 link additions
- 제안된 link removals
- confidence 변화
- 사용자 승인 필요 항목

초기에는 dreaming 결과를 note에 직접 쓰지 않는다. `_Agent/Graph/dreaming_runs.jsonl` 또는 status file에 기록하고 browser에서 검토한다.

## 9. Data Contracts

### 9.1 Status JSON

기본 경로:

```text
_Agent/Secondbrain/status.json
```

필수 fields:

```json
{
  "status": "running",
  "current_cycle": "running",
  "current_step": "summarize",
  "updated_at": "2026-06-27T10:00:00+09:00",
  "last_error": "",
  "user_action_required": "",
  "notification": {},
  "pipeline": [],
  "chatgpt_export": {}
}
```

### 9.2 Knowledge Graph JSON

기존:

```text
_Agent/Graph/knowledge_graph.json
```

browser는 기존 graph JSON을 계속 사용한다.

### 9.3 Event Bus

기존 evaluator event bus를 확장한다.

Event type 후보:

```text
secondbrain_status
export_ready
pipeline_stage_started
pipeline_stage_completed
pipeline_stage_failed
node_recall
dreaming_started
dreaming_edge_evaluated
dreaming_candidate_created
```

## 10. Config 초안

`secondbrain-browser`는 graph file과 status file을 모두 읽어야 한다. 초기에는 browser 내부 설정 파일 또는 `config.yaml`의 browser section을 통해 관리한다.

```yaml
secondbrain_browser:
  enabled: true
  graph_path: "_Agent/Graph/knowledge_graph.json"
  status_path: "_Agent/Secondbrain/status.json"
  status_poll_interval_ms: 2000
  action_mode: "local_service"
  local_service_url: "http://127.0.0.1:8765"
  action_service_url: "http://127.0.0.1:8766"
  action_service_url: "http://127.0.0.1:8766"
  show_export_notifications: true
  show_pipeline_status: true
  show_dreaming_overlay: true
  default_view:
    node_color_by: "area"
    edge_width_by: "confidence"
    highlight_selected_neighbors: true
```

`action_mode` 의미:

- `local_service`: secondbrain-agent local service에 HTTP로 직접 요청한다. 초기 기본값이다.
- `command_copy`: service가 꺼져 있을 때 실행할 CLI 명령을 보여주고 clipboard에 복사하는 fallback이다.
- `disabled`: read-only browser로 동작한다.

## 11. Manual Action Contract

초기 UI 버튼은 `secondbrain-agent browser-service`가 실행 중이면 localhost service에 직접 action을 요청한다. service가 꺼져 있으면 실행할 CLI 명령을 안내한다.

초기 action 예:

```json
{
  "id": "register_chatgpt_export",
  "label": "Register downloaded zip",
  "mode": "local_service",
  "command": "secondbrain-agent fetch-chatgpt-export --register-zip /path/to/file.zip",
  "requires_user_input": true
}
```

service action 예:

```json
{
  "id": "run_linking",
  "label": "Run link",
  "mode": "local_service",
  "method": "POST",
  "path": "/actions",
  "payload": {
    "action": "run_link"
  }
}
```

버튼 목록은 `config.yaml`의 `secondbrain_browser.actions`에서 관리한다.

## 12. UI Layout

권장 layout:

```text
Left sidebar:
  - Status
  - Notifications
  - Manual Actions
  - Filters

Center:
  - 3D Knowledge Graph
  - activation / dreaming / evaluator overlays

Right panel:
  - Selected node
  - Related links
  - Recall results
  - Edge evaluation
```

운영 도구이므로 marketing hero나 장식 중심 UI는 만들지 않는다. 밀도 있고 조용한 dashboard 형태로 구성한다.

## 13. 구현 단계

### Phase 1: Rename Surface

- visualizer UI title을 `Secondbrain Browser`로 변경
- README를 browser 역할 중심으로 수정
- package name 검토
- graph 기능은 그대로 유지

### Phase 2: Status File UI

- `status.json` load/upload 지원
- `visualizer/public/status.json` 자동 load
- status summary panel 추가
- user action notification banner 추가
- ChatGPT export ready 알림 표시

### Phase 3: Manual Action Panel

- local service action buttons 추가
- service unavailable fallback command 표시
- open Obsidian/graph/note link 유지
- export download link는 raw URL 저장 금지 원칙 때문에 직접 노출하지 않고 `open_chatgpt_export` action으로 실행

### Phase 4: Local Service Integration

- `secondbrain-agent browser-service` endpoint 구현
- browser에서 `/actions` service call
- status SSE subscribe
- allowlist action만 실행하고 임의 shell command는 거부

### Phase 5: Recall and Dreaming

- recall result panel 강화
- dreaming status overlay
- node/edge activation reuse
- proposed link add/remove review UI

## 14. 테스트 계획

- status JSON fixture rendering
- notification banner rendering
- missing status file fallback
- graph JSON + status JSON 동시 load
- export ready status에서 action_required banner 표시
- selected node Obsidian link 유지
- Playwright screenshot으로 graph canvas nonblank 확인
- TypeScript build/test

## 15. 결정 사항

- visualizer는 점진적으로 `secondbrain-browser`로 rename한다.
- ChatGPT export는 자동 다운로드하지 않고 사용자에게 다운로드 요청한다.
- status는 파일로 남기고 browser가 이를 표시한다.
- 자동 action 실행은 localhost allowlist service를 기본으로 하고, service가 꺼져 있으면 CLI command suggestion으로 fallback한다.
