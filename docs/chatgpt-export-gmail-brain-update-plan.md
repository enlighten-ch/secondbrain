---
title: ChatGPT Export Gmail Downloader and Brain Update Plan
type: development-plan
status: revised-plan
created: 2026-06-27
tags:
  - secondbrain-agent
  - gmail
  - chatgpt-export
  - secondbrain
  - knowledge-graph
---

# ChatGPT Export Gmail Downloader and Brain Update Plan

## 1. 목표

두 계층으로 분리해서 추가한다.

1. Gmail에서 OpenAI가 보낸 최신 ChatGPT data export ready 메일을 찾고, 메일 본문의 `Download data export` 링크를 추출한다.
2. OpenAI/Cloudflare 보안 절차를 자동화로 우회하지 않는다. export가 감지되면 `secondbrain-browser` UI와 status file을 통해 사용자에게 다운로드를 요청한다.
3. 사용자가 일반 브라우저에서 직접 export zip을 다운로드하면, secondbrain-agent가 다운로드 파일을 감지하거나 사용자가 지정한 파일을 `imports/chatgpt_exports/`로 등록한다.
4. brain 운영 총괄 모듈 `secondbrain`이 최신 export와 미처리 note 상태를 판단하고, 필요 시 `import -> process -> classify-notes -> link-notes -> refresh-knowledge-graph` 순서로 실행해 Knowledge Graph를 최신화한다.

초기 자동 브라우저 다운로드 구현은 OpenAI/Cloudflare 보안 확인에서 안정적이지 않으므로 폐기한다. 이후 구현 방향은 `gmail_export.py`가 export ready 상태를 감지하고, `secondbrain.py`와 `secondbrain-browser`가 사용자 다운로드 요청과 상태 관리를 담당하는 구조다.

기본 사용:

```bash
secondbrain-agent fetch-chatgpt-export --dry-run
secondbrain-agent fetch-chatgpt-export
secondbrain-agent secondbrain --dry-run
secondbrain-agent secondbrain --once
secondbrain-agent secondbrain
```

## 2. 현재 secondbrain-agent 흐름과 연결

현재 사용 가능한 핵심 명령:

```bash
secondbrain-agent import
secondbrain-agent process
secondbrain-agent classify-notes
secondbrain-agent link-notes
secondbrain-agent refresh-knowledge-graph
secondbrain-agent evaluate-links
```

새 기능은 기존 명령을 대체하지 않는다. Gmail downloader는 `imports` 폴더에 최신 ChatGPT export를 배치하는 역할만 맡고, `secondbrain` 운영 모듈은 기존 명령들을 안전하게 순차 실행하는 orchestrator가 된다.

권장 전체 흐름:

```text
Gmail
secondbrain-agent fetch-chatgpt-export
  ↓
secondbrain status.json
  ↓
secondbrain-browser notification:
"새 ChatGPT data export가 준비되었습니다. 일반 브라우저에서 다운로드해주세요."
  ↓
User downloads zip in normal browser
  ↓
imports/chatgpt_exports/
  ↓
secondbrain-agent import
  ↓
00_Inbox/AI_Chats/Raw/
  ↓
secondbrain-agent process
  ↓
30_Resources/AI_Chat_Summaries/
  ↓
secondbrain-agent classify-notes
  ↓
Project / Area links
  ↓
secondbrain-agent link-notes
  ↓
_Agent/Graph/semantic_edges.jsonl
  ↓
secondbrain-agent refresh-knowledge-graph
  ↓
_Agent/Graph/knowledge_graph.json
```

## 3. Gmail Export Downloader 설계

### 3.1 새 모듈

```text
src/secondbrain_agent/gmail_export.py
```

책임:

- Gmail API 인증
- 최신 OpenAI export ready 메일 검색
- 메일 본문 HTML/text 추출
- `Download data export` 링크 탐색
- 다운로드 링크 검증 및 canonical URL 선정
- export ready 상태를 status file에 기록
- secondbrain-browser가 표시할 사용자 알림 생성
- 사용자가 다운로드한 zip 감지 또는 수동 등록
- 중복 다운로드 방지 manifest 기록

다운로드는 agent가 자동으로 수행하지 않는다. OpenAI export link는 로그인, Cloudflare 사람 확인, 민감 데이터 다운로드 확인을 요구할 수 있으므로 일반 브라우저에서 사용자가 직접 처리한다. agent는 링크 감지와 알림, 다운로드 파일 등록까지만 담당한다.

권장 내부 구조:

```text
gmail_export.py
  Gmail search, message parse, link extraction, manifest

secondbrain.py
  export ready notification, status file, manual/download-folder registration
```

### 3.2 새 CLI

```bash
secondbrain-agent fetch-chatgpt-export --dry-run
secondbrain-agent fetch-chatgpt-export
```

옵션 초안:

```bash
secondbrain-agent fetch-chatgpt-export --newer-than-days 14
secondbrain-agent fetch-chatgpt-export --limit 5
secondbrain-agent fetch-chatgpt-export --force
secondbrain-agent fetch-chatgpt-export --open-link
secondbrain-agent fetch-chatgpt-export --register-zip /path/to/downloaded.zip
```

동작:

- `--dry-run`: Gmail 검색 결과, 메일 날짜, subject, 링크 발견 여부, 다운로드 예정 파일명만 출력한다. 파일 다운로드는 하지 않는다.
- 기본 실행: 가장 최근 valid export 링크 1개를 감지하고 status file에 `download_required` 알림을 기록한다.
- `--force`: manifest에 이미 기록된 message/link라도 다시 다운로드한다.
- `--open-link`: 추출한 export link를 기본 시스템 브라우저로 연다. 다운로드와 사람 확인은 사용자가 직접 수행한다.
- `--register-zip`: 사용자가 이미 다운로드한 zip을 imports folder에 등록하고 manifest를 기록한다.

### 3.3 Gmail Search Query

초기 query:

```text
subject:"ChatGPT - Your data export is ready" newer_than:14d
```

추가 필터는 config로 둔다.

```yaml
gmail_export:
  enabled: true
  query:
    subject: "ChatGPT - Your data export is ready"
    newer_than_days: 14
    from_addresses:
      - "noreply@tm.openai.com"
      - "noreply@openai.com"
```

OpenAI 발신 주소는 변경될 수 있으므로 subject를 1차 기준으로 삼고, from address는 optional allowlist로 다룬다.

### 3.4 인증 방식

Gmail은 사용자의 Google 계정 데이터이므로 OAuth를 사용한다.

권장 config:

```yaml
gmail_export:
  credentials_path: "./secrets/google_oauth_client.json"
  token_path: "./secrets/gmail_token.json"
  scopes:
    - "https://www.googleapis.com/auth/gmail.readonly"

  user_download:
    enabled: true
    downloads_dir: "/home/enlighten/Downloads"
    open_command: "xdg-open"
    wait_timeout_seconds: 0
    auto_register_latest_zip: false
```

보안 정책:

- OAuth client secret과 token은 `.gitignore` 대상이다.
- Gmail 권한은 read-only만 사용한다.
- 메일 삭제, label 수정, read 상태 변경은 하지 않는다.
- Gmail OAuth client secret과 token만 `.gitignore` 대상이다.
- OpenAI/ChatGPT 로그인 쿠키는 agent가 읽거나 저장하지 않는다.
- 자동화는 사용자가 받은 export link를 기본 브라우저에서 여는 것까지만 수행한다. 계정 생성, 로그인 우회, CAPTCHA/Cloudflare 우회는 하지 않는다.

필요 dependency 후보:

```text
google-api-python-client
google-auth-oauthlib
google-auth-httplib2
beautifulsoup4
```

HTML parsing은 `beautifulsoup4`를 쓰는 것이 안정적이다. 의존성을 줄이려면 표준 라이브러리 `html.parser`로 시작할 수 있으나, Gmail HTML은 복잡할 수 있어 bs4를 권장한다.

브라우저 자동화 의존성은 제거한다. 기본 브라우저 열기는 Linux에서는 `xdg-open`을 사용한다.

### 3.5 Link Extraction

메일 payload는 multipart일 수 있다.

처리 순서:

1. Gmail message payload 전체를 순회한다.
2. `text/html` part 우선, 없으면 `text/plain` part를 사용한다.
3. anchor text가 `Download data export`인 링크를 찾는다.
4. anchor text가 변형된 경우를 대비해 `href` 후보 중 OpenAI export download domain/pattern을 점수화한다.
5. 링크가 여러 개면 가장 높은 점수의 링크를 선택하고 terminal에 이유를 출력한다.

주의:

- Gmail은 일부 링크를 redirect/safe-browsing URL로 감쌀 수 있다.
- OpenAI export link는 만료될 수 있다.
- 다운로드 실패 시 `secondbrain` pipeline으로 넘어가지 않고 명확히 실패 처리한다.

### 3.6 User Download Request

목표 흐름:

```text
Gmail API
  -> Download data export link 추출
  -> _Agent/Secondbrain/status.json에 download_required 기록
  -> secondbrain-browser가 알림 표시
  -> 사용자가 일반 브라우저에서 직접 링크 열기/다운로드
  -> secondbrain-agent가 사용자가 지정한 zip 또는 Downloads의 최신 zip 등록
  -> imports/chatgpt_exports 아래 zip 저장
```

구현 정책:

- 자동 브라우저 download event를 기다리지 않는다.
- export ready가 감지되면 status file에 `user_action_required: download_chatgpt_export`를 기록한다.
- status에는 subject, received_at, message_id, download_url_hash, opened_at, registered_zip_path를 기록한다.
- raw download URL은 status file에 저장하지 않는다. 필요 시 command 실행 중에만 메모리에 보관한다.
- `--open-link`는 `xdg-open`으로 기본 브라우저를 열어준다.
- `--register-zip`은 사용자가 지정한 zip을 `imports/chatgpt_exports`로 복사하고 manifest에 기록한다.
- `auto_register_latest_zip`이 true이면 downloads_dir에서 command 시작 이후 생성된 최신 zip을 감지해 등록할 수 있다. 기본값은 false다.

Pseudo-code:

```python
message = find_latest_export_ready_email()
write_status({
    "user_action_required": "download_chatgpt_export",
    "chatgpt_export_ready": true,
    "message_id": message.message_id,
    "download_url_hash": sha256(message.download_url),
})
if open_link:
    subprocess.run(["xdg-open", message.download_url])
```

사용자가 다운로드 후:

```bash
secondbrain-agent fetch-chatgpt-export --register-zip ~/Downloads/chatgpt-export.zip
```

### 3.7 Download Storage

권장 config:

```yaml
gmail_export:
  download_dir: "./imports/chatgpt_exports"
  extract_dir: "./imports/chatgpt_exports/extracted"
  manifest_path: "./imports/chatgpt_exports/.manifest.json"
  keep_zip: true
  auto_extract: true
  download_strategy: "manual"
```

저장 파일명:

```text
chatgpt_export_YYYYMMDD_HHMMSS_<gmail_message_id>.zip
```

manifest 기록:

```json
{
  "message_id": "...",
  "thread_id": "...",
  "subject": "ChatGPT - Your data export is ready",
  "received_at": "2026-06-27T...",
  "download_url_hash": "...",
  "zip_path": "imports/chatgpt_exports/...",
  "sha256": "...",
  "downloaded_at": "2026-06-27T...",
  "status": "downloaded"
}
```

manifest는 URL 원문을 저장하지 않고 hash만 저장한다. export URL은 인증성 링크일 수 있으므로 평문 보관하지 않는다.

manifest에는 사용자 다운로드 등록 정보도 기록한다.

```json
{
  "download_strategy": "manual",
  "registered_from": "/home/enlighten/Downloads/chatgpt-export.zip",
  "registered_by": "user"
}
```

## 4. Secondbrain 운영 모듈 설계

### 4.1 새 모듈

```text
src/secondbrain_agent/secondbrain.py
```

책임:

- brain 운영 총괄
- 최신 export 존재 여부 판단
- GPT export fetch 주기 실행 판단
- pipeline step 실행 계획 생성
- 각 step 실행 전후 상태 기록
- 실패 시 이후 step 중단
- dry-run에서 실제 LLM/vault write가 발생하지 않도록 보장
- 전체 secondbrain update report 생성
- persistent status/state file 기록

### 4.2 새 CLI

`secondbrain`은 여러 하위 명령이나 mode로 쪼개지 않는다. 단일 명령 `secondbrain-agent secondbrain`만 둔다.

명령이 실행되면 항상 같은 순서로 운영한다.

```text
1. 기존 status file 읽기
2. update 필요 여부 check
3. GPT export fetch 주기 확인
4. 필요한 fetch/import/process/classify/link/refresh step 실행
5. 각 step 전후 status file 갱신
6. 최종 status file 기록
7. config상 scheduler.enabled=false면 종료
8. scheduler.enabled=true면 tick_seconds마다 같은 cycle 반복
```

```bash
secondbrain-agent secondbrain
secondbrain-agent secondbrain --dry-run
```

옵션 초안:

```bash
secondbrain-agent secondbrain --skip-fetch
secondbrain-agent secondbrain --skip-evaluate
secondbrain-agent secondbrain --process-limit 20 --classify-limit 50 --link-limit 50
secondbrain-agent secondbrain --once
```

`--once`는 `secondbrain.scheduler.enabled: true`인 설정에서도 한 cycle만 실행하고 종료하게 하는 override다. 별도 `status` command는 두지 않는다. 상태 확인은 `_Agent/Secondbrain/status.json` 파일을 읽거나, 향후 `secondbrain-browser`/Hermes가 해당 파일을 참조하는 방식으로 처리한다.

기본 단계:

```text
1. fetch-chatgpt-export
2. import
3. process
4. classify-notes
5. link-notes
6. refresh-knowledge-graph
```

선택 단계:

```text
7. evaluate-links
```

`evaluate-links`는 시간이 오래 걸릴 수 있으므로 기본 off 또는 config 기반으로 둔다.

### 4.3 Config 초안

```yaml
secondbrain:
  enabled: true

  scheduler:
    enabled: false
    tick_seconds: 60
    run_on_start: true
    state_path: "_Agent/Secondbrain/status.json"

  gpt_export_fetch:
    enabled: true
    interval_minutes: 360
    newer_than_days: 14
    run_on_start_if_never_run: true
    jitter_seconds: 60
    skip_if_previous_download_unprocessed: true

  update:
    run_import: true
    run_process: true
    run_classify: true
    run_link: true
    run_refresh_graph: true
    run_evaluate: false

    process_limit: 20
    classify_limit: 50
    link_limit: 50
    evaluate_limit: 100

    stop_on_error: true
    write_report: true
    report_dir: "_Agent/logs"
```

기존 `gmail_export` config는 Gmail 인증, 링크 추출, 사용자 다운로드 요청, 다운로드 zip 등록 설정을 담당한다. `secondbrain.gpt_export_fetch`는 이를 얼마나 자주 호출할지 결정하는 운영 정책이다.

`secondbrain-agent secondbrain --dry-run`은 다음을 출력한다.

- Gmail에서 찾은 최신 export 메일
- GPT export fetch 주기 기준 실행 필요 여부
- 다운로드 필요 여부
- import 대상 파일 수
- process 대상 raw note 수
- classify 대상 summary note 수
- link 대상 note 수
- refresh될 graph output path

### 4.4 주기 실행 정책

GPT export fetch는 주기적으로 실행되어야 한다. 단, 무조건 Gmail을 계속 조회하거나 브라우저를 여는 것이 아니라 config와 scheduler state를 기반으로 실행 여부를 판단한다.

권장 동작:

```text
secondbrain-agent secondbrain
  ↓ every scheduler.tick_seconds
check secondbrain.gpt_export_fetch.interval_minutes
  ↓ due이면
fetch-chatgpt-export
  ↓ new export 또는 미처리 데이터 있으면
secondbrain pipeline 실행
```

status/state file 예:

```json
{
  "last_tick_at": "2026-06-27T10:00:00+09:00",
  "current_cycle": "idle",
  "current_step": "",
  "last_gpt_export_fetch_started_at": "2026-06-27T09:00:00+09:00",
  "last_gpt_export_fetch_completed_at": "2026-06-27T09:00:22+09:00",
  "last_gpt_export_fetch_status": "no_new_export",
  "last_update_started_at": "2026-06-27T09:00:23+09:00",
  "last_update_completed_at": "2026-06-27T09:05:10+09:00",
  "last_update_status": "completed"
}
```

status는 terminal 출력만으로 끝내지 않고 `secondbrain.scheduler.state_path`에 JSON 파일로 기록한다. 따라서 process가 종료되어도 마지막 실행 상태, 실패 원인, 다음 fetch due time을 확인할 수 있어야 한다.

별도 status 명령은 두지 않는다. 상태는 항상 이 파일에 기록되며, 파일이 없으면 `never_run` 상태로 간주한다. 파일명은 기본적으로 `_Agent/Secondbrain/status.json`을 사용해 "scheduler 상태"보다 "secondbrain 운영 상태"임을 명확히 한다.

운영 방식은 두 가지를 모두 지원 가능하게 둔다.

- long-running local runner: `secondbrain.scheduler.enabled: true`로 설정한 뒤 `secondbrain-agent secondbrain` 실행
- 외부 scheduler: cron/systemd/Hermes가 `secondbrain-agent secondbrain --once` 또는 `fetch-chatgpt-export`를 주기 호출

초기 구현은 복잡도를 줄이기 위해 `secondbrain-agent secondbrain --once`와 기본 single-cycle 실행을 먼저 만들고, `scheduler.enabled: true` 반복 runner는 그 다음 단계로 확장할 수 있다.

### 4.5 최신 데이터 판단 기준

다운로드 기준:

- Gmail message id가 manifest에 없으면 new export
- message id는 같지만 zip이 없으면 re-download 대상
- `--force`면 manifest와 무관하게 다시 다운로드

secondbrain update 실행 기준:

- 새 export 다운로드 성공
- 또는 imports 폴더에 아직 import manifest에 없는 export 파일 존재
- 또는 raw note 중 `status: unprocessed` 존재
- 또는 summary note 중 `classification_status` 누락/needs_review/partial 존재
- 또는 note 중 `linking_status` 누락 존재

즉 "최신 export가 없다"는 이유만으로 무조건 전체 pipeline을 skip하지 않는다. 중간 단계에서 처리되지 않은 note가 있으면 해당 단계부터 진행한다.

## 5. Idempotency와 안전장치

반드시 지켜야 할 원칙:

- 같은 Gmail export는 manifest로 중복 다운로드하지 않는다.
- 같은 export 파일은 기존 import manifest와 연결해 중복 raw note를 만들지 않는다.
- `process`는 `status: unprocessed` raw note만 처리한다.
- `classify-notes`는 이미 충분히 처리된 note를 불필요하게 LLM 재분석하지 않는다.
- `link-notes`는 `linking_status: completed` note를 기본 skip한다.
- `refresh-knowledge-graph`는 `_Agent/Graph/knowledge_graph.json` 재생성만 수행한다.

Vault 직접 수정은 기존 pipeline이 필요한 범위에서만 수행한다. Gmail downloader 자체는 vault를 수정하지 않는다.

## 6. Terminal 출력 계획

`fetch-chatgpt-export` 출력 예:

```text
[Gmail Export]
query: subject:"ChatGPT - Your data export is ready" newer_than:14d
found: 1
latest:
  subject: ChatGPT - Your data export is ready
  received: 2026-06-27 08:31
  message_id: ...
  download_link: found
  status: new
user_action:
  required: download_chatgpt_export
  status_path: _Agent/Secondbrain/status.json
  message: 새 ChatGPT data export가 준비되었습니다. 일반 브라우저에서 다운로드해주세요.
manual_registration:
  command: secondbrain-agent fetch-chatgpt-export --register-zip /path/to/chatgpt-export.zip
```

`secondbrain` 출력 예:

```text
[Secondbrain Update Plan]
fetch export        pending
fetch interval      due
import              1 file
process             12 raw notes
classify-notes      12 summary notes
link-notes          12 source notes
refresh KG          _Agent/Graph/knowledge_graph.json
evaluate-links      skipped by config
```

실행 중에는 기존 progress bar 방식을 재사용한다.

## 7. 테스트 계획

### 7.1 Unit Tests

추가 테스트 파일:

```text
tests/test_gmail_export.py
tests/test_secondbrain.py
```

Gmail export 테스트:

- multipart Gmail message fixture에서 HTML body 추출
- `Download data export` anchor href 추출
- Gmail redirect URL 처리
- 링크 없는 메일에서 명확한 error
- manifest에 이미 있는 message skip
- `--force`면 재다운로드 대상으로 판단
- export ready status file 기록
- `--open-link`에서 open command 호출 여부 검증
- `--register-zip`에서 zip 복사, sha256 계산, manifest 기록
- raw download URL을 status file에 저장하지 않는지 검증

사용자 다운로드 등록 테스트:

- `--register-zip` 대상 파일이 없으면 명확한 error
- zip이 아닌 파일이면 등록 거부
- 같은 message id와 sha256이면 중복 등록 skip
- `auto_register_latest_zip: false`이면 Downloads folder를 임의로 스캔하지 않음
- dry-run에서는 파일 복사와 manifest write를 수행하지 않음

Secondbrain 운영 모듈 테스트:

- 새 export가 있을 때 전체 step plan 생성
- 새 export는 없지만 unprocessed raw note가 있으면 process부터 진행
- `gpt_export_fetch.interval_minutes`가 지나지 않았으면 fetch skip
- `run_on_start_if_never_run`이면 최초 실행 시 fetch 수행
- persistent status/state file에 마지막 fetch/update 시각, 현재 cycle, 현재 step, status 기록
- process 종료 후에도 `_Agent/Secondbrain/status.json` 파일에 마지막 상태가 남아 있음
- dry-run에서 실제 downloader/LLM/vault write 호출 금지
- step 실패 시 이후 step 중단
- limit 설정이 각 step에 전달되는지 확인

### 7.2 Integration Tests

외부 Gmail/LLM을 실제 호출하지 않고 fixture 기반으로 검증한다.

- Gmail API client는 fake service로 대체
- export ready 상태와 manual registration은 temporary directory에서 검증
- open link 동작은 실제 브라우저를 열지 않고 open command mock으로 검증
- 기존 CLI 함수는 monkeypatch로 호출 여부만 검증
- knowledge graph refresh는 temporary vault에서 확인

### 7.3 Manual Acceptance

승인 후 실제 환경에서 다음 순서로 확인한다.

```bash
secondbrain-agent fetch-chatgpt-export --dry-run
secondbrain-agent fetch-chatgpt-export
secondbrain-agent fetch-chatgpt-export --open-link
secondbrain-agent fetch-chatgpt-export --register-zip ~/Downloads/chatgpt-export.zip
secondbrain-agent secondbrain --dry-run
secondbrain-agent secondbrain --once
secondbrain-agent secondbrain
```

성공 조건:

- Gmail 최신 export 메일을 찾는다.
- download link가 `+`/HTML entity 문제 없이 추출된다.
- export ready 상태가 `_Agent/Secondbrain/status.json`에 기록된다.
- `secondbrain-browser`가 "새 ChatGPT data export가 준비되었습니다. 다운로드해주세요." 알림을 표시할 수 있다.
- `--open-link`는 사용자의 기본 브라우저를 열어주되 로그인/CAPTCHA/Cloudflare 처리는 사용자가 직접 수행한다.
- `--register-zip`은 사용자가 다운로드한 zip을 `imports/chatgpt_exports` 아래 등록한다.
- zip sha256과 Gmail message id가 manifest에 기록된다.
- manifest가 생성된다.
- secondbrain 단일 명령이 기존 pipeline을 순서대로 호출한다.
- `secondbrain.gpt_export_fetch.interval_minutes`에 따라 fetch 실행/skip이 결정된다.
- status/state file이 `_Agent/Secondbrain/status.json`에 기록된다.
- process 종료 후에도 `_Agent/Secondbrain/status.json`에서 마지막 상태를 조회할 수 있다.
- `_Agent/Graph/knowledge_graph.json`이 최신 timestamp로 갱신된다.
- secondbrain-browser에서 갱신된 graph와 status를 load할 수 있다.

## 8. 구현 단계

승인 후 다음 순서로 개발한다.

### Phase 1: Gmail export downloader

- config.example.yaml에 `gmail_export` 추가
- `.env.example` 또는 README에 OAuth secret 위치 설명 추가
- `gmail_export.py` 구현
- `fetch-chatgpt-export` CLI 추가
- `--open-link` 옵션 추가
- `--register-zip` 옵션 추가
- export ready status 기록 구현
- 사용자 다운로드 zip 등록 manifest 구현
- fixture 기반 unit test 작성

### Phase 2: Secondbrain 운영 모듈

- config.example.yaml에 `secondbrain` 추가
- `secondbrain.py` 구현
- 단일 `secondbrain-agent secondbrain` CLI 추가
- `--once` 옵션 추가
- GPT export fetch interval 판단과 persistent status/state file 기록 구현
- persistent status file read/write 구현
- 기존 command 함수를 직접 호출하거나 shared service function으로 분리
- dry-run plan 출력 구현
- unit test 작성

### Phase 3: 통합 검증

- `pytest -q`
- `secondbrain-agent fetch-chatgpt-export --dry-run`
- `secondbrain-agent fetch-chatgpt-export --open-link`
- `secondbrain-agent fetch-chatgpt-export --register-zip ~/Downloads/chatgpt-export.zip`
- `secondbrain-agent secondbrain --dry-run`
- `secondbrain-agent secondbrain --once`
- `_Agent/Secondbrain/status.json` 확인
- 실제 Gmail OAuth는 사용자 환경에서 최초 1회 브라우저 승인 필요
- 실제 ChatGPT/OpenAI 로그인과 Cloudflare 확인은 사용자의 일반 브라우저에서 직접 수행

## 9. 승인 전 결정 필요 사항

구현 전에 다음을 확정한다.

- Gmail OAuth credential 파일 위치: 기본 `./secrets/google_oauth_client.json`로 둘지 여부
- 사용자 다운로드 폴더 위치: 기본 `/home/enlighten/Downloads`로 둘지 여부
- export link 열기 명령: 기본 `xdg-open` 사용 여부
- 다운로드 zip 자동 감지 여부: 기본 `auto_register_latest_zip: false` 권장
- export zip 자동 압축해제 여부: 기본 `auto_extract: true` 권장
- `secondbrain` 기본 실행에 `fetch-chatgpt-export`를 포함할지 여부: 포함 권장
- GPT export fetch 실행주기: 기본 `secondbrain.gpt_export_fetch.interval_minutes: 360` 권장
- long-running scheduler를 초기 구현에 포함할지, 우선 `--once` single-cycle만 구현할지 여부
- `evaluate-links`를 기본 pipeline에 넣을지 여부: 기본 off 권장
- Gmail에서 찾을 기간: 기본 `newer_than_days: 14` 권장

## 10. 비고

현재 Codex 세션에는 Gmail connector가 노출되어 있지 않다. 따라서 실제 구현은 repo 내부 Python 모듈에서 Gmail API OAuth를 사용하는 방식으로 설계한다.

메일 링크로 받은 OpenAI export URL은 OpenAI/Cloudflare 보안 확인을 요구할 수 있다. 따라서 최종 설계는 자동 다운로드가 아니라 Gmail API로 export ready 상태를 감지하고, 사용자의 일반 브라우저 다운로드를 요청한 뒤, 사용자가 받은 zip을 등록하는 방식으로 둔다.
