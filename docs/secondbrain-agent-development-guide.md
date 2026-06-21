---
type: development-report
project: secondbrain-agent
created: 2026-06-20
status: current
tags:
  - secondbrain
  - secondbrain-agent
  - obsidian
  - llm
  - knowledge-graph
---

# Secondbrain Agent Development Report and Usage Guide

## 1. 목적

`secondbrain-agent`는 AI chat export와 Obsidian vault를 연결하는 자동화 도구이다.

현재 목표는 다음과 같다.

- ChatGPT/Claude/Codex/Ralph raw chat을 Obsidian raw note로 저장
- raw note를 LLM으로 요약하여 summary note 생성
- action item, tags, project, area, permanent candidate 정보를 추출
- summary note를 기존 Project/Area note와 연결
- Project와 Area를 배타적 분류가 아니라 독립적인 지식 분류 축으로 취급
- 애매한 domain/category 판단은 Claude API로 escalation
- high-confidence 새 category는 즉시 공식 Project/Area로 생성하고, medium-confidence 새 category는 candidate note로 제안
- 사용자의 approve/reject/correct feedback을 누적하여 분류 성능과 정책을 점진적으로 개선

## 2. 전체 구조

```text
AI chat export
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
10_Projects / 20_Areas / Category Candidates
  ↓
Obsidian Knowledge Graph
```

역할 분리는 다음과 같다.

```text
secondbrain-agent
= 파일 읽기/쓰기, config 관리, LLM 호출, catalog 생성, 링크 반영, feedback 기록

Remote LLM
= 빠른 요약 및 1차 분류

Claude API
= 애매한 domain 판단, category 후보 생성, classification policy review

Obsidian
= Markdown 저장소, review interface, Knowledge Graph 시각화

Hermes
= 향후 secondbrain-agent 명령을 반복 호출하는 운영자/스케줄러
```

## 3. Vault Directory Layout

권장 Obsidian vault 구조:

```text
Obsidian/SecondBrain/
  00_Inbox/
    AI_Chats/
      Raw/
        ChatGPT/
        Claude/
        Codex/
        Ralph/
      Needs_Review/
    Category_Candidates/

  10_Projects/
  20_Areas/

  30_Resources/
    AI_Chat_Summaries/
    Syntheses/

  40_Permanent/
    Candidates/

  _Agent/
    Classification/
      decisions.jsonl
      feedback.jsonl
      policy.yaml
      Policy_Reviews/
    Reviews/
```

Raw note는 source/audit 목적으로 유지한다. Knowledge Graph의 중심 노드는 summary, project, area, permanent candidate가 된다.

Obsidian Graph View에서 raw note를 제외하려면 filter에 다음을 사용한다.

```text
-path:"00_Inbox/AI_Chats/Raw"
```

## 4. LLM Configuration Policy

런타임 설정은 `config.yaml`로 통일한다.

`.env`에는 secret만 둔다.

```bash
OPENAI_API_KEY=...
REMOTE_LLM_API_KEY=...
ANTHROPIC_API_KEY=...
```

endpoint, model, timeout, max token 같은 runtime 설정은 `config.yaml`에 둔다.

```yaml
llm:
  provider: "openai_compatible"
  base_url: "http://127.0.0.1:11435/v1"
  model: "mistral-small3.2:24b"
  temperature: 0.2
  timeout_seconds: 300
  max_output_tokens: 2048
  context_length: 65536
```

`provider: openai_compatible`의 의미:

```text
Official OpenAI API를 사용한다는 뜻이 아니다.
OpenAI-compatible /v1/chat/completions protocol로 호출 가능한 서버를 뜻한다.
예: remote Ollama over SSH tunnel, vLLM, LM Studio, llama.cpp server.
```

현재 권장 연결:

```text
secondbrain-agent
  ↓ http://127.0.0.1:11435/v1
SSH tunnel
  ↓
remote Ollama server
```

## 5. 주요 Commands

### 5.1 Import

AI export JSON 파일을 raw Obsidian note로 변환한다.

```bash
secondbrain-agent scan
secondbrain-agent import --dry-run
secondbrain-agent import
```

결과:

```text
00_Inbox/AI_Chats/Raw/
```

raw note frontmatter 예:

```yaml
---
type: ai-chat-raw
source: ChatGPT
source_id: chatgpt_xxx
title: Example Conversation
status: unprocessed
summary_note:
sensitivity: unknown
tags:
  - ai-chat
  - raw
---
```

### 5.2 Process

unprocessed raw note를 요약한다.

```bash
secondbrain-agent process --limit 5 --dry-run
secondbrain-agent process --limit 5
```

동작:

1. `type: ai-chat-raw`, `status: unprocessed` raw note 탐색
2. privacy/sensitivity 검사
3. remote LLM 호출
4. summary 생성
5. action item 추출
6. 기본 classification metadata 생성
7. summary note 저장
8. raw note에 `status: processed`, `summary_note` 기록

summary note의 frontmatter `title`, 본문 첫 H1, 파일명은 동일한 note title을 기준으로 생성한다. 예를 들어 `Conversation Title - Summary.md` 형태가 된다. 장기 지식 후보와 Permanent Note 후보는 원본 raw note를 다시 열지 않고도 재사용할 수 있도록 개념, 절차, 제약, 예시, caveat를 포함한 self-contained 내용으로 생성한다.

실제 실행 중에는 전체 raw note 진행률과 현재 note 진행률을 함께 출력한다. stage는 `raw note import`, `분석 중`, `summary LLM 처리중`, `action item 추출중`, `local classification 처리중`, `summary note 저장중`, `저장/로그 완료` 순서로 표시되며 전체 진행률 기준 남은 예상시간도 함께 표시한다.

결과:

```text
30_Resources/AI_Chat_Summaries/
```

기존 summary note의 `title`과 파일명을 H1 기준으로 맞추려면 helper를 사용한다.

```bash
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --dry-run
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries
```

기본 동작은 기존 `title`도 H1 기준으로 덮어쓰고 Markdown 파일명도 title로 변경하는 것이다. 파일명은 공백을 유지하고 파일 시스템에서 위험한 문자만 치환한다. frontmatter만 수정하려면 `--no-rename`, 기존 title을 보존하고 누락된 title만 채우려면 `--preserve-existing`을 사용한다. skip되는 note는 `reason=...`, 파일명 충돌은 `file-skip-reason=rename-target-exists` 형태로 사유를 출력한다.

기존 note의 frontmatter `tags`를 일괄 편집하려면 helper를 사용한다.

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --add ai-chat-summary --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --remove raw --rename ai-chat=ai-chat-summary
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --set ai-chat-summary --set knowledge
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --sanitize
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --translate-korean --config config.yaml --dry-run
```

tag helper는 YAML frontmatter의 `tags`를 대상으로 `--add`, `--remove`, `--rename OLD=NEW`, `--set`, `--sanitize`, `--translate-korean`, `--dry-run`을 지원한다. tag는 영문 소문자 Obsidian-safe 값으로 저장하며 ASCII letter, number, hyphen, underscore, nested tag용 `/`만 허용한다. `#tag` 형태 입력은 `tag`로 정규화하고, 순서를 유지하면서 중복을 제거한다. `--translate-korean`은 `config.yaml`의 remote OpenAI-compatible LLM을 호출해 한글/non-English tag를 영어 tag로 변환한 뒤 저장한다. 변경이 없는 note는 `reason=no-change`로 skip된다.

### 5.3 Classify Notes

summary note를 Project/Area와 연결한다.

```bash
secondbrain-agent classify-notes --limit 20 --dry-run
secondbrain-agent classify-notes --limit 20
```

Project와 Area는 서로 대체 관계가 아니다.

```text
Project
= 현재 진행 중인 outcome, workstream, deliverable

Area
= 지속적으로 관리하는 관심사, 책임 영역, 지식 domain
```

따라서 하나의 summary note는 동시에 다음처럼 연결될 수 있다.

```yaml
project: secondbrain
area: Knowledge Management
project_links:
  - "[[10_Projects/secondbrain]]"
area_links:
  - "[[20_Areas/Knowledge Management]]"
```

분류 축 자체도 policy의 일부이다. `classification.axes`에 축을 추가하면 향후 `topic`, `system`, `priority`, `lifecycle` 같은 다른 분류 기준도 같은 방식으로 다룰 수 있다.

```yaml
classification:
  axes:
    - key: "project"
      label: "Projects"
      dirs:
        - "10_Projects"
      target_dir: "10_Projects"
      link_field: "project_links"
      candidate_field: "candidate_project"
      corrected_field: "corrected_project"
    - key: "area"
      label: "Areas"
      dirs:
        - "20_Areas"
      target_dir: "20_Areas"
      link_field: "area_links"
      candidate_field: "candidate_area"
      corrected_field: "corrected_area"
```

상위 모델의 `review-policy`는 threshold뿐 아니라 이 axes 구조 자체도 개선 대상으로 다룰 수 있다.

초기 정책:

```text
LLM prompt는 모든 configured axis에 대해 반드시 하나의 분류 결과를 내도록 강제한다.
Project와 Area는 독립 축이므로 하나의 note가 두 축에 동시에 속할 수 있다.

remote LLM이 모든 configured axis를 기존 domain에 confidence >= 0.82로 분류하고 local gate가 shallow/simple로 판단
→ Claude API를 호출하지 않고 즉시 자동 링크

note가 simple / shallow / low-importance이고 local gate가 충분하다고 판단
→ Claude API를 호출하지 않고 local 분류 결과만 반영

새 domain 생성, policy 판단, 중요한 구조 판단이 필요함
→ Claude API escalation으로 각 axis와 governance 판단을 다시 평가

한 축만 high confidence이거나 confidence가 섞여 있고 note가 중요하거나 깊이가 있음
→ Claude API escalation으로 각 axis를 다시 평가

Claude가 특정 axis를 high confidence existing domain으로 판단
→ 해당 axis를 자동 링크

Claude가 특정 axis를 high confidence new domain으로 판단
→ 해당 axis의 공식 domain note를 생성하고 즉시 링크

Claude가 특정 axis를 medium confidence 새 domain으로 판단
→ category candidate note 생성

일부 axis가 누락되거나 low confidence지만 다른 axis가 high confidence
→ high-confidence axis는 linked로 반영하고 누락 axis는 rationale과 terminal 출력에 표시

모든 axis가 애매함
→ classification_status: needs_review
```

summary note에 추가되는 metadata 예:

```yaml
project_links:
  - "[[10_Projects/secondbrain]]"
area_links:
  - "[[20_Areas/Knowledge Management]]"
classification_status: linked
classification_method: claude_escalated
classification_confidence: 0.91
classification_complexity: moderate
classification_importance: medium
classification_depth: moderate
classification_ambiguity: low
classification_escalate_to_claude: false
```

본문에는 `## 프로젝트 연결` section이 갱신된다.

`classify-notes`는 이미 분류되어 재분류 대상에서 제외되는 note도 `project_links` / `area_links`를 확인해 stale scalar field를 보정한다. 예를 들어 과거 note가 `area_links`는 가지고 있지만 `area: unknown`으로 남아 있으면, 연결된 Area note title을 기준으로 `area`를 동기화한다.

또한 `classify-notes`는 새로 도입된 linker metadata가 없는 오래된 summary note를 보강한다. LLM 없이 채울 수 있는 `linker_summary`, `key_claims`, `decisions`, `action_items`, `concepts`, `temporal_context`, `has_decision`, `has_action_items` 등은 본문 section과 기존 frontmatter에서 backfill한다. 이미 `linked`, `candidate`, `needs_review` 상태인 note는 `classification_depth`, `classification_importance`, `linker_mode`, `semantic_density` 같은 판단 필드를 채우기 위해 local LLM에 다시 보내지 않는다.

실제 실행 중에는 전체 note 진행률과 현재 note 진행률을 함께 출력한다. stage는 `노트 로드`, `분석 중`, `local LLM 처리중`, `escalate 결정`, `claude 응답 대기중`, `claude 응답 완료`, `저장/로그 완료` 순서로 표시되며 전체 진행률 기준 남은 예상시간도 함께 표시한다.

### 5.4 Review Categories

Claude가 medium-confidence로 제안한 새 category candidate를 Obsidian에서 검토하기 쉽게 dashboard를 만든다.

```bash
secondbrain-agent review-categories
```

결과:

```text
_Agent/Reviews/Category Review.md
```

candidate note 위치:

```text
00_Inbox/Category_Candidates/
```

candidate note 예:

```yaml
---
type: category_candidate
status: pending
decision: pending
candidate_project: Remote LLM Infrastructure
candidate_area:
corrected_project:
corrected_area:
confidence_project: 0.86
confidence_area:
rationale_project: "원격 LLM 연결과 SSH tunnel 운영 주제가 반복적으로 등장함."
rationale_area:
target_dir: 10_Projects
proposed_by: claude_category_proposal
related_notes:
  - "[[30_Resources/AI_Chat_Summaries/SSH Tunnel Summary]]"
user_feedback:
---
```

### 5.5 Apply Feedback

사용자는 Obsidian에서 candidate note의 `decision`만 수정하면 된다.

승인:

```yaml
decision: approve
```

거절:

```yaml
decision: reject
user_feedback: "별도 project가 아니라 secondbrain 구현 세부사항임."
```

수정:

```yaml
decision: correct
corrected_project: secondbrain
user_feedback: "secondbrain 하위 구현 주제로 분류."
```

적용:

```bash
secondbrain-agent apply-feedback --dry-run
secondbrain-agent apply-feedback
```

동작:

- `approve`: Project/Area note 생성 또는 기존 note 연결
- `reject`: candidate를 rejected 처리하고 feedback 기록
- `correct`: 사용자가 지정한 category로 관련 note 연결
- feedback은 `_Agent/Classification/feedback.jsonl`에 저장

### 5.6 Review Policy

Claude가 accumulated decision/feedback history를 보고 classification policy 개선안을 만든다.

```bash
secondbrain-agent review-policy
```

결과:

```text
_Agent/Classification/Policy_Reviews/
```

policy review note에서 사용자가 승인:

```yaml
policy_decision: approve
```

적용:

```bash
secondbrain-agent apply-policy
```

결과:

```text
_Agent/Classification/policy.yaml
```

## 6. Classification Feedback Loop

분류 성능은 다음 loop로 개선된다.

```text
classify-notes
  ↓
auto link / candidate / needs_review
  ↓
user approve/reject/correct
  ↓
apply-feedback
  ↓
feedback.jsonl 누적
  ↓
다음 Claude 호출 context에 반영
  ↓
review-policy
  ↓
policy.yaml 개선
```

Claude에게 전달되는 context:

- 현재 summary note
- 기존 Project/Area catalog
- domain metadata
- 최근 accepted/rejected/corrected examples
- 현재 policy threshold
- 사용자 feedback history

## 7. Hermes Skill Integration

향후 Hermes는 `secondbrain-agent` 명령을 skill로 반복 호출할 수 있다.

권장 skill 후보:

```text
secondbrain_process_inbox
→ secondbrain-agent process --limit 20

secondbrain_classify_notes
→ secondbrain-agent classify-notes --limit 20

secondbrain_review_categories
→ secondbrain-agent review-categories

secondbrain_apply_feedback
→ secondbrain-agent apply-feedback

secondbrain_review_policy
→ secondbrain-agent review-policy

secondbrain_apply_policy
→ secondbrain-agent apply-policy
```

운영 주기 예:

```text
Daily:
- scan/import
- process
- classify-notes

Weekly:
- review-categories
- review-policy

Manual approval:
- user edits candidate/policy notes in Obsidian
- Hermes calls apply-feedback/apply-policy
```

중요 조건:

- 명령은 idempotent해야 한다.
- 이미 처리된 raw note는 다시 처리하지 않는다.
- 이미 생성된 summary/candidate/policy는 중복 생성하지 않는다.
- 사용자가 승인한 feedback만 공식 구조에 반영한다.

## 8. Current Implementation Summary

현재 구현된 주요 파일:

```text
src/secondbrain_agent/cli.py
  CLI commands and config loading

src/secondbrain_agent/llm.py
  OpenAI, OpenAI-compatible, Ollama, Anthropic provider abstraction

src/secondbrain_agent/domain_linking.py
  Project/Area catalog, classification, wikilink writing,
  category candidate workflow, feedback application, policy review

src/secondbrain_agent/summarizer.py
  summary note rendering and writing

src/secondbrain_agent/raw_notes.py
  unprocessed raw note discovery

src/secondbrain_agent/obsidian_writer.py
  raw note writing and frontmatter update
```

최근 구현된 기능:

- remote OpenAI-compatible LLM provider
- SSH tunnel based remote LLM config
- Claude API provider
- Project/Area catalog scan
- summary note KG linking
- category candidate review loop
- user feedback apply loop
- Claude policy review loop
- runtime config centralization in `config.yaml`
- `.env` secrets-only policy

## 9. Recommended End-to-End Workflow

일상 사용 절차:

```bash
# 1. export 파일 확인
secondbrain-agent scan

# 2. raw note import
secondbrain-agent import --dry-run
secondbrain-agent import

# 3. raw note 요약
secondbrain-agent process --limit 5 --dry-run
secondbrain-agent process --limit 5

# 4. summary note를 Project/Area와 연결
secondbrain-agent classify-notes --limit 20 --dry-run
secondbrain-agent classify-notes --limit 20

# 5. category 후보 dashboard 생성
secondbrain-agent review-categories
```

Obsidian에서:

1. `Category Review.md` 확인
2. candidate note의 `decision` 수정
3. 필요한 경우 `user_feedback`, `corrected_project`, `corrected_area` 작성

그 후:

```bash
secondbrain-agent apply-feedback --dry-run
secondbrain-agent apply-feedback
```

주기적으로:

```bash
secondbrain-agent review-policy
```

Obsidian에서 policy review note를 확인하고:

```yaml
policy_decision: approve
```

적용:

```bash
secondbrain-agent apply-policy
```

## 10. Operational Checklist

초기 설정:

- [ ] `config.yaml`의 `obsidian.vault_path` 확인
- [ ] `config.yaml`의 `llm.base_url` 확인
- [ ] SSH tunnel 실행 여부 확인
- [ ] `.env`에 필요한 API key만 설정
- [ ] `ANTHROPIC_API_KEY`는 코드/config에 저장하지 않기

실행 전:

- [ ] `secondbrain-agent scan`
- [ ] `secondbrain-agent process --dry-run`
- [ ] `secondbrain-agent classify-notes --dry-run`

Obsidian Graph:

- [ ] raw note는 graph filter에서 제외
- [ ] summary note와 Project/Area link 중심으로 KG 확인
- [ ] medium-confidence candidate는 승인 전까지 공식 Project/Area로 보지 않기

보안:

- [ ] API key는 `.env` 또는 shell env에만 저장
- [ ] 대화나 commit에 노출된 key는 재발급
- [ ] sensitive raw chat은 Needs_Review로 보냄
