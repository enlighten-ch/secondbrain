---
title: Secondbrain Agent Helper Usage Guide
type: guide
tags:
  - secondbrain-agent
  - helpers
  - obsidian
---

# Secondbrain Agent Helper Usage Guide

이 문서는 `scripts/` 아래의 독립 실행 helper 목적과 사용법을 정리한다.

모든 helper는 실제 적용 전에 `--dry-run`으로 먼저 확인하는 것을 권장한다.

## 1. Note Title Backfill Helper

파일:

```bash
scripts/backfill_note_titles.py
```

목적:

- 기존 Markdown note의 첫 번째 본문 줄 또는 H1을 기준으로 frontmatter `title`을 채운다.
- 기본 동작은 기존 `title`도 덮어쓴다.
- 기본 동작은 Markdown 파일명도 title 기준으로 변경한다.
- summary note의 `title`, H1, 파일명을 일관되게 맞추는 vault migration 용도다.

대상:

- `.md` 단일 파일
- `.md` 파일들이 들어 있는 directory
- directory를 지정하면 하위 Markdown 파일을 재귀적으로 처리한다.

기본 사용:

```bash
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --dry-run
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries
```

frontmatter `title`만 수정하고 파일명은 바꾸지 않기:

```bash
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --no-rename --dry-run
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --no-rename
```

이미 `title`이 있는 note는 보존하고, 누락된 note만 채우기:

```bash
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --preserve-existing --dry-run
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --preserve-existing
```

단일 파일만 처리:

```bash
python scripts/backfill_note_titles.py "/path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries/Old Name.md" --dry-run
```

출력 예시:

```text
[update] /vault/30_Resources/AI_Chat_Summaries/old_name.md -> title=Remote LLM Setup file=Remote LLM Setup.md
[skip] /vault/30_Resources/AI_Chat_Summaries/empty.md reason=no-body-title

Done: 1 would update, 1 skipped.
```

skip reason:

- `no-body-title`: 본문에서 title로 사용할 줄을 찾지 못함
- `title-exists`: `--preserve-existing` 사용 중 이미 `title`이 있음
- `file-skip-reason=rename-target-exists`: 변경하려는 파일명이 이미 존재해서 파일명 변경은 건너뛰고 title만 갱신

주의:

- 기본 실행은 파일명을 변경한다.
- Obsidian link가 파일명 기반으로 직접 연결되어 있다면, 대량 rename 전 `--dry-run` 출력과 Obsidian backlink 상태를 확인한다.

## 2. Note Tag Edit Helper

파일:

```bash
scripts/edit_note_tags.py
```

목적:

- 기존 Markdown note의 YAML frontmatter `tags`를 일괄 편집한다.
- tag 추가, 제거, 이름 변경, 전체 교체, invalid tag sanitize를 지원한다.
- 한글 또는 non-English tag를 remote LLM으로 영어 tag로 변환할 수 있다.

tag 저장 규칙:

- 모든 tag는 영문 소문자 Obsidian-safe 값으로 저장한다.
- 허용 문자: ASCII letter, number, `-`, `_`, `/`
- leading `#`는 제거한다.
- 공백과 punctuation은 `-`로 변환한다.
- 숫자로만 된 tag는 `tag-2026`처럼 prefix를 붙인다.
- 중복 tag는 제거하고 기존 순서를 유지한다.

기본 구조:

```bash
python scripts/edit_note_tags.py <file-or-directory> [options]
```

tag 추가:

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --add ai-chat-summary --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --add ai-chat-summary
```

여러 tag 추가:

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain --add ai-chat-summary --add knowledge-management --dry-run
```

tag 제거:

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain --remove raw --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain --remove raw
```

tag 이름 변경:

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain --rename ai-chat=ai-chat-summary --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain --rename ai-chat=ai-chat-summary
```

모든 tag를 지정한 목록으로 교체:

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --set ai-chat-summary --set knowledge --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --set ai-chat-summary --set knowledge
```

invalid tag sanitize:

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain --sanitize --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain --sanitize
```

변환 예:

```text
#AI Chat     -> ai-chat
C++ Notes    -> c-notes
ROS 2        -> ros-2
2026         -> tag-2026
```

한글/non-English tag를 remote LLM으로 영어 tag로 변환:

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain --translate-korean --config config.yaml --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain --translate-korean --config config.yaml
```

`--translate-korean` 동작:

- `config.yaml`의 `llm` 설정을 읽는다.
- `llm.provider`는 `openai_compatible` 또는 `remote`여야 한다.
- remote OpenAI-compatible `/v1/chat/completions` endpoint를 호출한다.
- `.env` 또는 환경변수의 `REMOTE_LLM_API_KEY`가 있으면 사용한다.
- LLM이 반환한 영어 tag도 다시 deterministic sanitizer를 통과한다.

한글 tag 변환 예:

```text
한글 태그 -> korean-knowledge
개발      -> software-development
```

여러 작업을 한 번에 수행:

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain \
  --translate-korean \
  --sanitize \
  --rename ai-chat=ai-chat-summary \
  --add secondbrain \
  --config config.yaml \
  --dry-run
```

출력 예시:

```text
[update] /vault/30_Resources/AI_Chat_Summaries/note.md tags=[#AI Chat, 한글 태그] -> [ai-chat, korean-knowledge]
[skip] /vault/30_Resources/AI_Chat_Summaries/clean.md reason=no-change tags=[ai-chat-summary]

Done: 1 would update, 1 skipped.
```

skip reason:

- `no-change`: sanitize/translate/add/remove/rename/set 적용 후 결과가 기존과 동일함

주의:

- `--translate-korean`은 실제 LLM API를 호출한다. 비용, latency, tunnel 연결 상태를 확인한다.
- 대량 실행 전 반드시 `--dry-run`을 사용한다.
- tag를 완전히 교체하는 `--set`은 기존 tag를 지우므로 좁은 directory에서 먼저 확인한다.

## 3. Semantic Linker Commands

명령:

```bash
secondbrain-agent link-notes
secondbrain-agent evaluate-links
secondbrain-agent sync-obsidian-links
secondbrain-agent review-links
secondbrain-agent apply-link-feedback
```

목적:

- summary, synthesis, project, area, permanent candidate note 사이의 semantic edge를 생성한다.
- raw chat note는 기본적으로 semantic linking 대상에서 제외한다.
- Project/Area 분류 link는 만들지 않는다. 이 링크는 `classify-notes`가 담당한다.
- 모든 edge는 `_Agent/Graph/semantic_edges.jsonl`과 `_Agent/Graph/knowledge_graph.json`에 기록한다.
- link 품질 평가는 note에 쓰지 않고 `_Agent/Graph/link_evaluations.jsonl`과 `_Agent/Graph/evaluation_events.jsonl`에 기록한다.
- `linker.write_obsidian: true`일 때 high-confidence link를 note frontmatter/body에 선택적으로 projection한다.
- 처리 완료된 source note에는 `linking_status: completed`를 기록하고, 다음 실행부터 기본 skip한다.

dry-run:

```bash
secondbrain-agent link-notes --limit 5 --dry-run
secondbrain-agent link-notes --note "30_Resources/AI_Chat_Summaries/Example.md" --dry-run
```

실제 graph store 생성:

```bash
secondbrain-agent link-notes --limit 5
```

Obsidian note에도 strong link projection:

```yaml
linker:
  write_obsidian: true
```

```bash
secondbrain-agent link-notes --limit 5
```

외부 graph 시각화 tool용 JSON report:

```bash
secondbrain-agent link-notes --limit 5 --json-report
```

link 품질 평가:

```bash
secondbrain-agent evaluate-links --dry-run --limit 20
secondbrain-agent evaluate-links --limit 100
```

기본 평가는 LLM을 호출한다. 의미적 깊이와 연결 합리성은 판단 작업이므로 `evaluator.use_llm: true`가 기본값이다.
LLM 없이 빠른 deterministic audit만 수행하려면 `--no-llm`을 붙인다.

```bash
secondbrain-agent evaluate-links --dry-run --limit 20 --no-llm
secondbrain-agent evaluate-links --limit 100 --only-suspicious
```

Evaluator 설정은 `config.yaml`의 별도 `evaluator:` 블록에서 관리한다.

```yaml
evaluator:
  use_llm: true
  graph_dir: "_Agent/Graph"
  only_suspicious: false
  write_events: true
  merge_snapshot: true
  event_bus:
    enabled: true
    host: "127.0.0.1"
    port: 8765
    topic_path: "/events"
    state_path: "/state"
    health_path: "/health"
  max_edges_per_run:
  # llm을 생략하면 top-level llm 설정을 상속한다.
  # llm:
  #   provider: "openai_compatible"
  #   base_url: "http://127.0.0.1:11435/v1"
  #   model: "mistral-small3.2:24b"
```

평가 결과:

```text
_Agent/Graph/link_evaluations.jsonl
_Agent/Graph/evaluation_events.jsonl
_Agent/Graph/knowledge_graph.json
```

`link_evaluations.jsonl`은 edge별 `overall_quality`, `semantic_relatedness`, `reasonableness`, `knowledge_utility`, `relation_precision`, `evidence_grounding`, `verdict`, `rationale`을 저장한다.

`evaluation_events.jsonl`은 visualizer가 evaluator의 탐색 과정을 live/replay로 보여주기 위한 이벤트 로그다.
Live visualizer는 이 파일을 tailing하지 않고, evaluator가 실행 중에 여는 TCP/IP event bus를 구독한다.

Event bus 구조:

```text
topic/service base: http://127.0.0.1:8765
topic:   GET /events   # Server-Sent Events stream
service: GET /state    # latest evaluator event
service: GET /health   # liveness check
```

Visualizer의 **Evaluator Live** 패널에서 topic URL을 확인하거나 수정할 수 있다.

이미 생성된 graph link를 Obsidian note에 반영:

```bash
secondbrain-agent sync-obsidian-links --dry-run
secondbrain-agent sync-obsidian-links
```

완료된 note를 강제로 다시 linking:

```bash
secondbrain-agent link-notes --limit 5 --force
secondbrain-agent link-notes --note "30_Resources/AI_Chat_Summaries/Example.md" --force
```

link candidate 검토 dashboard 생성:

```bash
secondbrain-agent review-links
```

Obsidian에서 `00_Inbox/Link_Candidates` note의 `decision`을 `approve`, `reject`, `correct`로 수정한 뒤 적용:

```bash
secondbrain-agent apply-link-feedback --dry-run
secondbrain-agent apply-link-feedback
```

주의:

- `link-notes`는 remote LLM을 호출한다.
- `evaluate-links`는 기본적으로 LLM을 호출한다. `--no-llm`을 붙인 경우에만 deterministic-only로 동작한다.
- `evaluate-links`는 Obsidian note를 수정하지 않는다. 평가 결과는 graph layer에만 저장한다.
- `--dry-run`도 후보 판단을 위해 LLM을 호출하지만 파일은 쓰지 않는다.
- 이미 `linking_status: completed`인 source note는 기본적으로 LLM 호출 전에 skip한다. 재처리가 필요하면 `--force`를 사용한다.
- `sync-obsidian-links`는 LLM을 호출하지 않고 `_Agent/Graph/semantic_edges.jsonl`의 linked edge를 source note의 `related_links`, `semantic_links`, `## 관련 노트`에 반영한다.
- `linker.escalation.enabled: true`이면 high-value source note의 ambiguous link만 Claude에 escalation한다. Claude 설정은 `classification.escalation`의 Anthropic provider 설정을 재사용한다.
- `linker.candidates.enabled: false`가 기본 방향이다. 중간 confidence link는 candidate note를 만들지 않고, high-value 조건을 만족할 때만 Claude escalation 후 linked 또는 graph_only로 정리한다.
- LLM 입력은 compact payload를 사용한다. candidate에는 `path`, `title`, `type`, `linker_summary`, `concepts`, `project`, `area`, `retrieval_signals` 중심으로 전달한다.
- `linker.max_prompt_chars`를 초과하면 낮은 순위 후보를 자동으로 제외해 local LLM context overflow와 JSON 응답 truncation을 방지한다. 실행 결과의 `prompt chars`와 `trimmed candidates`를 확인한다.
- 실행 중 note representation cache를 사용해 같은 note를 반복 파싱하지 않는다. cache는 command 실행 범위에서만 유지되며 `linker.representation_cache_max_mb`로 메모리 상한을 지정한다. `0`으로 설정하면 cache를 비활성화한다.
- 실행 중에는 전체 note 진행률, 현재 note 진행률, 남은 예상시간을 함께 출력한다.
- stage는 `노트 로드`, `후보 검색중`, `prompt 준비중`, `remote LLM 응답 대기중`, `응답 파싱중`, `graph/candidate 저장중`, `저장/로그 완료` 순서로 표시된다.
- 별도 graph visualization tool은 `_Agent/Graph/knowledge_graph.json`을 primary input으로 사용한다.
- Obsidian Graph View는 optional curated projection 용도로만 사용한다.

## 권장 작업 순서

기존 summary note를 정리할 때:

```bash
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --sanitize --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --translate-korean --config config.yaml --dry-run
secondbrain-agent classify-notes --limit 20 --dry-run
```

문제가 없으면 같은 명령에서 `--dry-run`을 제거해 적용한다.

## 현재 Helper 목록

| Helper | 목적 | LLM 호출 |
| --- | --- | --- |
| `scripts/backfill_note_titles.py` | H1/첫 본문 줄 기준으로 `title`과 파일명 정리 | 없음 |
| `scripts/edit_note_tags.py` | frontmatter `tags` 일괄 편집, sanitize, 한글 tag 영어 변환 | `--translate-korean` 사용 시 remote LLM 호출 |
| `secondbrain-agent classify-notes` | Project/Area 링크, stale axis sync, deterministic linker metadata backfill | 신규/미분류 note에 local/remote LLM, 필요 시 Claude |
| `secondbrain-agent link-notes` | note-to-note semantic edge 생성 및 graph export | 미완료 source note에 remote LLM, 필요 시 Claude |
| `secondbrain-agent evaluate-links` | semantic edge 품질 평가, evaluation event 생성 | 기본 remote LLM, `--no-llm` 사용 시 없음 |
