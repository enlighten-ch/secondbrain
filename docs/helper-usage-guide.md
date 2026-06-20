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
secondbrain-agent review-links
secondbrain-agent apply-link-feedback
```

목적:

- summary, synthesis, project, area, permanent candidate note 사이의 semantic edge를 생성한다.
- raw chat note는 기본적으로 semantic linking 대상에서 제외한다.
- Project/Area 분류 link는 만들지 않는다. 이 링크는 `classify-notes`가 담당한다.
- 모든 edge는 `_Agent/Graph/semantic_edges.jsonl`과 `_Agent/Graph/knowledge_graph.json`에 기록한다.
- `--write-obsidian`을 줄 때만 high-confidence link를 note frontmatter/body에 선택적으로 projection한다.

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

```bash
secondbrain-agent link-notes --limit 5 --write-obsidian
```

외부 graph 시각화 tool용 JSON report:

```bash
secondbrain-agent link-notes --limit 5 --json-report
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
- `--dry-run`도 후보 판단을 위해 LLM을 호출하지만 파일은 쓰지 않는다.
- 별도 graph visualization tool은 `_Agent/Graph/knowledge_graph.json`을 primary input으로 사용한다.
- Obsidian Graph View는 optional curated projection 용도로만 사용한다.

## 권장 작업 순서

기존 summary note를 정리할 때:

```bash
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --sanitize --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --translate-korean --config config.yaml --dry-run
```

문제가 없으면 같은 명령에서 `--dry-run`을 제거해 적용한다.

## 현재 Helper 목록

| Helper | 목적 | LLM 호출 |
| --- | --- | --- |
| `scripts/backfill_note_titles.py` | H1/첫 본문 줄 기준으로 `title`과 파일명 정리 | 없음 |
| `scripts/edit_note_tags.py` | frontmatter `tags` 일괄 편집, sanitize, 한글 tag 영어 변환 | `--translate-korean` 사용 시 remote LLM 호출 |
| `secondbrain-agent link-notes` | note-to-note semantic edge 생성 및 graph export | 항상 remote LLM 호출 |
