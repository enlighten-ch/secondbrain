---
title: Secondbrain Classification Direction Summary
type: design-brief
tags:
  - secondbrain-agent
  - classification
  - linker-design
---

# Secondbrain Classification Direction Summary

이 문서는 향후 note linker 설계를 위한 기반 자료다. 현재 secondbrain-agent가 어떤 종류의 분류를 만들고, 어떤 방향으로 Knowledge Graph를 구성하려는지 요약한다.

## 1. 현재 Knowledge Graph의 중심 노드

현재 KG의 중심 노드는 raw chat이 아니라 정리된 지식 note다.

주요 노드:

- Summary note: `30_Resources/AI_Chat_Summaries`
- Project note: `10_Projects`
- Area note: `20_Areas`
- Synthesis note: `30_Resources/Syntheses`
- Permanent candidate note: `40_Permanent/Candidates`
- Category candidate note: `00_Inbox/Category_Candidates`

Raw chat note는 source/audit 목적이다. summary note와 raw note 사이의 링크는 유지하지만, 기본 KG 시각화와 linker의 핵심 연결 대상으로 삼지는 않는 방향이다.

## 2. 현재 분류 축

현재 공식 분류 축은 `classification.axes`로 정의한다.

기본 축:

```yaml
classification:
  axes:
    - key: project
      label: Projects
      dirs:
        - 10_Projects
      target_dir: 10_Projects
      link_field: project_links
      candidate_field: candidate_project
      corrected_field: corrected_project

    - key: area
      label: Areas
      dirs:
        - 20_Areas
      target_dir: 20_Areas
      link_field: area_links
      candidate_field: candidate_area
      corrected_field: corrected_area
```

Project와 Area는 서로 배타적인 분류가 아니다. 하나의 note는 동시에 하나의 Project와 하나의 Area에 속할 수 있다.

개념 구분:

- Project: 현재 진행 중인 outcome, workstream, deliverable
- Area: 장기적으로 관리하는 책임 영역, 관심사, 지식 domain

예:

```yaml
project: secondbrain
area: Knowledge Management
project_links:
  - "[[10_Projects/secondbrain]]"
area_links:
  - "[[20_Areas/Knowledge Management]]"
```

향후 추가 가능한 축:

- topic
- system
- priority
- lifecycle
- source_type
- abstraction_level

분류 축 자체도 policy의 일부로 보고, 상위 모델이 축 구조 개선을 제안할 수 있는 방향이다.

## 3. 분류 상태

각 note에는 classification 상태가 기록된다.

```yaml
classification_status: linked
classification_method: claude_escalated
classification_confidence: 0.91
classification_rationale: "..."
classified_at: "..."
```

상태 의미:

- `linked`: 충분히 confidence가 높은 분류 결과가 KG에 반영됨
- `candidate`: 새 Project/Area 후보가 필요하지만 사용자 검토가 필요함
- `needs_review`: 자동 분류가 애매해서 수동 검토가 필요함

중요한 정책:

- high-confidence 축은 즉시 반영한다.
- 다른 축이 누락되거나 low-confidence여도, high-confidence 축까지 `needs_review`로 막지 않는다.
- 누락 축은 terminal 출력과 rationale에 기록한다.
- 이미 `project_links` / `area_links`가 있는데 scalar `project` / `area`가 stale이면 `classify-notes`가 동기화한다.

## 4. LLM 분류 흐름

분류는 2단계 지능 구조다.

1. Remote LLM
   - 기본 분류기
   - OpenAI-compatible remote endpoint를 사용
   - SSH tunnel로 원격 Ollama/vLLM/LM Studio 같은 서버에 연결 가능

2. Claude API
   - escalation 및 policy review 담당
   - remote LLM confidence가 애매하거나 축이 불완전하면 호출
   - 기존 domain metadata와 과거 feedback을 context로 받음

현재 정책:

```text
remote confidence >= 0.82
→ 해당 축 자동 링크

0.45 <= remote confidence < 0.82 또는 축이 불완전함
→ Claude escalation

Claude high confidence existing domain
→ 해당 축 자동 링크

Claude high confidence new domain
→ 공식 Project/Area note 생성 후 즉시 링크

Claude medium confidence new domain
→ category candidate note 생성

둘 다 애매함
→ classification_status: needs_review
```

LLM prompt는 모든 configured axis에 대해 결과를 내도록 강제한다. 예를 들어 기본 설정에서는 Project 결과와 Area 결과를 모두 출력해야 한다.

## 5. Category Candidate와 사용자 feedback

Claude가 새 category가 필요하다고 판단했지만 바로 공식 생성하기 애매한 경우 candidate note를 만든다.

candidate note 위치:

```text
00_Inbox/Category_Candidates/
```

candidate frontmatter 예:

```yaml
type: category_candidate
status: pending
decision: pending
candidate_project: Remote LLM Infrastructure
candidate_area:
confidence_project: 0.86
confidence_area:
rationale_project: "..."
rationale_area:
related_notes:
  - "[[30_Resources/AI_Chat_Summaries/...]]"
```

사용자는 Obsidian에서 `decision`만 수정한다.

지원 decision:

- `approve`: 후보를 공식 domain note로 만들거나 기존 domain에 연결
- `reject`: 후보를 거절하고 feedback으로 기록
- `correct`: 사용자가 지정한 corrected field로 연결

feedback은 `_Agent/Classification/feedback.jsonl`에 기록되고, 이후 Claude 분류 context에 포함된다.

## 6. Tag 분류 방향

tag는 Project/Area보다 가벼운 보조 분류다.

현재 tag 정책:

- 모든 tag는 영어 lowercase ASCII로 저장
- Obsidian-safe 문자만 사용
- 허용 문자: letter, number, `-`, `_`, `/`
- leading `#`는 제거
- 한글/non-English tag는 helper에서 remote LLM으로 영어 tag로 변환 가능

tag 예:

```yaml
tags:
  - ai-chat-summary
  - knowledge-management
  - remote-llm
```

tag는 graph의 강한 구조 링크보다는 검색, 필터링, 약한 연결 후보 생성에 더 적합하다.

## 7. 현재 이미 생성되는 링크

현재 classify-notes가 생성하는 명시적 링크:

```yaml
project_links:
  - "[[10_Projects/secondbrain]]"
area_links:
  - "[[20_Areas/Knowledge Management]]"
```

본문에도 `## 프로젝트 연결` section이 갱신된다.

```markdown
## 프로젝트 연결

### Projects
- [[10_Projects/secondbrain]]

### Areas
- [[20_Areas/Knowledge Management]]
```

Raw source link:

```yaml
source: "[[raw-note-name]]"
```

Raw link는 audit trail로 유지하지만, KG linker의 주요 semantic edge로 다루지는 않는 방향이다.

## 8. Linker가 맡아야 할 다음 역할

현재 분류기는 note를 Project/Area에 붙이는 역할이 중심이다. linker는 이보다 더 세밀한 note-to-note 연결을 담당해야 한다.

linker가 만들 수 있는 연결 후보:

- Summary note <-> Summary note
- Summary note <-> Synthesis note
- Summary note <-> Permanent candidate note
- Permanent candidate note <-> Project/Area note
- Synthesis note <-> Project/Area note
- 같은 Project/Area 안의 관련 note끼리 연결
- 같은 tag를 가진 note끼리 연결 후보 제안
- 비슷한 장기 지식 후보 또는 Permanent Note 후보끼리 연결

권장 linker 방향:

- Project/Area link는 이미 classification이 담당하므로 중복 생성하지 않는다.
- raw source link는 유지하되 semantic graph edge로 과대평가하지 않는다.
- note-to-note semantic link는 별도 field나 본문 section으로 관리하는 것이 좋다.
- 자동 링크는 confidence와 rationale을 기록해야 한다.
- 애매한 연결은 candidate로 두고 사용자가 approve/reject할 수 있어야 한다.

## 9. Linker 설계 시 고려할 metadata

linker가 참고할 수 있는 필드:

```yaml
title:
type:
project:
area:
project_links:
area_links:
tags:
classification_status:
classification_confidence:
classification_rationale:
permanent_candidate:
sensitivity:
source:
```

본문에서 참고할 수 있는 section:

- `## 핵심 요약`
- `## 중요한 인사이트`
- `## 장기 지식 후보`
- `## Permanent Note 후보`
- `## 프로젝트 연결`
- `## 원본 링크`

linker는 특히 `장기 지식 후보`, `Permanent Note 후보`, `중요한 인사이트`를 강하게 참고하는 것이 좋다.

## 10. Linker의 권장 출력 형태 초안

향후 linker는 다음과 같은 frontmatter 또는 section을 추가할 수 있다.

frontmatter 예:

```yaml
semantic_links:
  - target: "[[30_Resources/AI_Chat_Summaries/Related Note|Related Note]]"
    target_path: "30_Resources/AI_Chat_Summaries/Related Note.md"
    relation: "supports"
    confidence: 0.84
    rationale: "Both notes describe remote LLM tunnel operation."
```

본문 section 예:

```markdown
## 관련 노트

- [[30_Resources/AI_Chat_Summaries/Related Note|Related Note]] - supports - remote LLM tunnel 운영 절차가 연결됨
- [[Another Note]] - contrasts - local Ollama 운영 방식과 비교됨
```

권장 relation 후보:

- `supports`
- `extends`
- `contrasts`
- `implements`
- `depends_on`
- `duplicates`
- `summarizes`
- `example_of`
- `source_for`

## 11. 설계 원칙

- Classification은 Project/Area 같은 구조적 축을 담당한다.
- Linker는 note 간 의미 연결을 담당한다.
- 자동 생성된 edge는 confidence와 rationale을 가져야 한다.
- 사용자가 쉽게 approve/reject/correct할 수 있어야 한다.
- raw note는 source/audit link로 유지하되 graph 중심 노드로 삼지 않는다.
- high-confidence link는 자동 반영 가능하지만, 애매한 link는 candidate로 둔다.
- 기존 Obsidian wikilink graph와 Dataview metadata를 모두 활용할 수 있어야 한다.
