---
title: Linker LLM Output and Development Plan
type: design-plan
status: draft
tags:
  - secondbrain-agent
  - linker
  - classification
  - prompt-design
---

# Linker LLM Output and Development Plan

이 문서는 Obsidian note `Additional Classification Requirements for Secondbrain Linker`와 `Secondbrain Linker Design Specification`을 바탕으로, note-to-note linker 개발 전에 remote LLM과 Claude LLM이 각각 출력해야 할 항목, 실제 linker 개발 계획, 그리고 생성된 link를 어떻게 시각화할지 정리한다.

## 1. 목표

현재 secondbrain-agent의 분류기는 note를 `Project` / `Area`에 연결한다. Linker는 이 결과를 기반으로 note 간 의미 연결을 만든다.

Linker가 판단해야 하는 질문:

- 이 note는 어떤 다른 note와 의미적으로 연결되는가?
- 연결 relation은 무엇인가?
- Obsidian wikilink로 본문에 반영할 만큼 강한가?
- 아니면 graph metadata 또는 candidate link로만 보관해야 하는가?

따라서 LLM 책임은 두 단계로 분리한다.

- Remote LLM: 원문을 linker-friendly note representation으로 압축한다.
- Claude LLM: note의 지식 체계상 역할과 linking strategy를 판단한다.

Metadata 저장의 canonical format은 Obsidian YAML properties다. JSON은 필요할 경우 LLM 응답을 안정적으로 파싱하기 위한 내부 transport format일 뿐이며, 최종 note에는 secondbrain-agent가 검증한 값만 Obsidian frontmatter로 기록한다.

## 2. Stage 1: Remote LLM 출력 항목

Remote LLM은 정교한 category governance를 맡지 않는다. 원문 raw chat 또는 summary 대상 conversation을 읽고, linker와 classifier가 재사용할 수 있는 compact factual representation을 만든다.

출력 위치는 summary note frontmatter를 기본으로 하되, 긴 항목은 본문 section으로 내려보낼 수 있다. 초기 구현은 frontmatter 중심으로 시작한다.

### Required Remote LLM Fields

```yaml
linker_summary: "1~3 sentence compact summary for candidate retrieval."

key_claims:
  - "Core claim stated as a reusable sentence."

decisions:
  - "Important decision made or confirmed in this note."

action_items:
  - "Concrete action item mentioned in this note."

concepts:
  - secondbrain-agent
  - remote-llm
  - knowledge-graph

system_components:
  - component: secondbrain-agent
    role: local-tool
  - component: obsidian
    role: knowledge-store

temporal_context:
  stage: design
  follows_up:
    - "previous decision or topic"
  decision_timing: current

long_term_knowledge_candidates:
  - "Reusable knowledge candidate with enough detail to stand alone."

has_decision: true
decision_count: 1
has_action_items: true
actionable: true
```

### Remote LLM Field Meaning

- `linker_summary`: candidate retrieval용 짧은 semantic summary.
- `key_claims`: supports, contrasts, extends 판단을 위한 claim 단위 표현.
- `decisions`: updates_decision, replaces, follows_up relation의 anchor.
- `action_items`: action_dependency 또는 project follow-up 후보.
- `concepts`: tag projection, retrieval, alias matching에 사용.
- `system_components`: architecture relation 판단에 사용.
- `temporal_context`: decision chain과 follow-up relation에 사용.
- `long_term_knowledge_candidates`: permanent note 또는 abstraction edge 후보.
- boolean/count fields: linker가 빠르게 후보 검색 전략을 조정하는 데 사용.

### Remote LLM Prompt 수정 방향

현재 `src/secondbrain_agent/summarizer.py`의 summary prompt는 Markdown 본문만 요구한다. Linker 개발을 위해 prompt는 Obsidian property에 들어갈 field 값을 명확히 요구하도록 확장한다.

권장 prompt 구조:

```text
You are preparing an AI chat summary for an Obsidian-based Second Brain.

Return:
1. Markdown summary using the required Korean headings.
2. Linker metadata fields that will be written into Obsidian YAML properties by secondbrain-agent.

Rules for linker metadata:
- linker_summary must be 1-3 sentences.
- key_claims, decisions, action_items, and long_term_knowledge_candidates must be self-contained.
- concepts must be English lowercase ASCII Obsidian-safe values.
- system_components must use {component, role}.
- If no item exists, return an empty list, not null.
- Boolean fields must be true or false.
- Do not generate full YAML frontmatter.
- Do not modify existing Obsidian properties.
```

초기 구현은 backward compatibility를 위해 다음 중 하나를 선택할 수 있다.

- Option A: 기존 Markdown summary를 유지하고, 뒤에 machine-readable metadata block을 받는다.
- Option B: provider 응답을 내부 JSON transport로 받고, secondbrain-agent가 `markdown_summary`와 metadata fields를 분리한다.

권장안은 Option A다. 최종 note 형식이 Obsidian 중심이라는 점이 명확하고, 기존 summary body 처리 흐름을 덜 흔든다. 다만 parser 안정성이 부족하면 Option B를 내부 transport로 사용할 수 있다. 어느 경우든 최종 저장은 Obsidian YAML properties로 통일한다.

## 3. Stage 2: Classification Gate와 Claude LLM 출력 항목

`classify-notes`는 먼저 local/remote LLM으로 Project/Area 분류와 classification gate를 함께 만든다. Claude는 모든 note에 호출되는 일반 분류기가 아니라, 더 깊은 판단이 필요한 경우에만 호출되는 governance/escalation 모델이다.

Local/remote LLM은 다음 gate 항목을 반드시 출력한다.

```yaml
classification_gate:
  complexity: simple        # simple | moderate | complex
  importance: low           # low | medium | high | critical
  depth: shallow            # shallow | moderate | deep
  enough_information: true
  ambiguity_level: low      # low | medium | high
  requires_policy_judgment: false
  requires_new_domain_judgment: false
  escalate_to_claude: false
  rationale: "Simple operational note; local classification is sufficient."
```

Escalation policy:

- 모든 configured axis가 기존 domain에 high confidence로 매칭되고 local gate가 shallow/simple로 판단하면 Claude를 호출하지 않는다.
- note가 simple/shallow/low-importance이고 ambiguity가 낮으면 Claude를 호출하지 않는다.
- 새 domain 생성, policy 판단, 깊은 구조 판단, high-importance note, ambiguous classification은 Claude로 보낸다.
- low-information note는 Claude를 호출하기보다 `needs_review` 또는 low-confidence local result로 남긴다.

Claude는 기존 Project/Area 분류를 유지하면서, Linker가 후보 검색과 relation 판단을 어떻게 수행할지 결정하는 strategy metadata를 추가한다.

Claude는 note-to-note semantic link를 직접 만들지 않는다. Linker가 사용할 policy와 prior만 만든다.

### Required Claude Fields

기존 분류 출력:

```yaml
matches:
  - kind: project
    title: secondbrain
    confidence: 0.91
    rationale: "Existing project fits the note."

new_categories:
  - kind: area
    title: Agentic Memory
    confidence: 0.78
    rationale: "No existing area fully covers this direction."
    suggested_parent: ""

rationale: "Overall classification rationale."
```

추가 linker strategy 출력:

```yaml
linker_strategy:
  abstraction_level: architecture
  knowledge_role: architecture_node
  salience: high
  salience_reasons:
    - "Defines the role separation between Hermes, secondbrain-agent, Obsidian, and remote LLM."

  narrative_axis:
    - secondbrain-system
    - agentic-memory

  linker_mode: architecture_linking

  relation_priors:
    - part_of
    - depends_on
    - implements
    - supports
    - updates_decision

  candidate_retrieval_policy:
    use_project_overlap: true
    use_area_overlap: true
    use_tag_overlap: true
    use_embedding_similarity: true
    use_graph_neighbors: true
    use_recency: true
    max_candidates: 25

  semantic_density: high
  max_auto_links: 5
  max_candidate_links: 10

  distinguishing_features:
    - "This note concerns system architecture, not a single implementation command."

  concept_abstraction_candidates:
    - "Hermes as operator and secondbrain-agent as deterministic tool"
```

### Claude Enum 초안

`abstraction_level`:

- `raw_episode`
- `summary`
- `implementation_detail`
- `technical_decision`
- `architecture`
- `principle`
- `strategy`
- `research_idea`
- `permanent_concept`

`knowledge_role`:

- `source_evidence`
- `working_summary`
- `decision_record`
- `architecture_node`
- `implementation_note`
- `concept_note`
- `synthesis_note`
- `review_note`
- `candidate_permanent`

`salience`:

- `low`
- `medium`
- `high`
- `critical`

`linker_mode`:

- `minimal`
- `same_project_only`
- `semantic_similarity`
- `architecture_linking`
- `decision_chain`
- `research_synthesis`
- `privacy_sensitive`
- `manual_review`

`semantic_density`:

- `low`
- `medium`
- `high`
- `hub`

초기 `relation_priors`:

- `supports`
- `extends`
- `contrasts`
- `implements`
- `depends_on`
- `part_of`
- `updates_decision`
- `replaces`
- `follows_up`
- `example_of`
- `abstracted_into`
- `supports_concept`
- `source_for`
- `duplicates`

### Claude Prompt 수정 방향

현재 `src/secondbrain_agent/domain_linking.py`의 `_classification_prompt()`는 `matches`, `new_categories`, `rationale`만 요구한다. 여기에 `linker_strategy` object를 추가한다.

수정할 핵심 지시:

```text
In addition to Project/Area classification, produce linker_strategy.

Do NOT create note-to-note links.
Do NOT inspect or infer links to specific vault notes.
Only decide the current note's linking strategy and relation priors.

linker_strategy must be present even when classification confidence is low.
If uncertain, choose conservative enum values and explain uncertainty in salience_reasons or distinguishing_features.

Do not generate full YAML frontmatter.
Return only the classification values and linker_strategy values.
secondbrain-agent will validate and write them into Obsidian properties.
```

Internal response shape:

```json
{
  "matches": [
    {"kind": "axis key", "title": "existing title", "confidence": 0.0, "rationale": "..."}
  ],
  "new_categories": [
    {"kind": "axis key", "title": "new title", "confidence": 0.0, "rationale": "...", "suggested_parent": ""}
  ],
  "linker_strategy": {
    "abstraction_level": "architecture",
    "knowledge_role": "architecture_node",
    "salience": "high",
    "salience_reasons": ["..."],
    "narrative_axis": ["secondbrain-system"],
    "linker_mode": "architecture_linking",
    "relation_priors": ["depends_on", "implements"],
    "candidate_retrieval_policy": {
      "use_project_overlap": true,
      "use_area_overlap": true,
      "use_tag_overlap": true,
      "use_embedding_similarity": true,
      "use_graph_neighbors": true,
      "use_recency": true,
      "max_candidates": 25
    },
    "semantic_density": "high",
    "max_auto_links": 5,
    "max_candidate_links": 10,
    "distinguishing_features": ["..."],
    "concept_abstraction_candidates": ["..."]
  },
  "classification_gate": {
    "complexity": "simple",
    "importance": "low",
    "depth": "shallow",
    "enough_information": true,
    "ambiguity_level": "low",
    "requires_policy_judgment": false,
    "requires_new_domain_judgment": false,
    "escalate_to_claude": false,
    "rationale": "Simple note; local classification is sufficient."
  },
  "rationale": "short explanation"
}
```

### Backfill Policy

`classify-notes`는 오래된 summary note가 새 linker metadata를 갖지 않아 `link-notes` 후보 검색이 약해지는 문제를 방지한다.

LLM 없이 backfill하는 필드:

- `linker_summary`
- `key_claims`
- `decisions`
- `action_items`
- `concepts`
- `system_components`
- `temporal_context`
- `long_term_knowledge_candidates`
- `has_decision`
- `decision_count`
- `has_action_items`
- `actionable`

새로 분류되는 note에서만 LLM이 판단하는 필드:

- `classification_complexity`
- `classification_importance`
- `classification_depth`
- `classification_ambiguity`
- `abstraction_level`
- `knowledge_role`
- `salience`
- `linker_mode`
- `relation_priors`
- `candidate_retrieval_policy`
- `semantic_density`

이미 `linked`, `candidate`, `needs_review` 상태인 note는 위 판단 필드를 채우기 위해 local LLM에 다시 보내지 않는다. 완료된 note에는 deterministic backfill만 적용하고, 깊이/중요도/linker mode 판단은 다음 신규 분류부터 생성한다.

## 4. Note 저장 방식

Obsidian YAML frontmatter를 공식 metadata 저장소로 사용한다. LLM은 note 파일이나 frontmatter 전체를 직접 작성하지 않는다. secondbrain-agent가 LLM 응답을 읽고, 허용된 field만 검증한 뒤 기존 note properties에 merge한다.

이 구조를 쓰는 이유:

- Obsidian properties와 Dataview에서 바로 사용할 수 있다.
- YAML frontmatter 손상 위험을 agent validation 단계에서 줄일 수 있다.
- 기존 `source`, `tags`, `project_links`, `area_links` 같은 필드를 LLM이 실수로 덮어쓰지 않는다.
- 향후 linker, review dashboard, graph export가 같은 property schema를 재사용할 수 있다.

### Summary Note Frontmatter

Remote LLM metadata는 summary 생성 시 바로 frontmatter에 저장한다.

```yaml
linker_summary:
key_claims:
decisions:
action_items:
concepts:
system_components:
temporal_context:
long_term_knowledge_candidates:
has_decision:
decision_count:
has_action_items:
actionable:
```

`concepts`는 tag와 다르다. tag는 검색용 보조 분류이고, concepts는 linker retrieval과 semantic comparison을 위한 normalized concept set이다.

### Classification Frontmatter

Claude strategy metadata는 `classify-notes` 실행 시 note frontmatter에 저장한다.

```yaml
abstraction_level:
knowledge_role:
salience:
salience_reasons:
narrative_axis:
linker_mode:
relation_priors:
candidate_retrieval_policy:
semantic_density:
max_auto_links:
max_candidate_links:
distinguishing_features:
concept_abstraction_candidates:
```

중첩 object인 `candidate_retrieval_policy`는 YAML map으로 저장한다.

## 5. secondbrain-agent 개발 계획

### Phase 1. Schema 추가

- `summarizer.py`에 `LinkerMetadata` dataclass 추가.
- `domain_linking.py`에 `LinkerStrategy` dataclass 추가.
- enum validation helper 추가.
- 모든 새 필드는 optional/backward-compatible로 처리.
- malformed 또는 누락된 필드는 안전한 default로 fallback.

### Phase 2. Remote LLM summary prompt 수정

- summary prompt가 Obsidian property에 들어갈 linker field 값을 명확히 출력하도록 변경한다.
- 기본 구현은 기존 Markdown summary + metadata block parser로 시작한다.
- parser 안정성이 부족하면 내부 transport만 JSON으로 전환한다.
- 기존 `summarize_conversation()` 호출부가 계속 문자열 summary를 받을 수 있도록 wrapper를 둔다.
- 새 함수 예:
  - `summarize_conversation_with_metadata()`
  - `parse_summary_response()`
  - `default_linker_metadata()`

### Phase 3. Summary note writer 수정

- `render_summary_note()`가 optional `linker_metadata`를 받도록 확장한다.
- `write_summary_note()`가 metadata를 frontmatter에 저장한다.
- 기존 테스트가 깨지지 않도록 metadata가 없으면 필드를 생략하거나 empty default를 저장한다.

권장: 초기에는 필드를 항상 저장한다. linker 입력 안정성이 높아진다.

### Phase 4. Claude classification prompt 수정

- `_classification_prompt()`에 `linker_strategy` schema를 추가한다.
- Project/Area axis coverage contract는 그대로 유지한다.
- `parse_link_decision()`이 `linker_strategy`를 읽어 `LinkDecision`에 보관한다.
- invalid enum은 conservative default로 normalize한다.

### Phase 5. Classification apply 수정

- `apply_link_decision()`이 `decision.linker_strategy`를 frontmatter에 기록한다.
- 기존 `project_links`, `area_links`, scalar `project`, scalar `area` 업데이트는 변경하지 않는다.
- dry-run terminal output에 linker strategy 요약을 추가한다.

예:

```text
[분류결과]
노트: Example Summary.md
project: secondbrain (0.91)
area: Knowledge Management (0.88)
linker_mode: architecture_linking
semantic_density: high
relation_priors: depends_on, implements, supports
rationale: ...
```

### Phase 6. Config 확장

`config.yaml`의 `classification` 아래에 linker metadata policy를 추가한다.

```yaml
classification:
  linker_metadata:
    enabled: true
    write_remote_metadata: true
    write_claude_strategy: true
    default_max_auto_links: 3
    default_max_candidate_links: 10
    allowed_relation_priors:
      - supports
      - extends
      - contrasts
      - implements
      - depends_on
      - part_of
      - updates_decision
      - replaces
      - follows_up
      - example_of
      - abstracted_into
      - supports_concept
      - source_for
      - duplicates
```

이 설정은 나중에 실제 `link-notes` command가 같은 relation taxonomy를 재사용하게 만든다.

### Phase 7. 테스트

추가할 테스트:

- Remote LLM prompt가 Obsidian property로 저장할 linker fields를 요구한다.
- Markdown summary + metadata block을 정상 parsing한다.
- malformed metadata block은 기존 Markdown summary와 default metadata로 처리된다.
- summary note frontmatter에 linker fields가 저장된다.
- Claude prompt가 `linker_strategy`를 요구한다.
- `parse_link_decision()`이 linker strategy를 파싱한다.
- invalid enum은 default로 normalize된다.
- missing `linker_strategy`는 기존 classification flow를 깨지 않는다.
- `apply_link_decision()`이 strategy fields를 note frontmatter에 기록한다.

## 6. Linker 개발 계획

Linker는 classification 결과를 재사용하지만 classification link를 다시 만들지 않는다. `project_links`와 `area_links`는 `classify-notes`가 담당하고, linker는 note-to-note semantic edge만 만든다.

주요 대상 note:

- `30_Resources/AI_Chat_Summaries`
- `30_Resources/Syntheses`
- `40_Permanent/Candidates`
- `10_Projects`
- `20_Areas`
- `00_Inbox/Category_Candidates`

기본 제외 대상:

- `00_Inbox/AI_Chats/Raw`
- attachment
- `_Agent` 내부 log/review/report
- `sensitivity: high` note
- archived note

### 6.1 Command

예상 command:

```bash
secondbrain-agent link-notes --limit 20 --dry-run
secondbrain-agent link-notes --note "30_Resources/AI_Chat_Summaries/Example.md" --dry-run
secondbrain-agent link-notes --limit 20 --json-report
secondbrain-agent review-links
secondbrain-agent apply-link-feedback
```

실행 중에는 전체 note 진행률과 현재 note 진행률을 함께 출력한다. stage는 `노트 로드`, `후보 검색중`, `prompt 준비중`, `remote LLM 응답 대기중`, `응답 파싱중`, `graph/candidate 저장중`, `저장/로그 완료` 순서로 표시되며 전체 진행률 기준 남은 예상시간도 함께 표시한다.

옵션 의미:

- `--dry-run`: 후보 검색과 LLM 판단만 보여주고 파일을 쓰지 않는다.
- `--note`: 특정 note 하나만 link 대상으로 처리한다.
- `--limit`: 처리할 source note 수를 제한한다.
- `--json-report`: 사람이 보는 terminal 출력 외에 machine-readable report를 출력한다.
- `--include-sensitive`: 기본 제외된 sensitive note를 명시적으로 포함한다.
- `--force`: `linking_status: completed`인 source note도 다시 linking한다.

Obsidian projection 설정:

```yaml
linker:
  write_obsidian: true
```

`write_obsidian: true`이면 high-confidence link를 source note의 `semantic_links` frontmatter와 `## 관련 노트` section에 반영한다. `false`이면 `_Agent/Graph` graph store만 primary store로 사용한다.

Link candidate note 설정:

```yaml
linker:
  candidates:
    enabled: false
```

`candidates.enabled: false`가 기본 정책이다. 중간 confidence link는 candidate note를 만들지 않는다. `candidate_requires_high_value: true`이면 high-value source note의 ambiguous link만 Claude escalation 대상이 되고, 그 외에는 `graph_only`로 남긴다. 사람이 직접 link 후보 inbox를 운영하고 싶을 때만 `true`로 둔다.

처리 완료 policy:

- `link-notes`가 source note 처리를 성공적으로 마치면 frontmatter에 `linking_status: completed`를 기록한다.
- 다음 실행부터 completed source note는 LLM provider 생성 전에 skip한다.
- completed note도 candidate target으로는 계속 사용한다. skip은 source 재처리 방지용이다.

### 6.2 Pipeline

```text
1. Scan eligible notes
2. Exclude raw/sensitive/agent/internal notes
3. Build NoteRepresentation from each source note
4. Retrieve candidate notes using metadata/tag/graph/recency/embedding hook
5. Merge and rank candidates
6. Send compressed source + candidates to Linker LLM
7. Validate remote LLM output
8. Escalate ambiguous/high-value cases to Claude when configured
9. Apply threshold policy
10. Append every accepted/graph-only edge to graph store
11. Update `knowledge_graph.json` snapshot for the external visualization tool
12. Optionally project strong links back to Obsidian properties/body
13. Optionally create link candidate notes only when `linker.candidates.enabled: true`
14. Mark source note `linking_status: completed`
15. Write run report
```

LLM input compression policy:

- Source note는 candidate보다 조금 더 풍부하게 전달한다.
- Source payload에는 `linker_summary`, 핵심 insight, key claim, decision, 장기 지식 후보, permanent 후보, concepts, project/area, tags, 주요 linker strategy field만 포함한다.
- Candidate payload는 compact하게 유지한다.
- Candidate payload에는 `path`, `title`, `type`, `linker_summary`, `concepts`, `project`, `area`, `retrieval_signals`, `candidate_score`만 포함한다.
- Candidate에서는 `action_items`, 긴 `classification_rationale`, 전체 frontmatter metadata를 제거한다.
- `link-notes` command 실행 중에는 note representation cache를 사용한다. cache는 command scope 안에서만 유지하며, 원문 body가 아니라 추출된 representation만 보관한다.
- cache 메모리 상한은 `linker.representation_cache_max_mb`에서 MB 단위로 지정한다. `0` 이하로 설정하면 cache를 비활성화한다.
- prompt 크기 상한은 `linker.max_prompt_chars`에서 지정한다. source + candidate payload가 이 값을 넘으면 낮은 ranking candidate부터 제외한다.
- local LLM context window를 넘으면 JSON 응답이 잘리거나 비어 `links: []`처럼 보일 수 있으므로, terminal의 `prompt chars`와 `trimmed candidates`를 진단 지표로 사용한다.

### 6.3 NoteRepresentation

Linker가 LLM에 전달할 입력은 원문 전체가 아니라 compressed representation이다.

- summary note content
- `linker_summary`
- `key_claims`
- `decisions`
- `concepts`
- `system_components`
- `long_term_knowledge_candidates`
- Project/Area links
- `abstraction_level`
- `knowledge_role`
- `salience`
- `narrative_axis`
- `linker_mode`
- `relation_priors`
- `candidate_retrieval_policy`
- `semantic_density`
- `classification_confidence`
- `classification_rationale`
- `permanent_candidate`
- `sensitivity`
- important body sections:
  - `## 핵심 요약`
  - `## 중요한 인사이트`
  - `## 장기 지식 후보`
  - `## Permanent Note 후보`
  - `## 관련 노트`

초기 data model:

```python
@dataclass
class NoteRepresentation:
    path: str
    title: str
    note_type: str
    summary: str
    insights: list[str]
    long_term_knowledge_candidates: list[str]
    permanent_note_candidates: list[str]
    metadata: dict
```

### 6.4 CandidateRetriever

모든 vault note를 LLM에 보내지 않는다. 먼저 deterministic retriever가 10~30개 후보만 만든다.

MVP retriever:

- metadata overlap: same project, same area, same type, same classification axis
- tag overlap: weak signal, candidate retrieval에만 사용
- graph neighbor: existing `project_links`, `area_links`, `semantic_links`의 1-hop/2-hop neighbor
- recency: 최근 7일 high priority, 최근 30일 medium priority
- embedding hook: interface만 만들고 초기 구현에서는 optional

초기 class 구조:

```python
class CandidateRetriever:
    def retrieve_by_metadata(...)
    def retrieve_by_tags(...)
    def retrieve_by_graph_neighbors(...)
    def retrieve_by_recency(...)
    def retrieve_by_embeddings(...)
```

초기 score:

```text
candidate_score =
  0.35 * metadata_overlap
+ 0.25 * tag_overlap
+ 0.20 * graph_spreading_activation
+ 0.10 * temporal_proximity
+ 0.10 * salience_overlap
```

embedding을 도입하면 다음 항목을 추가한다.

```text
0.25 * embedding_similarity
```

### 6.5 Linker LLM Input

Linker LLM에는 source note와 후보 note의 compressed representation만 전달한다.

```json
{
  "source_note": {
    "path": "30_Resources/AI_Chat_Summaries/New Note.md",
    "title": "New Note",
    "type": "ai-chat-summary",
    "summary": "...",
    "insights": ["..."],
    "metadata": {
      "project": "secondbrain",
      "area": "Knowledge Management",
      "tags": ["secondbrain-agent"],
      "linker_mode": "architecture_linking",
      "relation_priors": ["depends_on", "implements"],
      "semantic_density": "high"
    }
  },
  "candidate_notes": [
    {
      "path": "30_Resources/AI_Chat_Summaries/Related Note.md",
      "title": "Related Note",
      "summary": "...",
      "retrieval_signals": {
        "metadata_overlap": 0.8,
        "tag_overlap": 0.5,
        "graph_distance": 1,
        "recency_score": 0.6,
        "salience_score": 0.9
      }
    }
  ],
  "allowed_relations": ["supports", "extends", "depends_on"]
}
```

### 6.6 Relation Taxonomy

허용 relation은 통제된 집합으로 제한한다.

```text
supports
extends
contrasts
implements
depends_on
duplicates
summarizes
example_of
source_for
context_for
part_of
enables
updates_decision
replaces
follows_up
abstracted_into
supports_concept
analogy
weak_semantic_similarity
```

relation 판단 기준:

- `supports`: target이 source의 주장이나 설계를 뒷받침
- `extends`: source가 target의 내용을 확장
- `contrasts`: 접근법이나 관점이 다름
- `implements`: 추상 설계를 실제 구현으로 옮김
- `depends_on`: source 이해나 구현이 target에 의존
- `duplicates`: 거의 같은 내용
- `summarizes`: source가 target을 요약
- `example_of`: 구체 사례
- `source_for`: audit/source 관계
- `context_for`: 더 큰 맥락 제공
- `part_of`: 더 큰 시스템의 일부
- `enables`: target이 source 기능을 가능하게 함
- `updates_decision`: 이전 결정을 수정
- `replaces`: 이전 결정을 대체
- `follows_up`: 후속 논의
- `abstracted_into`: episode가 semantic concept으로 추상화됨
- `supports_concept`: concept note를 뒷받침
- `analogy`: 다른 domain이지만 구조가 유사
- `weak_semantic_similarity`: 약한 의미 유사성

### 6.7 Linker LLM Output

Linker LLM은 strict JSON을 반환한다. 이 JSON은 최종 저장 형식이 아니라 validation용 internal transport다.

```json
{
  "links": [
    {
      "target_path": "30_Resources/AI_Chat_Summaries/Related Note.md",
      "relation": "supports",
      "confidence": 0.84,
      "rationale": "Both notes describe remote LLM tunnel operation.",
      "evidence": [
        "Both discuss SSH tunnel endpoint http://127.0.0.1:11435/v1."
      ]
    }
  ],
  "rejected_candidates": [
    {
      "target": "[[Some Candidate]]",
      "reason": "Same tag overlap exists but semantic relation is too weak."
    }
  ]
}
```

Validation rules:

- `target_path` must exist inside the configured vault.
- `relation` must be in allowed relation taxonomy.
- `confidence` must be `0.0 <= confidence <= 1.0`.
- `rationale` must be non-empty.
- raw chat notes cannot be semantic targets by default.
- LLM은 `write_to_obsidian`, `graph_only`, `status`를 출력하지 않는다.
  이 값들은 `linker.write_obsidian`, confidence threshold, candidate policy를 기준으로 agent가 결정한다.

### 6.7.1 Claude Linker Escalation Output

Remote linker가 이미 compact source/candidate payload와 1차 link 판단을 만들고, Claude는 이 결과를 검토하는 reviewer로 동작한다.

Claude escalation trigger:

- remote output에 `candidate` 상태 link가 있고, `candidate_requires_high_value: false`이거나 source note가 high-value임
- source note가 `salience: high` 또는 `salience: critical`인데 high-confidence link가 없음
- source note의 `linker_mode`가 `architecture_linking`, `decision_chain`, `research_synthesis` 중 하나인데 high-confidence link가 없음

Claude input:

- source note는 remote linker와 같은 richer compressed payload
- candidate notes는 compact payload
- `remote_linker_output.links`
- `remote_linker_output.rejected_candidates`
- `allowed_relations`
- `escalation_reason`

Claude output은 remote linker와 같은 JSON schema를 사용한다. secondbrain-agent는 Claude output도 동일한 validation과 threshold policy에 통과시킨 뒤 저장한다. Claude가 유효한 link를 반환하면 `generated_by: linker_claude`, remote-only 결과는 `generated_by: linker_remote`로 graph event에 남긴다.

### 6.8 Threshold Policy

```text
confidence >= 0.82
→ auto link

candidate <= confidence < 0.82
→ Claude escalation only when enabled and high-value policy matches
→ if Claude confirms high confidence, linked
→ otherwise graph_only by default

confidence < candidate
→ reject or graph-only weak edge
```

Link candidate note 생성은 `linker.candidates.enabled: true`일 때만 예외적으로 사용한다.

`weak_semantic_similarity`와 `analogy`는 graph-only 기본값을 더 보수적으로 둔다. Primary visualization은 별도 graph tool이 담당하므로, Obsidian wikilink 반영은 사용자가 note 안에서 직접 보고 싶은 strong edge에 한정한다.

### 6.9 Storage

Primary storage는 machine graph store다.

```text
_Agent/Graph/semantic_edges.jsonl
_Agent/Graph/knowledge_graph.json
```

`semantic_edges.jsonl`은 append-only event log다. 모든 accepted, candidate, graph-only edge를 기록한다.

`knowledge_graph.json`은 별도 graph visualization tool이 읽는 최신 snapshot이다.

Strong link는 config가 허용할 때만 source note frontmatter에 projection한다.

```yaml
semantic_links:
  - target: "[[30_Resources/AI_Chat_Summaries/Related Note|Related Note]]"
    target_path: "30_Resources/AI_Chat_Summaries/Related Note.md"
    relation: supports
    confidence: 0.84
    rationale: "Both notes define remote LLM operation through SSH tunnel."
    status: linked
    generated_by: linker
    linked_at: "2026-06-21T00:00:00+09:00"
```

Strong link는 config가 허용할 때만 본문 `## 관련 노트`에도 projection한다.

```markdown
## 관련 노트

- [[30_Resources/AI_Chat_Summaries/Related Note|Related Note]] - supports - remote LLM tunnel 운영 절차가 연결됨
```

`semantic_edges.jsonl` 예:

```json
{
  "source": "30_Resources/AI_Chat_Summaries/New Note.md",
  "target": "30_Resources/AI_Chat_Summaries/Related Note.md",
  "relation": "analogy",
  "confidence": 0.72,
  "strength": 0.72,
  "rationale": "Both convert raw operational traces into structured long-term knowledge.",
  "write_to_obsidian": false,
  "graph_only": false,
  "status": "candidate",
  "created_at": "2026-06-21T00:00:00+09:00"
}
```

`write_to_obsidian`, `graph_only`, `status`, `strength`는 LLM 응답값이 아니라 agent가 validation 이후 계산한 graph event 속성이다. Machine graph에서 `strength`는 항상 `confidence`와 1:1로 같은 값이다.

Medium-confidence candidate note는 `linker.candidates.enabled: true`일 때만 별도 note로 만든다.

```text
00_Inbox/Link_Candidates/
```

Candidate note frontmatter:

```yaml
type: link_candidate
status: pending
decision: pending
source_note: "[[New Note]]"
target_note: "[[Candidate Note]]"
relation: analogy
confidence: 0.74
rationale: "..."
```

지원 decision:

```text
approve
reject
correct
```

### 6.10 Idempotency and Safety

- 같은 `(source, target, relation)` edge를 중복 생성하지 않는다.
- body `## 관련 노트` section에 같은 wikilink를 중복 추가하지 않는다.
- 사용자가 직접 수정한 link를 기본값으로 덮어쓰지 않는다.
- `auto_update_existing_links`가 true일 때만 기존 confidence/rationale을 갱신한다.
- raw chat note는 semantic source/target에서 기본 제외한다.
- `sensitivity: high` note는 `--include-sensitive` 없이는 제외한다.
- final permanent note는 config에서 허용한 경우에만 수정한다.
- 모든 write는 configured Obsidian vault 내부에서만 수행한다.

## 7. Link Visualization Plan

Graph 시각화는 Obsidian Graph View에 종속하지 않는다. 별도 graph visualization tool을 제작할 계획이므로, linker의 primary output은 해당 tool이 읽기 쉬운 machine graph API여야 한다.

```text
_Agent/Graph/semantic_edges.jsonl / knowledge_graph.json
= external graph visualization tool이 사용하는 primary graph

Obsidian wikilink / Dataview
= optional projection and review surface
```

### 7.1 External Graph Tool First

별도 graph tool은 `knowledge_graph.json`을 primary input으로 사용한다.

필수 요구:

- relation type별 edge color/style을 지원한다.
- confidence별 edge opacity/width/style을 지원한다.
- Project/Area/Type/Salience/Narrative axis 필터를 지원한다.
- raw/audit/source link를 기본 숨김 처리한다.
- candidate edge와 linked edge를 구분해서 보여준다.
- source note를 열 수 있도록 Obsidian path 또는 local file path를 node metadata에 포함한다.
- graph-only weak edge도 tool 안에서는 탐색 가능해야 한다.

`knowledge_graph.json`은 시각화 tool의 안정적인 input contract로 둔다.

초안:

```json
{
  "schema_version": "2026-06-21-v1",
  "generated_at": "2026-06-21T00:00:00+09:00",
  "nodes": [
    {
      "id": "30_Resources/AI_Chat_Summaries/New Note.md",
      "title": "New Note",
      "type": "ai-chat-summary",
      "path": "30_Resources/AI_Chat_Summaries/New Note.md",
      "project": "secondbrain",
      "area": "Knowledge Management",
      "tags": ["secondbrain-agent"],
      "salience": "high",
      "semantic_density": "high",
      "narrative_axis": ["secondbrain-system"],
      "obsidian_uri": "obsidian://open?...",
      "is_raw": false,
      "is_sensitive": false
    }
  ],
  "edges": [
    {
      "id": "source|supports|target",
      "source": "30_Resources/AI_Chat_Summaries/New Note.md",
      "target": "30_Resources/AI_Chat_Summaries/Related Note.md",
      "relation": "supports",
      "confidence": 0.84,
      "strength": 0.84,
      "status": "linked",
      "write_to_obsidian": true,
      "graph_only": false,
      "rationale": "Both notes describe remote LLM tunnel operation."
    }
  ]
}
```

### 7.2 Visual Encoding

권장 relation color:

- `supports`, `extends`: green
- `contrasts`, `replaces`: red
- `depends_on`, `implements`, `part_of`: blue
- `follows_up`, `updates_decision`, `precedes`: orange
- `abstracted_into`, `supports_concept`: purple
- `context_for`, `source_for`, `summarizes`: teal
- `analogy`, `weak_semantic_similarity`: gray

권장 edge style:

- `confidence >= 0.82`: solid edge
- `0.60 <= confidence < 0.82`: dashed candidate edge
- `confidence < 0.60`: faint graph-only edge, hidden by default

권장 node style:

- `salience: critical`: largest node
- `salience: high`: large node
- `semantic_density: hub`: ring or halo
- `sensitivity: high`: hidden by default
- `type: ai-chat-raw`: hidden by default

권장 layout:

- default: force-directed semantic graph
- project view: group by `project`
- area view: group by `area`
- narrative view: group by `narrative_axis`
- temporal view: sort/facet by `created`, `updates_decision`, `follows_up`

### 7.3 Graph Tool Filters

외부 tool은 최소한 다음 필터를 제공해야 한다.

```text
node.type
node.project
node.area
node.tags
node.salience
node.semantic_density
node.narrative_axis
edge.relation
edge.confidence
edge.strength
edge.status
edge.graph_only
edge.write_to_obsidian
```

기본 preset:

```text
Curated Graph
= status: linked AND confidence >= 0.82 AND graph_only = false

Full Semantic Graph
= all non-raw, non-sensitive nodes and all non-rejected edges

Candidate Review
= status: candidate OR confidence between 0.60 and 0.82

Decision Chain
= relation in [follows_up, updates_decision, replaces, precedes]

Architecture Graph
= relation in [depends_on, implements, part_of, enables]
```

### 7.4 Obsidian Projection

Obsidian은 primary graph renderer가 아니다. Obsidian에는 다음만 선택적으로 남긴다.

- high-confidence link의 `semantic_links` frontmatter
- source note body의 `## 관련 노트`
- candidate review note
- Dataview dashboard

Obsidian Graph View는 간단한 curated graph 확인용으로만 사용한다. Relation별 edge style이 필요하면 외부 graph tool을 사용한다.

Obsidian Graph View 권장 필터:

```text
-path:00_Inbox/AI_Chats/Raw
-path:_Agent
-path:00_Inbox/Link_Candidates
```

### 7.5 Dataview Link Dashboard

Obsidian 안에서 relation별 link를 탐색하기 위해 dashboard note를 만든다.

예상 위치:

```text
_Agent/Reviews/Link Review.md
_Agent/Graph/Semantic Graph Dashboard.md
```

Dataview 예:

```dataview
TABLE semantic_links.relation AS Relation,
      semantic_links.target AS Target,
      semantic_links.confidence AS Confidence,
      linker_mode,
      semantic_density
FROM "30_Resources"
WHERE semantic_links
SORT file.mtime DESC
```

Pending candidate 검토:

```dataview
TABLE source_note, target_note, relation, confidence, decision
FROM "00_Inbox/Link_Candidates"
WHERE type = "link_candidate" AND status = "pending"
SORT confidence DESC
```

### 7.6 CLI Visualization Summary

`link-notes --dry-run`은 연결 후보를 사람이 읽기 쉽게 출력한다.

```text
Linker dry-run

Scanned notes: 120
Eligible notes: 58
Skipped raw notes: 42
Skipped sensitive notes: 3

Processing:
- 30_Resources/AI_Chat_Summaries/Hermes Remote LLM.md

Candidates:
- Remote LLM Server Setup.md
  relation: supports
  confidence: 0.88
  action: would_write_obsidian

- Agentic Memory Architecture.md
  relation: abstracted_into
  confidence: 0.74
  action: would_create_candidate
```

`--json-report`는 외부 graph renderer가 바로 사용할 수 있는 run-level report를 출력한다.

### 7.7 Visualizer Current Settings

Visualizer는 graph를 보는 도구이므로 사용자가 현재 조정한 시각화 설정을 저장하고 복원할 수 있어야 한다.
이 기능은 evaluator와 직접 연결되지는 않지만, graph 품질을 비교하거나 evaluation replay를 볼 때 같은 조건으로 반복 관찰하기 위해 필요하다.

저장 대상:

```yaml
filters:
  project:
  area:
  relation:
  min_strength:
  include_graph_only:
  include_weak_similarity:
  show_isolated:

rendering:
  node_size_scale:
  link_width_scale:
  link_opacity_scale:
  charge_strength:
  base_link_distance:

motion:
  auto_rotate:
  rotation_axis:
  rotation_rate:
  multi_neighbor_links:
  neural_activation:
  activation_rate:

evaluation_layer:
  show_evaluation_overlay:
  quality_threshold:
  show_rejected_edges:
  replay_speed:
```

우선 구현은 browser `localStorage`를 사용한다.

기능:

- 현재 visualizer 설정 저장
- 저장된 설정 불러오기
- 기본값으로 초기화
- JSON export/import
- 현재 설정값을 compact summary로 표시

권장 UI:

```text
Settings
- Save current
- Load saved
- Reset defaults
- Export JSON
- Import JSON
```

주의:

- 현재 설정은 note나 vault markdown에 쓰지 않는다.
- visualizer 설정은 graph data와 분리한다.
- 향후 smart glasses / gesture exploration 환경에서는 같은 설정 schema를 session profile로 재사용한다.

## 8. Link Evaluation Plan

Linker가 만든 link의 `confidence`는 생성 시점의 자기 확신이다. 별도 evaluator는 그 link가 실제로 합리적이고 의미적으로 깊은 연결인지 평가한다.
평가 결과는 note frontmatter/body에 추가하지 않고 graph layer에만 저장한다.

저장 위치:

```text
_Agent/Graph/link_evaluations.jsonl
_Agent/Graph/evaluation_events.jsonl
_Agent/Graph/knowledge_graph.json
```

`link_evaluations.jsonl`은 최종 평가 결과를 저장한다.

`evaluation_events.jsonl`은 evaluator의 탐색 과정을 replay하거나 audit하기 위한 event log다.
실시간 visualizer는 이 파일을 읽지 않고, evaluator가 실행 중에 여는 TCP/IP event bus를 구독한다.

`knowledge_graph.json`은 visualizer용 snapshot이다. edge에 evaluation metadata를 병합할 수 있지만, canonical evaluation log는 `link_evaluations.jsonl`로 둔다.

### 8.1 Evaluation Scores

Evaluator는 link 하나마다 다음 항목을 평가한다.

```yaml
semantic_relatedness: 0.0
reasonableness: 0.0
knowledge_utility: 0.0
relation_precision: 0.0
evidence_grounding: 0.0
overall_quality: 0.0
verdict: keep | review | hide | reject
rationale: ""
```

의미:

- `semantic_relatedness`: 두 note가 같은 단어가 아니라 같은 개념, 문제, 맥락을 공유하는 정도
- `reasonableness`: 사람이 봤을 때 이 link가 납득되는 정도
- `knowledge_utility`: recall, 탐색, 추론에 도움이 되는 정도
- `relation_precision`: `supports`, `depends_on`, `implements`, `contrasts` 같은 relation type이 정확한 정도
- `evidence_grounding`: 두 note의 실제 내용에 근거가 있는 정도
- `overall_quality`: 위 항목을 종합한 최종 품질 점수

기본 판정:

```text
overall_quality >= 0.80
→ strong semantic link

0.65 <= overall_quality < 0.80
→ acceptable link

0.45 <= overall_quality < 0.65
→ weak / review

overall_quality < 0.45
→ hide or reject
```

### 8.2 Deterministic Pre-Evaluation

Evaluator는 기본적으로 LLM을 사용한다. 다만 LLM을 호출하기 전에 빠른 rule-based precheck를 항상 수행한다.
이 precheck는 LLM 입력에 포함되고, `--no-llm` 또는 `evaluator.use_llm: false`일 때는 deterministic-only audit 결과로 사용된다.

입력:

- source/target path
- relation
- confidence/strength
- source/target project, area, tags
- source/target concepts
- source/target linker_summary
- source/target key_claims / decisions / permanent candidates

검사 항목:

- path가 raw/sensitive note인지
- source와 target이 같은 note인지
- relation이 allowed relation인지
- confidence가 너무 낮은지
- source/target concepts overlap이 있는지
- project/area만 같고 semantic evidence가 없는 link인지
- 특정 hub node로 link가 과도하게 몰리는지
- 동일 source-target-relation 중복이 있는지

결과:

```yaml
precheck_status: pass | suspicious | skip
precheck_reasons:
  - "low concept overlap"
  - "relation allowed"
  - "high confidence but weak metadata evidence"
```

기본 정책에서는 `pass` edge도 LLM 평가 대상으로 보낸다. `evaluator.only_suspicious: true`이면 suspicious edge만 평가한다.

### 8.3 LLM Evaluation

LLM 평가는 link 생성과 다르게 동작한다. Linker는 link를 만들고, evaluator LLM은 이미 생성된 link를 감사한다.

LLM 입력은 compact해야 한다.

```json
{
  "edge": {
    "source": "source path",
    "target": "target path",
    "relation": "supports",
    "confidence": 0.86,
    "rationale": "linker rationale"
  },
  "source_note": {
    "title": "...",
    "type": "...",
    "project": "...",
    "area": "...",
    "linker_summary": "...",
    "concepts": ["..."],
    "key_claims": ["..."],
    "decisions": ["..."],
    "permanent_candidates": ["..."]
  },
  "target_note": {
    "title": "...",
    "type": "...",
    "project": "...",
    "area": "...",
    "linker_summary": "...",
    "concepts": ["..."],
    "key_claims": ["..."],
    "decisions": ["..."],
    "permanent_candidates": ["..."]
  },
  "graph_context": {
    "source_degree": 8,
    "target_degree": 12,
    "shared_neighbors": 2,
    "nearby_relations": ["depends_on", "supports"]
  },
  "precheck": {
    "status": "suspicious",
    "reasons": ["high confidence but low concept overlap"]
  }
}
```

LLM은 다음 JSON만 반환한다.

```json
{
  "semantic_relatedness": 0.82,
  "reasonableness": 0.78,
  "knowledge_utility": 0.74,
  "relation_precision": 0.69,
  "evidence_grounding": 0.76,
  "overall_quality": 0.76,
  "verdict": "keep",
  "issues": ["relation could be more precise"],
  "suggested_relation": "extends",
  "suggested_action": "keep_with_relation_review",
  "rationale": "The notes share a direct architectural concept, but the supports relation is slightly broad."
}
```

중요 규칙:

- LLM은 note를 수정하지 않는다.
- LLM은 link를 직접 삭제하지 않는다.
- LLM은 평가 점수와 제안만 반환한다.
- `write_to_obsidian` 같은 projection 여부는 LLM이 판단하지 않는다.
- 최종 graph 반영 여부는 agent policy가 결정한다.

### 8.4 Remote LLM and Claude Roles

Remote/local LLM:

- 기본 edge 평가 담당
- compact source/target payload 기반으로 semantic quality 점수 산출
- low-cost repeated audit에 사용
- 충분히 명확한 weak/strong link는 remote 평가만으로 처리

Claude:

- evaluator policy의 고난도 판단 담당
- remote 평가 결과가 linker confidence와 크게 충돌할 때 사용
- high-value node의 critical edge 평가
- relation taxonomy 개선 제안
- 사용자 feedback history를 반영한 calibration 개선

Claude escalation 조건:

```text
link_confidence >= 0.82 and overall_quality < 0.55
→ high-confidence but suspicious edge

link_confidence < 0.65 and deterministic evidence is strong
→ possible underrated edge

source or target salience in [high, critical] and verdict in [review, reject]
→ high-value knowledge review

relation_precision < 0.55 and semantic_relatedness >= 0.75
→ relation type may be wrong, not the link itself
```

Claude 출력도 remote evaluator와 같은 schema를 사용한다. Agent는 `generated_by: evaluator_claude`만 추가한다.

### 8.5 Evaluation Events for Visualization

Evaluator의 평가 과정은 visualizer에서 볼 수 있도록 두 경로로 전달한다.

1. Live topic: evaluator process가 local TCP/IP event bus를 열고 Server-Sent Events로 publish한다.
2. Replay log: 같은 event를 `_Agent/Graph/evaluation_events.jsonl`에 append한다.

Event bus는 ROS의 topic/service 구조를 단순 모사한다.

```text
topic/service base: http://127.0.0.1:8765
topic:   GET /events   # live SSE stream
service: GET /state    # latest event snapshot
service: GET /health   # liveness check
```

예:

```json
{"event": "select_source", "source": "A.md", "progress": 0.05}
{"event": "scan_candidate", "source": "A.md", "target": "B.md", "progress": 0.20}
{"event": "evaluate_relation", "source": "A.md", "target": "B.md", "relation": "supports", "progress": 0.45}
{"event": "score_edge", "source": "A.md", "target": "B.md", "overall_quality": 0.76, "progress": 0.80}
{"event": "finalize_edge", "source": "A.md", "target": "B.md", "verdict": "keep", "progress": 1.0}
```

Visualizer 동작:

- 현재 evaluator가 보는 source node를 밝게 표시
- 평가 중인 target node를 pulse로 표시
- 평가 중인 link를 scan beam처럼 강조
- 평가 완료된 link는 `overall_quality`에 따라 색/투명도 변경
- live mode에서는 event bus를 구독해 즉시 반영
- replay mode에서는 `evaluation_events.jsonl`을 나중에 재생

이 기능은 evaluator가 digital brain을 훑고 평가하는 과정을 보여주는 layer다. Graph 자체를 수정하는 기능이 아니다.

## 9. Implementation Order

```text
S001. Add SemanticLink and LinkCandidate data models
S002. Add NoteRepresentation extractor
S003. Add CandidateRetriever using metadata and tags
S004. Add graph neighbor and recency retrievers
S005. Add optional embedding retriever interface
S006. Add Linker LLM prompt and strict output parser
S007. Add link validation and threshold policy
S008. Add semantic_edges.jsonl append writer
S009. Add knowledge_graph.json snapshot writer
S010. Add graph export schema for external visualization tool
S011. Add optional frontmatter semantic_links writer
S012. Add optional body ## 관련 노트 section writer
S013. Add link candidate note workflow
S014. Add link feedback storage and apply command
S015. Add CLI command link-notes
S016. Add review-links dashboard command
S017. Add tests and README/helper documentation
S018. Add visualizer current settings save/load/reset/export/import
S019. Add link evaluation data model and JSONL writer
S020. Add deterministic link pre-evaluation
S021. Add remote LLM link evaluator prompt and parser as the default evaluator path
S022. Add Claude escalation for suspicious/high-value evaluations
S023. Add evaluation_events.jsonl event writer
S024. Add visualizer evaluation layer live/replay mode
S025. Add graph snapshot evaluation metadata merge
```

## 10. Tests Required

- candidate retrieval by metadata
- candidate retrieval by tag overlap
- candidate retrieval excludes raw notes
- candidate retrieval excludes sensitive notes
- graph neighbor candidate retrieval
- recency candidate retrieval
- Linker LLM output validation
- invalid relation rejection
- auto-link threshold behavior
- candidate-link threshold behavior
- graph-only weak edge behavior
- duplicate edge prevention
- frontmatter `semantic_links` update
- body `## 관련 노트` update
- `semantic_edges.jsonl` append
- `knowledge_graph.json` snapshot generation
- graph export contains visualization fields
- graph export excludes raw/sensitive nodes by default
- `--dry-run` writes nothing
- feedback reject prevents re-suggestion
- Obsidian dashboard note generation
- visualizer current settings save/load/reset
- visualizer settings JSON export/import validation
- deterministic evaluator flags suspicious links
- LLM evaluator output validation
- evaluation score threshold behavior
- Claude evaluator escalation conditions
- evaluation_events.jsonl append
- knowledge_graph.json includes optional evaluation metadata
- visualizer evaluation layer renders evaluated edge styles

## 11. Definition of Done

```bash
secondbrain-agent link-notes --dry-run --limit 5
```

위 명령은 파일을 수정하지 않고 links, relation, confidence, action을 보여줘야 한다.

`linker.write_obsidian: true`로 설정한 뒤 `link-notes`를 실행하면 다음을 생성해야 한다.

```text
- _Agent/Graph/semantic_edges.jsonl entries
- _Agent/Graph/knowledge_graph.json snapshot
- graph export fields needed by the external visualization tool
- optional high-confidence links in source note semantic_links frontmatter
- optional source note ## 관련 노트 section updates
- optional 00_Inbox/Link_Candidates notes only when `linker.candidates.enabled: true`
```

```bash
secondbrain-agent review-links
```

위 명령은 pending link candidates와 recent semantic links를 Obsidian dashboard로 보여줘야 한다.

```bash
secondbrain-agent evaluate-links --dry-run --limit 20
```

위 명령은 기본적으로 configured evaluator LLM을 호출하고, note를 수정하지 않은 채 edge별 evaluation score, verdict, rationale을 보여줘야 한다.

```bash
secondbrain-agent evaluate-links --dry-run --limit 20 --no-llm
```

위 명령은 LLM 없이 deterministic-only 평가를 수행해야 한다.

`evaluate-links`를 실행하면 다음을 생성할 수 있어야 한다.

```text
- _Agent/Graph/link_evaluations.jsonl
- _Agent/Graph/evaluation_events.jsonl
- optional evaluation metadata in _Agent/Graph/knowledge_graph.json
```

Visualizer는 current settings를 저장/복원할 수 있어야 하며, evaluation layer를 통해 평가 중인 node/link와 평가 결과를 보여줘야 한다.

## 12. 구현 원칙

- Remote LLM은 factual extraction과 compression에 집중한다.
- Claude는 governance와 linking strategy에 집중한다.
- Classifier는 note-to-note link를 직접 만들지 않는다.
- Linker는 Project/Area classification을 중복하지 않는다.
- Raw note link는 audit trail로 유지하되 semantic edge로 취급하지 않는다.
- 별도 graph visualization tool을 primary 시각화 대상으로 삼는다.
- Obsidian Graph View는 optional curated projection으로만 사용한다.
- `_Agent/Graph`에는 weak/candidate/graph-only edge까지 보존하고, visualization에 필요한 node/edge metadata를 포함한다.
- 모든 자동 결정은 confidence와 rationale을 기록한다.
- 사용자가 approve/reject/correct할 수 있는 review flow를 유지한다.
- Evaluator 결과는 note frontmatter/body에 쓰지 않고 graph layer에만 저장한다.
- Link confidence와 evaluation quality는 별도 값으로 유지한다.
- Visualizer current settings는 graph data와 분리하고 local/session profile로 관리한다.
- Evaluator는 기본적으로 LLM을 사용하며, deterministic precheck는 LLM 입력과 fallback audit으로 사용한다.
- Evaluator 설정은 `evaluator:` config block에서 관리하고, `evaluator.llm`이 없으면 top-level `llm` 설정을 상속한다.
