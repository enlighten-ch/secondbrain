---
title: Camera Activity Classification Remote Server Plan
type: development-plan
status: draft
created: 2026-07-04
tags:
  - secondbrain
  - context-kernel
  - camera
  - activity-classification
  - vlm
  - ollama
  - claude
  - remote-server
  - privacy
---

# Camera Activity Classification Remote Server Plan

## 1. 목표

연결된 camera image를 분석하여 사용자가 현재 어떤 행동을 하고 있는지 분류하는 `Camera Activity Classifier`를 추가한다.

이 기능은 사용자를 감시하기 위한 영상 저장 시스템이 아니라, Secondbrain의 `Context Kernel`이 현재 작업 맥락을 더 정확히 이해하도록 돕는 보조 신호다. 예를 들어 사용자가 코딩 중인지, 회의 중인지, 자리를 비웠는지, 독서/필기 중인지, 휴식 중인지 같은 상태를 짧은 evidence로 변환해 `current_context.json`, `activity_events.jsonl`, `context_episodes.jsonl`에 반영한다.

초기 구현은 VLM, 즉 Vision Language Model provider abstraction을 두고, 현재 Secondbrain이 이미 사용하는 remote LLM 설정을 우선 재사용한다. 현재 `llm.provider: openai_compatible`, `llm.base_url`, `llm.model: mistral-small3.2...` 형태의 remote Mistral 설정이 image input을 받을 수 있으므로, `camera-classify-once`는 별도 camera provider 설정 없이 이 endpoint에 image를 함께 전송한다.

다만 모든 행동 분류 단계가 VLM을 필요로 하는 것은 아니다. `camera가 연결되어 있는지`, `camera가 다른 프로세스에서 사용 중인지`, `keyboard/mouse activity가 있는지`, `AFK인지`, `active app/window가 무엇인지` 같은 pre-classification gate는 기존 local signal만으로 처리할 수 있다. VLM은 sampled camera image를 실제로 보고 `reading`, `writing`, `meeting`, `away`, `phone_use` 같은 semantic activity를 판단해야 할 때만 호출한다.

Mistral 공식 문서 기준 vision-capable model은 Chat Completions API로 image input을 처리할 수 있다. OpenAI-compatible vision endpoint는 일반적으로 `messages[].content`에 text block과 `image_url` block을 함께 넣는 형태를 쓴다. Anthropic Claude, Ollama, llama.cpp 같은 실행 경로도 유지할 수 있으므로, 구현은 특정 provider 전용이 아니라 `CameraVLMProvider` contract 위에 얹는다.

참고:

- Anthropic Vision docs: https://platform.claude.com/docs/en/build-with-claude/vision
- Anthropic Messages API docs: https://platform.claude.com/docs/en/build-with-claude/working-with-messages
- Mistral Vision docs: https://docs.mistral.ai/studio-api/conversations/vision
- Ollama Vision models: https://ollama.com/blog/vision-models
- Ollama Vision API: https://docs.ollama.com/capabilities/vision
- llama.cpp multimodal docs: https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md

## 2. 비목표

초기 버전에서 하지 않을 것:

- raw camera video 녹화
- continuous streaming video 분석
- 얼굴 식별, 신원 추정, 감정 추정, 나이/성별/인종 추정
- 타인 감시 목적의 multi-person tracking
- webcam 이미지를 Obsidian final permanent note에 자동 삽입
- API key 하드코딩
- 사용자가 pause한 상태에서 frame capture 또는 upload 지속
- configured project directory와 configured Obsidian directory 밖에 산출물 기록

분류 대상은 identity가 아니라 activity다. 사람이 화면에 보이더라도 “누구인가”가 아니라 “현재 작업 상태가 무엇인가”만 판단한다.

## 3. 기존 코드와의 연결점

현재 `Context Kernel`에는 camera collector의 설정과 device status event가 이미 존재한다.

- `config.example.yaml`
  - `context_kernel.collectors.camera.enabled`
  - `context_kernel.collectors.camera.store_image`
  - `context_kernel.collectors.camera.store_ocr_summary`
- `src/secondbrain_agent/context_kernel.py`
  - `ContextKernelConfig.camera_enabled`
  - `ContextKernelConfig.camera_store_image`
  - `collect_camera_status(config)`
  - camera source summary path
- `src/secondbrain_agent/llm.py`
  - `AnthropicProvider`는 이미 존재하지만 현재 `LLMProvider.complete(prompt: str)`는 text-only contract다.

따라서 신규 개발은 완전한 별도 앱이 아니라 다음 확장으로 본다.

```text
local camera collector
  -> local pre-classification gate
  -> sampled image frame only when needed
  -> current remote LLM / VLM classification
  -> activity event JSON
  -> Context Kernel encode_current_context
  -> Secondbrain recall / status / browser
```

## 4. 권장 아키텍처

### 4.1 Local collector

로컬 머신에서 camera frame을 직접 캡처한다. 단, 기본 정책은 매우 보수적으로 둔다.

- `camera.image_analysis.enabled: false` 기본값
- 사용자가 명시적으로 켜야 동작
- `context off` 상태에서는 즉시 중지
- AFK 또는 excluded app/domain/path 상태에서는 capture 생략 가능
- 고정 주기가 아니라 event-aware sampling 사용

초기 샘플링 정책:

```yaml
context_kernel:
  collectors:
    camera:
      enabled: true
      image_analysis:
        enabled: false
        remote_url: "http://127.0.0.1:8790"
        sample_interval_seconds: 30
        min_interval_seconds: 10
        max_frames_per_hour: 120
        resize_width: 640
        jpeg_quality: 70
        store_image: false
        raw_image_buffer_seconds: 0
        send_when_afk: false
```

collector 책임:

- camera device status 확인
- local signal 기반 pre-classification gate 실행
- frame capture
- resize/compress
- optional local blur/redaction preprocessing
- request idempotency key 생성
- remote server로 image bytes 전송
- 응답을 `ActivityEvent(source="camera", event_type="activity_classification")`로 저장

### 4.2 VLM 필요성 검토

행동 분류 pipeline은 세 단계로 나눈다.

#### 4.2.1 Stage A: VLM 불필요

다음 판단은 Claude API, Ollama VLM 같은 Vision Language Model 없이 처리한다.

- camera device present/busy
- user AFK 여부
- keyboard/mouse activity 존재
- active app/window 기반의 rough activity
- microphone/camera가 회의 앱에서 사용 중인지 여부
- 최근 `screen_text`, `typing_summary`, `active_file` 기반 context confidence
- capture/upload를 해도 되는 privacy gate

이 단계의 출력은 `camera_precheck` event로 남길 수 있다.

```json
{
  "source": "camera",
  "event_type": "camera_precheck",
  "camera_present": true,
  "camera_busy": false,
  "capture_allowed": false,
  "reason": "context already confident from keyboard/screen signals"
}
```

이 단계만으로도 `away`, `active_desktop`, `likely_meeting`, `coding_from_app_signal` 같은 coarse activity는 추정할 수 있다. 따라서 VLM 호출은 default path가 아니라 escalation path로 둔다.

#### 4.2.2 Stage B: VLM 선택적

다음 조건에서는 VLM 호출을 생략하거나 낮은 빈도로만 호출한다.

- active app/window와 typing/screen evidence만으로 confidence가 충분함
- 최근 camera classification 결과와 상태가 변하지 않음
- 사용자가 AFK이고 `send_when_afk=false`
- excluded app/domain/path가 활성화됨
- rate limit 또는 daily budget에 도달함
- image hash가 직전 frame과 거의 동일함

권장 호출 조건:

```text
call VLM only if:
  image_analysis.enabled == true
  and logging_allowed == true
  and capture_allowed_by_privacy == true
  and context_confidence < camera_escalation_threshold
  and state_changed_since_last_camera_result == true
  and rate_limit_allows == true
```

#### 4.2.3 Stage C: VLM 필요

다음 요구사항을 만족하려면 Claude API, Ollama vision model, llama.cpp multimodal server 같은 Vision Language Model이 필요하다.

- image 안의 scene/object/posture를 보고 semantic activity를 판단
- `reading` vs `writing` vs `phone_use` vs `paper_note_taking` 구분
- camera image와 active app hint가 충돌할 때 visual evidence로 보정
- non-sensitive visual summary 생성
- multiple people / sensitive scene 같은 safety 판단

전통적인 computer vision이나 작은 detector로 일부 대체할 수는 있지만, 그것만으로는 `책상 앞에 앉아 있음` 이상의 의미 분류가 약하다. 이 프로젝트의 제약은 local LLM을 요구하지 않는 것이지, local VLM을 금지하는 것이 아니다. 따라서 “camera image 자체를 이해하는 semantic classification”은 VLM으로 구현한다. Claude vision은 기본 cloud provider이고, Ollama/llama.cpp는 교체 가능한 local 또는 remote VLM 실행 경로다. 반대로 “VLM을 호출할지 말지 결정하는 gate”는 반드시 local/rule-based로 구현한다.

이 결론에 따라 MVP vertical slice는 다음 순서가 맞다.

```text
local precheck without VLM
  -> only if needed, capture one frame
  -> configured VLM classification
  -> validated compact camera event
```

### 4.3 Remote server

현재 구현은 별도 remote camera server를 먼저 두지 않는다. `secondbrain-agent camera-classify-once`가 기존 `llm` 설정의 remote OpenAI-compatible endpoint로 image를 직접 전송한다.

연속 모니터링은 `secondbrain-agent camera-monitor`가 담당한다. 이 명령은 로컬 HTTP UI를 열고, 최신 camera frame을 `/frame.jpg`로 제공하며, VLM 분류 결과를 `/state.json`으로 제공한다. 브라우저 화면은 최신 frame을 계속 갱신하고 하단 overlay에 `primary_label`, confidence, non-sensitive summary를 표시한다. 프레임 캡처 루프와 VLM 분류 루프는 분리한다. VLM 요청이 몇 초 동안 blocking되어도 최신 frame 갱신은 계속되어야 한다.

VLM 요청은 최신 frame을 primary evidence로 보내되, 최근 VLM 분석 결과를 temporal context로 함께 보낼 수 있다. raw video를 장기 저장하거나 모든 frame을 전송하는 대신, 직전 분석 결과들의 label/confidence/summary만 prompt에 포함한다. 단, low-confidence 결과를 오래 유지하면 잘못된 label이 다음 판단을 오염시킬 수 있으므로 confidence가 낮을수록 history를 줄이거나 비운다.

Adaptive context window:

```text
no previous result       -> 0s
last confidence >= 0.65  -> 30s, usable recent results only
0.45 <= confidence < .65 -> 15s, usable recent results only
confidence < 0.45       -> 0s, reset previous VLM history
```

이전 VLM 결과는 최신 frame 판단을 안정화하기 위한 보조 정보다. 최신 frame이 이전 결과와 명확히 충돌하면 최신 frame을 우선한다. `unknown` 또는 confidence 0.45 미만의 이전 결과는 prompt history에서 제외한다.

Camera monitor와 Context Kernel의 통신 수단:

```text
camera-monitor
  -> activity_events.jsonl
     source=camera
     event_type=activity_classification
     raw image 없음
  -> current_context.json refresh

Context Kernel / recent events
  -> camera-monitor UI state only
     active_app
     window_title
     active_project
     active_area
     active_task
     typing_summary
     screen_text_summary
     current_context_summary
     context_judgement
       activity_type
       active_project
       active_area
       active_task
       confidence
       importance_score
       encoder
       evidence_sources
       summary
     previous VLM results
```

즉 별도 IPC나 socket protocol을 먼저 만들지 않고, MVP는 이미 있는 Context Kernel storage를 통신면으로 사용한다. monitor가 쓴 compact camera event는 Context Kernel이 읽고, Context Kernel이 window와 typing 기반으로 정리한 project / area / task / active window / typing / screen summary는 monitor UI state에만 반영한다.

camera monitor UI는 Context Kernel hint를 함께 표시한다. 특히 `context_judgement`는 화면 우측 상단의 고정 `Context Kernel Judgement` 패널로 분리해 activity/project/area/task/confidence/importance/encoder/evidence/summary를 명확하게 보여준다. 이 judgement는 별도 context hint loop에서 UI state에 반영하며, VLM classification loop는 Context Kernel hint 수집을 기다리지 않는다. 따라서 remote VLM 응답이 느리거나 실패해도 Context Kernel의 현재 판단은 UI에서 확인할 수 있고, 반대로 Context Kernel hint 수집이 느려도 영상 분석 루프를 막지 않는다. 하단의 `Injected Context`는 UI가 받은 전체 Context Kernel hint JSON을 디버깅용으로 표시한다.

중요: VLM 영상 분석 prompt에는 Context Kernel의 semantic judgement, active project/area/task, active window, typing summary, screen text summary를 넣지 않는다. VLM은 최신 frame과 usable previous VLM result만 보고 독립적으로 image activity를 판단한다. Context Kernel과 VLM이 서로의 의미 판단을 prompt로 되먹임하면 상태 업데이트가 느려지고 잘못된 activity label이 고착될 수 있기 때문이다.

후속으로 camera activity task 전용 remote server가 필요하면 다음 API를 추가한다.

```text
POST /v1/camera/activity-classifications
GET  /v1/camera/activity-classifications/{request_id}
GET  /health
```

remote server 책임:

- request authentication
- request size/rate limit
- image validation
- duplicate request id 처리
- configured VLM provider 호출
- JSON response validation
- result cache 저장
- raw image 즉시 폐기
- audit log에는 image hash, timestamp, model, latency, classification만 기록

server는 raw image를 장기 저장하지 않는다. debug mode에서도 TTL이 명시된 임시 buffer만 허용한다.

### 4.4 VLM provider client

현재 `AnthropicProvider.complete(prompt: str)`와 `OpenAICompatibleProvider.complete(prompt: str)`는 텍스트만 받을 수 있으므로 image block을 다루기 어렵다. 두 가지 선택지가 있다.

권장안:

- `CameraVLMProvider` protocol을 새로 만든다.
- `ClaudeVisionProvider`, `OllamaVisionProvider`, `OpenAICompatibleVisionProvider`를 provider 구현체로 둔다.
- camera activity task 전용 method를 둔다.

예:

```python
class CameraVLMProvider(Protocol):
    def classify_activity(self, image: ImageInput, prompt: str) -> str:
        ...
```

또는 더 task-specific하게:

```python
class CameraActivityClassifier:
    def classify(self, frame: CameraFrame, context: CameraContext) -> CameraActivityResult:
        ...
```

초기 구현은 후자가 낫다. 이미지 task는 응답 schema, safety policy, retry, idempotency가 일반 summary/classifier와 다르기 때문이다.

### 4.5 VLM 실행 pipeline 검토

Ollama처럼 LLM을 쉽게 설치하고 호출하는 도구는 Vision Language Model에도 있다. 이 프로젝트에서는 provider를 다음 우선순위로 지원한다.

1. Claude vision provider
   - 장점: 설치가 거의 없고 품질 기준 provider로 쓰기 좋다.
   - 단점: webcam image가 외부 API로 전송되므로 privacy gate가 중요하다.
   - 용도: MVP baseline, local VLM 품질 평가 기준.
2. Ollama vision provider
   - Ollama는 vision model을 지원한다. 공식 예시에는 `llava:7b`, `llava:13b`, `llava:34b` 실행이 포함된다.
   - Ollama REST API는 vision request에서 base64 image를 `images` 배열로 전달한다.
   - 장점: 설치와 실행이 가장 단순하다. 기존 `OpenAICompatibleProvider` 운영 경험과 잘 맞는다.
   - 단점: model별 image API 형식과 품질 차이가 있으므로 activity schema validation이 필요하다.
   - 용도: 개인 PC나 remote GPU 서버에서 간단히 시작하는 local/private VLM path.
3. llama.cpp multimodal provider
   - llama.cpp는 `libmtmd` 기반 multimodal input을 지원하고, `llama-server`를 OpenAI-compatible `/chat/completions` API로 사용할 수 있다.
   - 장점: GGUF 기반 경량 배포와 CPU/GPU 혼합 운영에 유리하다.
   - 단점: model별 projector/mmproj 준비와 serving 옵션이 Ollama보다 복잡하다.
   - 용도: resource-constrained remote server 또는 reproducible local deployment.
4. OpenAI-compatible vision provider
   - 일부 Vision Language Model server는 OpenAI-compatible image input을 제공한다.
   - 장점: remote GPU server나 다른 serving tool을 같은 adapter로 붙일 수 있다.
   - 단점: 서버마다 image request shape이 다를 수 있으므로 provider별 adapter 검증이 필요하다.
   - 용도: Ollama/llama.cpp 이외의 Vision Language Model server 확장.

권장 적용 방향:

```text
CameraActivityClassifier
  -> CameraVLMProvider protocol
     -> ClaudeVisionProvider
     -> OllamaVisionProvider
     -> OpenAICompatibleVisionProvider
        - llama.cpp server
        - other OpenAI Vision-compatible servers
```

현재 구현은 `provider: openai_compatible_vision`을 기존 `llm` 설정에서 생성한다. 즉 현재 remote Mistral endpoint를 그대로 사용한다. `provider: claude`와 `provider: ollama`는 module-level adapter로 유지하지만, CLI 기본 경로는 별도 camera config가 아니라 `llm` config다.

## 5. 데이터 계약

### 5.1 Request

```json
{
  "request_id": "camera-20260704T120000Z-sha256...",
  "captured_at": "2026-07-04T12:00:00+09:00",
  "source": {
    "device_id": "default",
    "host_id": "local-machine-hash"
  },
  "image": {
    "media_type": "image/jpeg",
    "data_base64": "...",
    "sha256": "..."
  },
  "context_hint": {
    "active_app": "Code",
    "window_title": "context_kernel.py",
    "active_project": "secondbrain",
    "active_area": "context-kernel",
    "active_task": "camera monitor context fusion",
    "current_activity_type": "coding",
    "current_context_confidence": 0.87,
    "current_context_importance": 0.76,
    "current_context_encoder": "rule_based",
    "current_evidence_sources": ["active_window", "typing_context"],
    "context_judgement": {
      "activity_type": "coding",
      "active_project": "secondbrain",
      "active_area": "context-kernel",
      "active_task": "camera monitor context fusion",
      "confidence": 0.87,
      "importance_score": 0.76,
      "encoder": "rule_based",
      "evidence_sources": ["active_window", "typing_context"],
      "summary": "Code에서 camera monitor context fusion 작업 중으로 추정됩니다."
    },
    "afk": false,
    "collection_profile": "full_context"
  },
  "policy": {
    "classify_identity": false,
    "classify_emotion": false,
    "store_image": false,
    "allowed_labels_version": "2026-07-04-v1"
  }
}
```

### 5.2 Response

```json
{
  "request_id": "camera-20260704T120000Z-sha256...",
  "provider": "claude",
  "model": "configured-vision-model",
  "classified_at": "2026-07-04T12:00:02+09:00",
  "activity": {
    "primary_label": "coding",
    "secondary_labels": ["desk_work", "focused_work"],
    "confidence": 0.82,
    "visibility": "person_visible",
    "attention_state": "focused",
    "posture": "seated_at_desk",
    "environment": "desk",
    "rationale": "User appears seated at a desk facing a monitor; context hint indicates Code is active."
  },
  "evidence": {
    "non_sensitive_summary": "Seated desk work with visible monitor use.",
    "objects": ["desk", "monitor", "keyboard"],
    "excluded_observations": ["identity", "emotion", "demographics"]
  },
  "safety": {
    "contains_multiple_people": false,
    "sensitive_scene": false,
    "should_store": false,
    "should_use_for_context": true
  }
}
```

### 5.3 Context Kernel event

로컬 저장 event는 raw image 없이 축약된 결과만 남긴다.

```json
{
  "timestamp": "2026-07-04T12:00:02+09:00",
  "source": "camera",
  "event_type": "activity_classification",
  "request_id": "camera-20260704T120000Z-sha256...",
  "primary_label": "coding",
  "secondary_labels": ["desk_work", "focused_work"],
  "confidence": 0.82,
  "attention_state": "focused",
  "non_sensitive_summary": "Seated desk work with visible monitor use.",
  "image_sha256": "sha256...",
  "memory_tier": "activity_event"
}
```

## 6. Label taxonomy

초기 label은 너무 세밀하게 만들지 않는다. camera image는 ambiguity가 크므로 high-level activity를 안정적으로 분류한다.

Primary labels:

- `coding`
- `writing`
- `reading`
- `meeting`
- `browsing`
- `desk_work`
- `away`
- `phone_use`
- `paper_note_taking`
- `eating_or_drinking`
- `break`
- `unknown`

Auxiliary fields:

- `attention_state`: `focused` | `interrupted` | `away` | `unknown`
- `posture`: `seated_at_desk` | `standing` | `away` | `unknown`
- `environment`: `desk` | `meeting_room` | `unknown`
- `visibility`: `person_visible` | `no_person_visible` | `partial` | `unknown`

규칙:

- label은 allowlist 외 값을 버린다.
- confidence가 낮으면 `primary_label: unknown`으로 낮춘다.
- active app/window hint와 camera result가 충돌하면 둘 다 evidence로 남기고 Context Kernel encoder가 결합 판단한다.
- camera 단독으로 Project/Area를 확정하지 않는다.

## 7. Prompt 설계

VLM prompt는 identity와 emotion inference를 금지하고 JSON만 요구한다. Claude, Ollama, llama.cpp 등 어떤 Vision Language Model provider를 쓰더라도 동일한 schema를 요구한다.

핵심 지시:

```text
You classify a user's current activity from a single webcam frame for a private Second Brain context system.

Do not identify the person.
Do not infer age, gender, ethnicity, health, emotion, or sensitive attributes.
Do not describe private text visible in the image unless it is necessary and non-sensitive.
Classify only observable activity and context.
Use the latest frame as the primary evidence. Use previous VLM results only as temporal context to stabilize ambiguous activity labels.
If the latest frame clearly contradicts previous results, prefer the latest frame and explain the change.
Do not use Context Kernel semantic judgement, active project, active task, active window, typing summary, or screen text to classify the image.
This visual classification must stay independent; Context Kernel fusion happens after this result is produced.

Return valid JSON using the provided schema.
If the frame is unclear, return primary_label "unknown" with low confidence.
```

VLM prompt에 제공하는 context는 visual classification 독립성을 위해 제한한다.

```text
Visual classification context:
- context_kernel_semantic_judgement: intentionally_not_provided
- active_window_or_typing_hint: intentionally_not_provided
- screen_text_hint: intentionally_not_provided
- previous_vlm_context_window_seconds: 15

Previous VLM activity results:
- 2026-07-04T12:00:00+09:00 label=reading confidence=0.82 summary=...
- 2026-07-04T12:00:05+09:00 label=writing confidence=0.58 summary=...
```

## 8. Privacy / Security 정책

기본 원칙:

- image analysis는 opt-in
- raw frame은 저장하지 않음
- server도 raw frame을 요청 처리 후 폐기
- request/response에는 image hash만 남김
- 모든 API key는 `.env` 또는 환경변수로만 로드
- remote server URL과 API key는 `config.yaml`에 path/reference로만 설정
- local collector는 configured project/vault directory 외부에 산출물을 쓰지 않음
- `context off`는 camera collector와 upload를 모두 중지

remote server 인증:

- MVP: static bearer token from environment variable
- 다음 단계: mTLS 또는 signed request
- request body max size 제한
- per-host rate limit
- duplicate `request_id` replay는 cached result 반환

민감 장면 처리:

- multiple people이 보이면 `should_use_for_context=false`를 기본값으로 둘 수 있다.
- bedroom, medical, banking, private document 상황은 `sensitive_scene=true`로 표시하고 context 반영을 생략한다.
- 회의 중 camera image는 원격으로 보내지 않거나, user가 명시적으로 허용한 경우에만 낮은 빈도로 분석한다.

## 9. Idempotency

idempotency key는 다음 값으로 만든다.

```text
sha256(host_id + device_id + captured_at_bucket + image_sha256 + policy_version)
```

동작:

- 같은 `request_id`가 다시 오면 VLM provider를 재호출하지 않고 기존 result 반환
- 로컬 `activity_events.jsonl`에는 같은 `request_id`를 중복 append하지 않음
- remote result cache TTL은 설정 가능
- raw image는 cache하지 않고 result만 cache

## 10. Remote server 구현 계획

### S001. Server skeleton

- `src/secondbrain_agent/camera_activity_server.py` 또는 별도 package module 추가
- FastAPI 사용 여부 결정
  - 현재 preferred stack에는 FastAPI가 없으므로 MVP는 표준 library HTTP server도 가능
  - 운영 편의상 FastAPI + uvicorn이 더 적합하지만 dependency 추가가 필요함
- `/health`
- `/v1/camera/activity-classifications`
- config/env loader
- bearer token authentication

### S002. VLM provider clients

- `CameraVLMProvider` protocol 추가
- Claude Messages API image block 지원 client 추가
- Ollama vision client 추가
- base64 image 또는 provider별 image request 구성
- timeout/retry
- model/max tokens 설정
- JSON extraction and validation
- unit test에서는 real API 호출 금지, fake client 사용

### S003. Schema and validation

- `CameraActivityRequest`
- `CameraActivityResult`
- `CameraActivityLabel`
- allowlist validation
- confidence clamp
- unknown fallback
- sensitive scene gate

### S004. Local camera collector

- camera device status만 보던 기존 collector에 image sampling option 추가
- OpenCV dependency를 바로 추가할지, OS command backend를 둘지 결정
- MVP 후보:
  - Linux: `fswebcam` 또는 OpenCV
  - cross-platform: OpenCV
- resize/compress
- image hash
- remote call
- response event write

### S005. Context Kernel integration

- `camera.activity_classification` event를 `infer_current_context` evidence로 반영
- desk work / away / meeting 신호를 기존 active app, keyboard/mouse, AFK signal과 결합
- camera confidence가 낮으면 activity decision에 낮은 weight 적용
- `build_llm_context_payload`에 non-sensitive camera summary 추가

### S006. CLI

추가 command:

```bash
secondbrain-agent camera-server --host 127.0.0.1 --port 8790
secondbrain-agent camera-classify-once --device /dev/video0
secondbrain-agent camera-monitor --device /dev/video0
secondbrain-agent context run --with-camera
```

운영 command:

```bash
secondbrain-agent context off
secondbrain-agent context on
```

기존 pause/resume semantics와 일치시킨다.

### S007. Tests

필수 테스트:

- request schema validation
- invalid label fallback
- confidence clamp
- duplicate request id가 VLM client를 재호출하지 않음
- raw image가 result cache에 저장되지 않음
- auth failure
- `store_image=false`일 때 local event에 base64/image path가 없음
- `context off` 상태에서 capture/upload가 발생하지 않음
- camera event가 `encode_current_context`에 반영됨

## 11. Config 초안

```yaml
camera_activity:
  enabled: false
  provider: "claude"  # claude | ollama | openai_compatible_vision
  server:
    enabled: false
    host: "127.0.0.1"
    port: 8790
    auth_token_env: "SECONDBRAIN_CAMERA_SERVER_TOKEN"
    result_cache_path: "_Agent/Context/camera_activity_cache.jsonl"
    result_cache_ttl_hours: 24
    store_raw_images: false
    debug_raw_image_ttl_seconds: 0
  claude:
    api_key_env: "ANTHROPIC_API_KEY"
    model: "configured-claude-vision-model"
    timeout_seconds: 60
    max_output_tokens: 1024
  ollama:
    base_url: "http://127.0.0.1:11434"
    model: "llava:7b"
    timeout_seconds: 120
    max_output_tokens: 512
  openai_compatible_vision:
    base_url: "http://127.0.0.1:8000/v1"
    api_key_env: "CAMERA_VLM_API_KEY"
    model: "configured-vlm"
    timeout_seconds: 120
    max_output_tokens: 512
  labels:
    version: "2026-07-04-v1"
    min_confidence: 0.55
  privacy:
    send_when_afk: false
    suppress_multiple_people: true
    suppress_sensitive_scene: true
    allow_identity_inference: false
    allow_emotion_inference: false
```

`context_kernel.collectors.camera.image_analysis`는 local collector 설정이고, `camera_activity.server`는 remote server 설정이다. 하나로 합치지 않는 편이 좋다. local capture policy와 remote inference service policy의 lifecycle이 다르기 때문이다.

## 12. 운영 배포

MVP 운영 형태:

```text
local secondbrain-agent
  captures one compressed frame occasionally
  sends image_url data URI to configured llm.base_url
  calls configured remote Mistral / OpenAI-compatible VLM
  returns compact JSON

local secondbrain-agent
  writes non-image activity event
  updates current_context.json
```

권장 네트워크 구성:

- 현재 remote Mistral endpoint가 이미 `llm.base_url`로 설정되어 있으면 추가 tunnel/server가 필요 없다.
- 기존 `REMOTE_LLM_API_KEY` 또는 `OPENAI_API_KEY` 환경변수를 그대로 사용한다.
- remote endpoint가 private network에 있으면 기존 remote LLM tunnel을 그대로 사용한다.

### 12.1 현재 remote Mistral 실행 방법

`config.yaml`의 기존 `llm` 설정이 image-capable Mistral endpoint를 가리키면 바로 실행한다.

```yaml
llm:
  provider: "openai_compatible"
  base_url: "http://127.0.0.1:11435/v1"
  model: "mistral-small3.2:24b"
  temperature: 0.2
  timeout_seconds: 300
  max_output_tokens: 2048
```

이미지 파일을 직접 분류:

```bash
secondbrain-agent camera-classify-once --image /tmp/camera-frame.jpg
```

`--image`를 생략하면 `fswebcam`으로 `/dev/video0`에서 한 장 캡처한다.

```bash
secondbrain-agent camera-classify-once
```

다른 camera device:

```bash
secondbrain-agent camera-classify-once --device /dev/video2
```

결과만 보고 Context Kernel event를 쓰지 않으려면:

```bash
secondbrain-agent camera-classify-once --image /tmp/camera-frame.jpg --no-write
```

연속 영상 + VLM 인식 overlay:

```bash
secondbrain-agent camera-monitor
```

실행 후 브라우저에서 다음 주소를 연다.

```text
http://127.0.0.1:8791
```

옵션:

```bash
secondbrain-agent camera-monitor --device /dev/video2
secondbrain-agent camera-monitor --frame-interval 0.5 --classify-interval 3
secondbrain-agent camera-monitor --host 0.0.0.0 --port 8791
secondbrain-agent camera-monitor --no-write
```

동작:

- `/frame.jpg`: 최신 camera frame
- `/state.json`: 최신 VLM classification result
- browser overlay: `primary_label`, confidence, adaptive context window, previous result count, summary, VLM result age, Context Kernel judgement panel, error 상태
- 기본값은 Context Kernel event를 쓰고 `current_context.json`을 갱신한다.
- `--no-write`를 쓰면 시각화만 수행하고 Context Kernel에는 반영하지 않는다.

### 12.2 Ollama Vision Language Model 설정

Ollama는 local/private VLM 실행 경로다. 현재 기본 CLI는 기존 `llm` 설정을 보므로, Ollama를 쓰려면 `llm.provider: ollama`와 vision-capable model을 설정한다.

설치와 model 준비:

```bash
ollama serve
ollama pull llava:7b
```

간단한 확인:

```bash
ollama run llava:7b
```

Secondbrain 설정:

```yaml
llm:
  provider: "ollama"
  base_url: "http://127.0.0.1:11434"
  model: "llava:7b"
  temperature: 0.2
  timeout_seconds: 120
  max_output_tokens: 512
  num_ctx: 4096
```

remote GPU 서버의 Ollama를 사용할 때는 SSH tunnel을 둔다.

```bash
ssh -L 11434:127.0.0.1:11434 user@remote-gpu-host
```

이 경우 local config의 `base_url`은 그대로 `http://127.0.0.1:11434`를 사용한다. remote server 방식으로 운영한다면 local machine은 camera activity server token만 알고, 실제 Ollama endpoint는 remote server 내부에서만 접근하게 둔다.

### 12.3 llama.cpp Vision Language Model 설정

llama.cpp는 GGUF 기반으로 경량 배포가 필요할 때 쓴다. model과 multimodal projector 준비 방식은 model마다 다르므로, MVP에서는 provider contract만 열어두고 기본 구현 대상은 Ollama로 둔다.

권장 방향:

```text
llama-server
  -> OpenAI-compatible vision endpoint
  -> OpenAICompatibleVisionProvider
  -> CameraActivityClassifier
```

설정 초안:

```yaml
camera_activity:
  enabled: true
  provider: "openai_compatible_vision"
  openai_compatible_vision:
    base_url: "http://127.0.0.1:8000/v1"
    api_key_env: "CAMERA_VLM_API_KEY"
    model: "configured-vlm"
    timeout_seconds: 120
    max_output_tokens: 512
```

이 path는 실제 llama.cpp server의 image request shape을 확인한 뒤 adapter test를 추가하고 활성화한다.

## 13. 실패 처리

- VLM timeout: `primary_label=unknown`, `should_use_for_context=false`, retry backoff
- invalid JSON: raw response를 debug log에 저장하지 않고 parse error만 기록
- image too large: local resize 후 재시도, 그래도 실패하면 skip
- auth failure: collector 비활성화하고 error event 기록
- repeated failures: sampling interval 자동 증가

## 14. Acceptance Criteria

MVP가 통과하려면 다음을 만족해야 한다.

- 사용자가 opt-in하지 않으면 image capture가 일어나지 않는다.
- real Claude/Ollama API 없이 fake client로 pytest가 통과한다.
- provider별 vision request는 image input을 실제 image block 또는 image field로 전달한다.
- response는 allowlisted activity schema로 validation된다.
- raw image/base64가 `activity_events.jsonl`, `current_context.json`, `context_episodes.jsonl`에 남지 않는다.
- 같은 request를 반복 실행해도 duplicate event와 duplicate VLM call이 생기지 않는다.
- `context off` 상태에서는 capture와 upload가 모두 중지된다.
- camera classification은 Context Kernel의 보조 evidence로만 쓰이고 Project/Area를 단독 확정하지 않는다.

## 15. 개발 순서

1. `CameraActivityResult` schema와 parser를 만든다.
2. fake VLM client로 classifier unit test를 먼저 작성한다.
3. remote server endpoint와 idempotent result cache를 구현한다.
4. Claude provider와 Ollama provider를 구현한다.
5. local one-shot image classify command를 만든다.
6. Context Kernel event integration을 추가한다.
7. config example과 helper guide를 업데이트한다.
8. end-to-end dry run 문서를 추가한다.

초기 vertical slice는 `camera-classify-once`가 가장 좋다. continuous `context run` 통합은 raw image 정책, rate limit, pause semantics가 검증된 뒤 붙인다.
