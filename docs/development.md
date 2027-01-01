# 구조와 유지보수

[위키 홈](README.md) · [설계 배경](background.md) · [웹 서비스](monitor.md) · [파이프라인 편집](editor.md)

## 변경할 곳 찾기

| 대상 | 모듈 |
|---|---|
| 명령행 옵션과 실행 설정 | [cli.py](../src/vlm_curator/cli.py), [config.py](../src/vlm_curator/config.py), [local.toml](../configs/local.toml) |
| 데이터셋 생성, 상태, 분할 중복 검사 | [datasets](../src/vlm_curator/datasets), [작업 공간 테스트](../tests/test_datasets.py) |
| 최적화 계획, 후보 선택, 버전 관리 | [engine.py](../src/vlm_curator/optimizer/engine.py), [search.py](../src/vlm_curator/optimizer/search.py), [registry.py](../src/vlm_curator/optimizer/registry.py) |
| 평가 척도와 제안 검증 | [evaluators](../src/vlm_curator/optimizer/evaluators), [strategies](../src/vlm_curator/optimizer/strategies), [통합 테스트](../tests/test_optimizer.py) |
| 입력 데이터 규격과 이미지 처리 | [models.py](../src/vlm_curator/models.py), [media.py](../src/vlm_curator/pipeline/media.py) |
| 샘플별 작업 배정과 중복, 분할 충돌 검사 | [manifest.py](../src/vlm_curator/pipeline/manifest.py) |
| 프롬프트, 모델 응답 형식과 정답 비교 | [prompts/v1](../src/vlm_curator/prompts/v1), [recipe.py](../src/vlm_curator/recipe.py) |
| 조건부 입력 분리, 노출 검사와 필수 사실 대조 | [prompts/reference](../src/vlm_curator/prompts/reference), [conditioning.py](../src/vlm_curator/conditioning.py), [검증 테스트](../tests/test_conditioned.py) |
| 그래프와 노드별 입력 | [연결 규칙](../src/vlm_curator/workflow.py), [모델 설정](../src/vlm_curator/model_settings.py), [요청 생성](../src/vlm_curator/pipeline/node_requests.py) |
| 구간별 롤아웃 | [입출력 구간 실행](../src/vlm_curator/pipeline/rollout.py), [출력 채점](../src/vlm_curator/pipeline/scoring.py), [설정 편집기](../web/src/RolloutEditor.tsx), [통합 테스트](../tests/test_rollout_runtime.py), [브라우저 테스트](../web/tests/rollout.spec.ts) |
| 후보 생성·검수 순서 | [inference.py](../src/vlm_curator/pipeline/inference.py), [그래프 검증 테스트](../tests/test_workflow_schema.py), [실행 테스트](../tests/test_workflow_runner.py) |
| 캔버스와 연결 편집 | [화면](../web/src/Flow.tsx), [연결 조작](../web/src/workflow.ts), [도구](../web/src/workflow-tools.tsx), [브라우저 테스트](../web/tests/workflow.spec.ts) |
| 출력 언어·분량·기술 용어 검사 | [profiles.py](../src/vlm_curator/profiles.py), [공통 프롬프트](../src/vlm_curator/prompts/profile.txt), [통합 테스트](../tests/test_profile_pipeline.py) |
| 모델 호출과 노드별 설정 | [OpenAI 호환](../src/vlm_curator/backend.py), [Codex](../src/vlm_curator/codex.py), [NVIDIA](../src/vlm_curator/nvidia.py), [노드 설정 테스트](../tests/test_node_models.py) |
| 모니터링과 웹 실행 제어 | [단계 기록](../src/vlm_curator/pipeline/telemetry.py), [HTTP API](../src/vlm_curator/monitor/app.py), [실행 제어](../src/vlm_curator/monitor/controller.py), [프런트엔드](../web/src) |
| 노드 편집과 버전 전환 | [편집기](../web/src/PipelineEditor.tsx), [입력 항목](../web/src/node), [초안 검증](../src/vlm_curator/monitor/recipes.py), [버전 테스트](../tests/test_recipe_versions.py) |
| 단일 샘플 비교 | [테스트 제어](../src/vlm_curator/monitor/editor.py), [실행과 비교](../src/vlm_curator/monitor/trials.py), [HTTP 테스트](../tests/test_monitor_editor.py) |
| 노드 디버깅 | [실행 범위와 기록](../src/vlm_curator/pipeline/debug.py), [입력 선택과 실행](../src/vlm_curator/monitor/debugger.py), [캐시](../src/vlm_curator/monitor/debug_cache.py), [API 테스트](../tests/test_monitor_debug.py), [웹 테스트](../web/tests/debug.spec.ts) |
| 동시성, 재개와 체크포인트 | [runner.py](../src/vlm_curator/pipeline/runner.py), [store.py](../src/vlm_curator/pipeline/store.py) |
| 학습 형식과 통계 | [export.py](../src/vlm_curator/pipeline/export.py), [compare.py](../src/vlm_curator/compare.py) |

## 처리 규칙

`pipeline.workflow`가 없으면 `default_workflow()`가 해당 데이터셋의 기본 경로 하나를 만든다. `Workflow.paths()`는 입력에서 연결선을 따라가며 순서를 결정한다. 화면 좌표와 배열 순서는 실행에 영향을 주지 않는다.

`job_for_sample`은 원본 이미지 순서를 유지하고, 데이터셋 종류와 샘플에 맞는 생성 유형 하나와 프로필 하나를 선택한다. 중복 제거 후 SQLite에 `sample_id`별 작업을 최대 한 건 등록한다. 웹 테스트와 본 실행은 같은 선택 규칙을 공유한다.

`Generator.run`이 경로를 한 번 순회한다. 요청은 `NodeInputs`에서 구성한다. `Sections`는 지정한 구간에 진입할 때 같은 상태에서 후보를 독립적으로 생성하고, 출력 루브릭으로 선택한 상태 하나만 다음 단계로 전달한다. `rollout_ranges`에 구간별 비교 결과가 남는다. 명시적으로 저장한 그래프의 `nodes` 배열에는 중간 결과가 남는다. 최상위 `candidate`는 마지막 후보를 가리킨다. 다듬기에서 문장이 바뀌면 최상위 검수 결과를 비운다.

1. 한 작업은 순서가 고정된 이미지 목록을 갖는다. 작업을 시작할 때 로컬 이미지 해시를 다시 대조한다. 생성과 검수는 같은 이미지 입력을 사용한다.
2. 풀이 후보는 `answerable`, `evidence`, `explanation`, `answer`를 반환한다. 각 근거는 `image_index`를 1부터 사용한다. 필요한 이미지가 빠졌거나 답할 수 없거나 설명이 비어 있으면 후보를 기각한다.
3. 정답과 별칭은 유니코드 및 공백을 정규화한다. 서술형 답은 대소문자를 무시하고 비교한다. 객관식은 `A`와 `(A)`를 같은 선택지로 본다. 숫자는 Decimal로 비교한다. 단위 환산이나 자유 서술문 의미 판정은 수행하지 않는다. `mW`와 `MW`는 다른 단위다.
4. 검수 모델은 `visual`, `logic`, `coverage`를 모두 참으로 판정해야 한다. `reason`은 검수용이다. [조건부 생성](conditioned.md)에서는 `standalone`도 통과해야 한다. 조건부 캡션은 추가로 `judge_conditions`에서 사실, 위치, 캡션 인용을 대조한다.
5. 전체 실행에서는 주 스레드만 SQLite에 결과를 쓴다. 처리 중에는 작업 목록을 일정 개수씩 읽고, 출력 시에도 한 행씩 순회한다. 학습 파일에는 채택된 풀이와 답 또는 캡션이 들어간다. 단답형은 답만 내보낸다. 검수 사유와 개별 후보의 내부 필드는 감사 파일에 남긴다.
6. 웹 샘플 테스트도 같은 `Generator`로 생성·검수하고 `training_row`로 출력 문장을 만든다. 테스트에서는 체크포인트를 읽기 전용으로 열며, 반려된 후보도 비교할 수 있다. 테스트 결과는 서버 메모리에만 남는다.
7. [노드 디버깅](editor.md#노드-디버깅)은 데이터셋의 `/debug/inspect`에서 서버가 샘플과 노드 입력을 확인한다. `/debug/pin`으로 고정하고 `/debug`에 실행을 요청한다. 세 요청 모두 POST다. 클라이언트는 샘플 식별자와 서버가 발급한 키를 보내며 중간 후보를 직접 보내지 않는다. 상태 조회는 `GET /debug/{id}`, 중지는 `POST /debug/{id}/stop`을 사용한다. 추가 모델 연동 시 공급자가 제공한 사용량만 `record_usage`에 전달한다.

## 새 모델 연결

`Backend.generate(Request) -> dict`를 구현하고 [설정 스키마](../src/vlm_curator/config.py)와 [runner.py](../src/vlm_curator/pipeline/runner.py)의 `_provider`에 연결한다. `open_backend`는 기본 클라이언트와 노드별 클라이언트를 열고 `Request.operation`으로 호출 대상을 고른다.

`Request`에는 역할, 작업 이름, 렌더링된 프롬프트, 순서 있는 이미지, 응답 스키마, 선택적인 `reasoning_effort`가 있다. 역할별로 허용된 데이터만 전달하도록 정답을 담은 `Sample` 전체를 넘기지 않는다. 요청 하나에서 별도 병렬 처리를 시작하면 동시성 상한이 깨질 수 있다. 로그에 원본 HTTP 본문과 인증 값을 기록하지 않는다.

`BackendError`는 개별 작업 실패로 저장된다. `EndpointError`가 발생하면 해당 실행에서 새 작업 배정도 멈춘다. 모의 백엔드를 주입하는 [오프라인 예제](../examples/offline.py)를 참고한다.

## 최적화 전략 추가

[자동 최적화](optimizer.md)의 `propose` 요청에는 이미지가 없다. 새 제안 방식은 [Proposer](../src/vlm_curator/optimizer/search.py)의 호출 규약에 맞춰 `Experiment.execute(proposer=...)`에 전달한다. 제안 요청에 검수 사유 원문이나 비공개 입력을 넣지 않는다. 전달받은 백엔드로 모델을 호출해야 예산에 반영된다. 외부 탐색 도구와 연결해도 채점과 버전 등록 조건은 유지한다.

## 테스트와 배포

```sh
uv run --extra monitor pytest -q
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run --extra designer pytest -q tests/test_nvidia.py
npm --prefix web ci
npm --prefix web run build
uv build --wheel
```

[통합 테스트](../tests/test_pipeline.py)는 첫 10개 요청을 모두 모은 뒤 진행하도록 만들어 실제 동시성을 검사한다. [HTTP 테스트](../tests/test_backend.py)는 모델 응답과 네트워크 장애를 모의한다. 선택 패키지가 없거나 운영체제가 맞지 않으면 해당 테스트를 건너뛴다.

웹 UI를 wheel에 포함하려면 `uv build --wheel` 전에 npm 빌드를 마친다. [브라우저 테스트](monitor.md#5-개발-및-검증)는 격리된 데모에서 실행한다.

## 호환성 관리

- 웹에서 직접 저장한 버전은 원본 템플릿과 편집 가능한 설정의 무결성을 검사한다. 실행 체크포인트는 실제 적용된 템플릿과 생성 설정, 입력의 해시를 확인한다. 동시 작업 수처럼 [재개 시 바꿀 수 있는 설정](operations.md#중단과-재개)은 실행 해시에서 제외한다.
- 캡션 체크포인트 형식 5는 두 장을 한 작업으로 처리한다. 이전 형식의 캡션 체크포인트는 보관하고 새 출력 폴더에서 실행한다.
- Python 코드의 채택 정책, 출력 형식, 작업 키 계산을 바꾸면 `store.initialize`의 `format`도 검토한다. 기존 실행과 호환되지 않으면 해당 버전을 올리고 새 출력 폴더를 사용한다.
- 의존성 변경 시 `uv.lock`과 `web/package-lock.json`을 함께 확인한다. 실제 문서·이미지와 결과물은 Git에서 제외한 `data/`와 `runs/`에 보관한다.
