# 구조와 유지보수

[위키 홈](README.md) · [프롬프트 실험](prompts.md) · [설계 배경](../multimodal_curation.md)

## 변경할 곳 찾기

| 대상 | 모듈 |
|---|---|
| 명령행 옵션과 실행 설정 | [cli.py](../src/vlm_curator/cli.py), [config.py](../src/vlm_curator/config.py), [local.toml](../configs/local.toml) |
| 데이터셋 생성, 상태, 분할 중복 검사 | [datasets](../src/vlm_curator/datasets), [작업 공간 테스트](../tests/test_datasets.py) |
| 최적화 계획, 후보 선택, 버전 관리 | [engine.py](../src/vlm_curator/optimizer/engine.py), [search.py](../src/vlm_curator/optimizer/search.py), [registry.py](../src/vlm_curator/optimizer/registry.py) |
| 평가 척도와 제안 검증 | [evaluators](../src/vlm_curator/optimizer/evaluators), [strategies](../src/vlm_curator/optimizer/strategies), [통합 테스트](../tests/test_optimizer.py) |
| 입력 데이터 규격과 이미지 처리 | [models.py](../src/vlm_curator/models.py), [media.py](../src/vlm_curator/pipeline/media.py) |
| 작업 분리와 중복, 분할 충돌 검사 | [manifest.py](../src/vlm_curator/pipeline/manifest.py) |
| 프롬프트, 모델 응답 형식과 정답 비교 | [prompts/v1](../src/vlm_curator/prompts/v1), [recipe.py](../src/vlm_curator/recipe.py) |
| 조건부 입력 분리, 노출 검사와 필수 사실 대조 | [prompts/reference](../src/vlm_curator/prompts/reference), [conditioning.py](../src/vlm_curator/conditioning.py), [검증 테스트](../tests/test_conditioned.py) |
| 후보 생성·검수 순서 | [inference.py](../src/vlm_curator/pipeline/inference.py) |
| 출력 언어·분량·기술 용어와 재시도 안내 | [profiles.py](../src/vlm_curator/profiles.py), [공통 프롬프트](../src/vlm_curator/prompts/profile.txt), [통합 테스트](../tests/test_profile_pipeline.py) |
| 모델 전송 방식 | [backend.py](../src/vlm_curator/backend.py), [nvidia.py](../src/vlm_curator/nvidia.py) |
| 모니터링과 웹 실행 제어 | [모니터링 위키](monitor.md), [단계 기록](../src/vlm_curator/pipeline/telemetry.py), [API](../src/vlm_curator/monitor), [프런트엔드](../web/src) |
| 동시성, 재개와 체크포인트 | [runner.py](../src/vlm_curator/pipeline/runner.py), [store.py](../src/vlm_curator/pipeline/store.py) |
| 학습 형식과 통계 | [export.py](../src/vlm_curator/pipeline/export.py), [compare.py](../src/vlm_curator/compare.py) |

## 처리 규칙

1. 한 작업은 순서가 고정된 이미지 목록을 갖는다. 작업을 시작할 때 로컬 이미지 해시를 다시 대조한다. 생성과 검수는 같은 이미지 입력을 사용한다.
2. 풀이 후보는 `answerable`, `evidence`, `explanation`, `answer`를 반환한다. 각 근거는 `image_index`를 1부터 사용한다. 필요한 이미지가 빠졌거나 답할 수 없거나 설명이 비어 있으면 후보를 기각한다.
3. 정답과 별칭은 유니코드 및 공백을 정규화한다. 서술형 답은 대소문자를 무시하고 비교한다. 객관식은 `A`와 `(A)`를 같은 선택지로 본다. 숫자는 Decimal로 비교한다. 단위 환산이나 자유 서술문 의미 판정은 수행하지 않는다. `mW`와 `MW`는 다른 단위다.
4. 검수 모델은 `visual`, `logic`, `coverage`를 모두 참으로 판정해야 한다. `reason`은 검수용이다. [조건부 생성](conditioned.md)에서는 `standalone`도 통과해야 한다. 조건부 캡션은 추가로 `judge_conditions`에서 사실, 위치, 캡션 인용을 대조한다.
5. 작업자가 생성한 결과는 주 스레드만 SQLite에 쓴다. 처리 중에는 작업 목록을 일정 개수씩 읽고, 출력 시에도 한 행씩 순회한다. 학습 파일에는 검증된 설명과 답 또는 캡션만 사용한다. 검수 사유와 개별 후보의 내부 필드는 감사 파일에 남긴다.

## 새 모델 연결

최적화의 `propose` 요청에는 이미지가 없다. 새 제안 방식은 [Proposer](../src/vlm_curator/optimizer/search.py)의 호출 규약에 맞춰 `Experiment.execute(proposer=...)`에 전달한다. 외부 탐색 도구와 연결해도 채점과 버전 등록 조건은 유지한다. 제안 모델을 호출할 때는 전달받은 백엔드를 사용해야 호출 예산에 포함된다. 독립 검수의 원문이나 비공개 입력을 후보 생성에 넣지 않는다.

`Backend.generate(Request) -> dict`를 구현하고 `runner.open_backend`에 등록한다. 정답을 담은 `Sample` 전체를 전달하지 않는다. `Request`에는 역할, 작업 이름, 렌더링된 프롬프트, 순서 있는 이미지, 응답 스키마, 선택적인 `reasoning_effort`가 있다. 요청 하나에서 별도 병렬 처리를 시작하면 동시성 상한이 깨질 수 있다. 로그에 원본 HTTP 본문과 인증 값을 기록하지 않는다.

`BackendError`는 개별 작업 실패로 저장된다. `EndpointError`는 서버 전체에 영향을 주므로 새 작업도 멈춘다. 모의 백엔드를 주입하는 [오프라인 예제](../examples/offline.py)를 참고한다.

## 테스트와 배포

```sh
uv run pytest -q
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run --extra designer pytest -q tests/test_nvidia.py
uv build --wheel
```

[통합 테스트](../tests/test_pipeline.py)는 첫 10개 요청을 모두 모은 뒤 진행하도록 만들어 실제 동시성을 검사한다. 후보 기각, 근거 누락, 이미지 순서, 오류와 중단 후 재개, 프롬프트 변경, 분할 누수, 비교 결과도 확인한다. [HTTP 테스트](../tests/test_backend.py)는 모델 응답과 네트워크 장애를 모의한다. NVIDIA의 선택 패키지가 없거나 운영체제가 맞지 않으면 해당 SDK 테스트만 건너뛴다.

프롬프트 또는 생성 설정이 바뀌면 레시피 해시도 바뀐다. Python 코드에 있는 채택 정책, 출력 형식, 작업 키 계산을 바꾸면 `store.initialize`의 `format`도 올리고 신규 출력 폴더를 사용한다. 생성된 `uv.lock`은 의존성 버전과 함께 관리한다. 실제 문서·이미지와 결과물은 버전 관리에서 제외된 `data/`와 `runs/`에 보관한다.
