# NVIDIA 백엔드

**데이터셋을 대량 정제할 때** [NeMo Curator 배치 정제 가이드](curation.md)에서 `pipeline.curation.engine`, 입력·출력 샤드, Docker 설치와 GPU 중복 제거를 확인한다. 이 문서는 `pipeline.backend`에서 선택하는 모델 호출 경로를 다룬다.

[위키 홈](README.md) · [설정 예시](../configs/local.toml) · [어댑터 소스](../src/vlm_curator/nvidia.py) · [통합 테스트](../tests/test_nvidia.py)

생성 모델과 검수 모델은 각각 OpenAI 호환 `/v1/chat/completions` API를 제공해야 한다. 이미지 두 장을 비교하려면 **두 서버 모두 한 요청에 이미지 두 장을 받을 수 있어야 한다.** 이 프로젝트는 모델 가중치를 내려받거나 추론 서버를 시작하지 않는다.

| TOML의 `pipeline.backend` | 실행 경로 | 선택 기준 |
|---|---|---|
| `openai` | HTTP 클라이언트에서 직접 호출 | 기본 설치로 실행하거나 서버의 `response_format`을 제어할 때 |
| `designer` | NeMo Data Designer 0.9.1의 `preview()` | macOS나 Linux에서 NVIDIA 합성 데이터 레시피를 사용할 때 |
| `curator` | NeMo Curator 1.4.0의 `DataDesignerStage.process()` | Linux에서 Curator의 `DocumentBatch` 연동을 사용할 때 |

## Data Designer 시작하기

프로젝트 루트에서 [기본 설정](../configs/local.toml)을 `configs/designer.toml`로 복사한다. 복사한 파일의 `[pipeline]`에서 `backend = "designer"`로 바꾼다. `[teacher]`와 `[judge]`에는 실제 서버의 `base_url`과 `model`을 쓴다. URL은 `/v1`까지 포함하고 `/chat/completions`는 생략한다.

인증이 필요한 경우 `api_key_env`에는 환경 변수 이름만 쓴다. 예를 들어 `api_key_env = "TEACHER_API_KEY"`가 있으면 실행 환경에 해당 변수를 지정해야 한다. 인증이 필요 없는 로컬 서버에서는 이 항목을 생략한다.

```sh
uv run --extra designer vlm-curator run \
  --config configs/designer.toml \
  --input examples/samples.jsonl \
  --output runs/designer \
  --workers 10
```

실행하면 모델 서버로 이미지와 프롬프트가 전송된다. 처음에는 작은 입력과 적은 작업자 수로 눈에 보이는 근거가 정확한지 확인하고 서버 처리량에 맞춰 작업자 수를 늘린다.

## Linux에서 Curator 사용하기

[Curator 1.4.0은 Linux에서만 실행된다](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/nemo_curator/__init__.py). Linux 환경에서 위 파일을 `configs/curator.toml`로 복사하고 `backend = "curator"`로 바꾼다. 이 프로젝트의 `curator` 선택 의존성은 `nemo-curator[sdg_cpu]`를 설치한다. GPU 추론은 모델 서버가 담당한다.

```sh
uv run --extra curator vlm-curator run \
  --config configs/curator.toml \
  --input examples/samples.jsonl \
  --output runs/curator \
  --workers 10
```

각 호출은 [DataDesignerStage](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/nemo_curator/stages/synthetic/nemo_data_designer/data_designer.py)에 한 행짜리 `DocumentBatch`를 전달한다. 이 경로는 현재 프로세스에서 실행되며 Ray 클러스터를 자동 구성하지 않는다. 작업자 수는 프로젝트의 스레드 풀에서 제어한다. 각 작업자는 한 번에 모델 요청을 한 건씩 처리한다.

## 데이터와 설정의 처리 방식

1. 원본 순서의 이미지 목록과 렌더링된 프롬프트만 시드 행으로 만든다. [조건부 모드](conditioned.md)에서 풀이 생성 프롬프트에는 정답과 힌트가, 캡션 생성과 조건 대조 프롬프트에는 주석이 들어간다. 질문에 포함된 `{{ ... }}`도 그대로 모델에 전달한다.
2. [ImageContext](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/packages/data-designer-config/src/data_designer/config/models.py#L82-L123)에서 이미지 목록을 개별 입력 블록으로 펼친다. 로컬 파일을 변환한 데이터 URI와 HTTP URL이 한 목록에 섞여도 순서가 유지된다.
3. 생성과 검수 양쪽에 `LLMStructuredColumnConfig`를 사용한다. [응답 스키마](../src/vlm_curator/recipe.py)에서 JSON 형식을 만들고 SDK가 형식 지시를 추가한다. NVIDIA 모드에서는 `response_format` 설정을 사용하지 않는다.
4. 응답은 애플리케이션 스키마로 다시 검증한 뒤 공통 채택 절차에 넘긴다. [NVIDIA의 멀티이미지 QA 예시](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/docs/assets/recipes/vlm_long_doc/07-multi-page-windowed-qa-sdg.py)는 질문도 생성한다. 여기서는 입력 데이터의 기존 질문을 사용한다.

`timeout`은 SDK에 맞춰 초 단위로 올림한다. `retries`는 Data Designer의 `max_conversation_restarts`에 대응한다. 네트워크 오류에는 SDK의 HTTP 재시도 정책도 적용되므로 모델 요청 총횟수가 이 값보다 많을 수 있다.

## 연결 전 확인

아래 테스트는 실제 SDK로 요청을 만들고 HTTP 응답과 토큰 수 계산을 테스트 코드로 대체한다. 외부 모델과 API 키가 필요 없다. 첫 번째 명령은 Data Designer를 검사하고, 두 번째 명령은 Linux에서 Curator 경로까지 검사한다.

```sh
uv run --extra designer pytest -q tests/test_nvidia.py
uv run --extra curator pytest -q tests/test_nvidia.py
```

실제 실행에서는 Data Designer가 기본 설정을 `~/.data-designer`에 생성할 수 있다. 다른 위치를 쓸 때는 프로세스를 시작하기 전에 `DATA_DESIGNER_HOME`을 설정한다. 토큰 통계 계산에 쓰이는 `tiktoken`이 첫 사용 시 `cl100k_base` 어휘 파일을 받으려 할 수 있다. 폐쇄망에서는 미리 준비한 `TIKTOKEN_CACHE_DIR`을 지정한다.
