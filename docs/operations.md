# 실행과 복구

[위키 홈](README.md) · [데이터셋별 실행](datasets.md) · [모니터링](monitor.md) · [입출력 규격](data.md)

이 문서는 설정 파일과 입력 경로를 직접 지정하는 `validate`와 `run` 기준이다. 데이터셋의 활성 버전과 분할 검사를 적용하려면 [`dataset check`와 `dataset run`](datasets.md)을 사용한다. 대시보드는 각 데이터셋의 `runs/`에서 실행 기록을 읽는다.

## 실행 전 확인

프로젝트 루트에서 `uv sync --frozen`을 실행한다. [기본 설정](../configs/local.toml)을 `configs/private.toml`로 복사하고 생성 서버(`http://127.0.0.1:8000/v1`)와 검수 서버(`http://127.0.0.1:8001/v1`)의 주소와 모델명을 실제 환경에 맞춘다.

| 설정 | 의미 |
|---|---|
| `pipeline.backend` | `openai`는 OpenAI 호환 HTTP 요청, `designer`와 `curator`는 [NVIDIA SDK](nvidia.md), `codex`는 [로그인된 Codex CLI](codex-luna.md) |
| `pipeline.node_models` | [노드별 모델 설정](editor.md#모델과-출력-설정). 지정하지 않은 단계는 `teacher` 또는 `judge` 설정 사용 |
| `pipeline.conditioning` | 기본 `blind`. 정답·힌트와 캡션 필수 요소를 사용하려면 [`reference`](conditioned.md) |
| `pipeline.steps` | 노드 실행 순서를 배열로 작성한다. `workflow`와 동시 사용 불가. [CLI 구성 예시](cli.md) |
| `pipeline.quality_mode` | 기본 `production`은 마지막 후보 검수가 필요하다. `experiment`는 감사 기록만 남기며 학습 파일은 항상 비어 있다. |
| `pipeline.curation` | [대량 데이터 정제와 중복 제거](curation.md). 선택한 경우 체크포인트 형식 7을 사용한다. |
| `pipeline.workers` | 동시 작업 상한. 기본 10, CLI의 `--workers`가 우선 |
| `pipeline.rollouts` | 입력과 출력 포트가 지정된 구간을 최대 두 개까지 반복한다. 각 구간의 최고점 결과 하나만 다음 단계에 전달한다. [루브릭과 설정 예제](rollouts.md) |
| `pipeline.profiles`, `profile_mode`, `profile_seed` | 등록한 [언어·분량·추론 강도](profiles.md) 중 샘플당 한 프로필을 배정 |
| `pipeline.failure_limit` | 기본 20. 연속으로 처리 오류가 난 작업 수가 이 값에 도달하면 새 작업을 시작하지 않음 |
| `pipeline.tolerance` | 숫자 정답의 절대 오차 한도. 기본 0. 단위는 일치해야 함 |
| `pipeline.sft` | 기본 `true`로 SFT만 생성. 캡션용은 `false` |
| `pipeline.captions` | SFT는 `[]`. 캡션은 기본 `["dense", "comparative"]`. [캡션 종류 결정 방식](data.md#한-행에서-생성할-작업) |
| `pipeline.prompt_dir`, `pipeline.image_root` | TOML 파일을 기준으로 해석. 미지정 시 내장 프롬프트와 입력 JSONL의 부모 폴더 사용 |

기존 설정에서 `candidates`는 1, `blind_retry`는 `false`만 허용한다. 두 키 모두 생략할 수 있다. 이전 혼합 데이터셋을 옮길 때는 [이전 절차](datasets.md#기존-설정-이전하기)를 따른다.

### 모델과 노드 설정

`[teacher]`는 생성, `[judge]`는 검수의 기본값이다. 한 단계만 변경하려면 TOML에 아래와 같은 표를 추가한다. `solve`, `caption`, `judge_solution`, `judge_caption`, `judge_conditions` 중 필요한 단계만 지정한다.

```toml
[pipeline.node_models.solve]
model = "math-vlm"
temperature = 0.3
max_tokens = 2048
```

위는 OpenAI 호환 모델 예시다. Codex의 개별 설정 표에는 `model`과 `effort` 두 필드만 쓴다. 생성에는 [프로필에 지정한 추론 강도](profiles.md)가 우선한다. 모든 노드는 해당 역할의 연결 주소와 인증 설정을 사용한다.

### OpenAI 호환 HTTP

`base_url`에 `/chat/completions`는 붙이지 않는다. 기본 설정 파일에서 `temperature`는 생성 0.6, 검수 0이다. `max_tokens`는 응답 토큰 한도, `timeout`은 초 단위 제한이다. `retries = 2`이면 최초 시도 외에 최대 두 번 재시도한다. 모델 API 키는 환경 변수에 두고, TOML에는 `api_key_env = "TEACHER_API_KEY"`처럼 이름만 쓴다.

직접 HTTP 모드의 `response_format`은 서버에 맞춘다.

| 모드 | 요청 |
|---|---|
| `json_schema` | 서버에 JSON Schema로 출력을 제약하도록 요청. 기본값 |
| `json_object` | 서버의 JSON 객체 모드와 프롬프트의 스키마 지시를 함께 사용 |
| `prompt` | 프롬프트에 스키마를 추가. 서버의 `response_format` 매개변수는 생략 |

세 모드 모두 응답을 같은 Pydantic 스키마로 검사한다. 외부 서버를 지정하면 질문과 원본 이미지 또는 이미지 주소가 전송된다. 검수 서버에는 후보도 전달한다. `reference`에서는 생성 서버에 풀이용 정답·힌트 또는 캡션용 조건을 전송하고, 검수 서버에 캡션 조건을 별도 요청으로 전송한다. 실제 데이터에 허용된 서버를 사용한다.

## 작은 표본에서 전체 실행까지

여기서는 [입력 규격](data.md)에 맞춘 `data/train.jsonl`을 준비했다고 가정한다. `validate`는 모델을 호출하지 않는다. 미리 전체 입력과 작업 개수를 확인한 뒤, `run`에서 먼저 작은 부분을 처리한다.

```sh
uv run vlm-curator validate --config configs/private.toml --input data/train.jsonl

uv run vlm-curator run --config configs/private.toml --input data/train.jsonl \
  --limit 30 --workers 2 --output runs/check-01

uv run vlm-curator run --config configs/private.toml --input data/train.jsonl \
  --workers 10 --output runs/train-01
```

`--limit`은 비어 있지 않은 입력 행 수를 제한한다. **중복 제거 후 샘플 한 건당 작업 한 건**을 등록한다. 예를 들어 이미지 두 장을 사용하는 서로 다른 문제 30개를 검증하면 `rows`는 30, `jobs`는 `{"sft": 30}`이다. 프로필 개수와 롤아웃 횟수는 작업 수에 영향을 주지 않는다.

작업 하나는 SFT 한 문제 또는 캡션 한 건이다. `--workers 10`은 **한 실행에서 생성·검수를 합쳐 최대 10개 작업**을 처리한다. 작업별로 한 번에 모델 요청 하나를 보내며, 워커가 비면 다음 작업을 배정한다. 결과는 완료 시각과 무관하게 입력 순서대로 기록한다.

아래는 백엔드 내부 재시도를 제외한 기본 경로의 샘플당 모델 호출 상한이다. [롤아웃 구간](rollouts.md#실행과-비용)이 있으면 구간 밖의 모델 호출 노드 수에 각 구간의 `반복 횟수 × (구간 안의 모델 호출 노드 수 + Judge 루브릭 수)`를 더한다.

| 작업 | 최대 호출 수 |
|---|---:|
| 풀이 | 2 |
| `blind` 캡션 | 2 |
| `reference` 캡션, 조건 검수 포함 | 3 |

프로필 검사는 로컬에서 수행한다. 반려된 샘플은 추가 생성 없이 종료한다. HTTP 백엔드의 `retries`는 전송 오류나 구조화 응답 오류가 발생한 요청에만 적용한다. 백엔드의 재시도도 끄려면 생성·검수 서버 양쪽에 `retries = 0`을 지정한다.

노드별 실제 호출, 소요 시간과 제공된 비용은 [usage](usage.md)로 확인한다. `summary.json`의 `leakage_flags`와 [독립 검수 결과](natural.md)는 구분한다.

## 중단과 재개

```sh
uv run vlm-curator run --config configs/private.toml --input data/train.jsonl \
  --workers 5 --output runs/train-01 --resume
```

- 작업이 끝날 때마다 `state.sqlite3`에 커밋한다. 첫 Ctrl+C에서는 추가 작업을 멈추고 이미 시작한 요청이 끝나기를 기다린다. 긴 타임아웃이나 재시도가 있으면 종료에 시간이 걸릴 수 있다.
- `--resume`은 `pending`과 `failed`만 **작업 시작부터** 재처리한다. 검수 중 실패한 후보도 다시 생성될 수 있다. `accepted`와 `rejected`는 다시 호출하지 않는다. JSONL은 체크포인트에서 다시 만들므로 결과가 누적 중복되지 않는다.
- 롤아웃 후보 필터가 추가되면서 구간이 있는 실행의 체크포인트 형식이 6으로 변경됐다. 이전 형식의 롤아웃은 기록을 보존하고 새 이름으로 실행한다.
- 이전 버전의 캡션 체크포인트는 이미지별로 작업을 나눴을 수 있어 새 실행에서 재사용할 수 없다. 기존 기록은 조회용으로 보관하고 새 실행 이름을 지정한다. 혼합 데이터셋은 [종류별로 분리](datasets.md#기존-설정-이전하기)한다.
- 입력 순서·원본 이미지·제한 범위·프롬프트·모델·생성 조건이 바뀌면 다른 폴더를 사용한다. 같은 실행에서는 작업자 수, 연속 실패 한도, 타임아웃, 재시도 수, 키 환경 변수 이름을 조정할 수 있다.
- 출력 폴더마다 동시에 한 프로세스만 쓴다. 실행 중에는 SQLite가 최신 상태다. JSONL과 통계는 종료 또는 정상적인 중단 처리 중에 내보낸다. 준비 단계에서 강제 종료돼 체크포인트가 없으면 새 폴더로 시작한다.

## 문제 해결

| 증상 | 확인할 내용 |
|---|---|
| HTTP 401·403·404 | 직접 HTTP 모드는 추가 작업을 멈춘다. 키와 접근 권한, API 주소, 모델명을 확인한다. 주소나 모델명을 수정했다면 새 폴더로 시작한다. |
| HTTP 400 또는 invalid structured response | 서버가 두 장과 출력 형식을 지원하는지 확인한다. `json_object` 또는 `prompt` 모드와 토큰 한도를 작은 표본으로 시험한다. |
| 429, 타임아웃 | 직접 모드에서 지연 후 재시도한다. 반복되면 `--workers`를 낮추고 `--resume`을 사용한다. |
| 정답이 맞는데 탈락 | `audit.jsonl`에서 `missing_evidence`, `answer_mismatch`, `judge_rejected`를 구별한다. 단위, 별칭과 검수 사유를 확인한다. |
| 실행이 성공했는데 결과가 비어 있음 | `summary.json`의 `counts.rejected`, `by_kind`, `rejection_reasons`를 확인한다. 품질 탈락은 `rejected`, 통신 오류는 `failed`로 집계한다. |
| 서버를 바꿔서 비교하고 싶음 | 새 출력 폴더로 실행하고 [compare](prompts.md)로 비교한다. |

`run` 종료 코드는 정상 0, 완료됐으나 실패 작업이 남으면 1, 입력·설정 오류나 연속 실패로 중단하면 2, 사용자 중단은 130이다.
