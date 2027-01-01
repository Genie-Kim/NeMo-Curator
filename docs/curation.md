# 대규모 데이터셋 정제와 NeMo Curator

[위키 홈](README.md) · [웹 편집](editor.md) · [CLI](cli.md) · [버전](versions.md) · [모델 연결](nvidia.md)

## 처리 순서

파이프라인 편집기는 CLI와 같은 레시피를 읽고 저장한다. **배치 정제**는 데이터셋 전체에 적용된다. 샘플 안에서 실행할 생성·다듬기·검수 노드와 반복 구간은 기존 그래프에서 편집한다.

```text
train.jsonl 또는 train/*.jsonl
  → 분할과 입력 검증
  → 질문 길이 필터, 전체 입력 중복 제거
  → 남은 샘플당 파이프라인 1회
      → 지정한 구간만 롤아웃
      → 최종 검수
  → 채택 문장 길이 필터, 출력 중복 제거
  → 학습 JSONL과 선택한 크기의 출력 샤드
```

| 설정 | 역할 |
|---|---|
| `pipeline.backend` | 모델 호출을 담당한다. `openai`, `codex`, `designer`, `curator` 중 선택한다. |
| `pipeline.curation.engine` | 배치의 텍스트 정제를 담당한다. `local`은 기본 Python 설치에서, `nemo`는 Linux의 NeMo Curator에서 실행한다. |
| `pipeline.workers` | 동시에 생성할 샘플 수다. 정제 배치 크기와 별개다. |
| `nemo-dedup` | Linux GPU 서버에서 별도로 실행하는 대량 입력 중복 제거 명령이다. |

예를 들어 Linux에서 `backend = "openai"`와 `engine = "nemo"`를 함께 쓰면 이미지와 프롬프트는 지정한 VLM 서버에 보내고 텍스트 필터는 로컬 NeMo에서 처리한다. 기존 `backend = "curator"`는 [Data Designer를 통한 모델 호출](nvidia.md)을 선택하는 설정이다. 배치 정제는 모든 모델 백엔드와 독립적으로 설정할 수 있다.

## 웹에서 구성하기

1. 데이터셋을 열고 **파이프라인 → 파이프라인 편집**에서 노드, 연결, 프롬프트, 모델 설정, 반복 구간을 편집한다.
2. **배치 정제 설정 → 배치 정제 사용**을 켠다. 처리 엔진, 배치 크기, 입력·출력 중복 기준, 글자 수와 샤드당 행 수를 정한다.
3. **샘플 테스트**와 **노드 디버깅**에서 개별 생성 결과를 확인한다. 두 기능은 원본 한 건을 시험하므로 데이터셋 단위 필터와 중복 제거를 건너뛴다.
4. **새 버전 저장**을 누른다. **생성 시작**에서 저장한 버전을 선택하고 소량의 샘플로 확인한다. 모델을 호출하기 전에 비용 상한과 입력 제외 건수를 확인하려면 같은 버전으로 `plan`을 실행한다.
5. 실행 후 **파이프라인**에서 입력 제외, 출력 제외, 최종 저장 수와 샤드 수를 본다. **샘플 및 결과**에서는 검수에 통과한 문장이 최종 파일에서 빠진 이유를 확인할 수 있다.

정제 설정을 꺼서 다시 저장하거나 이전 버전을 활성화할 수 있다. 웹에서 저장한 버전과 CLI의 `dataset snapshot`은 같은 형식이다. Linux용 버전을 macOS에서도 편집하고 저장할 수 있다. 실제 `nemo` 생성은 필수 모듈이 없으면 모델을 호출하기 전에 중단한다.

## 입력을 여러 파일로 준비하기

한 파일은 기존처럼 `data/train.jsonl`을 사용한다. 대량 입력은 아래 구조로 나눌 수 있다.

```text
datasets/my-sft/
├── pipeline.toml
├── prompts/
└── data/
    ├── train/
    │   ├── part-00001.jsonl
    │   └── part-00002.jsonl
    ├── dev.jsonl
    ├── holdout.jsonl
    └── images/
```

- `train/*.jsonl`을 사용하면 초기화할 때 생긴 `train.jsonl`은 비어 있거나 없어야 한다. 두 곳에 모두 데이터가 있으면 중단한다. `train/` 안에서는 바로 아래의 일반 `*.jsonl` 파일만 이름순으로 읽는다. 파일명 숫자 폭을 맞춰 둔다.
- 작업 공간의 이미지 경로는 항상 `data/` 기준이다. 한 샘플의 이미지 1~2장을 같은 행에 넣는다. `dev`와 `holdout`은 단일 JSONL을 유지한다.
- 파일과 배치 경계를 넘어 동일한 ID와 분할 충돌을 확인한다. 같은 ID를 재사용하면 입력 오류다. 서로 다른 ID가 같은 생성 과제를 나타낼 때 중복 제거를 적용한다.
- `--limit`은 정제 전 비어 있지 않은 행 수 기준이다. `dataset check`와 `plan`의 분할 검증은 전체 입력을 읽는다. 구조만 점검하려면 `plan --recipe-only`를 사용한다.
- 입력 위치를 직접 지정하는 `run --input 디렉터리`도 가능하다. 이때 상대 이미지 기준은 `pipeline.image_root` 또는 해당 디렉터리다. 데이터셋 버전과 분할 검사는 `dataset run`에서 관리한다.

## CLI 설정과 검증

기존 `pipeline.toml`에 아래 표를 추가한다. 기본 설치에서 시험할 때는 `engine = "local"`로 설정한다. 표 전체를 생략하면 기존 실행과 같은 입력 중복 제거와 학습 파일 형식을 유지한다.

```toml
[pipeline.curation]
engine = "nemo"
batch_size = 1024
min_input_chars = 0
max_input_chars = 12000
dedup_input = "whitespace"
min_output_chars = 1
max_output_chars = 20000
dedup_output = "context"
shard_rows = 50000
```

| 옵션 | 의미 |
|---|---|
| `batch_size` | 정제 작업 한 번에 다룰 행 수. 1~65,536, 기본 1,024 |
| `min_input_chars`, `max_input_chars` | SFT 질문의 글자 수. 캡션 입력은 적용 대상에서 제외 |
| `min_output_chars`, `max_output_chars` | 학습용 최종 텍스트의 글자 수. SFT에서는 마지막 답도 포함 |
| `dedup_input` | `exact`가 기본이다. `whitespace`는 SFT 질문의 연속 공백과 줄바꿈을 비교할 때만 정리한다. |
| `dedup_output` | 기본 `off`. `context`는 같은 split에서 이미지 순서·유형·공개 질문·생성문을 비교한다. `text`는 같은 split의 생성문만 비교한다. |
| `shard_rows` | 기본 0은 통합 파일만 저장한다. 양수면 통합 파일을 유지하고 지정한 행 수의 샤드도 쓴다. |

글자 수는 양쪽 경계를 포함한다. 최대값을 생략하면 상한이 없다. 길이는 공백 정규화 전에 검사한다. 비교할 때 공백을 정리해도 모델에 전달하는 원문과 학습 문장은 바뀌지 않는다. 입력 질문의 공백·들여쓰기가 의미를 갖는 코드나 표에는 `exact`가 적합하다. 출력의 두 중복 제거 방식은 공백을 정규화한다. 서로 다른 문제에 똑같은 단답이 나오는 경우 `text`가 정상 데이터를 제거할 수 있으므로 `off` 또는 `context`를 권장한다.

이미지 순서가 바뀌거나 질문이 다르면 별도 과제다. 로컬 파일은 내용 해시, 원격 이미지는 URL로 비교한다. 동일 SFT 과제의 정답 또는 실제 생성에 쓰는 힌트가 충돌하면 중단한다. 조건부 캡션은 필요한 사실과 위치까지 같아야 입력 중복이다. 같은 과제에서는 첫 행을 유지한다. 다른 크기로 재인코딩한 이미지의 시각적 유사도와 문장의 의미 유사도는 비교하지 않는다.

```sh
ds=datasets/my-sft
uv run --extra nemo vlm-curator plan "$ds" --version base --limit 500
uv run --extra nemo vlm-curator dataset snapshot "$ds" --version base --name batch-v1
uv run --extra nemo vlm-curator dataset run "$ds" --version batch-v1 --name pilot --limit 500
uv run --extra nemo vlm-curator dataset status "$ds"
```

`plan`은 입력 필터와 중복 제거를 실제로 수행하고 남은 작업 수와 모델 호출 상한을 계산한다. 출력 필터는 생성 후에 적용하므로 호출 비용을 절감하지 않는다. 프롬프트 최적화 비교는 같은 dev·holdout 표본을 유지하기 위해 배치 정제를 건너뛰며 최종 저장 버전에는 정제 설정을 보존한다.

## Linux 서버와 Docker

[NeMo Curator의 텍스트 처리](https://docs.nvidia.com/nemo/curator/latest/about/concepts/text/data/processing)에 맞춰 `DocumentBatch`, `Modify`와 `Filter`를 사용한다. CPU 모드에서 전체 입력과 출력의 중복 인덱스는 SQLite에 쓴다. 이 모드는 한 서버에서 동작하고 GPU나 Ray 클러스터를 요구하지 않는다. 각 실행의 체크포인트는 한 프로세스가 쓴다.

저장소 루트에서 다음을 실행한다. 컨테이너 사용자에게 데이터셋과 스크래치 디렉터리의 쓰기 권한이 필요하다.

```sh
export VLM_UID=$(id -u) VLM_GID=$(id -g)
export VLM_SCRATCH_DIR="$PWD/.curation-scratch"
mkdir -p "$VLM_SCRATCH_DIR"
docker compose -f compose.yaml -f compose.nemo.yaml up --build -d monitor
docker compose -f compose.yaml -f compose.nemo.yaml exec monitor \
  vlm-curator plan /datasets/my-sft --version base
```

[Compose 추가 설정](../compose.nemo.yaml)은 NeMo 의존성을 설치하고 `TMPDIR`과 `SQLITE_TMPDIR`을 별도의 디스크 경로에 연결한다. 대규모 실행 시 정제 인덱스, 체크포인트, 감사 파일, 통합 출력과 샤드 사본, 재개 시 임시 출력이 함께 들어갈 공간을 준비한다. `VLM_EXTRA`를 이미 지정했다면 `nemo` 또는 Data Designer를 함께 설치하는 `curator`를 선택한다. 서버 접속, 인증 설정과 운영 방법은 [모니터 가이드](monitor.md)를 참고한다.

## GPU에서 대량 입력 중복 제거

선택 기능인 `nemo-dedup`은 [NVIDIA의 ExactDeduplicationWorkflow](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/nemo_curator/stages/deduplication/exact/workflow.py)를 호출한다. Linux, CUDA 12용 RAPIDS, NVIDIA GPU가 필요하다. 로컬 Ray 프로세스를 사용하는 별도 CLI 작업이다. 웹 서버의 CPU 정제 설정에서 자동으로 실행되지 않는다.

```sh
python3.12 -m venv .venv-nemo-gpu
.venv-nemo-gpu/bin/python -m pip install --extra-index-url https://pypi.nvidia.com \
  -e . 'nemo-curator[cuda12,deduplication_cuda12]==1.4.0'
.venv-nemo-gpu/bin/vlm-curator nemo-dedup datasets/my-sft \
  --version batch-v1 --output runs/my-sft-clean --gpus 1 --shard-rows 100000
```

- 새 출력 디렉터리를 지정한다. 원본 파일을 수정하지 않는다. GPU에는 순번과 과제 식별용 해시만 보낸다. 임시 디스크에는 입력 원문이 기록되므로 비공개 경로를 사용한다.
- NeMo가 반환한 중복 ID와 건수를 검증하고 동일 그룹의 첫 행을 보존한다. 길이 제한을 벗어난 질문은 이 단계에서 다른 행과 합치지 않고 본 실행의 길이 필터에 맡긴다.
- 결과 `train-*.jsonl`을 확인한 뒤 새 데이터셋의 `data/train/`에 두고 원본과 같은 상대 경로로 이미지를 제공한다. 같은 조건과 프로필을 사용해 `plan`으로 점검한다. 기존 데이터셋을 교체할 때는 원본과 실행 중인 작업을 먼저 보존한다.
- 이 도구는 단일 GPU 서버의 입력 준비용이다. 전체 생성 단계가 여러 서버에 분산되지는 않는다. 단일 서버에 충분히 들어가는 입력은 기본 CPU 중복 제거로 먼저 측정한다.

## 결과 확인과 검증 범위

`summary.json`의 `counts.accepted`는 샘플별 검수를 통과한 수다. 학습 파일에 실제로 들어간 수는 `curation.exported`다. `input_filtered`, `input_duplicates`, `output_filtered`, `output_duplicates`, `shards`도 함께 기록된다. 입력 제외 사유는 체크포인트의 `input_exclusions`, 출력 제외 사유는 `curation.jsonl`에서 확인한다. `experiment`에서는 학습 행이 저장되지 않는다. 최종 학습 데이터에는 `sft.jsonl`이나 `pretrain.jsonl`, 또는 `shards/manifest.json`이 가리키는 파일 중 한 벌만 사용한다.

입력이나 레시피를 변경하면 새 실행 이름을 지정한다. 동일한 실행을 재개할 때는 기존 입력 전체의 지문을 대조하고 결과를 입력 순서대로 다시 정제한다. 배치 정제를 켠 실행은 체크포인트 형식 7을 사용한다.

```sh
uv run python examples/curation.py --groups 1000
uv run --extra nemo python examples/curation.py --engine nemo --groups 1000
```

[오프라인 예제](../examples/curation.py)는 임시 작업 공간에 10개 입력 파일을 만든다. Linux ARM64에서 실제 NeMo 1.4.0 CPU 단계를 통과시킨 결과 10,000건 중 질문 길이 1,000건과 입력 중복 1,000건이 제외됐다. 고정 응답 모델로 8,000건을 검수한 뒤 출력 길이 1,000건과 출력 중복 1,000건을 제외해 6,000건을 샤드 6개에 저장했다. 같은 Docker 이미지에서 웹 API로 NeMo 버전을 저장·실행한 결과 공개 모델 응답을 재생한 SFT 16건 중 14건, 캡션 16건 중 13건이 학습 파일에 들어갔다. 다운로드 행 수와 저장 통계가 일치했다. 이 검증에서는 모델 처리 성능이나 GPU 처리량을 측정하지 않았다. GPU 전용 경로는 모의 SDK와 실제 Parquet ID 파일로 검증했으며 실제 CUDA 장비 검증이 남아 있다.
