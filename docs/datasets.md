# 데이터셋마다 독립적으로 작업하기

[위키 홈](README.md) · [예제 4종](../datasets/README.md) · [입력 규격](data.md) · [CLI 버전 관리](versions.md) · [모니터링](monitor.md) · [자동 최적화](optimizer.md)

대량 입력은 `data/train/*.jsonl`에 나누어 둘 수 있다. [여러 입력 파일과 NeMo 정제](curation.md)에서 파일 경계 처리, 입력 중복 검사와 학습 파일 분할을 설명한다.

## 1. 종류와 설정 선택

저장소 루트에서 실행한다. 아래 명령은 이미지 1~2장을 입력하는 기하학 문제 데이터셋을 만든다.

```sh
uv run vlm-curator dataset init datasets/geometry --kind sft --config configs/conditioned-luna.toml
uv run vlm-curator dataset list
```

| `--kind` | 생성 대상 | `reference` 모드의 입력 |
|---|---|---|
| `sft` | 검증 가능한 풀이와 정답 | `question`, `gold_answer`, 선택적 `hints` |
| `caption` | 이미지 1~2장의 설명 또는 두 장의 비교 캡션 | `caption_conditions`의 필수 사실과 선택적 `bbox` |

기본값은 `sft`다. 두 종류 모두 `sample_id`와 `images`가 필요하다. `dataset.toml`의 종류가 풀이·캡션 경로를 결정한다. 초기화 시 지정한 설정과 프롬프트를 복사하므로 이후에는 해당 데이터셋 안의 파일을 편집한다. `--config`를 생략하면 [로컬 OpenAI 호환 서버](operations.md), `reference` 모드, 동시 작업 10개로 시작한다. 위 예시는 [Codex 설정](../configs/conditioned-luna.toml)을 명시해 워커 2개로 시작한다.

```text
datasets/geometry/
├── README.md                  입력 준비 안내
├── dataset.toml               종류
├── pipeline.toml              모델, 검수, 프로필, 동시성
├── optimizer.toml             탐색 횟수, 호출 예산, 시드
├── data/
│   ├── images/                원본 이미지
│   ├── train.jsonl            실제 학습 데이터 생성
│   ├── dev.jsonl              프롬프트 탐색
│   └── holdout.jsonl          최종 후보와 기존 버전 비교
├── prompts/
│   ├── base/                  직접 편집할 기본 템플릿
│   ├── versions/              직접 저장한 버전과 최적화 검증을 통과한 버전
│   └── active.json            처음 activate할 때 생성
├── experiments/               실험별 점수, 후보, 검수 기록
└── runs/                      실행별 학습 파일과 체크포인트
```

### 같은 원본으로 SFT와 캡션을 모두 만들 때

```sh
uv run vlm-curator dataset init datasets/charts-sft --kind sft
uv run vlm-curator dataset init datasets/charts-caption --kind caption
```

예를 들어 메뉴와 주문서 두 장에 대해 결제액을 묻는 문제는 `charts-sft`에, 두 문서의 항목과 배치를 묘사하는 작업은 `charts-caption`에 둔다. 두 데이터셋에서 같은 `sample_id`와 이미지 순서를 사용하면 결과를 나중에 연결하기 쉽다. 중복 검사는 데이터셋별로 이루어지므로 분할도 똑같이 맞춘다. 프롬프트, 루브릭, 버전, 실행 이름과 결과는 각각 관리한다.

### 기존 설정 이전하기

기존 `mixed` 작업 공간은 기록 조회용으로 둔다. 예전 체크포인트와 버전 원본을 보존하고 새 작업 공간에 필요한 입력, 이미지, 모델 설정과 프롬프트만 옮긴다. 각 데이터셋의 그래프에서 해당 생성 노드부터 저장까지 한 경로만 연결한다.

- SFT에는 `sft = true`와 `captions = []`를 사용한다. 캡션에는 `sft = false`와 `captions = ["dense", "comparative"]`를 사용한다. `short`와 `dense` 중 하나만 지정한다.
- `candidates`와 `blind_retry`는 삭제한다. 여러 후보가 필요한 단계에 [롤아웃 구간과 루브릭](rollouts.md)을 지정한다.
- 여러 프로필을 등록할 때는 `profile_mode = "sample"`을 사용한다. 특정 언어·분량만 필요하면 `--profile`로 고정한다.
- `dataset check`로 두 작업 공간을 각각 확인한 뒤 새 실행 이름을 지정한다.

## 2. 입력 분리와 검사

이미지 경로는 항상 이 데이터셋의 `data/`를 기준으로 작성한다. 예를 들어 `data/train.jsonl`의 한 줄은 다음과 같다. 아래 경로에 실제 그림을 놓은 뒤 사용한다.

```json
{"sample_id":"tri-01","images":["images/triangle.png"],"question":"선분 BD의 길이를 구하고 마지막 줄에는 숫자만 적어 주세요.","gold_answer":"12","hints":["넓이를 두 가지 방법으로 표현할 수 있다."],"source_id":"workbook-page-01"}
```

- `sample_id`는 세 파일 전체에서 고유해야 한다. 한 이미지의 여러 질문은 같은 파일에 둔다. 같은 원본의 크롭, 다른 해상도 이미지, 연속 프레임에는 공통 `source_id`를 준다.
- 세 파일 간에 동일한 이미지 바이트나 `source_id`가 있으면 차단한다. 원격 URL은 문자열 기준이므로 같은 이미지에 다른 주소가 붙으면 `source_id`로 묶어야 한다. Codex CLI는 로컬 이미지만 받는다.
- `split`은 생략할 수 있다. `dataset run`은 분할 간 중복을 검사한 뒤 `train.jsonl`로 학습 파일을 만든다. 여기에 `train` 이외의 분할을 적으면 오류가 난다. 개발용과 검증용 입력은 최적화할 때만 필요하며, 평가 결과의 `split`은 파일명을 따른다.
- `check`는 모델을 호출하지 않고 설정, 분할별 입력 수와 작업 수를 확인한다. `--version`과 `--profile`을 지정하면 실제로 사용할 조합을 검사한다.

```sh
uv run vlm-curator dataset check datasets/geometry
uv run vlm-curator dataset versions datasets/geometry
```

## 3. 생성, 재개, 결과 확인

먼저 `pipeline.toml`과 `prompts/base/`에서 모델과 프롬프트를 편집한다. `plan`으로 검수 순서와 호출 상한을 확인하고, `check`로 입력을 검사한 뒤 `snapshot`으로 설정을 고정한다. 다음 명령은 모델을 호출하지 않는다.

```sh
uv run vlm-curator plan datasets/geometry --version base
uv run vlm-curator dataset check datasets/geometry --version base
uv run vlm-curator dataset snapshot datasets/geometry --name geometry-v1
```

`dataset run`은 모델을 호출한다. 표본을 확인한 뒤 같은 버전으로 전체 입력을 처리한다. 두 실행은 각각 별도 폴더에 기록된다.

```sh
uv run vlm-curator dataset run datasets/geometry --version geometry-v1 --name pilot --limit 20 --workers 2
uv run vlm-curator dataset run datasets/geometry --version geometry-v1 --name train-v1 --workers 10
uv run vlm-curator dataset status datasets/geometry
```

중단되면 같은 명령에 `--resume`을 붙인다. 활성 버전이 바뀌었다면 `runs/<이름>/run.json`의 `prompt_version`을 확인해 `--version`으로 지정한다. 입력, 프로필, 모델 또는 프롬프트가 바뀌면 새 실행 이름을 사용한다. [재개 규칙](operations.md#중단과-재개)을 참고한다.

`status`는 저장된 실행 결과와 실험 기록을 요약한다. 진행 중인 작업은 [대시보드](monitor.md)의 파이프라인과 타임라인에서 확인한다.

`quality_mode = "production"`이 기본이다. 학습에는 `runs/<이름>/sft.jsonl`의 `messages` 또는 `pretrain.jsonl`의 `text`와 대응 이미지를 사용한다. `experiment` 모드에서는 후보를 검토할 수 있고 학습 파일은 비어 있다. 이미지의 기준 폴더는 `data/`다. `audit.jsonl`이나 `experiments/`는 정답과 평가용 정보를 포함한다. 데이터셋별 `.gitignore`는 원본·생성물·실험 기록을 제외한다. 공유 전 설정과 프롬프트에 비공개 값이 없는지 확인한다.

## 4. 버전과 프로필 선택

1. `dataset check`, `dataset run`, `optimize`, `rsi`는 활성 버전을 사용한다. 특정 버전을 일회성으로 선택하려면 `--version`을 붙인다. `--version base`는 현재 `pipeline.toml`과 `prompts/base/`를 읽는다.
2. [CLI 버전 관리](versions.md)의 `dataset snapshot`은 기본적으로 `base`를 저장한다. 저장본을 다음 실행의 기본값으로 지정하려면 `uv run vlm-curator dataset activate datasets/geometry geometry-v1`을 실행한다. [웹 편집](editor.md)도 같은 버전 목록을 공유한다.
3. [출력 프로필](profiles.md)은 `pipeline.toml`의 `[[pipeline.profiles]]`에 추가한다. `--profile ko-short`처럼 지정하면 한 프로필로만 생성하거나 최적화한다. 생략하면 생성은 샘플마다 프로필 하나를 배정하고, 최적화는 공통 지시문을 찾는다.
4. `conditioning`을 변경할 때는 해당 모드의 [템플릿](prompts.md)도 함께 준비하고 `dataset check`로 다시 확인한다.
