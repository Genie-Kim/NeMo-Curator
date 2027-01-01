# 데이터셋마다 독립적으로 작업하기

[위키 홈](README.md) · [실행 가능한 예제](../datasets/README.md) · [입력 규격](data.md) · [자동 최적화](optimizer.md)

## 1. 종류와 설정 선택

저장소 루트에서 실행한다. 아래 명령은 이미지 1~2장을 입력하는 기하학 문제 데이터셋을 만든다.

```sh
uv run vlm-curator dataset init datasets/geometry --kind sft --config configs/conditioned-luna.toml
uv run vlm-curator dataset list
```

| `--kind` | 생성 대상 | `reference` 모드의 입력 |
|---|---|---|
| `sft` | 검증 가능한 풀이와 정답 | `question`, `gold_answer`, 선택적 `hints` |
| `caption` | 개별 및 비교 캡션 | `caption_conditions`의 필수 사실과 선택적 `bbox` |
| `mixed` | 입력 행에 따라 두 종류 모두 | 해당하는 필드를 함께 넣는다 |

세 종류 모두 `sample_id`와 `images`가 필요하다. `dataset.toml`의 종류가 생성할 작업을 결정한다. 초기화 때 지정한 설정과 프롬프트를 독립적으로 복사하므로 이후에는 데이터셋 안의 파일을 편집한다. `--config`를 생략하면 [로컬 서버](operations.md)를 사용하며 동시 작업 상한은 10이다. `api_key_env`에는 환경 변수 이름만 넣는다.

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

[파이프라인 편집](editor.md)에서 데이터셋마다 다른 버전을 만들거나 이전 버전을 불러올 수 있다. 직접 저장한 버전은 프롬프트와 편집 가능한 설정을 함께 보관한다. 운영 중 쓰는 버전 폴더는 직접 수정하지 않는다.

## 2. 입력 분리와 검사

이미지 경로는 항상 이 데이터셋의 `data/`를 기준으로 작성한다. 예를 들어 `data/train.jsonl`의 한 줄은 다음과 같다. 아래 경로에 실제 그림을 놓은 뒤 사용한다.

```json
{"sample_id":"tri-01","images":["images/triangle.png"],"question":"선분 BD의 길이를 구하고 마지막 줄에는 숫자만 적어 주세요.","gold_answer":"12","hints":["넓이를 두 가지 방법으로 표현할 수 있다."],"source_id":"workbook-page-01"}
```

- 한 이미지로 여러 질문을 만들면 같은 파일에 두고 `sample_id`를 다르게 준다. 같은 원본의 크롭, 다른 해상도 이미지, 연속 프레임에는 공통 `source_id`를 준다.
- 세 파일 간에 동일한 이미지 바이트나 `source_id`가 있으면 차단한다. 원격 URL은 문자열 기준이므로 같은 이미지에 다른 주소가 붙으면 `source_id`로 묶어야 한다. Codex CLI는 로컬 이미지만 받는다.
- `split` 필드는 생략해도 된다. 일반 생성은 `train.jsonl`만 읽어 학습 파일을 만들며 그 파일 안의 다른 분할 표시는 오류다. 최적화 시에는 평가 결과의 `split`을 파일명에 맞춰 기록한다. 개발용과 검증용 입력은 최적화할 때만 필수다.
- 생성과 실험을 시작하기 전에 파일과 작업 개수를 확인한다. `check`는 모델 호출이 없다.

```sh
uv run vlm-curator dataset check datasets/geometry
uv run vlm-curator dataset status datasets/geometry
```

## 3. 생성, 재개, 결과 확인

```sh
uv run vlm-curator dataset run datasets/geometry --name pilot --limit 20 --workers 2
uv run vlm-curator dataset run datasets/geometry --name train-v1 --workers 10
uv run vlm-curator dataset status datasets/geometry
```

중단되면 같은 명령에 `--resume`을 붙인다. 입력, 프로필 또는 프롬프트가 바뀌면 기존 체크포인트와 섞지 않고 새 실행 이름을 사용한다. 활성 버전이 바뀐 경우 `--version base` 또는 `--version <기존 이름>`으로 당시 버전을 명시할 수 있다. 실행 중 사용한 버전과 프롬프트는 `runs/<이름>/run.json`에 남는다. `status`는 저장된 결과를 요약하며 실행 중인 작업의 실시간 카운터는 제공하지 않는다.

학습에는 `runs/<이름>/sft.jsonl`의 `messages` 또는 `pretrain.jsonl`의 `text`와 대응 이미지를 사용한다. 이미지의 기준 폴더는 `data/`다. `audit.jsonl`이나 `experiments/`는 정답과 평가용 정보를 포함한다. 데이터셋별 `.gitignore`는 원본·생성물·실험 기록을 제외한다. 공유 전 설정과 프롬프트에 비공개 값이 없는지 확인한다.

## 4. 언어·길이별 프롬프트 운영

[프로필 예시](profiles.md)의 `[[pipeline.profiles]]`를 해당 데이터셋의 `pipeline.toml`에 추가한다. `--profile ko-short`처럼 이름으로 한 프로필만 선택해 최적화하거나 생성한다. 모든 프로필에 공통으로 쓸 개선 지시문은 `--profile`을 생략해 찾는다. 설정에 따라 기본 프롬프트가 달라지므로 `conditioning`이나 `blind_retry`를 변경할 때는 해당 모드의 [템플릿](prompts.md)도 함께 준비한다.
