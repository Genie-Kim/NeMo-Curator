# 데이터셋마다 독립적으로 작업하기

[위키 홈](README.md) · [예제 3종](../datasets/README.md) · [입력 규격](data.md) · [모니터링](monitor.md) · [자동 최적화](optimizer.md)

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

세 종류 모두 `sample_id`와 `images`가 필요하다. `dataset.toml`의 종류가 풀이·캡션 경로를 결정한다. 초기화 시 지정한 설정과 프롬프트를 복사하므로 이후에는 해당 데이터셋 안의 파일을 편집한다. `--config`를 생략하면 [로컬 OpenAI 호환 서버](operations.md), `reference` 모드, 동시 작업 10개로 시작한다. 위 예시는 [Codex 설정](../configs/conditioned-luna.toml)을 명시해 워커 2개로 시작한다.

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

```sh
uv run vlm-curator dataset run datasets/geometry --name pilot --limit 20 --workers 2
uv run vlm-curator dataset run datasets/geometry --name train-v1 --workers 10
uv run vlm-curator dataset status datasets/geometry
```

중단되면 같은 명령에 `--resume`을 붙인다. 활성 버전이 바뀌었다면 `runs/<이름>/run.json`의 `prompt_version`을 확인해 `--version`으로 지정한다. 입력, 프로필, 모델 또는 프롬프트가 바뀌면 새 실행 이름을 사용한다. [재개 규칙](operations.md#중단과-재개)을 참고한다.

`status`는 저장된 실행 결과와 실험 기록을 요약한다. 진행 중인 작업은 [대시보드](monitor.md)의 파이프라인과 타임라인에서 확인한다.

학습에는 `runs/<이름>/sft.jsonl`의 `messages` 또는 `pretrain.jsonl`의 `text`와 대응 이미지를 사용한다. 이미지의 기준 폴더는 `data/`다. `audit.jsonl`이나 `experiments/`는 정답과 평가용 정보를 포함한다. 데이터셋별 `.gitignore`는 원본·생성물·실험 기록을 제외한다. 공유 전 설정과 프롬프트에 비공개 값이 없는지 확인한다.

## 4. 버전과 프로필 선택

1. `dataset check`, `dataset run`, `optimize`는 활성 버전을 사용한다. 특정 버전을 일회성으로 선택하려면 `--version`을 붙인다. `--version base`는 현재 `pipeline.toml`과 `prompts/base/`를 읽는다.
2. [파이프라인 편집](editor.md)에서 기본값을 불러와 프롬프트와 모델 설정, [출력 프로필](profiles.md)을 한 버전으로 저장한다. 기존 버전에서 분기할 때도 새 이름을 사용한다. 기본 파일에서 직접 프로필을 추가하려면 `pipeline.toml`에 `[[pipeline.profiles]]`를 설정한다.
3. `--profile ko-short`처럼 선택한 버전에 등록된 프로필을 지정하면 한 프로필로만 생성하거나 최적화한다. 생략하면 생성은 해당 버전의 프로필 적용 방식을 따르고, 최적화는 공통 지시문을 찾는다.
4. `conditioning`이나 `blind_retry`를 변경할 때는 해당 모드의 [템플릿](prompts.md)도 함께 준비하고 `dataset check`로 다시 확인한다.
