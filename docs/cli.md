# CLI로 파이프라인 만들고 운영하기

[위키 홈](README.md) · [데이터셋](datasets.md) · [디버깅](debug-cli.md) · [버전](versions.md) · [사용량](usage.md) · [웹 모니터](monitor.md)

평소에는 데이터셋의 `pipeline.toml`과 `prompts/base/`를 코드 편집기에서 수정한다. CLI만 설치해도 검증, 단일 노드 실험, 버전 관리, 전체 생성, 결과 분석이 가능하다. 웹에서도 같은 데이터셋 폴더에 연결해 그래프를 편집하고 [배치 정제](curation.md)를 설정한 뒤 버전을 저장·실행할 수 있다.

## 1. 작업본 확인

저장소 루트에서 `uv sync --frozen`을 실행한다. 아래 명령은 [공개 예제 준비](../datasets/README.md) 후 `document-sft`를 사용한다. 직접 만들려면 `uv run vlm-curator dataset init datasets/my-project --kind sft`로 시작해 [입력 규격](data.md)에 맞춰 데이터를 넣는다. 캡션은 별도 폴더에 `--kind caption`으로 만든다.

```sh
ds=datasets/document-sft
uv run vlm-curator nodes
uv run vlm-curator dataset show "$ds" --version base --templates
uv run vlm-curator dataset check "$ds" --version base
uv run vlm-curator plan "$ds" --version base --limit 1
```

- `base`는 디스크의 작업본이다. 다른 버전이 활성화돼 있다면 `--version base`를 명시해야 로컬 수정이 반영된다. `dataset show --templates`의 출력에는 직접 작성한 지시문도 들어간다.
- `nodes`는 연결 가능한 작업, 모델 역할, 반복 가능한 노드, 루브릭과 출력 호환성을 JSON으로 보여 준다. 웹도 같은 정보를 읽는다.
- `dataset check`는 분할과 입력 전체, 설정을 검증한다. `plan`은 실제 경로와 반복 구간, 모델 이름, 학습 출력 여부, 호출 상한을 계산한다. 두 명령 모두 모델을 호출하지 않는다.
- `plan --recipe-only`는 입력과 이미지가 없어도 쓸 수 있다. `--limit`은 train의 처리 행 수를 제한한다. 분할 간 중복 확인은 전체에 적용된다. `max_calls`는 중복 제거된 작업 수 기준이며 HTTP 재시도는 제외한다. 실제 호출은 필터 탈락 등으로 줄어든다.

## 2. 실행 순서를 파일로 편집

다음은 풀이용 `pipeline.toml`의 일부다. 기존 `[pipeline]` 아래 같은 키를 교체하고, `[teacher]`와 `[judge]` 등 연결 설정은 유지한다. `[[pipeline.rollouts]]`는 별도 표다.

```toml
[pipeline]
sft = true
captions = []
conditioning = "reference"
quality_mode = "production"
workers = 10
steps = [
  "solve",
  { op = "rewrite", id = "rewrite-1", prompt = "Check units and remove repeated phrases." },
  "check-solve",
  "judge_solution",
]

[[pipeline.rollouts]]
input = "rewrite-1"
output = "rewrite-1"
count = 2
rubrics = [
  { kind = "answer" },
  { kind = "judge", weight = 3, prompt = "Check image evidence, unit consistency and clarity." },
]
```

이 구성은 원본당 `solve` 1회, 다듬기 2회, 채점 최대 2회, 최종 검수 최대 1회다. `check-solve`는 로컬 검사다. 총 모델 호출 상한은 6회다. 서로 겹치지 않는 [반복 구간](rollouts.md)을 두 개까지 설정할 수 있다.

- `steps`에 처리 순서만 쓴다. 입력·저장 노드와 좌표·연결선은 자동으로 생성된다. `workflow`와 동시에 지정할 수 없다. 두 키를 모두 생략하면 작업 종류에 따른 기본 경로가 적용된다.
- `"rewrite"`와 `"review"`는 여러 개 놓을 수 있다. ID를 생략하면 `rewrite-1`, `review-1`처럼 번호가 부여된다. 순서를 자주 바꾸는 구간은 명시적으로 ID를 지정하면 안전하다. 기본 노드의 템플릿은 `prompts/base/`에 있다.
- 조건부 캡션은 별도 작업 공간에서 `sft = false`로 설정한다. 기본 경로는 `steps = ["caption", "check-caption", "judge_caption", "judge_conditions"]`다. `blind`에서는 `judge_conditions`를 뺀다.
- `production`이 기본이다. 마지막 생성·다듬기 이후에 해당 작업의 검수 또는 추가 검수(`review-N`)가 필요하다. 조건부 캡션은 `judge_conditions`도 필요하다. `plan.required_reviews`에는 대표 검수 ID가 나온다. [최적화](optimizer.md)는 평가 지표 계산을 위해 기본 검수 노드를 요구한다.
- 검수가 빠진 초안도 `debug`로 시험할 수 있다. 여러 행을 실험하려면 `quality_mode = "experiment"`를 사용한다. 감사 기록과 사용량은 남고 `sft.jsonl`, `pretrain.jsonl`은 비어 있다. 이때 `accepted`는 실험 경로를 통과한 수다.

## 3. 한 건을 비교하고 버전 고정하기

이제 실제 [모델](codex-luna.md)을 호출한다. `x-bakery`는 메뉴와 주문서 두 장을 쓰는 예제다.

```sh
uv run vlm-curator debug "$ds" --version base --sample x-bakery --mode all --node judge_solution
# prompts/base/judge_solution.txt를 수정한다.
uv run vlm-curator debug "$ds" --version base --sample x-bakery --mode node --node judge_solution --pin
uv run vlm-curator plan "$ds" --version base
uv run vlm-curator dataset snapshot "$ds" --version base --name bakery-v1 --note "검수 기준 수정"
```

`--pin`은 같은 입력과 이전 출력을 비교 기준으로 유지한다. `all`, `to`, `node`, `from` 실행 범위와 체크포인트 재사용은 [디버깅 가이드](debug-cli.md)를 참고한다. `snapshot`은 활성 버전을 바꾸지 않는다. 웹에서 저장한 버전도 `dataset show`로 확인하고 `--version`으로 지정할 수 있다.

### 자동으로 후보를 비교할 때

[`optimize`](optimizer.md)는 생성 지시문을 탐색하고 [`rsi`](rsi-pipeline.md)는 기본 경로에서 지시문 또는 선택 노드를 바꾼다. `rsi`를 시험할 때는 롤아웃이 없는 별도 예제를 사용한다. 두 명령의 `--plan`은 모델을 호출하지 않는다.

```sh
uv run vlm-curator optimize "$ds" --version base --target solve --plan
uv run python examples/optimizer/rsi_dataset.py --fresh-test
uv run vlm-curator rsi datasets/rsi-free --learn 6 --test 3 --plan
```

`datasets/rsi-free`가 이미 있으면 예제 준비를 생략한다. 새 버전이 등록돼도 기존 활성 버전은 유지된다.

## 4. 실행하고 결과 확인하기

```sh
uv run vlm-curator dataset run "$ds" --version bakery-v1 --name pilot --limit 1
uv run vlm-curator usage "$ds/runs/pilot" --sample x-bakery
uv run vlm-curator dataset status "$ds"
uv run vlm-curator dataset run "$ds" --version bakery-v1 --name batch-01 --workers 10
uv run vlm-curator usage "$ds/runs/batch-01"
```

완료한 표본에서 `audit.jsonl`의 반려 사유와 학습 파일을 확인한 뒤 전체를 실행한다. 운영 기본값을 바꾸려면 `dataset activate "$ds" bakery-v1`을 사용한다. 이전 이름을 다시 지정하면 [롤백](versions.md)된다. 실행 중 중지와 재개는 [실행 가이드](operations.md)를 참고한다.

[타임라인](monitor.md)과 [usage](usage.md)로 모델 호출과 비용을 확인한다. `summary.json`의 `leakage_flags`는 규칙 기반 신호다. 최종 누출률은 [블라인드 검수](natural.md)에서 채택 여부를 가린 전체 후보에 독립 라벨을 붙여 비교한다.
