# 프롬프트 자동 최적화

[위키 홈](README.md) · [데이터셋 준비](datasets.md) · [프로필](profiles.md) · [CLI 버전 관리](versions.md) · [Luna 실험 기록](../examples/optimizer/luna.json)

한 번에 한 데이터셋의 풀이 생성(`solve`) 또는 캡션 생성(`caption`) 지시문을 최적화한다. 파이프라인의 노드도 바꾸려면 [구조 최적화](rsi-pipeline.md)를 사용한다. `optimize`는 유전 알고리즘과 실패 지표 기반 Reflection을 사용한다. 기존 Codex, OpenAI 호환 서버, NVIDIA 연동을 그대로 사용할 수 있다.

## 1. 모델 호출 없이 비용 계획 확인

```sh
uv run python datasets/create_examples.py
uv run vlm-curator optimize datasets/diagram-sft --target solve --plan \
  --generations 2 --population 2 --max-calls 18
```

`dev.jsonl`과 `holdout.jsonl`에 해당 작업이 각각 하나 이상 있어야 한다. 풀이 최적화에서는 단답형과 질문 없는 행을 제외한다. 두 파일은 처음에 고정하고 학습용 입력과의 중복, 경로, 작업 수를 검사한다. 각 평가에서는 첫 후보만 생성·검수한다. 최적화 실험에서는 운영 파이프라인의 [롤아웃 구간](rollouts.md)을 반복하지 않는다. 별도 평가 횟수는 `repeats`로 지정한다.

[편집한 파이프라인](editor.md)에서는 대상 경로의 다듬기·추가 검수도 각각 한 번의 호출로 계산한다. 규칙 검사는 모델을 호출하지 않는다. 최적화 점수는 **최종 문장**을 평가하므로 마지막 다듬기 뒤에 풀이 검수 또는 캡션 검수가 필요하다. 조건부 캡션에는 조건 검수도 있어야 한다. 이 조건을 충족하지 않으면 계획 단계에서 필요한 노드 이름을 알려 준다. 최적화 결과를 버전으로 저장할 때는 원래 경로와 롤아웃 설정을 유지한다.

| 데이터셋의 `optimizer.toml` | CLI | 기본값 | 의미 |
|---|---|---:|---|
| `generations` | `--generations` | 2 | 탐색 세대 수 |
| `population` | `--population` | 3 | 세대마다 시도할 새 후보 수 |
| `repeats` | `--repeats` | 1 | 같은 프롬프트로 독립적으로 생성·검수하는 횟수 |
| `max_calls` | `--max-calls` | 300 | 제안·생성·검수를 합한 모델 호출 상한 |
| `seed` | `--seed` | 42 | 부모 선택 난수 시드. 모델 출력까지 고정하지는 않는다. |

명령행 값이 파일보다 우선한다. `--plan`은 다음 값을 반환한다.

| 항목 | 해석 |
|---|---|
| `minimum_calls` | 기준과 새 후보 하나를 두 분할에서 모두 평가할 수 있는 예산 |
| `full_search_max_calls` | 모든 후보를 평가할 때의 호출 상한 |
| `affordable_candidates` | 최종 검증 예산을 확보하고도 평가할 수 있는 후보 수. 0이면 실제 탐색은 모델 호출 전에 중단된다. |

예를 들어 개발용과 최종 검증용 풀이가 각각 1건이고 새 후보가 4개라면, 개발용 생성·검수에 최대 10회, 제안 4회, 최종 비교 4회로 총 18회다. 조건부 캡션은 필수 사실·위치 검수가 작업마다 한 번 더 들어간다. `repeats`는 생성·검수 전체에 적용한다. 탈락으로 검수를 생략하거나 중복 제안이 나오면 남은 예산으로 다음 후보를 시도한다. 한도는 백엔드의 논리 호출 기준이며 SDK 내부 전송 횟수, 토큰 수와 실제 요금은 달라질 수 있다.

## 2. 탐색과 평가

```sh
uv run vlm-curator optimize datasets/diagram-sft --target solve --name solve-v1 \
  --generations 2 --population 2 --max-calls 18

uv run vlm-curator optimize datasets/document-caption --target caption --name cap-v1 \
  --generations 1 --population 1 --repeats 2 --max-calls 25
```

두 명령은 실제 모델을 호출한다. 같은 이름의 실험을 덮어쓰지 않는다. 중단되거나 모델 호출에 실패한 경우 기존 기록을 확인하고 새 이름으로 다시 실행한다. 일반 학습 데이터의 `dataset run --resume`은 그대로 사용할 수 있다.

1. **기준 측정** — 현재 활성 버전 또는 `--version`으로 지정한 버전을 `dev`에서 평가한다. 검수 템플릿과 척도, 모델 설정은 후보 간 동일하다.
2. **후보 제안** — 매 세대 첫 후보는 Reflection으로 실패 지표를 분석한다. Mutation은 접근법을 바꾸고 Crossover는 두 개 이상의 후보 지시문이 확보되면 우수 후보의 장점을 결합한다. 매 세대 상위 후보를 다음 세대의 부모로 남긴다.
3. **개발용 비교** — 생성 템플릿에 짧은 지시문을 추가한다. 개발 점수가 기존보다 높고 채택 수가 줄지 않으며 출처 누출이 늘지 않은 후보 중 최고점 한 개만 고른다. 채택 수와 누출 기준은 프로필별로도 확인한다.
4. **최종 검증** — 후보를 선택한 뒤 `holdout`에서 기존 버전과 후보를 비교한다. 동일한 개선 기준을 다시 만족해야 새 버전을 저장한다. 검증 데이터는 제안에 쓰지 않는다. 같은 검증 세트를 반복 사용해 실험을 선택했다면 최종 품질은 별도 데이터로 측정한다.

`propose` 요청은 Teacher 기본 모델을 사용한다. 작업 종류, 언어·길이 범위, 부모 지시문, 집계된 탈락 원인과 점수만 보낸다. 질문, 정답·힌트·좌표, 원본 이미지, 검수 사유 원문은 제외한다. 실제 생성과 검수에는 [노드별 설정](operations.md#모델과-노드-설정)과 [조건부 입력 규칙](conditioned.md)이 적용된다.

`--profile ko-short`처럼 한 프로필에만 적용할 수 있다. 프로필을 생략하면 전체에 공통으로 적용하고 `profile_mode`도 유지한다. 풀이와 캡션은 데이터셋별로 독립적인 버전과 최적화 이력을 보관한다. 사용자 정의 노드의 지시문, 언어·길이 규칙, 출력 스키마, 검수 지시문은 탐색 대상에서 제외한다.

## 3. 점수 해석

기존 정답·근거·언어·글자 수 검사, 출처 언급 검사, 시각적 사실 및 논리 검수, 조건부 캡션 필수 요소 검사에서 탈락한 작업은 0점이다. 통과한 작업은 같은 검수 요청에서 세부 항목을 0~4점으로 받고 다음 가중치를 적용해 0~1로 정규화한다.

| 풀이 | 비중 | 캡션 | 비중 |
|---|---:|---|---:|
| 이미지 근거 | 30% | 필수 내용 반영 | 30% |
| 검증 가능한 논리 | 30% | 이미지 근거 | 30% |
| 자연스러움 | 20% | 위치 정확성 | 15% |
| 간결성 | 10% | 자연스러움 | 15% |
| 언어·분량·문체 | 10% | 언어·분량·문체 | 10% |

탈락과 반복을 포함한 전체 작업 수로 나눈다. 모델 호출 오류나 불완전한 채점은 실험을 중단시킨다. 동일 모델을 생성과 검수에 쓰면 공통 오류가 있을 수 있다. 실제 적용 전에는 `audit.jsonl`의 채택·탈락 사례를 각각 원본 이미지와 대조한다.

## 4. 실험 확인과 버전 전환

```sh
uv run vlm-curator dataset status datasets/diagram-sft
uv run vlm-curator dataset versions datasets/diagram-sft
```

| 결과 | 해석 |
|---|---|
| `no_dev_gain` | 개발 기준을 통과한 후보가 없어 최종 비교를 생략했다. |
| `no_holdout_gain` | 최종 검증에서 이득이 없거나 채택 수·누출 조건을 충족하지 못했다. |
| `validated` | 검증을 통과해 `prompts/versions/<실험명>/`에 전체 템플릿, `guidance.json`, 운영 설정을 포함한 `version.json`을 저장했다. |

검증을 통과해도 **활성 버전은 유지된다**. 새 버전은 실험을 시작할 때의 전체 운영 설정을 고정한다. `base`나 기존 프롬프트 전용 버전에서 시작해도 동일하다. `--profile`로 평가할 프로필을 한정하거나 실험 중 롤아웃을 생략해도 결과 버전에는 모든 원래 프로필과 구간 설정이 남는다. 운영 파이프라인의 품질은 해당 버전으로 실제 롤아웃을 포함한 표본을 생성해 확인한다.

아래는 `solve-v1`이 실제 등록된 경우다. 설정을 확인한 뒤 작은 표본을 생성한다. 검토를 마치면 기본 버전을 전환한다. 마지막 명령은 작업본으로 돌아갈 때만 실행한다.

```sh
uv run vlm-curator dataset show datasets/diagram-sft --version solve-v1 --templates
uv run vlm-curator dataset run datasets/diagram-sft --version solve-v1 --limit 1 --name preview
uv run vlm-curator dataset activate datasets/diagram-sft solve-v1
uv run vlm-curator dataset activate datasets/diagram-sft base
```

실험 폴더 `experiments/<실험명>/`에는 호출 계획과 입력 해시(`plan.json`), 원래 프롬프트(`base/`), 계보·점수·탈락 사유(`history.jsonl`), 후보별 상세 결과(`dev/`, 평가했다면 `holdout/`), 호출 수(`calls.json`)와 결론(`result.json`)이 남는다. 반복 평가 시 각 폴더 밑의 `repeat-001/` 등에서 개별 기록을 확인할 수 있다. 템플릿 해시가 바뀌거나 필요한 프로필이 사라진 버전은 활성화할 수 없다.

## 5. 실제 Luna 소규모 시험

[기록과 생성된 지시문](../examples/optimizer/luna.json)에서 두 실험의 후보별 결과를 볼 수 있다. 모델은 GPT-6 Luna였다.

- **도형 풀이** — 개발용 [블록 투영](../examples/natural/images/d_stacks.png) 한 문제로 2세대에 걸쳐 후보 4개를 탐색했다. 검수 모델이 기존 풀이에서 가운데 열의 최대 높이를 2로 오독했다. 실제 값은 3이고 기존 풀이의 계산 `2 + 3 + 4 = 9`가 맞다. 자동 채점상 개발 점수가 0에서 1로 올랐지만 이 차이로 개선을 판단할 수 없다. [지레 평형](../examples/natural/images/d_lever.png) 한 문제의 최종 비교에서 양쪽 모두 1점을 받아 기존 버전을 유지했다. 총 18회 호출했다.
- **문서 캡션** — [자전거 대여 차트](../examples/natural/images/t_chart.png)에서 기존 지시와 새 후보를 각각 두 번 평가했다. 네 캡션 모두 필수 사실과 위치 검수를 통과했고 모두 1점이었다. 개발 점수가 같아 최종 검증을 생략했다. 총 13회 호출했다.

두 실험은 동작 확인을 위한 작은 예시다. 실제 데이터셋에는 기하·OCR·표·두 이미지 비교 등 운영할 유형과 언어별 난이도가 고르게 포함되도록 표본을 구성한다.
