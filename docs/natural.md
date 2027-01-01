# 출처 누출 측정

[위키 홈](README.md) · [원본 문제와 조건](../examples/natural/samples.jsonl) · [첫 실험 통계](../examples/natural/results/leakage.json) · [최종 SFT](../examples/natural/training/sft.jsonl) · [최종 사전학습 캡션](../examples/natural/training/pretrain.jsonl)

## 내 데이터에서 같은 검사를 하는 방법

먼저 실행 폴더의 `summary.json`에서 `leakage_flags`를 확인한다. 생성 단계에서 기록한 **로컬 규칙 탐지 건수**다. 탐지된 문장이 실제로 출처를 언급했는지와 검수기가 놓친 문장이 있는지는 독립 판독으로 측정한다.

1. 대기·실패 작업이 없는 실행을 고른다. 아래 예시는 `datasets/geometry-sft/runs/pilot`이다. 두 명령 모두 모델을 호출하지 않는다.

   ```sh
   uv run vlm-curator leakage datasets/geometry-sft/runs/pilot \
     --worksheet runs/review.jsonl
   ```

2. 검토자는 생성 순서와 판정이 가려진 `runs/review.jsonl`의 각 `text`를 읽는다. 답이나 주석을 전달받았다고 밝힌 경우 해당 구절을 그대로 `leak_quote`에 복사한다. 누출이 없으면 빈 문자열 `""`을 적는다. `null`은 미검수다. 문장이 같아도 후보마다 ID가 다르므로 모든 행을 유지한다.
3. 검수가 끝난 파일로 지표를 집계한다.

   ```sh
   uv run vlm-curator leakage datasets/geometry-sft/runs/pilot \
     --labels runs/review.jsonl
   ```

워크시트는 정답·힌트·좌표 필드, 내부 근거, 모델 판정, 노드 이름을 제외한다. 원본 질문이나 생성문 안에 포함된 정보는 그대로 남는다. 명령은 중복 ID, 빠진 행, 바뀐 후보, 원문에 없는 인용을 거부한다. `production` 실행은 실제 학습 파일과 채택한 문장도 대조한다. `experiment` 실행에서는 학습 파일이 비어 있어야 하며, `accepted`는 실험의 검사를 통과한 후보를 뜻한다. 워크시트와 감사 기록은 학습 파일과 구분한다.

## 단계별 지표 읽기

`audit.jsonl`의 `generations`는 학습용 문장을 후보가 만들어진 순서대로 보관한다. `final_generation`은 최종 선택된 문장의 0부터 시작하는 인덱스다. 최고점 후보가 첫 반복에서 나왔다면 그 뒤에 실행한 후보도 판독에 포함된다.

| 키 | 집계 대상 |
|---|---|
| `first` | 작업마다 맨 처음 생성한 초안 한 건 |
| `raw` | `solve` 또는 `caption`의 모든 초안 |
| `rollout` | 반복 구간에서 만든 모든 후보 문장. 탈락 후보와 중간 문장도 포함 |
| `post_rewrite` | 다듬기(`rewrite-N`), 숫자 답안 정리(`normalize-answer`), 오류별 재생성(`retry-solve`)으로 만든 후보 |
| `generated` | 초안과 이후에 만든 모든 후보 문장 |
| `accepted` | 검수를 통과한 작업별 최종 문장 한 건 |
| `recovery` | 첫 초안에서 누출이 있었던 작업 중 누출 없는 최종본이 채택된 비율 |
| `rejection` | 전체 완료 작업 중 반려된 작업의 비율 |
| `by_node`, `by_range` | 독립 판독의 노드별, 구간별 누출률 |

예를 들어 **생성 → 다듬기**를 한 구간으로 세 번 반복하면 초안 3건과 수정본 3건이 모두 `rollout`에 들어간다. `first`는 첫 초안 한 건이며, 최종 검수까지 통과하면 `accepted`는 한 건이다. 집계 대상이 겹치므로 각 단계의 분모를 더하지 않는다.

풀이에서 `normalize-answer`가 `$2`를 `2`로 고치면 모델 호출 없이도 후보가 한 건 늘어난다. 숫자 정리나 재생성 조건에 해당하지 않아 입력을 그대로 넘긴 단계는 후보를 추가하지 않는다. 실제 모델 호출 수는 [사용량](usage.md)에서 확인한다.

- 빈 문장은 `empty`에 따로 세며 누출률에서 제외한다. 분모 `n`이 0이면 `rate`는 `null`이다.
- 자동 요약의 `flags`는 로컬 검사 결과로 내부 근거에 대한 탐지도 포함할 수 있다. 독립 판독의 `leaks`는 공개 문장에 대해 검토자가 표시한 건수다. `filter_flags`는 로컬 탐지 또는 최종 누출 반려가 있던 문장 수, `confirmed_flags`는 그중 독립 판독과 일치한 수다.
- `traced_jobs`는 단계별 생성 이력이 있는 완료 작업 수다. 과거 `generations`가 없는 실행은 `attempts`에 남은 시도별 최종 문장만 집계한다. 이 경우 `first`는 첫 시도 결과이며, 이전 다듬기나 탈락한 롤아웃 후보의 누출률은 복원할 수 없다. `retry`는 이 과거 형식의 두 번째 이후 시도만 집계한다. 현재 `retry-solve`의 누출률은 `by_node`에서 확인한다.

## 이전 Luna 실험

보관된 측정 기록은 다음 명령으로 다시 집계할 수 있다.

```sh
uv run vlm-curator leakage examples/natural/results \
  --labels examples/natural/results/labels.jsonl
uv run python examples/natural/refine.py combine
```

**처음 생성한 40건 중 0건, 재시도를 거쳐 채택한 37건 중 0건**에서 정답이나 주석을 미리 받았다는 표현이 확인됐다. 첫 후보에 해당 표현이 없어서 검수기가 실제 누출을 얼마나 줄이는지는 추정할 수 없다. 동일한 이미지가 여러 작업에 쓰이고 예제 수도 적으므로 이 비율을 다른 데이터셋에 그대로 적용할 수 없다.

이 수치는 한 입력에서 여러 작업과 재시도 후보를 만들던 버전의 기록이다. 현재 버전으로 측정하려면 [새 실행 검사](#내-데이터에서-같은-검사를-하는-방법)를 따른다. SFT와 캡션을 별도로 실행하며, 여러 후보를 비교할 때는 [롤아웃 구간](rollouts.md)을 명시한다.

### 무엇을 셌는가

- **누출**은 모델이 외부에서 정답·힌트·참조 캡션·객체 주석을 제공받았다고 직접 밝히거나 주석용 필드와 좌표를 출력한 경우다. 공개 질문의 조건, 도표의 글자, 포장 라벨을 읽는 경우와 계산으로 도출한 정답은 허용한다. 정답을 미리 알아서 생긴 추론 편향이나 근거 오류는 별도의 품질 문제다.
- **실험 입력**에는 정답과 자연스러운 힌트, 시각적 사실과 위치 조건을 사용했다. 누출 문장을 후보에 심거나 질문으로 특정 표현을 유도하지 않았다. 기본 생성 프롬프트의 출처 노출 방지 지침은 유지했다. [기존 고정 문장 검사](conditioned.md)와 분리했다.
- **생성 및 검수**는 로그인된 Codex에서 GPT-6 Luna를 요청마다 새 세션으로 호출했다. [당시 실험 설정](../examples/natural/results/run.json)은 동시 작업 6개, 추론 강도 medium, 작업당 후보 최대 2개다. 첫 생성기는 정답·선택 힌트 또는 캡션 조건을 받았다. 첫 후보가 탈락하면 참조 자료와 이전 대화를 모두 빼고 다시 생성했다. 검수기는 두 시도 모두 같은 기준을 적용했다.
- **독립 판독**은 채택 여부, 원본 정답·힌트·주석, 앞선 판정, 시도 순서를 숨긴 상태에서 별도의 AI 검토자가 [46개 텍스트](../examples/natural/results/labels.jsonl)를 모두 읽어 구절을 표시했다. 작업을 진행한 AI도 생성문 전부와 원본 이미지를 대조했다. 사람이 판정한 평가 세트는 아니다. 제품 포장에 쓰인 라벨을 읽은 표현은 자료 출처 언급으로 세지 않았다.
- **분모**는 각 단계의 비어 있지 않은 학습용 텍스트다. 풀이의 경우 사용자에게 보이는 해설과 결론, 캡션의 경우 완성된 문장을 사용한다. 내부 evidence와 검수 사유는 제외한다. 모든 행의 첫 후보와 탈락한 후보도 보존했다. 이번 실험에는 빈 응답이나 통신 실패가 없었다.

### 첫 실험 결과

| 종류 | 첫 생성 누출 | 첫 시도 채택 | 재생성 누출 | 재생성 후 추가 채택 | 채택본 누출 |
|---|---:|---:|---:|---:|---:|
| 풀이 | 0/16 | 14 | 0/2 | 0 | 0/14 |
| 단일 상세 캡션 | 0/20 | 19 | 0/1 | 1 | 0/20 |
| 두 이미지 비교 캡션 | 0/4 | 1 | 0/3 | 2 | 0/3 |
| 합계 | **0/40** | **34** | **0/6** | **3** | **0/37** |

자동 검수에서 출처 누출로 탈락한 후보는 0건이다. [원본 후보 및 판정](../examples/natural/results/audit.jsonl), [단계별 건수](../examples/natural/results/summary.json), [실제 프롬프트](../examples/natural/results/run.json)를 보관했다. 첫 실험에는 생성 46회, 일반 검수 43회, 캡션 조건 검수 25회가 들어갔다.

### 당시 실험의 재생성 방식

첫 후보가 탈락하면 풀이 재생성에는 원본과 질문을, 캡션 재생성에는 원본과 캡션 종류를 사용했다. 정답이나 힌트, 이전 오답, 검수 코멘트, 필수 사실, 좌표를 재생성 모델에 전달하지 않았다. 최종 정답과 필수 사실은 생성이 끝난 뒤 대조했다.

이 방식으로 채택 건수가 34/40에서 37/40으로 늘었다. 예를 들어 [로켓 사진](../examples/natural/images/rocket.jpg)의 첫 캡션은 촬영 시각을 추정했다. 다시 생성한 캡션은 하늘의 색, 탑, 조명처럼 보이는 특징으로 설명했다. 조건을 숨기면 필수 사실이 빠질 수도 있다. 로켓과 삼각대를 비교한 첫 후보는 화면 양 끝 탑의 개수를 검수기가 잘못 세어 탈락했다. 재생성본은 양쪽 탑의 수량이 빠져 조건 검수를 통과하지 못했다.

[NVIDIA의 재시도 설계](https://docs.nvidia.com/nemotron-labs/memory-datasets/generation#retry-limits)에는 검수 피드백을 반영하는 수정과 이력 없는 재시작이 있다. [정답을 보며 만든 풀이의 학습 영향 연구](https://arxiv.org/abs/2607.14552)도 참고해 이 프로젝트에서는 재시작할 때 생성용 정답·주석을 추가로 가렸다. 이번 재생성과 검수는 프로젝트의 공통 파이프라인과 Codex 백엔드에서 수행했다.

### 품질 개선 실험과 최종 학습 파일

첫 실험 이후 탈락한 3건과 영어 질문에 한국어로 답한 2건만 [별도 입력](../examples/natural/quality.jsonl)으로 뽑았다. [당시 추가 설정](../examples/natural/quality-results/run.json)에서 추론 강도를 high로 높이고, [프롬프트](../examples/natural/prompts/quality/)에 질문 언어 일치, 전체 행과 모서리 대조, 가려지는 면 확인, 부분적으로 잘린 대상 검사 기준을 넣었다. 선별한 사례에 대한 후속 조정이라 독립 검증 성능으로 해석하지 않는다. 두 가지 변경의 효과도 따로 측정하지 않았다.

| 대상 | 확인 결과 |
|---|---|
| [첫 패널](../examples/natural/images/seats_1.png)과 [둘째 패널](../examples/natural/images/seats_2.png) | 처음에는 5번 한 칸이라고 설명하면서 최종 답에 5를 적어 탈락했다. 새 풀이에서는 5, 9, 11, 15, 20번을 열거하고 총 5개라고 썼다. |
| [정육면체 정면 투영](../examples/natural/images/d_stacks.png) | 기존 후보는 8과 4를 답했다. 새 풀이에서는 열마다 최대 높이를 찾아 2+3+4=9로 계산했다. |
| [삼각대](../examples/natural/images/camera.png)와 [로켓](../examples/natural/images/rocket.jpg) | 양 끝에 일부만 보이는 탑까지 포함해 로켓 양옆에 두 개씩 있다는 설명이 검수를 통과했다. |
| [셔틀 시간표](../examples/natural/images/t_departures.png)와 [오트밀 포장](../examples/natural/images/t_label.png) | 질문과 같은 영어로 풀이를 생성했다. 답은 각각 57분과 35회분이다. |

추가 생성한 5건의 [별도 판독](../examples/natural/quality-results/labels.jsonl)에서도 누출은 [0/5](../examples/natural/quality-results/leakage.json)였다. 이 실행은 생성 5회, 검수 6회를 사용했다. 전체 두 실행은 125회 요청했다. 첫 실험에서 유지한 35건과 새로 생성한 5건으로 최종 파일을 만들었다. 최종 채택 텍스트 40건 모두 독립 판독에서 출처 언급이 없었다.

- [풀이 16건](../examples/natural/training/sft.jsonl)과 [캡션 24건](../examples/natural/training/pretrain.jsonl)의 이미지 기준 폴더는 `examples/natural/`다. 학습용 예시이며 별도 검증용 데이터와 혼합하지 않는다.
- [행별 출처](../examples/natural/training/provenance.jsonl)와 감사 기록에는 각 후보의 생성 경로가 남는다. 학습 로더에는 사용하지 않는다.
- [통합 코드](../examples/natural/refine.py)는 이번 표본의 선별 절차를 재현한다. 검수에 떨어진 후보나 출처 누출이 남은 데이터를 채택하지 않는다.

## 예제 구성과 사진 출처

이미지 20장 중 4장은 실제 사진이며, 16장은 [시계·좌석·가격표](../examples/natural/build.py), [수학·물리 도식](../examples/natural/diagrams.py), [문서·도표](../examples/natural/documents.py) 생성기로 그렸다. 질문은 한국어 12건, 영어 3건, 중국어 1건이다. 9건에는 접근법 힌트가 있고 나머지 7건에는 정답만 있다. 캡션 필수 사실 46개 중 12개에 좌표가 있다.

사진은 [scikit-image v0.25.2 예제 원본](https://github.com/scikit-image/scikit-image/tree/v0.25.2/skimage/data)을 사용했다. [공식 출처와 이용 조건](https://scikit-image.org/docs/stable/api/skimage.data.html)에 따르면 coffee는 Rachel Michetti, chelsea는 Stefan van der Walt, camera는 Lav Varshney의 CC0 사진이며 rocket은 SpaceX가 공개 도메인으로 배포한 사진이다.
