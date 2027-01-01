# 정답·힌트로 풀이 만들기와 필수 요소를 반영한 캡션

[위키 홈](README.md) · [풀이 입력](../examples/conditioned/samples-sft.jsonl) · [캡션 입력](../examples/conditioned/samples-caption.jsonl) · [기본 프롬프트](../src/vlm_curator/prompts/reference/) · [실험 기록](../examples/conditioned/metrics.json)

정답은 있지만 풀이가 없는 문제나, 캡션에 꼭 들어가야 할 위치·상황이 있는 이미지에 `conditioning = "reference"`를 사용한다. 생성 모델은 추가 자료를 보고, 학생에게는 원본에서 확인할 수 있는 설명을 학습시킨다. 생성에 어떤 자료를 썼는지는 `run.json`과 `audit.jsonl`에 남긴다.

## 먼저 결과 보기

| [기하 문제](../examples/conditioned/triangle.png) | [도형 배치](../examples/conditioned/shapes.png) |
|---|---|
| ![직각삼각형 ABC와 빗변에 내린 높이 BD](../examples/conditioned/triangle.png) | ![왼쪽의 원과 오른쪽의 삼각형 및 정사각형](../examples/conditioned/shapes.png) |

**기하 문제**의 질문은 선분 BD의 길이다. 정답 12와 피타고라스 정리, 넓이 비교에 대한 힌트 두 개를 제공했다. [Luna가 생성한 SFT 응답](../examples/conditioned/sft.jsonl)은 다음과 같다.

> 피타고라스 정리로 AC=√(15²+20²)=25이다. 삼각형 ABC의 넓이를 두 방식으로 나타내면 (15×20)/2=(25×BD)/2이므로 BD=12.  
> 12

**도형 배치**에는 필수 사실 세 개와 각 도형의 경계 상자를 제공했다. [Luna의 사전학습용 캡션](../examples/conditioned/pretrain.jsonl)은 위치를 자연어로 표현했다.

> 흰 배경에 세 가지 색 도형이 놓여 있다. 왼쪽에는 빨간 원이 있고, 오른쪽 위에는 꼭짓점이 위를 향한 노란 삼각형이 있다. 삼각형 바로 아래에는 파란 정사각형이 배치되어 있다.

## 내 데이터로 실행하기

[기본 설정](../configs/local.toml)의 `[pipeline]` 안에서 `conditioning = "reference"`로 변경한다. 설정을 생략하면 기존 `blind` 모드로 실행한다. 이 모드에서는 문제의 정답은 로컬 대조에만 사용하며 힌트와 캡션 조건을 무시한다.

**SFT 전용 파일**은 `sft = true`와 `captions = []`를 사용한다.

```jsonl
{"sample_id":"q1","images":["triangle.png"],"question":"BD의 길이는 얼마인가? 풀이를 쓰고 마지막 줄에 숫자만 적어라.","gold_answer":"12","hints":["삼각형 ABC의 넓이를 두 가지 방법으로 계산할 수 있다."]}
```

**캡션 전용 파일**은 `sft = false`와 `captions = ["dense"]`를 사용한다.

```jsonl
{"sample_id":"c1","images":["shapes.png"],"caption_conditions":[{"fact":"왼쪽에 빨간 원이 있다.","bbox":[0.125,0.3,0.375,0.7]},{"fact":"노란 삼각형 바로 아래에 파란 정사각형이 있다."}]}
```

- **정답만 있는 문제**에는 `question`과 `gold_answer`를 넣고 `hints`를 생략한다. 힌트는 접근법에 관한 선택적 조언이다. 문제에 필요한 전제라면 학생도 볼 수 있게 질문에 넣는다. 풀이를 학습시키려면 `answer_only`를 생략하거나 `false`로 둔다.
- **캡션**은 `caption_conditions`의 각 `fact`를 필수로 다룬다. 정확한 상황 묘사만 있어도 된다. `bbox`가 있으면 그 안의 대상과 캡션의 위치 표현까지 검사한다. 서로 다른 사실은 나눠 쓰면 누락된 항목을 찾기 쉽다. 여러 필수 요소를 다룰 때는 `captions = ["dense"]`부터 시작한다.
- **좌표**는 왼쪽 위를 원점으로 한 `[x1, y1, x2, y2]`다. 픽셀 경계값을 각각 `[왼쪽/W, 위/H, 오른쪽/W, 아래/H]`로 나눈다. 예를 들어 800×500에서 `[100,150,300,350]`은 `[0.125,0.3,0.375,0.7]`이다. 범위는 0~1이고 너비와 높이는 양수여야 한다.
- **이미지 두 장**은 각 사실의 `image_index`에 1 또는 2를 쓴다. 기본은 1이다. 두 이미지를 원래 순서로 함께 처리한다. [비교 캡션이 활성화된 경우](data.md#한-행에서-생성할-작업) 기본적으로 두 장의 차이와 공통점을 설명한다. 두 장의 필수 사실을 모두 검사하려면 양쪽에 조건을 적는다.
- **작업 종류**는 데이터셋이 정한다. SFT는 질문과 정답이 있어야 하고, `reference` 캡션은 필수 사실이 있어야 한다. 풀이 요청에는 캡션 조건을, 캡션 요청에는 문제·정답·힌트를 전달하지 않는다.

로그인한 [Codex CLI](codex-luna.md)에서 아래 명령을 실행할 수 있다. `validate`만 오프라인 검사다. 실제 실행은 Codex 이용량을 사용하므로 매번 새 폴더를 지정하거나 [재개 조건](operations.md)을 확인한다.

```sh
uv run vlm-curator validate --config configs/conditioned-luna.toml \
  --input examples/conditioned/samples-sft.jsonl
uv run vlm-curator validate --config configs/conditioned-luna-captions.toml \
  --input examples/conditioned/samples-caption.jsonl

uv run vlm-curator run --config configs/conditioned-luna.toml \
  --input examples/conditioned/samples-sft.jsonl --output runs/reference-sft
uv run vlm-curator run --config configs/conditioned-luna-captions.toml \
  --input examples/conditioned/samples-caption.jsonl --output runs/reference-caption
```

전체 데이터에는 `--input data/train.jsonl --workers 10`을 사용한다. 모델 서버와 [NVIDIA 백엔드](nvidia.md)에도 같은 모드가 적용된다. 두 Luna 예제 모두 동시 작업 상한이 2개다. 기본 경로에서는 샘플 한 건에 대해 풀이 최대 2회, 캡션 최대 3회 요청한다.

## 채택 기준과 프롬프트 조정

| 단계 | 모델에 보내는 정보 | 확인하는 내용 |
|---|---|---|
| `solve` | 이미지, 질문, `${reference}`에 담긴 정답·힌트 | 그림의 표시와 질문에서 결론이 도출되는 짧은 교육용 해설 |
| `caption` | 이미지, 유형, `${conditions}`에 담긴 필수 사실·좌표 | 관찰할 수 있는 내용을 장면과 연결한 문장 |
| 로컬 검사 | 모델 호출 없음 | 답·별칭 대조, 이미지별 근거, 빈 결과, 메타데이터 표현, 좌표 목록 |
| `judge_solution` 또는 `judge_caption` | 원본 이미지, 질문 또는 유형, 생성 후보 | 시각적 근거, 논리, 완전성, 독자가 추가 자료 없이 이해할 수 있는지 |
| `judge_conditions` | 이미지, 캡션, 유형, 조건 목록 | 모든 필수 사실과 위치를 하나씩 확인하고 실제 캡션 구절을 인용 |

검수기는 후보에 적힌 결론은 볼 수 있다. 정답표와 힌트 원문을 별도로 받지 않는다. 캡션의 마지막 검수에서만 조건을 다시 보여 준다. 조건별 `visible`, `covered`, `position_matches`가 모두 참이어야 하며, 프로그램이 각 번호가 정확히 한 번 나왔는지와 `quote`가 실제 캡션에 있는지를 검사한다. `reference_leak`은 메타데이터 노출, `not_standalone`은 추가 전제에 의존하거나 답만 반복하는 후보, `condition_missing`은 필수 사실 누락, `condition_position_mismatch`는 위치 오류를 뜻한다.

```sh
uv run vlm-curator prompts --conditioning reference --output prompts/ref-v2
# prompts/ref-v2/solve.txt를 편집한다.
uv run vlm-curator run --config configs/conditioned-luna.toml \
  --input examples/conditioned/samples-sft.jsonl --prompt-dir prompts/ref-v2 --output runs/ref-v2
uv run vlm-curator compare runs/reference-sft runs/ref-v2 --changes runs/ref-diff.jsonl
```

`solve.txt`에는 `${question}`과 `${reference}`가 필요하다. `caption.txt`에는 `${kind}`와 `${conditions}`가 필요하며 두 생성 템플릿 모두 `${attempt}`를 쓸 수 있다. `judge_conditions.txt`는 `${conditions}`와 `${candidate}`를 요구한다. 나머지 두 검수 템플릿은 [기본 모드의 변수](prompts.md)만 받는다. 검수 기준을 고정하고 생성 템플릿만 바꿔 실험한다.

## 정답을 받았다는 표현 걸러내기

실제 생성에서 출처 언급이 얼마나 발생했는지 확인하려면 [자연 발생 실험](natural.md)을 참고한다. 아래 고정 문장 시험은 검수기의 특정 동작을 확인하는 용도다.

“정답을 3이라고 했으므로”는 출처를 드러낸다. “따라서 정답은 3이다”는 정상적인 결론이다. 숫자나 ‘정답’이라는 단어 하나만으로 구별할 수 없으므로 두 단계로 검사한다.

1. [로컬 검사](../src/vlm_curator/conditioning.py)에서 정답을 전달받았다는 표현과 주석·캡션 출처를 언급하는 표현을 찾는다. 걸린 후보는 모델 검수 전에 제외한다.
2. 조건부 검수의 `judge_solution`과 `judge_caption`은 후보가 추가 자료를 받았다고 밝힌 구절을 `source_mention`에 그대로 인용한다. 이런 언급이 없으면 빈 문자열을 쓴다. 인용이 있으면 다른 항목이 모두 통과해도 `reference_leak`으로 제외한다. 검수에서 탈락하면 처리를 마친다. 여러 후보를 각각 검수하려면 [롤아웃 구간](rollouts.md)에 해당 검수 노드를 포함한다.

파란 원 세 개가 있는 [같은 이미지](../examples/images/a.png)를 놓고 고정된 풀이와 캡션의 첫 구절만 바꿔 [Luna 검수 결과](../examples/conditioned/attribution-check.json)를 비교했다. 기존 검수는 “정답을 3이라고 했으므로”를 붙인 풀이까지 채택했다. 보완 후 해당 문구는 로컬 검사와 별도로 실행한 Luna 검수 양쪽에서 걸렸다. “함께 받은 묘사를 참고하면”은 로컬 검사를 지나갔지만 검수기가 해당 구절을 인용했다. 두 문구를 뺀 후보는 각각 통과했다. 이 실험은 직접 작성한 후보에 대한 검수 시험으로 자연 발생하는 누출 빈도를 측정하지 않았다.

기존 `reference` 실행과 검수 형식이 달라서 새 출력 폴더를 사용한다. 사용자 정의 검수 프롬프트도 `source_mention`의 인용 규칙을 반영해야 한다. `blind` 모드에는 변경이 없다.

## Luna로 확인한 범위

[실험 기록](../examples/conditioned/metrics.json)은 같은 `gpt-6-luna`를 생성과 검수에 별도 세션으로 호출한 결과다. [예제 생성기](../examples/conditioned/build.py)로 기하 문제, 그림, [의도적으로 틀린 입력](../examples/conditioned/contradictions.jsonl)을 재생성할 수 있다.

| 입력 | 결과 |
|---|---|
| 직각삼각형, 정답 12와 힌트 2개 | 빗변 25와 넓이 등식을 사용해 12를 도출해 채택 |
| [판매표 두 장](../examples/luna/samples.jsonl)의 첫 행, 힌트 없이 정답 29만 사용 | 3월 115개, 4월 144개로 계산해 [29를 도출](../examples/luna/conditioned-sft.jsonl)해 채택 |
| 도형 3개의 사실과 좌표 | 필수 사실·위치 3개 모두 통과 |
| 같은 기하 문제에 잘못된 정답 13 | 생성 답이 12여서 `answer_mismatch`로 제외 |
| 빨간 원의 위치를 파란 정사각형으로 지정 | 상세 묘사가 부족하다는 첫 검수의 판정으로 제외. 이 실행은 좌표 검사에 도달하지 않음 |
| 통과한 캡션을 고정하고 원의 좌표만 변경 | [좌표 단독 검사](../examples/conditioned/check_region.py)에서 원만 위치 불일치로 판정 |

```sh
uv run vlm-curator run --config configs/conditioned-luna.toml \
  --input examples/luna/samples.jsonl --limit 1 --output runs/ref-pair
uv run vlm-curator run --config configs/conditioned-luna.toml \
  --input examples/conditioned/contradictions.jsonl --limit 1 --output runs/ref-negative
uv run python examples/conditioned/check_region.py
```

**학습 파일은 `sft.jsonl`과 `pretrain.jsonl`만 사용한다.** `audit.jsonl`과 비교 기록, 체크포인트에는 원래 조건과 검수 내역이 남는다. 학생 입력에 메타데이터를 넣지 않아도 질문 자체에 정답이 들어 있으면 노출된다. 자동 검수는 모든 누출 표현을 탐지하지 못하고, 좌표 일치는 시각 모델의 판정이므로 픽셀 단위의 검증을 보장하지 않는다. 대량 생성 전에 별도 표본에서 순환 논증, 그림에 없는 전제, 위치 오류와 오탈락을 직접 확인한다.

## 관련 연구와 NVIDIA 지원 범위

[NeMo Curator 1.4의 합성 데이터 단계 목록](https://docs.nvidia.com/nemo/curator/v26.09/curate-text/synthetic)에서 이 생성·검수 절차를 모두 제공하는 전용 단계는 확인되지 않았다. [NeMo Data Designer의 이미지 입력과 구조화 출력](https://docs.nvidia.com/nemo/datadesigner/latest/concepts/columns)을 포함해 여러 백엔드에서 쓸 수 있도록 이 저장소의 [생성 단계](../src/vlm_curator/pipeline/inference.py)와 [조건 검사](../src/vlm_curator/conditioning.py)에 구현했다.

[STaR 3.2절](https://arxiv.org/pdf/2203.14465#page=4)은 틀린 문제에 정답을 힌트로 제공해 풀이를 다시 생성한다. [LLaVA 3절](https://arxiv.org/pdf/2304.08485#page=3)은 캡션과 경계 상자로 시각 지시 데이터를 합성한다. 여기서는 생성기가 실제 이미지도 함께 본다. [SDFT](https://proceedings.mlr.press/v306/shenfeld26a.html)의 시범을 보는 교사와 학생의 입력을 구분하는 아이디어를 참고했다. 구현 범위는 사전학습·SFT용 오프라인 데이터 생성까지이며 SDFT의 온폴리시 학습은 포함하지 않는다.
