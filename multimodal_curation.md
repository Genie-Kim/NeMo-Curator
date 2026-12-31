# 이미지 1~2장으로 캡션과 시각 추론 SFT 데이터 만들기

기준은 [NeMo Curator v1.4.0](https://github.com/NVIDIA-NeMo/Curator/releases/tag/v1.4.0)과 [이 버전의 합성 데이터 패키지가 지정한 Data Designer 0.9.1](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/pyproject.toml#L287-L295)이다. 아래는 질문과 정답이 있고 풀이가 비어 있는 경우를 위한 설계 예시다.

## 기능을 고르는 기준

| 도구 | 직접 지원하는 작업 | 이 태스크에서의 역할 |
|---|---|---|
| [Curator Text](https://docs.nvidia.com/nemo/curator/latest/curate-text) | JSONL·Parquet 입출력, 공개 문서 수집, 언어 감지·번역, 정규화, 규칙·분류기 기반 품질 판정, 정확·유사·의미 중복 제거 | 원본과 생성 결과의 품질 관리. 같은 질문이라도 이미지가 다르면 다른 문제일 수 있으므로 질문만으로 중복을 판정하지 않는다. |
| [Curator 합성 데이터](https://docs.nvidia.com/nemo/curator/v26.09/curate-text/synthetic) | 다국어 QA, 문서 기반 QA, 문체 변환, 지식 추출, 요약, Data Designer 연동 | `DistillStage`의 역할은 문서 압축이다. 기존 시각 QA의 풀이 생성에는 `DataDesignerStage`와 VLM을 사용한다. |
| [Curator Interleaved](https://docs.nvidia.com/nemo/curator/v26.09/curate-text/process-data/interleaved/filters) | 이미지 선명도, QR 코드, 이미지·텍스트 비율, CLIP 유사도 기반 필터링 | 대략적인 정합성 검사용. CLIP으로 숫자나 두 이미지의 관계를 판정하지 않는다. |
| [Nemotron OCR](https://docs.nvidia.com/nemo/curator/v26.09/curate-text/synthetic/nemotron-ocr) | 단어와 위치 추출, 검증 및 OCR 질의응답 생성 | 문서나 차트의 텍스트 확인을 보조한다. |
| [Curator Image](https://docs.nvidia.com/nemo/curator/v26.09/curate-images/process-data)와 [Video](https://docs.nvidia.com/nemo/curator/latest/curate-video/process-data/captions-preview) | 정지 이미지의 임베딩·미적 품질·NSFW 필터, 영상 구간별 캡션 생성·개선 | 정지 이미지 캡션은 아래 Data Designer 설정으로 생성한다. |

소규모라면 [Data Designer의 다중 이미지 예제](https://docs.nvidia.com/nemo/datadesigner/dev-notes/vlm-long-document-understanding)로 먼저 실험하고 분산 처리가 필요할 때 Curator를 연결한다. [`extract_reasoning_content=True`](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/packages/data-designer-engine/src/data_designer/engine/column_generators/generators/llm_completion.py#L120-L141)는 모델이 별도로 돌려준 추론 필드를 저장한다. 이 옵션만으로 기존 정답에 풀이가 생기지는 않는다.

## 학습 단위

| 용도 | 모델 입력 | 학습할 텍스트 |
|---|---|---|
| 사전학습용 개별 캡션 | 이미지 한 장 | 핵심 장면을 설명하는 짧은 캡션 또는 세부 묘사 |
| 사전학습용 비교 캡션 | 순서가 고정된 관련 이미지 두 장 | 공통 대상과 눈으로 확인되는 차이 |
| 추론 SFT | 이미지 1~2장과 질문 | 근거를 연결한 간결한 풀이와 최종 답 |
| 단답 SFT | 이미지 1~2장과 단답 지시가 있는 질문 | 검증된 최종 답만 |

같은 이미지가 여러 질문에 쓰이면 개별 캡션은 이미지 ID별로 한 번만 생성한다. 연관 이미지와 문서 원본이 학습·평가 세트 양쪽에 나타나지 않게 원본 단위로 분할한다. 정답만 있고 질문 자체가 없으면 먼저 질문이나 태스크 명세를 확보한다. 새로 생성한 질문은 별도 데이터로 표시한다.

## 입력 구성

한 행에 한 문제를 저장한다. `images`는 순서 있는 URL 목록이며, 다음은 가상의 예시다.

```json
{"sample_id":"ex-01","images":["https://example.org/a.png","https://example.org/b.png"],"question":"첫 번째 표에 비해 두 번째 표의 A 상품 판매량은 몇 개 늘었나?","gold_answer":"5개","requires_both":true}
```

[Curator의 DataDesignerStage](https://docs.nvidia.com/nemo/curator/latest/curate-text/synthetic/nemo-data-designer)는 `DocumentBatch`를 입력으로 쓴다. 이미지와 텍스트가 여러 행으로 나뉜 `InterleavedBatch`를 쓰면 먼저 `sample_id`로 모으고 `position` 순으로 정렬해 위 구조로 변환한다. [CLIP 필터](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/nemo_curator/stages/interleaved/filter/clip_score_filter.py#L66-L73)는 개별 이미지를 제거할 수 있고 [남은 행의 순번도 다시 매긴다](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/nemo_curator/stages/interleaved/stages.py#L120-L130). 필터 전후에 원본 이미지 ID 목록을 순서까지 대조하고, 달라진 문제는 격리한다.

## Data Designer 설정 예시

아래 코드는 열 구성만 정의한다. `teacher`와 `judge`는 실제 모델을 등록할 때 쓸 별칭이다. 두 모델의 서버 모두 한 요청에 이미지 두 장을 처리할 수 있어야 한다. 예시는 모델 서버가 접근할 수 있는 URL을 사용한다. 비공개 PNG를 직접 전달할 때는 [ImageContext](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/packages/data-designer-config/src/data_designer/config/models.py#L82-L123)에 `data_type=dd.ModalityDataType.BASE64, image_format=dd.ImageFormat.PNG`를 지정하고, 접두사 없이 인코딩한 PNG 문자열 목록을 쓴다.

```python
import data_designer.config as dd
from pydantic import BaseModel

class Evidence(BaseModel):
    image_index: int
    fact: str

class Solution(BaseModel):
    answerable: bool
    evidence: list[Evidence]
    explanation: str
    answer: str

media = [dd.ImageContext(column_name="images", data_type=dd.ModalityDataType.URL)]

solve = dd.LLMStructuredColumnConfig(
    name="candidate",
    model_alias="teacher",
    multi_modal_context=media,
    output_format=Solution,
    prompt=(
        "질문에 답하라. 이미지 번호는 입력 순서대로 1부터 시작한다. "
        "evidence에는 답에 필요한 이미지별 관찰과 그 위치를 적어라. "
        "explanation에는 관찰이 답을 뒷받침하는 비교나 계산을 간결하게 적어라. "
        "answer에는 단위를 포함한 최종 답만 적어라. "
        "근거가 부족하면 answerable을 false로 두고 answer는 빈 문자열로 남겨라. "
        "질문은 다음과 같다. {{ question }}"
    ),
)

verify = dd.LLMJudgeColumnConfig(
    name="review",
    model_alias="judge",
    multi_modal_context=media,
    prompt=(
        "원본에서 필요한 값과 대상을 직접 확인하고 계산을 다시 하라. "
        "후보의 각 주장이 해당 이미지의 근거와 맞는지 평가하라. "
        "질문은 {{ question }} 이다. 두 장 모두 필요한지 표시한 값은 "
        "{{ requires_both }} 이다. 평가할 후보는 {{ candidate }} 이다."
    ),
    scores=[
        dd.Score(name=name, description=criterion,
                 options={"0": "오류 또는 확인 불가", "1": "확인됨"})
        for name, criterion in [
            ("visual", "이미지 번호, 위치, 대상, 문자, 수치와 단위가 모두 정확하다."),
            ("logic", "제시한 관찰만으로 비교나 계산이 성립하고 최종 답이 맞다."),
            ("coverage", "필요한 모든 이미지에서 답에 기여하는 근거를 제시했다."),
        ]
    ],
)

caption = dd.LLMTextColumnConfig(
    name="caption",
    model_alias="teacher",
    multi_modal_context=media,
    prompt=(
        "한 장이면 주요 대상과 장면을 먼저 설명하고, 식별할 수 있는 수량, "
        "위치 관계, 읽을 수 있는 핵심 글자를 덧붙여라. 표와 차트는 제목, "
        "행·열 또는 축, 단위와 대표 수치를 연결하라. 두 장이면 첫째와 "
        "둘째를 구분해 공통점과 확인 가능한 차이를 서술하라. "
        "촬영 순서, 변화의 원인, 인물의 의도, 읽히지 않는 글자를 추정하지 마라."
    ),
)
```

## 생성과 채택

1. **풀이 생성** — [NVIDIA의 다중 이미지 QA 예제](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/docs/assets/recipes/vlm_long_doc/07-multi-page-windowed-qa-sdg.py#L663-L689)에서 질문 생성 단계는 생략한다. 기존 질문을 사용해 `solve`를 실행한다. 첫 시도에서 정답을 프롬프트에 넣지 않는다. 어려운 문제에는 다른 교사나 다른 샘플링으로 재시도하고 후보별 ID를 기록한다.
2. **정답 대조** — `answerable`이 참이고 정답이 일치하는 후보만 검증한다. 객관식은 선택지 대응을 확인하고, 수치는 단위와 허용 오차를 적용한다. 자유 서술형은 동치 표현을 허용하되 모순이 있으면 보류한다. 모두 실패하면 원본과 라벨을 재점검한다.
3. **근거 검증** — [NVIDIA의 VLM 평가 예제](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/docs/assets/recipes/vlm_long_doc/09-frontier-judge-sdg.py)를 참고해 별도 실행에서 `verify`를 사용한다. 후보와 원본 이미지를 함께 넣는다. 최초 실험에서는 세 항목이 모두 1인 후보만 채택한다. 두 장이 필수면 근거에 1번과 2번이 모두 등장해야 하고, 두 관찰이 각각 결론에 필요해야 한다. [Curator 1.4.0의 기본 Judge YAML 처리 코드](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/nemo_curator/eval/llm_judge/workflow.py#L220-L242)는 이미지 설정을 넘기지 않으므로 위처럼 직접 구성한다.
4. **캡션 생성** — [이미지 설명 예제](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/docs/notebook_source/4-providing-images-as-context.py#L160-L211)를 참고한다. `caption`은 질문·정답 없이 이미지별로 한 번씩 실행하고, 비교가 의미 있는 쌍에 한해 두 장을 함께 넣어 한 번 더 실행한다. 다른 VLM에 원본과 캡션을 보내 개별 주장을 대조한다. 글자·단위·축은 OCR이나 원본 표가 있으면 교차 확인한다.
5. **학습 형식** — SFT 응답에는 검증된 설명과 답을 넣는다. 점수, 후보 ID, 검수 사유는 학습 응답에서 제외한다. 단답만 요구한 질문은 단답 지시를 유지하거나, 설명까지 요구하도록 지시를 바꿔 별도 샘플을 만든다.

가상의 표에서 A 상품 판매량이 각각 12개와 17개라면 충분한 풀이 예시는 “첫 번째 표의 A 상품 판매량은 12개이고 두 번째 표는 17개다. 따라서 17 − 12 = 5개 늘었다.”이다. 양쪽 표의 수치를 13개와 18개로 잘못 읽은 후보도 답은 5개가 된다. 이런 오류는 최종 답만 대조하면 통과한다.

## 소규모 평가

한 장, 두 장 필수, 두 장 중 한 장만 필요한 문제를 나눠 표본 검수한다. 정답 일치율과 별도로 **정답이 맞은 후보 중 시각적 근거가 틀린 비율**과 **캡션의 검증 가능한 주장 중 틀린 비율**을 집계한다. 두 장이 필요한 문제는 한 장씩 가렸을 때 여전히 풀리는지 점검한다. 순서 의존 문제는 두 장을 맞바꾸고 바뀐 정답도 함께 검증한다. 우연히 맞힐 수 있는 문제는 이 검사만으로 자동 탈락시키지 않는다.

공개 비교 자료로 [NVIDIA Mantis-Instruct CoT](https://huggingface.co/datasets/nvidia/Nemotron-VLM-Dataset-v2/blob/main/mantis_instruct_cot/README.md)의 라벨 구성과 [Nemotron의 풀이 검수 기준](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/docs/train-models/faq/index.md#how-do-you-handle-samples-whose-final-answer-is-correct-but-whose-reasoning-path-is-poor)을 참고할 수 있다. 위 프롬프트와 채택 기준은 이 작업을 위한 제안이며 실제 모델의 성능 측정 결과는 없다.
