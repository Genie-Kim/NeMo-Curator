# NVIDIA 연동과 시각적 근거 검증의 설계 배경

[위키 홈](README.md) · [NVIDIA 설치와 실행](nvidia.md) · [조건부 생성](conditioned.md) · [코드 구조](development.md)

기준은 [NeMo Curator v1.4.0](https://github.com/NVIDIA-NeMo/Curator/releases/tag/v1.4.0)과 [이 버전의 합성 데이터 패키지가 지정한 Data Designer 0.9.1](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/pyproject.toml#L287-L295)이다. 이 문서는 초기 조사에서 참고한 도구와 채택 기준을 정리한다. 실행 가능한 구성은 [NVIDIA 어댑터](../src/vlm_curator/nvidia.py)에 있다.

## 기능을 고르는 기준

| 도구 | 직접 지원하는 작업 | 이 태스크에서의 역할 |
|---|---|---|
| [Curator Text](https://docs.nvidia.com/nemo/curator/latest/curate-text) | JSONL·Parquet 입출력, 공개 문서 수집, 언어 감지·번역, 정규화, 규칙·분류기 기반 품질 판정, 정확·유사·의미 중복 제거 | 원본과 생성 결과의 품질 관리. 같은 질문이라도 이미지가 다르면 다른 문제일 수 있으므로 질문만으로 중복을 판정하지 않는다. |
| [Curator 합성 데이터](https://docs.nvidia.com/nemo/curator/v26.09/curate-text/synthetic) | 다국어 QA, 문서 기반 QA, 문체 변환, 지식 추출, 요약, Data Designer 연동 | `DistillStage`의 역할은 문서 압축이다. 기존 시각 QA의 풀이 생성에는 `DataDesignerStage`와 VLM을 사용한다. |
| [Curator Interleaved](https://docs.nvidia.com/nemo/curator/v26.09/curate-text/process-data/interleaved/filters) | 이미지 선명도, QR 코드, 이미지·텍스트 비율, CLIP 유사도 기반 필터링 | 대략적인 정합성 검사용. CLIP으로 숫자나 두 이미지의 관계를 판정하지 않는다. |
| [Nemotron OCR](https://docs.nvidia.com/nemo/curator/v26.09/curate-text/synthetic/nemotron-ocr) | 단어와 위치 추출, 검증 및 OCR 질의응답 생성 | 문서나 차트의 텍스트 확인을 보조한다. |
| [Curator Image](https://docs.nvidia.com/nemo/curator/v26.09/curate-images/process-data)와 [Video](https://docs.nvidia.com/nemo/curator/latest/curate-video/process-data/captions-preview) | 정지 이미지의 임베딩·미적 품질·NSFW 필터, 영상 구간별 캡션 생성·개선 | 정지 이미지 캡션은 VLM에 이미지와 지시문을 함께 전달해 생성한다. |

소규모라면 [Data Designer의 다중 이미지 예제](https://docs.nvidia.com/nemo/datadesigner/dev-notes/vlm-long-document-understanding)로 먼저 실험하고 분산 처리가 필요할 때 Curator를 연결한다. [`extract_reasoning_content=True`](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/packages/data-designer-engine/src/data_designer/engine/column_generators/generators/llm_completion.py#L120-L141)는 모델이 별도로 돌려준 추론 필드를 저장한다. 이 옵션만으로 기존 정답에 풀이가 생기지는 않는다.

## 학습 단위

| 용도 | 모델 입력 | 학습할 텍스트 |
|---|---|---|
| 사전학습용 일반 캡션 | 이미지 1~2장 | 핵심 장면을 설명하는 짧은 캡션 또는 세부 묘사 |
| 사전학습용 비교 캡션 | 순서가 고정된 관련 이미지 두 장 | 공통 대상과 눈으로 확인되는 차이 |
| 추론 SFT | 이미지 1~2장과 질문 | 근거를 연결한 간결한 풀이와 최종 답 |
| 단답 SFT | 이미지 1~2장과 단답 지시가 있는 질문 | 검증된 최종 답만 |

한 입력에서 질문 풀이와 캡션이 모두 필요하면 두 데이터셋으로 분리한다. 이미지 순서, 캡션 유형, 조건과 프로필이 같은 캡션 작업은 실행 안에서 중복을 제거한다. 연관 이미지와 문서 원본이 학습·평가 세트 양쪽에 나타나지 않게 원본 단위로 분할한다. 정답만 있고 질문 자체가 없으면 먼저 질문이나 태스크 명세를 확보한다. 새로 생성한 질문은 별도 데이터로 표시한다.

## 입력 구성

[입력 JSONL](data.md)에 한 행당 한 문제를 저장한다. `images`에는 순서대로 로컬 경로나 URL을 넣는다. 다음은 URL을 쓴 가상의 예시다.

```json
{"sample_id":"ex-01","images":["https://example.org/a.png","https://example.org/b.png"],"question":"첫 번째 표에 비해 두 번째 표의 A 상품 판매량은 몇 개 늘었나?","gold_answer":"5개","requires_both":true}
```

[Curator의 DataDesignerStage](https://docs.nvidia.com/nemo/curator/latest/curate-text/synthetic/nemo-data-designer)는 `DocumentBatch`를 입력으로 쓴다. 이미지와 텍스트가 여러 행으로 나뉜 `InterleavedBatch`를 쓰면 먼저 `sample_id`로 모으고 `position` 순으로 정렬해 위 구조로 변환한다. [CLIP 필터](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/nemo_curator/stages/interleaved/filter/clip_score_filter.py#L66-L73)는 개별 이미지를 제거할 수 있고 [남은 행의 순번도 다시 매긴다](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/nemo_curator/stages/interleaved/stages.py#L120-L130). 필터 전후에 원본 이미지 ID 목록을 순서까지 대조하고, 달라진 문제는 격리한다.

## 공개 레시피를 적용한 방식

- [다중 이미지 QA 예제](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/docs/assets/recipes/vlm_long_doc/07-multi-page-windowed-qa-sdg.py#L663-L689)에서 질문 생성 단계를 생략하고 기존 질문을 사용한다. `blind`에서는 정답을 코드에서만 대조한다. `reference`에서는 생성 모델이 정답과 힌트를 참고하고, 별도 검수 요청에는 이미지와 질문, 후보를 전달한다.
- [VLM 평가 예제](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/docs/assets/recipes/vlm_long_doc/09-frontier-judge-sdg.py)를 참고해 검수 모델도 원본 이미지를 보도록 구성했다. [Curator 1.4.0의 기본 Judge YAML 처리](https://github.com/NVIDIA-NeMo/Curator/blob/v1.4.0/nemo_curator/eval/llm_judge/workflow.py#L220-L242)와 구분해, 생성과 검수 모두 [구조화된 응답](../src/vlm_curator/recipe.py)을 검사한다.
- [이미지 설명 예제](https://github.com/NVIDIA-NeMo/DataDesigner/blob/v0.9.1/docs/notebook_source/4-providing-images-as-context.py#L160-L211)처럼 이미지를 문맥으로 전달한다. 비교 캡션은 두 이미지를 입력 순서대로 함께 제시한다. 조건부 캡션에서는 원본에 비춰 필수 사실과 위치를 추가 검수한다.
- [학습 파일](data.md#결과-파일)에는 최종 답변과 캡션을 담는다. 후보별 근거와 검수 이력은 감사 기록에 남긴다.

가상의 표에서 A 상품 판매량이 각각 12개와 17개라면 충분한 풀이 예시는 “첫 번째 표의 A 상품 판매량은 12개이고 두 번째 표는 17개다. 따라서 17 − 12 = 5개 늘었다.”이다. 양쪽 표의 수치를 13개와 18개로 잘못 읽은 후보도 답은 5개가 된다. 이런 오류는 최종 답만 대조하면 통과한다.

## 소규모 평가

한 장, 두 장 필수, 두 장 중 한 장만 필요한 문제를 나눠 표본 검수한다. 정답 일치율과 별도로 **정답이 맞은 후보 중 시각적 근거가 틀린 비율**과 **캡션의 검증 가능한 주장 중 틀린 비율**을 집계한다. 두 장이 필요한 문제는 한 장씩 가렸을 때 여전히 풀리는지 점검한다. 순서 의존 문제는 두 장을 맞바꾸고 바뀐 정답도 함께 검증한다. 우연히 맞힐 수 있는 문제는 이 검사만으로 자동 탈락시키지 않는다.

공개 비교 자료로 [NVIDIA Mantis-Instruct CoT](https://huggingface.co/datasets/nvidia/Nemotron-VLM-Dataset-v2/blob/main/mantis_instruct_cot/README.md)의 라벨 구성과 [Nemotron의 풀이 검수 기준](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/docs/train-models/faq/index.md#how-do-you-handle-samples-whose-final-answer-is-correct-but-whose-reasoning-path-is-poor)을 참고할 수 있다. 이 프로젝트에서 측정한 결과는 [실제 Luna 실험](natural.md)과 [한 샘플 비교](editor.md)에 정리했다.
