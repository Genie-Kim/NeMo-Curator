# 입출력 규격

[위키 홈](README.md) · [실행과 복구](operations.md) · [스키마 소스](../src/vlm_curator/models.py)

## 입력 JSONL

UTF-8 파일에 한 줄당 하나의 JSON 객체를 넣는다. 빈 줄은 건너뛴다. 아래 예제는 [예시 이미지 폴더](../examples/images)를 기준으로 한다. 한 데이터셋은 한 종류의 출력만 생성한다.

**SFT 입력**에는 질문과 정답을 함께 둔다.

```jsonl
{"sample_id":"a","images":["images/a.png"],"question":"파란 원은 몇 개인가? 단위와 함께 답만 써라.","gold_answer":"3개","answer_only":true}
{"sample_id":"ab","images":["images/a.png","images/b.png"],"question":"두 번째 그림에 원이 몇 개 더 있나? 두 그림을 비교해 설명하라.","gold_answer":"2개","answer_aliases":["두 개"],"requires_both":true}
```

**캡션 입력**은 별도 데이터셋에 둔다. 아래는 `blind` 모드용이다. `reference` 모드에서는 각 행에 [필수 사실](conditioned.md)을 하나 이상 넣는다.

```jsonl
{"sample_id":"b","images":["images/b.png"],"split":"train"}
{"sample_id":"ab","images":["images/a.png","images/b.png"],"compare":true}
```

| 필드 | 의미와 기본 동작 |
|---|---|
| `sample_id` | 비어 있지 않은 고유 문자열. 같은 실행에서 중복이면 오류 |
| `images` | 문자열 목록, 1~2개. 모델은 입력 순서대로 1번과 2번으로 참조 |
| `question`, `gold_answer` | SFT에 사용하는 질문과 정답 문자열. `answer`도 정답 키로 허용. 둘 다 생략하면 캡션 전용 |
| `answer_aliases` | 허용할 대체 정답 문자열 목록. 기본값은 빈 목록 |
| `hints` | [조건부 풀이](conditioned.md)에만 제공하는 힌트 문자열 목록. 질문과 정답이 있어야 사용 가능 |
| `caption_conditions` | [조건부 캡션](conditioned.md)에 반드시 반영할 `fact` 목록. 각 항목에 `image_index`와 정규화한 `bbox`를 선택적으로 지정 |
| `requires_both` | 기본 `false`. `true`이면 두 이미지 모두에서 관찰 근거가 있어야 검수로 진행 |
| `compare` | 두 장의 비교 캡션 생성 여부. `comparative`를 지원하면 기본적으로 두 장을 비교하고, `false`이면 일반 설명을 생성 |
| `answer_only` | 기본 `false`. `true`여도 풀이와 검증은 진행하고 SFT 응답에 검증된 답만 저장. 질문의 단답 지시와 맞춰 설정 |
| `split` | 기본 `train`. 자동으로 비율을 나누지 않는다. 같은 이미지 또는 원본이 둘 이상의 분할에 들어가면 중단 |
| `source_id` | 같은 원본의 여러 페이지, 크롭, 연속 촬영본을 묶는 문자열. 서로 다른 파일의 분할 누수를 막을 때 사용 |

허용되지 않은 필드는 입력 오류다. 기존 데이터의 정수형 ID나 답은 문자열로 변환해서 넣는다. 질문이 없는 정답만으로는 원래 과제를 특정할 수 없으므로 질문을 함께 넣는다.

### 한 행에서 생성할 작업

SFT는 한 행의 이미지와 질문을 한 문제로 처리한다. 캡션도 한 행의 이미지 1~2장을 순서대로 함께 보내고 **캡션 한 건**을 만든다. 아래 예시는 `sft = false`일 때의 동작이다.

| `captions` | 이미지 한 장 | 이미지 두 장 |
|---|---|---|
| `["dense", "comparative"]` | 상세 설명 | 비교 캡션. `compare: false`이면 상세 설명 |
| `["short"]` | 한 문장 설명 | 두 장을 한 문장으로 설명 |
| `["dense"]` | 상세 설명 | 두 장을 함께 상세히 설명 |
| `["comparative"]` | 입력 오류 | 비교 캡션. `compare: false`이면 입력 오류 |

`short`와 `dense`를 동시에 지정할 수 없다. 사진별로 독립적인 설명이 필요하면 각 사진을 다른 `sample_id`의 한 줄로 준비한다. 관련 사진들은 같은 `source_id`와 `split`을 사용한다. 설정과 입력이 맞지 않으면 모델을 호출하기 전에 오류가 난다.

## 이미지 처리

- 상대 경로는 JSONL의 부모 폴더에서 찾는다. `pipeline.image_root`를 지정하면 해당 경로가 기준이다. 절대 경로도 기준 폴더 내부여야 한다. 로컬 JPEG·PNG·WebP 한 장짜리 파일을 디코딩하고 바이트를 데이터 URI로 변환해 서버로 보낸다.
- HTTP(S) 주소는 입력 순서대로 전달한다. 접근 가능 여부와 실제 내용은 서버가 확인한다. `validate`는 원격 파일을 받지 않는다. 모델과 출력 파일에 URL 전체가 전달되므로 임시 서명이나 비밀 값이 있는 주소 대신 안정적인 경로를 권장한다.
- 로컬 파일은 바이트의 SHA-256, URL은 주소 문자열의 SHA-256을 이미지 식별자로 쓴다. URL이 같고 내용만 바뀌면 감지할 수 없다. 서로 다른 URL이 같은 파일을 가리키는 경우 `source_id`를 지정하거나 먼저 로컬에 저장한다.
- 중복 판정은 실행 범위 안에서 이루어진다. 순서 있는 이미지 목록에 캡션은 캡션 종류를, SFT는 질문을 더해 구분한다. 중복 작업은 처음 본 행을 유지한다. 같은 문제의 정답이나 풀이 조건이 다르면 입력 오류다.
- `reference`에서는 캡션의 조건 목록까지 같아야 중복이다. 같은 문제에 다른 힌트를 주려면 별도 실행으로 나눈다. `blind`에서도 주석 형식과 파일 변경을 검사하지만 주석을 모델에 전달하지 않는다.

## 결과 파일

[출력 프로필](profiles.md)을 사용하면 프로필 이름도 작업 키에 포함된다. 해당 학습 행의 최상위에 `profile`과 `language`가 추가된다. SFT 질문 끝에는 언어와 풀이 분량 요청이 붙는다. `answer_only = true`인 단답 작업은 프로필로 복제하지 않고 기존 형식을 유지한다.

| 파일 | 용도 |
|---|---|
| `sft.jsonl` | 채택된 QA. `messages` 안의 사용자 입력은 이미지 블록 1~2개와 질문, 응답은 설명과 답 또는 답만 포함 |
| `pretrain.jsonl` | 채택된 `short`, `dense`, `comparative` 캡션. `images`와 `text`를 함께 사용 |
| `audit.jsonl` | 샘플별 후보와 판정, 탈락 사유, [롤아웃](rollouts.md) 구간별 출력과 점수 |
| `failed.jsonl` | 모델 호출이나 파싱 등 처리 오류가 난 작업. 품질 미달은 `audit.jsonl`에서 `rejected`로 확인 |
| `summary.json` | 작업별 상태, 시도 횟수, 검수 횟수, 시각적 오류, 탈락 사유별 건수. 없는 카운터는 0으로 해석 |
| `run.json` | 실행 설정, 프롬프트 원문, 입력·레시피·프롬프트 해시, 작업 개수. 환경 변수 이름만 저장 |
| `state.sqlite3` | 재개용 작업 계획과 결과. 실행 폴더와 함께 보관 |

모든 학습 행에 `job_key`, `sample_id`, `images`, `split`이 있다. 한 실행에서 채택된 `sample_id`마다 학습 행 한 건을 쓴다. 여러 데이터셋의 결과를 합칠 때는 데이터셋명과 `sample_id`를 함께 확인한다. 이미지 참조는 입력 문자열 그대로다. 학습 로더의 이미지 기준 경로를 원래 `image_root`로 설정한다. **서로 다른 분할은 한 파일에 함께 기록되므로 학습 전에 `split == "train"`을 선택한다.**

SFT의 `messages` 예시

```json
[
  {"role":"user","content":[{"type":"image","image":"images/a.png"},{"type":"image","image":"images/b.png"},{"type":"text","text":"두 번째 그림에 원이 몇 개 더 있나? 두 그림을 비교해 설명하라."}]},
  {"role":"assistant","content":"첫 그림에는 3개, 둘째에는 5개가 있어 5 − 3 = 2개 더 많다.\n2개"}
]
```

실제 학습 프레임워크의 채팅 템플릿과 이미지 토큰 규칙은 데이터 로더에서 적용한다. `audit.jsonl`에는 정답과 검수 의견이 포함되므로 학습 입력에 그대로 섞지 않는다.
