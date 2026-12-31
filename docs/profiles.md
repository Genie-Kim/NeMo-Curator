# 언어·분량·추론 강도 설정

[위키 홈](README.md) · [Luna 설정](../configs/profiles-luna.toml) · [프롬프트 실험](prompts.md) · [검수와 복구](operations.md)

한 이미지와 질문으로 짧은 한국어 풀이, 긴 영어 풀이, 두 언어의 캡션을 만들 수 있다. **모델이 문제를 푸는 데 쓰는 추론 강도**와 **독자가 읽을 본문 분량**을 독립적으로 지정한다. 복잡한 문제에 높은 추론 강도를 쓰고 최종 풀이를 짧게 만들 수도 있다.

## GPU 비교표로 시작하기

[가상의 GPU 5종을 비교한 표](../examples/profiles/accelerator.png)에서 Memory와 Power 조건을 모두 만족하는 모델을 고른다. 적격 모델 중 Clover와 Dahlia의 Throughput 차이는 236 − 192 = 44 tokens/s다. 캡션에는 표의 대상과 수량, 오른쪽 끝 열의 위치와 단위, Elm의 값과 막대 길이가 들어가야 한다. [문제와 조건](../examples/profiles/samples.jsonl)은 [생성 스크립트](../examples/profiles/build.py)와 함께 제공한다.

```sh
# 검증만 하면 모델을 호출하지 않는다. 문제 하나에서 풀이 4건과 캡션 4건이 계획된다.
uv run vlm-curator validate --config configs/profiles-luna.toml \
  --input examples/profiles/samples.jsonl

# 로그인된 Codex에서 Luna로 모든 프로필을 실행한다.
uv run vlm-curator run --config configs/profiles-luna.toml \
  --input examples/profiles/samples.jsonl --output runs/gpu-all

# 이름으로 한 프로필만 선택하면 풀이 1건과 캡션 1건을 만든다.
uv run vlm-curator run --config configs/profiles-luna.toml --profile ko-long \
  --input examples/profiles/samples.jsonl --output runs/gpu-ko-long
```

## Luna에서 생성한 예시

[풀이 4건](../examples/profiles/sft.jsonl) · [캡션 4건](../examples/profiles/pretrain.jsonl) · [실행별 검수 통계](../examples/profiles/results.json)

| 프로필 | 풀이 글자 수 | 캡션 글자 수 |
|---|---:|---:|
| ko-short | 113 | 81 |
| ko-long | 264 | 408 |
| en-short | 166 | 146 |
| en-long | 506 | 606 |

하나의 표로 실행한 예시다. 네 풀이의 마지막 답은 모두 44이며, 모든 본문에 `GPU`와 `Throughput`이 원문 그대로 있다. 최종 8건을 직접 읽었을 때 외부에서 정답·힌트·주석을 제공받았다는 문구는 보이지 않았다. 표본이 작아 전체 데이터의 누출률은 [별도 검수](natural.md)로 확인해야 한다.

처음에는 한 조건에 열 위치와 단위를 함께 적었다. 자동 검수에서 위치를 생략한 캡션도 통과해 두 조건을 분리하고 열 머리글에 `bbox`를 추가했다. 이 입력으로 실행한 `profiles-luna-v3`에서는 8건 중 6건을 채택했다. 짧은 한국어 풀이에서는 `GPU`가 빠졌고, 긴 한국어 캡션에서는 영문 용어를 번역해 탈락했다. 두 작업의 생성 강도를 각각 `low → medium`, `medium → high`로 높인 재시험에서도 분량과 검수 조건을 모두 만족하는 후보는 없었다.

이후 예제의 짧은 한국어 풀이 상한을 125자에서 155자, 긴 한국어 캡션 상한을 360자에서 420자로 조절해 두 작업만 다시 실행했다. 각각 첫 번째, 두 번째 후보가 통과했다. 위 표는 원래 채택된 6건과 재시험에서 채택된 2건을 합친 실측치다. 결과 파일은 모델이 작성한 채택본을 그대로 담았다. `results.json`의 `counts`는 작업 수, `rejection_reasons`는 탈락 후보 수다.

## 실제 데이터셋에서 여러 길이 섞기

사용 중인 TOML의 `[pipeline]`에 아래 설정을 합친다. 기존의 `backend`, `conditioning`, `[teacher]`, `[judge]`는 유지한다. 기존 키를 중복해서 넣지 않는다. 일반 설정은 [local.toml](../configs/local.toml)을 참고한다. GPU 예제의 필수 용어는 다른 주제에 맞게 제거하거나 변경한다.

```toml
[pipeline]
workers = 10
captions = ["dense", "comparative"]
profile_mode = "sample"
profile_seed = 42

[[pipeline.profiles]]
name = "ko-brief"
language = "ko"
reasoning_effort = "high"
sft_length = "short"
caption_length = { min_chars = 45, max_chars = 110 }
term_map = { "처리량" = "Throughput", "지연 시간" = "latency" }

[[pipeline.profiles]]
name = "en-detailed"
language = "en"
reasoning_effort = "medium"
sft_length = "long"
caption_length = "medium"
caption_effort = "low"
```

- `all`은 기본값이다. 작업 하나에 프로필이 4개면 4개를 만든다. 같은 입력의 여러 버전을 비교할 때 쓴다.
- `sample`은 SFT와 각 캡션 작업에 프로필을 하나씩 배정한다. 같은 행의 풀이와 캡션에 다른 언어가 배정될 수 있다. 작업 내용·시드·프로필 순서가 같으면 입력 순서나 동시 실행 수가 바뀌어도 같은 배정이 나온다. 언어별 건수를 정확히 맞추는 방식은 아니다.
- `workers`는 모든 프로필을 합친 동시 작업 상한이다. `--workers 10`으로 실행 시 덮어쓸 수 있다. 프로필을 늘려도 동시에 처리하는 작업 상한은 유지된다.
- 프로필을 생략하면 기존 레시피대로 질문 언어로 풀이를 쓰고 한국어 캡션을 만든다. `answer_only = true`인 SFT는 검증 후 답만 내보내므로 프로필을 적용하지 않고 한 번만 처리한다.

## 무엇을 조절할까

| 설정 | 적용 범위 |
|---|---|
| `language` | `ko` 또는 `en`. SFT의 풀이와 캡션 본문에 적용한다. 원래 질문과 정답의 표기 규칙을 유지한다. |
| `reasoning_effort` | 풀이 생성 모델의 추론 강도. `low`, `medium`, `high`, `xhigh` 중 모델이 지원하는 값을 선택한다. |
| `caption_effort` | 캡션 생성 모델의 추론 강도. 풀이와 독립적이다. |
| `sft_length` | 풀이 본문인 `explanation`의 글자 수. 마지막에 따로 쓴 정답 줄과 `evidence`는 제외한다. |
| `caption_length` | 캡션의 `text` 전체 글자 수. `captions`의 `short`는 한 문장이라는 형식이므로 여러 분량이 필요하면 `dense` 또는 두 이미지의 `comparative`를 권장한다. |
| `required_terms` | 모든 본문에 반드시 등장할 공개 표기 목록. 예를 들어 `["GPU", "Throughput"]`이면 두 단어를 모두 검사한다. `GPU는`은 허용하고 `gpu`, `GPUs`, `iGPU`는 통과시키지 않는다. |
| `term_map` | 언급할 때에만 표기법을 정하는 용어집. `{ "메모리" = "Memory" }`는 ‘메모리’가 포함된 본문을 재생성하되, 해당 개념을 억지로 넣게 하지 않는다. 왼쪽 문자열은 부분 일치로 검사하므로 문맥에 따라 뜻이 달라지는 짧은 단어에 주의한다. |

한국어 출력은 기술 용어, 약어, 모델명과 단위를 영어 원문으로 유지하도록 지시한다. 언어 검사는 인용문을 제외하고 한글과 영문이 나타나는지 살펴 명백한 오류를 걸러낸다. 자연스러운 문장인지와 의미가 맞는지는 검수 모델도 확인한다. 일관된 영문 표기가 중요한 도메인에는 용어집을 함께 쓴다. 두 용어 설정은 검수 모델에도 전달되므로 정답이나 비공개 힌트를 넣지 않는다.

Codex에서는 지정한 강도가 생성 호출의 `--effort`로 전달된다. 생략한 경우 해당 역할의 기본값을 쓴다. HTTP와 NVIDIA에서는 명시한 경우에만 `reasoning_effort`를 전송한다. 서버가 이 옵션을 지원하지 않으면 두 effort 설정을 생략한다. 검수 모델의 설정은 독립적이다. 학습 파일에는 검증된 공개 풀이와 답 또는 캡션만 저장한다.

### 글자 수 기준

| 언어 | short | medium | long |
|---|---:|---:|---:|
| 한국어 | 20–90 | 91–180 | 181–360 |
| 영어 | 35–160 | 161–320 | 321–640 |

양 끝의 공백을 제거하고 내부 공백, 문장부호, 줄바꿈을 포함한 Python 문자열 길이로 양쪽 경계를 포함해 검사한다. 직접 범위를 설정할 때는 `min_chars`와 `max_chars`를 함께 지정한다. 생략한 길이에는 강제 범위가 없다. 길이를 맞추려고 문장을 잘라내지 않는다. 정보량이 많은 표나 비교 문제는 정답 근거를 모두 담을 여유가 필요하다.

## 검수와 프롬프트 수정

- `language_mismatch`, `length_mismatch`, `missing_required_term`, `term_mismatch`는 로컬 검사 탈락 사유다. 다음 생성 시 길이 통계와 공개 용어 지시만 추가한다. 이전 문장은 전달하지 않는다. `blind_retry = true`이면 해당 피드백도 제외한다. 비공개 참고 자료의 처리 방식은 [조건부 생성](conditioned.md)을 따른다.
- `candidates` 횟수까지 재시도하고 모두 실패한 작업은 `rejected`에 남긴다. `--resume`은 미완료 또는 호출 실패 작업용이다. 탈락한 유형을 재시험할 때는 `--profile`과 새 출력 폴더를 쓴다. 풀이만 필요하면 `captions = []`, 캡션만 필요하면 `sft = false`를 지정한다.
- `summary.json`의 `by_profile`에는 유형별 상태와 채택한 본문의 최소·최대 글자 수가 기록된다. `audit.jsonl`에서는 개별 후보의 검사 결과와 글자 수를 살펴본다. 학습 행에는 `profile`과 `language`가 추가된다. SFT는 원래 질문 뒤에 언어와 길이 요청을 덧붙여 같은 질문의 여러 응답을 구분한다. 원본 입력 파일은 유지한다.
- `uv run vlm-curator prompts --conditioning reference --profiles --output prompts/profile-v1`으로 템플릿을 꺼낸다. `blind_retry`를 사용 중이면 `--blind-retry`도 추가한다. 생성 템플릿의 `${response_language}`를 유지하고 공통 기준은 [profile.txt](../src/vlm_curator/prompts/profile.txt)에서 조절한다. `--prompt-dir prompts/profile-v1`으로 적용한다. 프로필이나 프롬프트를 바꾸면 새 실행 폴더를 사용한다.
