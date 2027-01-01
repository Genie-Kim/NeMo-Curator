# 생성·검수 프롬프트 비교하기

[위키 홈](README.md) · [실행과 복구](operations.md) · [입출력 규격](data.md)

직접 편집한 두 버전은 이 문서의 `compare` 명령으로 비교한다. 자동으로 개선안을 만들고 점수를 확인하려면 [프롬프트 자동 최적화](optimizer.md)를 사용한다.

이 문서는 기본 `blind` 모드 기준이다. 정답·힌트와 캡션 조건을 사용하려면 [조건부 프롬프트 5개](conditioned.md)를 `prompts --conditioning reference`로 복사한다. 두 모드의 실행을 비교하려면 같은 입력으로 작업 종류, 수, 순서를 맞춘다. 조건에 따라 일부 캡션이 생략될 수 있다. 모드가 바뀌면 검수 기준도 바뀌므로 생성 프롬프트의 효과만 분석할 때는 같은 모드를 유지한다.

두 이미지에서 수치를 잘못 읽고도 차이만 우연히 맞히는 경우를 줄여 보자. **풀이 생성 프롬프트 한 개만 바꾸고** 검수 모델과 검수 기준은 고정한다.

## 1. 프롬프트 복사

[출력 프로필](profiles.md)을 적용할 때는 복사 명령에 `--profiles`를 추가한다. 생성 템플릿의 `${response_language}`와 생성·검수 공통 `profile.txt`를 함께 편집할 수 있다. 공통 기준을 변경한 실험은 검수 기준도 달라질 수 있다.

조건부 생성에서 `blind_retry = true`를 쓰면 `uv run vlm-curator prompts --conditioning reference --blind-retry --output prompts/retry-v1`으로 7개 파일을 복사한다. `retry_solve.txt`는 일반 풀이와 같은 공개 변수만 받고, `retry_caption.txt`는 `${kind}`, `${image_count}`, `${attempt}`를 받는다. 재시도 템플릿에서는 정답·힌트·주석과 이전 응답을 참조할 수 없다. [검수 전후 비교](natural.md)에서 재시도가 몇 건이나 추가로 채택됐는지 따로 확인한다.

프로젝트 루트에서 [기본 프롬프트](../src/vlm_curator/prompts/v1/)를 새 폴더 두 곳에 복사한다.

```sh
uv run vlm-curator prompts --output prompts/v1
uv run vlm-curator prompts --output prompts/v2
```

| 파일 | 필수 변수 | 선택 변수 |
|---|---|---|
| `solve.txt` | `${question}` | `${image_count}`, `${requires_both}`, `${attempt}` |
| `judge_solution.txt` | `${question}`, `${candidate}` | `${image_count}`, `${requires_both}` |
| `caption.txt` | `${kind}` | `${image_count}` |
| `judge_caption.txt` | `${kind}`, `${candidate}` | `${image_count}` |

`${candidate}`는 검수할 후보의 JSON 문자열이며 `${kind}`는 `short`, `dense`, `comparative` 중 하나다. 정답은 프로그램이 직접 대조하므로 `${gold_answer}`는 사용할 수 없다. 달러 기호 자체는 `$$`로 쓴다. 파일 네 개를 모두 유지하고 [응답 필드](../src/vlm_curator/recipe.py)의 이름과 자료형을 바꾸지 않는다.

## 2. 한 가지 가설 검증

`prompts/v2/solve.txt`의 근거 지시 다음에 아래 문장을 추가한다.

> 두 이미지를 비교할 때는 같은 대상을 각 이미지에서 따로 찾아라. 각 fact에 대상을 식별하는 위치와 해당 이미지에서 직접 읽거나 센 값을 단위와 함께 적어라. 표에서는 행·열 이름도 적어라. 두 값의 차이를 구할 때는 질문이 어느 쪽을 기준으로 삼는지 확인하고 explanation에 두 값이 들어간 식을 보여라.

먼저 모델 호출 없이 입력과 변수 구성을 확인한다. `--prompt-dir`은 현재 작업 폴더 기준이며 TOML의 `pipeline.prompt_dir`보다 우선한다.

```sh
uv run vlm-curator validate --input examples/samples.jsonl --prompt-dir prompts/v2
```

## 3. 같은 표본에 두 버전 실행

[모델 서버 설정](operations.md)을 마친 뒤 `configs/private.toml`을 사용한다. 두 번 모두 실제 모델에 요청한다. 예제는 동작 확인용이다. 품질 실험에서는 한 장, 두 장 필수, OCR 등 주요 유형을 담은 별도 검증 파일로 두 명령의 입력을 함께 바꾼다. 풀이만 실험할 때는 두 실행 모두 `[pipeline]`에서 `captions = []`로 설정하면 비용을 줄일 수 있다.

```sh
uv run vlm-curator run --config configs/private.toml --input examples/samples.jsonl --limit 100 \
  --prompt-dir prompts/v1 --output runs/v1
uv run vlm-curator run --config configs/private.toml --input examples/samples.jsonl --limit 100 \
  --prompt-dir prompts/v2 --output runs/v2
uv run vlm-curator compare runs/v1 runs/v2 --changes runs/v1-v2.jsonl
```

`--limit 100`은 비어 있지 않은 첫 100행을 사용한다. 무작위 표본이 필요하면 미리 섞은 입력 파일 하나를 고정한다. 프롬프트를 바꾸면 새 출력 폴더로 실행한다. `--resume`은 같은 입력과 레시피의 미완료 작업에만 사용한다. `run.json`에 당시의 프롬프트와 해시가 남는다.

## 4. 채택 여부 결정

1. `changed_prompts`에 `solve`만 있고 `config_changed`와 `judge_changed`가 모두 `false`인지 확인한다. `by_kind.sft`의 `incomplete` 작업은 비교에서 제외되므로 실패 원인을 확인하고 복구한다.
2. `paired`는 양쪽 모두 처리가 끝난 작업 수다. `gained`와 `lost`는 각각 새로 채택된 수와 새로 탈락한 수다. `baseline_first_pass`와 `variant_first_pass`로 첫 후보 채택 수를, 각 `*_attempts`로 전체 후보 시도 수를 비교한다.
3. `runs/v1-v2.jsonl`에는 시도 기록이 달라진 쌍이 담긴다. 양쪽 모두 통과한 사례도 원본과 대조한다. 예를 들어 3개와 5개를 4개와 6개로 읽으면 차이는 여전히 2개다. 이런 사례를 포함해 **검수한 채택본 중 근거가 틀린 비율**을 유형별로 기록한다. 전체 기록은 각 실행의 `audit.jsonl`에서 확인할 수 있다.
4. 채택률이 올라가도 근거 오류가 늘었다면 새 버전 도입을 보류한다. 생성 결과가 매번 달라질 수 있으므로 차이가 작으면 반복 실행하거나 별도 표본으로 재확인한다. 검수 프롬프트를 조정할 때는 사람이 판정한 표본과 대조해 잘못 채택한 사례와 잘못 탈락시킨 사례를 각각 센다.
