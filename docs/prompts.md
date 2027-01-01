# 생성·검수 프롬프트 비교하기

[위키 홈](README.md) · [실행과 복구](operations.md) · [입출력 규격](data.md)

| 비교 범위 | 방법 |
|---|---|
| 같은 샘플 한 건 | [노드 편집과 샘플 테스트](editor.md)에서 기존 문장과 새 후보를 나란히 읽는다. |
| 같은 입력으로 완료한 두 실행 | 아래 `compare` 명령으로 작업별 채택 여부와 후보 변화를 집계한다. |
| 여러 개선안 탐색과 최종 검증 | [프롬프트 자동 최적화](optimizer.md)에서 개발용과 검증용 입력을 분리한다. |

이미 [데이터셋 작업 공간](datasets.md)에서 두 버전을 실행했다면 [결과 비교](#4-결과-비교)로 이동한다. 아래 실험은 `blind` 모드에서 **풀이 생성 프롬프트 한 개만 바꾸고** 검수 모델과 기준을 고정한다. 두 이미지에서 수치를 잘못 읽고도 차이만 우연히 맞히는 경우를 줄이는 것이 목표다.

## 1. 프롬프트 복사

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

`${candidate}`는 검수할 후보의 JSON 문자열이며 `${kind}`는 `short`, `dense`, `comparative` 중 하나다. 생성 템플릿에는 `${response_language}`와 `${brief}`도 사용할 수 있다. 정답은 프로그램이 직접 대조하므로 `${gold_answer}`는 사용할 수 없다. 달러 기호 자체는 `$$`로 쓴다. 파일 네 개를 모두 유지하고 [응답 필드](../src/vlm_curator/recipe.py)의 이름과 자료형을 바꾸지 않는다.

모드와 설정에 맞게 두 복사 명령에 같은 옵션을 추가한다.

- [조건부 생성](conditioned.md)은 `--conditioning reference`로 캡션 조건 검수를 포함한 템플릿 5개를 복사한다.
- `blind_retry = true`이면 `--conditioning reference --blind-retry`로 재시도용 `retry_solve.txt`와 `retry_caption.txt`도 포함한다. 두 템플릿에서 정답·힌트·주석과 이전 응답을 참조할 수 없다. [재시도 평가](natural.md)에서 추가 채택 수를 확인한다.
- [출력 프로필](profiles.md)을 적용하면 `--profiles`로 응답 언어 변수와 생성·검수 공통 `profile.txt`를 함께 복사한다. 공통 템플릿을 변경하면 검수 기준도 바뀐다.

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
```

`--limit 100`은 비어 있지 않은 첫 100행을 사용한다. 무작위 표본이 필요하면 미리 섞은 입력 파일 하나를 고정한다. 프롬프트를 바꾸면 새 출력 폴더로 실행한다. `--resume`은 같은 입력과 레시피의 미완료 작업에만 사용한다. `run.json`에 당시의 프롬프트와 해시가 남는다.

## 4. 결과 비교

```sh
uv run vlm-curator compare runs/v1 runs/v2 --changes runs/v1-v2.jsonl
```

첫 두 경로는 각각 기준 실행과 비교 실행의 폴더다. 데이터셋에서 작업했다면 `datasets/geometry/runs/pilot`과 같은 **실행 경로**를 쓴다. `--changes`에는 새 파일 경로를 지정한다. 비교 자체는 모델을 호출하지 않는다.

양쪽 입력 행과 이미지, 생성 작업 수·순서, 프로필 이름이 일치해야 한다. `blind`와 `reference` 사이에는 조건이 빠진 이미지의 캡션이 생략될 수 있다. 검수 기준도 달라지므로 프롬프트 자체의 효과를 측정할 때는 같은 모드를 유지한다.

1. 이 예제에서는 `changed_prompts`에 `solve`만 있고 `config_changed`와 `judge_changed`가 모두 `false`여야 한다. `judge_changed`는 검수 템플릿, Judge 기본값, 검수 노드별 설정과 검수에 쓰는 프로필을 비교한다. `by_kind.sft`의 `incomplete` 작업은 집계에서 제외되므로 실패 원인을 확인하고 복구한다.
2. `paired`는 양쪽 모두 처리가 끝난 작업 수다. `gained`와 `lost`는 각각 새로 채택된 수와 새로 탈락한 수다. `baseline_first_pass`와 `variant_first_pass`로 첫 후보 채택 수를, 각 `*_attempts`로 전체 후보 시도 수를 비교한다.
3. `runs/v1-v2.jsonl`에는 시도 기록이 달라진 쌍이 담긴다. 양쪽 모두 통과한 사례도 원본과 대조한다. 예를 들어 3개와 5개를 4개와 6개로 읽으면 차이는 여전히 2개다. 이런 사례를 포함해 **검수한 채택본 중 근거가 틀린 비율**을 유형별로 기록한다. 전체 기록은 각 실행의 `audit.jsonl`에서 확인할 수 있다.
4. 채택률이 올라가도 근거 오류가 늘었다면 새 버전 도입을 보류한다. 생성 결과가 매번 달라질 수 있으므로 차이가 작으면 반복 실행하거나 별도 표본으로 재확인한다. 검수 프롬프트를 조정할 때는 사람이 판정한 표본과 대조해 잘못 채택한 사례와 잘못 탈락시킨 사례를 각각 센다.
