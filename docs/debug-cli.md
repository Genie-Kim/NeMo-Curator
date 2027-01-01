# CLI에서 샘플 한 개로 노드 디버깅하기

[위키 홈](README.md) · [데이터셋 관리](datasets.md) · [버전 관리](versions.md) · [웹 편집기](editor.md) · [롤아웃](rollouts.md)

`debug`는 샘플 한 개의 생성·검수 결과만 비교한다. 모니터링 서버가 없어도 실행할 수 있다. 선택한 범위에 따라 실제 모델을 호출하므로 먼저 `plan`에서 노드 ID와 롤아웃 횟수를 확인한다. 디버깅에서는 학습 데이터나 새 실행 체크포인트를 만들지 않는다.

## 검수 프롬프트만 바꾸기

[예제 준비](../datasets/README.md) 후 저장소 루트에서 실행한다. 아래 명령은 `data/train.jsonl`에서 `d-frame` 한 건만 읽는다.

```sh
ds=datasets/diagram-sft
uv run vlm-curator plan "$ds" --version base
uv run vlm-curator debug "$ds" --sample d-frame --version base --mode all --node judge_solution
```

`$ds/prompts/base/judge_solution.txt`를 수정하고 같은 입력으로 검수 노드만 다시 실행한다.

```sh
uv run vlm-curator debug "$ds" --sample d-frame --version base --mode node --node judge_solution --pin
```

- JSON의 `before.output`과 `after.output`은 노드의 이전 판정과 새 판정이다. 두 노드 입력은 `before.input`과 `after.input`에 표시된다. 생성 노드라면 출력에 풀이와 답 또는 캡션이 담긴다.
- `steps`는 이번에 실행한 단계만 순서대로 보여 준다. `calls`는 롤아웃 채점까지 포함한 모델 호출 수이며 `elapsed_ms`는 실행 시간이다.
- `--mode node`에서 규칙 검사(`check-solve`, `check-caption`)와 숫자 답안 정리(`normalize-answer`)는 로컬에서 실행해 모델 호출이 0회다. 오류별 재생성(`retry-solve`)은 공개 질문과 후보에서 형식이나 근거 문제가 확인될 때만 모델을 한 번 호출한다.
- 같은 명령을 반복해도 `--pin`을 붙이면 비교 기준은 유지된다. 처음 추가한 노드처럼 기존 출력이 없으면 첫 결과가 비교 기준이 된다. `--pin`을 빼고 실행하면 이번 실행 경로가 다음 비교 기준으로 바뀐다.
- `--version`을 생략하면 활성 버전을 사용한다. 로컬 파일을 편집할 때는 `--version base`, 저장본을 시험할 때는 `--version 이름`을 지정한다. `--profile 이름`으로 특정 출력 프로필을 선택할 수 있다.

## 실행 범위 고르기

| `--mode` | 실행 범위 | 입력과 용도 |
|---|---|---|
| `all` | 전체 경로 | 원본부터 시작한다. 기본 모드이며 설정된 롤아웃을 수행한다. `--node`를 생략하면 경로에서 텍스트 후보를 출력하는 마지막 노드를 비교한다. |
| `to` | 시작부터 지정한 노드까지 | 비교할 노드 입력을 새로 준비한다. |
| `node` | 지정한 노드 한 개 | 기존 입력으로 프롬프트나 설정만 바꿔서 비교한다. |
| `from` | 지정한 노드부터 끝까지 | 변경한 결과가 이후 검수에 미치는 영향을 살핀다. |

부분 실행은 롤아웃 구간에 있는 노드도 한 번씩만 실행한다. `node`와 `from`에서 첫 노드를 제외한 나머지는 기존 입력이 필요하다. 이전 단계의 프롬프트나 모델 설정이 달라지면 기본적으로 재사용을 중단한다. `--pin`을 지정하면 이전 입력을 그대로 시험할 수 있다. 새 연결과 현재 설정을 반영하려면 `to`나 `all`로 다시 실행한다.

```sh
uv run vlm-curator debug "$ds" --sample d-frame --mode to --node check-solve
uv run vlm-curator debug "$ds" --sample d-frame --mode from --node check-solve

uv run vlm-curator debug datasets/image-caption --sample p-support --mode all --node judge_conditions
uv run vlm-curator debug datasets/image-caption --sample p-support --mode node --node judge_conditions --pin
```

`status`가 `completed`이면 부분 실행을 마쳤다. `accepted`는 실행한 경로에서 마지막 검사까지 통과했다는 뜻이다. 실제 학습용 배포 전에는 `dataset check`와 `dataset run`으로 전체 검수 정책을 적용한다. `rejected`이면 해당 단계의 `rejection`을 확인한다. 앞 단계에서 중단되면 선택한 노드의 `after`가 비어 있을 수 있다. 모델 실패는 `failed`와 종료 코드 1, 선택 오류나 입력 누락은 종료 코드 2로 알린다.

## 저장된 실행과 비교하기

해당 실행에 `d-frame`이 있으면 다음 명령으로 원본 생성과 로컬 검사를 반복하지 않고 검수만 다시 수행한다.

```sh
uv run vlm-curator debug "$ds" --run pilot-v1 --sample d-frame --version base --mode node --node judge_solution --pin
```

`--run`은 `runs/pilot-v1/state.sqlite3`의 샘플과 이전 출력을 읽기 전용으로 사용한다. 현재 버전의 설정을 시험하며 기존 실행은 바뀌지 않는다. 원래 사용한 출력 프로필이 현재 설정에도 있으면 유지한다. 같은 비교를 반복할 때도 `--run`을 지정한다. `source`는 기존 입력을 가져온 위치에 따라 `checkpoint` 또는 `cache`이며, 이전 기록이 없으면 `null`이다.

## 캐시와 비공개 데이터

데이터셋마다 `runs/.debug/latest.json` 파일 하나에 최근 경로를 저장한다. 새 파일 권한은 `0600`이고 교체는 원자적으로 수행한다. 웹 편집기의 메모리 캐시와 별도로 관리한다. 다른 샘플을 실행하면 이전 기록을 교체하며, 원본·로컬 이미지·프로필이 달라지면 해당 캐시를 재사용하지 않는다. 서버 장애나 모델 응답 오류로 실패한 실행은 캐시를 덮어쓰지 않는다.

원본 정답·힌트·캡션 조건 필드, 렌더링한 프롬프트, 인증 정보, 검수자의 자유 서술은 별도로 저장하지 않는다. 후속 노드를 재실행하려면 **모델이 생성한 답과 근거를 포함한 후보**가 필요하다. 후보에 원문이 섞일 수 있으므로 캐시와 터미널 출력을 비공개로 관리한다. 디버깅이 끝나면 해당 파일을 지워도 기존 실행과 저장한 버전은 유지된다.
