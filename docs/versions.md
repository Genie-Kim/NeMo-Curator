# CLI에서 파이프라인 버전 관리하기

[위키 홈](README.md) · [데이터셋 준비](datasets.md) · [프롬프트 최적화](optimizer.md) · [웹 편집과 롤백](editor.md#3-버전-저장과-롤백)

**`base`는 직접 편집하는 작업본**이다. `pipeline.toml`과 `prompts/base/`를 수정한 뒤 새 이름으로 저장하면 이후에 파일을 바꿔도 그 버전을 다시 실행할 수 있다. CLI와 웹은 데이터셋의 같은 버전 목록과 `prompts/active.json`을 사용한다.

## 작업본을 검증하고 저장하기

[예제 데이터셋](../datasets/README.md)의 `diagram-sft` 경로를 사용한다. 다음 명령은 모델을 호출하지 않는다.

```sh
ds=datasets/diagram-sft
uv run vlm-curator dataset versions "$ds"
uv run vlm-curator dataset show "$ds" --version base
uv run vlm-curator plan "$ds" --version base
uv run vlm-curator dataset check "$ds" --version base
uv run vlm-curator dataset snapshot "$ds" --name diagram-v1 --note "이미지 근거 검수 추가"
```

- `show`는 버전, 활성 버전, 형식 번호, `revision`과 실제 적용되는 설정을 JSON으로 출력한다. `--templates`로 템플릿 원문을 포함할 수 있다. 서버 주소와 인증 설정은 제외한다. 그래프의 사용자 지시문이나 루브릭에 직접 쓴 내용은 표시되므로 공유 전에 확인한다.
- `plan`은 실행 순서, 반복 구간, 검수 요건과 호출 상한을 보여 준다. `dataset check`는 데이터셋 입력과 분할까지 확인한다.
- `snapshot`은 **기본적으로 `base`를 복사**한다. 다른 버전이 활성 상태여도 방금 편집한 파일이 저장된다. `--version 이름`을 명시하면 해당 버전을 원본으로 사용한다. 이름은 1~80자의 문자·숫자·밑줄·하이픈·점으로 짓는다. 맨 앞의 점과 예약어 `base`는 허용되지 않는다.
- `snapshot`은 프롬프트와 실행 계획을 검사한다. `production`에서 마지막 생성·다듬기 후 필요한 검수가 빠지면 저장을 중단한다. `experiment`로 저장한 버전은 검수 규칙을 실험하는 용도이며 학습 자료를 내보내지 않는다. 웹에서는 노드 실험을 위해 미완성 검수 구성을 보관할 수 있다.
- 기존 이름을 덮어쓰지 않는다. 새 버전을 저장해도 활성 버전은 유지된다.

## 한 번 실행하고 기본 버전으로 전환하기

첫 명령은 실제 모델을 호출한다. `--version`을 지정하면 다른 데이터셋이나 다음 실행에 영향을 주지 않고 시험할 수 있다.

```sh
uv run vlm-curator dataset run "$ds" --version diagram-v1 --name pilot-v1 --limit 1
uv run vlm-curator dataset activate "$ds" diagram-v1
uv run vlm-curator dataset show "$ds" --templates
```

`dataset run`, `dataset check`, `dataset show`, `plan`, `optimize`는 버전을 생략하면 활성 버전을 읽는다. `--workers`와 `--profile`은 해당 실행만 조정한다. [중단한 실행](operations.md#중단과-재개)을 재개하려면 원래 버전·프로필·행 수 제한을 사용한다.

직전 버전이 `diagram-v1`이면 다음 명령으로 복귀한다. 진행 중인 실행과 기존 학습 파일은 그대로 유지된다.

```sh
uv run vlm-curator dataset activate "$ds" diagram-v1
```

편집 중인 파일을 기본값으로 쓰려면 `dataset activate "$ds" base`를 사용한다. 이전 작업본의 내용을 복구하려면 미리 저장해 둔 버전을 지정해야 한다.

## 저장 범위와 재현성

새 버전은 `prompts/versions/<이름>/`에 템플릿 원문과 `version.json`을 저장한다. 웹 저장, CLI 저장, 자동 최적화 결과가 동일한 형식 2를 사용한다.

| 항목 | 동작 |
|---|---|
| 실행 경로 | 기본 경로도 노드와 연결선으로 구체화해 저장한다. 롤아웃 구간·횟수·루브릭·필터 설정과 [데이터셋 배치 정제](curation.md)의 엔진·제외 기준·샤드 크기를 함께 보관한다. |
| 생성 조건 | 데이터셋 종류, 캡션 유형, `conditioning`, `quality_mode`, 정답 허용 오차, 기본 워커 수, 모든 프로필과 배정 시드 `profile_seed`를 고정한다. |
| 모델 및 프롬프트 | 백엔드 종류, 모델, 응답 형식, 노드별 설정, 템플릿, 최적화로 추가한 지시문을 고정한다. |
| 배포 환경 | 현재 `pipeline.toml`에서 접속 주소, 키 환경 변수 이름, 타임아웃, 통신 재시도, 연속 오류 한도를 읽는다. 파일 경로는 현재 데이터셋에서 계산한다. |
| 원본과 결과 | 원본 이미지와 입력 JSONL은 `data/`에, 실제 실행 옵션·입력 해시·체크포인트는 `runs/<실행명>/`에 남는다. |

불러올 때 저장본과 현재 데이터셋의 종류 또는 백엔드가 다르면 실행을 거부한다. `revision`은 저장할 설정과 템플릿 원문에서 계산한다. 검수 정책이나 프로필 배정 시드가 바뀌면 웹의 이전 초안에도 변경을 알린다. 실행 중인 모델 서버의 가중치, 프로그램 버전, 원본 파일과 모델의 샘플링 난수는 이 버전으로 복원할 수 없다. 실험을 재현하려면 코드 커밋, 입력 데이터, 모델 배포 버전도 함께 관리한다.

## 구버전을 고정하기

`dataset show`의 `snapshot_format`이 `null`이면 작업본, `1`이면 기존 형식이다. 기존 웹 버전은 편집 가능한 일부 설정만 저장했다. 프롬프트 전용 최적화 버전은 실행 설정을 현재 작업본에서 가져온다. 기록되지 않았던 설정을 처음 생성 당시의 값으로 자동 복구할 수는 없다.

기존 버전의 실제 적용 조건을 먼저 확인하고 새 이름으로 저장한다. 다음은 `old-v1`이 있는 경우다.

```sh
uv run vlm-curator dataset show "$ds" --version old-v1 --templates
uv run vlm-curator dataset snapshot "$ds" --version old-v1 --name pinned-v2
uv run vlm-curator dataset check "$ds" --version pinned-v2
```

형식 2에서는 자동 최적화가 특정 프로필 하나로 평가했더라도 전체 운영 프로필과 롤아웃을 함께 보존한다. [저장 형식](../src/vlm_curator/recipes/snapshots.py)과 [버전 관리](../src/vlm_curator/recipes/versions.py), [회귀 테스트](../tests/test_snapshots.py)를 참고한다.
