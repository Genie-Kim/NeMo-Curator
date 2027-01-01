# VLM Curator 작업 가이드

사용 흐름은 [README](README.md), 파일별 역할과 테스트는 [개발 가이드](docs/development.md), 데이터셋 실행은 [CLI 가이드](docs/cli.md)에서 확인한다. 아래 명령은 저장소 루트에서 실행한다.

## 작업 시작

- `git status --short --branch`로 현재 브랜치와 기존 변경을 확인한다. 여러 워크트리에서 작업할 때는 `git worktree list`로 경로를 확인한다.
- Python 3.11~3.13과 uv를 사용한다. 웹 작업은 Node.js 22.12 이상에서 `npm --prefix web ci`로 의존성을 설치한다.
- 모델 없이 확인하려면 `uv run --frozen vlm-curator validate --input examples/samples.jsonl`을 실행한다. 데이터셋 작업본은 `uv run --frozen vlm-curator plan datasets/<이름> --version base --recipe-only`로 확인한다. 버전을 생략하면 활성 버전을 읽는다.
- 예제와 테스트는 임시 작업 공간이나 공개 데이터를 사용한다. 사용자 데이터, 생성 결과, 로컬 버전, API 키, 렌더링된 비공개 프롬프트를 커밋하지 않는다.

## 변경 지점

| 작업 | 먼저 볼 코드 |
|---|---|
| 그래프·노드·반복 구간 | `workflow/`와 `pipeline/inference.py`, `pipeline/rollout.py` |
| 프롬프트·검수·모델 요청 | `prompts/`, `recipe.py`, `quality/`, `pipeline/node_requests.py` |
| CLI·웹 편집과 버전 | `datasets/cli.py`, `recipes/`, `monitor/editor.py`, `web/src/editor-jobs.ts` |
| 프롬프트 탐색·구조 최적화 | `optimizer/engine.py`, `optimizer/rsi.py`, 공통 `optimizer/workspace.py`와 `optimizer/trials.py` |
| 대량 처리 | `pipeline/inputs.py`, `pipeline/manifest.py`, `curation/` |

Python 경로는 `src/vlm_curator/` 기준이다. CLI와 웹의 실행 규칙은 공통 Python 모듈에 둔다. 노드·루브릭 목록은 `vlm-curator nodes`와 `/api/registry`가 공유한다.

## 유지할 동작

- 한 데이터셋은 SFT 또는 캡션 하나를 담당한다. 원본 한 건은 이미지 1~2장을 함께 처리한다. 한 경로 안에서 입력·출력이 하나씩인 최대 두 구간만 반복한다.
- 후보가 바뀌면 이전 판정을 무효화한다. 운영용 출력은 최종 후보 검수를 통과해야 한다. `experiment` 모드는 학습 파일을 비워 둔다.
- 정답과 힌트는 허용된 생성 단계에만 전달한다. 조건부 캡션의 필수 요소는 조건 검수에서도 사용한다. 최적화 제안에는 개발 샘플의 집계값만 전달하고 후보를 확정한 뒤에만 holdout을 평가한다.
- 저장한 버전과 과거 체크포인트의 호환성을 점검한다. 최적화가 새 버전을 만들어도 기존 활성 버전은 유지한다.

## 검증

- `make check-python`은 Ruff와 pytest, `make check-web`은 TypeScript 검사다. `make check`로 함께 실행한다.
- RSI를 수정하면 `make check-rsi`로 후보 채택과 기각을 모두 재현한다. 실제 모델을 호출하지 않는다.
- 웹 동작을 수정하면 [격리 데모에서 브라우저 테스트](docs/monitor.md#5-개발-및-검증)를 실행한다. Vite 빌드는 `src/vlm_curator/monitor/static/`을 교체한다.
- 동작이나 명령이 바뀌면 관련 위키와 예시를 갱신하고 `git diff --check`로 마무리한다.
