# VLM Curator

이미지 1~2장에서 멀티모달 LLM 학습용 텍스트를 생성한다. 이미지와 질문에서 근거를 찾은 풀이와 최종 답은 **SFT**로, 개별 이미지 설명과 두 이미지 비교 캡션은 **사전학습용 JSONL**로 내보낸다. 데이터셋마다 생성·다듬기·검수 노드를 연결하고 파이프라인 전체를 버전별로 관리할 수 있다.

[프로젝트 위키](docs/README.md) · [데이터셋 준비](docs/datasets.md) · [대시보드 배포](docs/monitor.md) · [노드 편집과 롤백](docs/editor.md) · [노드 디버깅](docs/editor.md#노드-디버깅) · [개발 가이드](docs/development.md)

## 대시보드 둘러보기

Docker Compose로 공개 예제를 재생한다. 모델이나 API 키 없이 생성 시작·중지·재개, 검수 결과, 타임라인과 버전 관리를 확인할 수 있다.

```sh
docker compose --profile demo up --build -d demo
```

[데모 열기](http://127.0.0.1:8788) → **멀티모달-QA → 파이프라인 편집 → 노드 추가**에서 풀이 생성 다음에 **다듬기**를 넣는다. **샘플 테스트**에서 `x-clocks`를 고르면 새 경로와 기존 결과를 비교할 수 있다. 데모는 저장된 응답을 재생한다. 프롬프트에 따른 실제 출력 변화는 [Luna 비교 화면](docs/monitor/luna-comparison.png)에서 확인할 수 있다.

프롬프트 하나만 비교하려면 **노드 디버깅 → 샘플 선택 → 입력 고정 → 프롬프트 편집 → 이 노드만**을 사용한다. 데이터셋마다 최근 테스트 샘플 한 건의 노드별 입출력을 메모리에 보관한다. [실제 Luna 비교 화면](docs/monitor/debug-luna.png)

같은 입력에서 여러 결과를 만들어 최고점 후보만 다음 단계에 넘기려면 **파이프라인 편집 → 롤아웃 설정**을 연다. 최대 두 구간에 각각 입력 포트 하나, 출력 포트 하나, 반복 횟수와 채점 기준을 지정한다. [구간별 롤아웃과 루브릭](docs/rollouts.md)

[![생성 및 검수 노드가 표시된 파이프라인 편집기](docs/monitor/editor.png)](docs/editor.md)

| 사용 환경 | 실행 방법 |
|---|---|
| Linux 서버와 OpenAI 호환 모델 | [Docker에 실제 데이터셋 연결](docs/monitor.md#2-linux-서버에서-실제-데이터셋-연결) · `127.0.0.1:8787` |
| 기존 Codex CLI 로그인 | [호스트에서 모니터 실행](docs/monitor.md#3-기존-codex-로그인-또는-로컬-python-사용) · `127.0.0.1:8789` |
| NVIDIA 연동 | [Data Designer 또는 Linux용 NeMo Curator 설정](docs/nvidia.md) |

## 모델 없이 확인하기

macOS 또는 Linux에서 Python 3.11~3.13과 uv를 사용한다. 아래 명령은 저장소 루트에서 실행한다.

```sh
uv sync --frozen
uv run vlm-curator validate --input examples/samples.jsonl
uv run python examples/offline.py --output runs/first-demo
```

[원 3개](examples/images/a.png)와 [원 5개](examples/images/b.png)를 고정 응답으로 처리한다. `runs/first-demo/`에서 `sft.jsonl` 2건과 `pretrain.jsonl` 5건을 확인한다. 다시 실행할 때는 새 출력 폴더를 선택한다.

## 내 데이터로 시작하기

```sh
uv run vlm-curator dataset init datasets/my-project --kind mixed
```

1. `--kind`는 `sft`, `caption`, `mixed` 중 하나를 고른다. [예제 데이터셋 세 종류](datasets/README.md)를 복사해 살펴볼 수도 있다.
2. `datasets/my-project/pipeline.toml`에서 생성 모델 `teacher`와 검수 모델 `judge`를 지정한다. 인증이 필요하면 `api_key_env`에 환경 변수 **이름**을 적는다.
3. 이미지는 `data/images/`에, [입력 JSONL](docs/data.md)은 `data/train.jsonl`에 넣는다. 새 데이터셋의 기본 모드는 `reference`다. 정답과 힌트, 캡션 필수 요소를 제공하는 방법은 [조건부 생성](docs/conditioned.md)을 참고한다. 모드 설정을 생략한 단독 CLI 설정은 `blind`를 사용한다.
4. 아래 검사로 입력과 작업 수를 확인한다. 마지막 명령은 실제 모델을 호출한다. 먼저 한 샘플을 확인하고 전체 생성 시 `--limit`을 빼고 새 실행 이름을 지정한다.

```sh
uv run vlm-curator dataset check datasets/my-project
uv run vlm-curator dataset run datasets/my-project --name pilot --limit 1
```

기본 동시 작업 수는 10개다. 실행별 출력은 `datasets/my-project/runs/`에 쌓인다. [중지와 재개](docs/operations.md), [출력 길이와 언어](docs/profiles.md), [프롬프트 자동 최적화](docs/optimizer.md)는 위키에서 확인한다.

## 실제 생성 예시

| 입력 | 결과 |
|---|---|
| 정답과 힌트가 있는 기하 문제, 위치 조건이 있는 도형 | [풀이](examples/conditioned/sft.jsonl) · [캡션](examples/conditioned/pretrain.jsonl) |
| 한국어·영어와 기술 용어가 섞인 GPU 표 | [분량별 풀이](examples/profiles/sft.jsonl) · [분량별 캡션](examples/profiles/pretrain.jsonl) |
| 도형, 문서, 사진을 포함한 40개 작업 | [출처 누출 측정](docs/natural.md) · [최종 SFT](examples/natural/training/sft.jsonl) · [최종 캡션](examples/natural/training/pretrain.jsonl) |
