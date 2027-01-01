# VLM Curator

이미지 1~2장에서 멀티모달 LLM 학습용 텍스트를 생성한다. 데이터셋마다 **SFT 풀이** 또는 **사전학습용 캡션** 중 하나를 선택하고 생성·다듬기·검수 노드를 연결한다.

**원본 샘플 하나에 파이프라인 하나**를 실행한다. 두 장을 한 줄에 넣으면 함께 처리한다. 여러 후보가 필요할 때는 [롤아웃 구간](docs/rollouts.md)만 반복하고 루브릭으로 고른 결과 하나를 뒤로 넘긴다.

[CLI 작업 가이드](docs/cli.md) · [프로젝트 위키](docs/README.md) · [데이터셋 준비](docs/datasets.md) · [대시보드 배포](docs/monitor.md) · [노드 편집과 롤백](docs/editor.md) · [단일 노드 테스트](docs/debug-cli.md) · [개발 가이드](docs/development.md)

**웹과 CLI에서 같은 파이프라인을 편집하고 버전을 관리한다.** 그래프 앞뒤에 [대량 입력 정제와 학습 파일 분할](docs/curation.md)을 설정할 수 있다. [Linux용 NeMo Curator 환경](docs/curation.md#linux-서버와-docker)은 기존 VLM 백엔드와 함께 사용한다.

프롬프트만 조정하려면 [`optimize`](docs/optimizer.md)를 사용한다. [`rsi`와 웹의 **AI로 최적화**](docs/rsi-pipeline.md)는 생성 지시문과 선택 노드 변경을 최대 두 번 시험한다. 별도 검증을 통과한 후보는 비활성 버전으로 저장한다.

## 모델 없이 확인하기

macOS 또는 Linux에서 Python 3.11~3.13과 uv를 사용한다. 아래 명령은 저장소 루트에서 실행한다.

```sh
uv sync --frozen
uv run vlm-curator validate --input examples/samples.jsonl
uv run python examples/offline.py --output runs/first-demo
```

[원 3개](examples/images/a.png)와 [원 5개](examples/images/b.png)를 고정 응답으로 처리한다. `runs/first-demo/`에서 `sft.jsonl` 2건을 확인한다. 다시 실행할 때는 새 출력 폴더를 선택한다.

개발 환경에서는 `make check-rsi`로 공개 입력 형식과 고정 응답을 사용해 최적화 후보가 채택되거나 기각되는 과정을 재현할 수 있다. 전체 검사와 코드 구조는 [작업 가이드](AGENTS.md)를 참고한다.

## 내 데이터로 시작하기

```sh
uv run vlm-curator dataset init datasets/my-project --kind sft
```

1. `--kind`는 `sft` 또는 `caption`을 고른다. 두 결과가 모두 필요하면 [문서 예제](datasets/README.md)처럼 별도 폴더를 만든다.
2. `datasets/my-project/pipeline.toml`에서 생성 모델 `teacher`와 검수 모델 `judge`를 지정한다. 인증이 필요하면 `api_key_env`에 환경 변수 **이름**을 적는다.
3. 이미지는 `data/images/`에, [입력 JSONL](docs/data.md)은 `data/train.jsonl`에 넣는다. 새 데이터셋의 기본 모드는 `reference`다. 정답과 힌트, 캡션 필수 요소를 제공하는 방법은 [조건부 생성](docs/conditioned.md)을 참고한다. 모드 설정을 생략한 단독 CLI 설정은 `blind`를 사용한다.
4. 아래 검사로 입력과 작업 수를 확인한다. 마지막 `dataset run`은 실제 모델을 호출한다. 먼저 한 샘플을 확인하고 전체 생성 시 `--limit`을 빼고 새 실행 이름을 지정한다.

```sh
uv run vlm-curator dataset check datasets/my-project
uv run vlm-curator plan datasets/my-project --limit 1
uv run vlm-curator dataset run datasets/my-project --name pilot --limit 1
```

기본 동시 작업 수는 10개다. 실행별 출력은 `datasets/my-project/runs/`에 쌓인다. [중지와 재개](docs/operations.md), [출력 길이와 언어](docs/profiles.md), [프롬프트 자동 최적화](docs/optimizer.md)는 위키에서 확인한다.

터미널에서는 `pipeline.toml`의 `steps`와 `prompts/base/`를 편집한다. 웹에서는 **파이프라인 편집**에서 노드와 연결선을 바꾸고 **배치 정제 설정**에서 전체 입출력 정책을 조정한다. [CLI 가이드](docs/cli.md)에서 한 건을 고정해 노드만 다시 실행하고, [버전 저장](docs/versions.md) 후 [노드별 사용량](docs/usage.md)을 확인하는 방법을 설명한다. `production`은 마지막 문장의 필수 검수를 확인하며 `experiment`는 감사 기록만 남기고 학습 파일을 비워 둔다.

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

## 실제 생성 예시

아래는 기존 Luna 실험에서 채택한 결과다. 지금은 작업 종류와 프로필을 바꿔 비교할 때 별도 실행으로 관리한다.

| 입력 | 결과 |
|---|---|
| 정답과 힌트가 있는 기하 문제, 위치 조건이 있는 도형 | [풀이](examples/conditioned/sft.jsonl) · [캡션](examples/conditioned/pretrain.jsonl) |
| 한국어·영어와 기술 용어가 섞인 GPU 표 | [분량별 풀이](examples/profiles/sft.jsonl) · [분량별 캡션](examples/profiles/pretrain.jsonl) |
| 도형, 문서, 사진을 포함한 40개 작업 | [출처 누출 측정](docs/natural.md) · [최종 SFT](examples/natural/training/sft.jsonl) · [최종 캡션](examples/natural/training/pretrain.jsonl) |
