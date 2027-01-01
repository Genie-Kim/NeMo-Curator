# VLM Curator

이미지 1~2장으로 시각적 근거가 있는 SFT 답변과 사전학습용 캡션을 생성한다. 사용자에게 보여 줄 수 있는 풀이와 캡션만 검수를 거쳐 학습 파일에 넣는다.

**[데이터셋별 작업 공간](docs/datasets.md)** 에 입력, 모델·언어 설정, 프롬프트 버전과 생성 결과를 분리한다. **[프롬프트 자동 최적화](docs/optimizer.md)** 는 개발용 데이터로 생성 지시문을 개선하고 별도 검증을 통과한 버전을 저장한다. [Luna 실험 결과](examples/optimizer/luna.json)에서 실제 후보와 점수를 볼 수 있다.

| 생성 모드 | 사용 방법 |
|---|---|
| [`reference` 조건부 생성](docs/conditioned.md) | 정답과 선택 힌트로 풀이를 만들거나, 필수 사실과 경계 상자를 반영해 캡션을 만든다. 검수기는 원본과 후보를 대조하고 캡션의 필수 요소를 따로 확인한다. |
| `blind` 기본값 | 이미지와 질문으로 풀이를 생성하고 정답은 프로그램에서 대조한다. 캡션은 이미지만 사용한다. |

**[언어·분량·추론 강도 설정](docs/profiles.md)**에서 한 입력으로 한국어와 영어의 짧은 버전과 긴 버전을 만들거나, 전체 데이터셋에 프로필을 섞어 배정할 수 있다. [GPU 표](examples/profiles/accelerator.png)와 [Luna 설정](configs/profiles-luna.toml)으로 영어 기술 용어를 유지하며 생성한 [풀이 4건](examples/profiles/sft.jsonl)과 [캡션 4건](examples/profiles/pretrain.jsonl)을 비교해 볼 수 있다.

[Luna 기하 풀이](examples/conditioned/sft.jsonl) · [필수 요소를 반영한 캡션](examples/conditioned/pretrain.jsonl) · [힌트 없는 두 이미지 풀이](examples/luna/conditioned-sft.jsonl) · [실행 설정](configs/conditioned-luna.toml)

[자연 발생 누출 실험](docs/natural.md)에서 Luna가 직접 쓴 첫 후보 40건과 재생성본 6건, 검수 통계, 바로 읽을 수 있는 [풀이](examples/natural/training/sft.jsonl)와 [캡션](examples/natural/training/pretrain.jsonl)을 확인할 수 있다.

**[프로젝트 위키](docs/README.md)** · [입력 예시](examples/samples.jsonl) · [설정](configs/local.toml) · [프롬프트 실험](docs/prompts.md) · [NVIDIA 연동](docs/nvidia.md)

## 생성 대시보드

[모니터링 위키](docs/monitor.md)에서 데이터셋별 생성 제어, 단계별 프롬프트, 이미지와 학습 결과 비교, 검수 타임라인을 볼 수 있다. 데모와 운영용 서버는 서로 다른 폴더를 사용한다.

**[파이프라인 편집과 샘플 테스트](docs/editor.md)** 에서 노드별 프롬프트와 모델 설정을 수정하고 같은 이미지의 기존 결과와 초안을 비교한다. 저장한 버전은 데이터셋별로 활성화하거나 롤백할 수 있다. [실제 Luna 비교 화면](docs/monitor/luna-comparison.png)도 확인할 수 있다.

```sh
# 공개 Luna 응답을 재생하는 데모
docker compose --profile demo up --build -d demo

# 실제 datasets/를 연결하는 운영 화면
VLM_UID="$(id -u)" VLM_GID="$(id -g)" docker compose up --build -d monitor
```

[데모 열기](http://127.0.0.1:8788) · [운영 화면 열기](http://127.0.0.1:8787) · [Codex CLI로 호스트에서 실행하기](docs/monitor.md#3-기존-codex-로그인-또는-로컬-python-사용)

## 모델 없이 확인하기

macOS 또는 Linux에서 Python 3.11~3.13과 uv를 사용한다. 프로젝트 기본 버전은 3.12다. 모든 명령은 프로젝트 루트에서 실행한다.

```sh
uv sync --frozen
uv run vlm-curator validate --input examples/samples.jsonl
uv run python examples/offline.py --output runs/first-demo
```

오프라인 예제는 [원 3개](examples/images/a.png)와 [원 5개](examples/images/b.png)를 입력하고 고정된 HTTP 응답을 사용한다. `runs/first-demo`에서 SFT 2건과 캡션 5건을 확인할 수 있다. 재실행할 때는 새 출력 폴더를 선택한다.

## 여러 데이터셋 관리하기

[도형 풀이, 사진 캡션, 문서 혼합 예제](datasets/README.md)를 로컬에 준비한다. 아래 명령은 모델을 호출하지 않는다.

```sh
uv run python datasets/create_examples.py
uv run vlm-curator dataset list
uv run vlm-curator dataset check datasets/diagram-sft
uv run vlm-curator optimize datasets/diagram-sft --target solve --plan
```

새 데이터셋은 `uv run vlm-curator dataset init datasets/my-project --kind mixed`로 만든다. `--kind`는 `sft`, `caption`, `mixed` 중에서 선택한다. [실행 가이드](docs/datasets.md)에서 사용자 데이터 배치와 실행 방법을 확인한다.

## 실제 모델로 실행하기

로그인된 Codex로 소규모 테스트를 하려면 [GPT-6 Luna 실험 기록과 실행 방법](docs/codex-luna.md)을 참고한다. [예제 입력](examples/luna/samples.jsonl), [실제 SFT 결과](examples/luna/sft.jsonl), [실제 캡션 결과](examples/luna/pretrain.jsonl)를 바로 확인할 수 있다.

[기본 설정](configs/local.toml)을 복사해 `teacher`와 `judge`의 `base_url`, `model`을 배포된 모델에 맞춘다. 기본 프로필은 로컬 OpenAI 호환 서버의 예시 주소를 사용한다. 인증이 필요하면 `api_key_env`에 환경 변수 **이름**을 지정한다. 모델이 이미지와 질문을 처리할 수 있는지, 두 서버 모두 여러 이미지를 지원하는지 확인한다.

```sh
cp configs/local.toml configs/private.toml
# configs/private.toml을 편집한 뒤 실행
uv run vlm-curator run --config configs/private.toml \
  --input examples/samples.jsonl --output runs/pilot --workers 2
```

실제 데이터셋은 `--input`에 JSONL 경로를 지정하고 `--limit` 없이 실행한다. 기본 동시 작업 수는 **10**이다. 중단한 실행에는 같은 명령에 `--resume`을 추가한다. [실행과 복구](docs/operations.md)에 예제가 있다.

NVIDIA를 쓰려면 `backend`를 `designer` 또는 `curator`로 바꾸고 [선택 패키지](docs/nvidia.md)를 설치한다. Curator는 Linux 전용이다. 이 저장소는 학습 데이터를 준비하며 가중치 다운로드나 모델 학습을 수행하지 않는다.
