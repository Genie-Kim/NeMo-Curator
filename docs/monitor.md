# 데이터셋 생성 모니터

[위키 홈](README.md) · [데이터셋 준비](datasets.md) · [실행과 복구](operations.md) · [공개 데모](../examples/monitor/README.md)

데이터셋을 고르면 실행별로 파이프라인, 샘플 및 결과, 타임라인을 전환할 수 있다. 웹에서 시작한 실행은 브라우저를 닫아도 서버에서 계속된다. [CLI](cli.md)에서 시작한 작업은 같은 데이터셋 폴더를 연결해 조회한다. CLI 프로세스의 중지는 실행한 터미널에서 처리한다.

웹에서 전체 그래프와 프롬프트를 편집하고, [배치 정제·중복 제거와 파일 분할](curation.md)을 구성한 뒤 새 버전으로 저장할 수 있다. Linux에서 NeMo를 함께 설치하려면 [NeMo용 Compose 구성](curation.md#linux-서버와-docker)을 사용한다.

데이터셋마다 생성 경로가 하나 있다. 아래 절차에서 같은 샘플 ID의 풀이와 캡션을 각 데이터셋에서 확인할 수 있다.

![데이터셋별 진행률과 검수 결과를 요약하는 대시보드](monitor/dashboard.png)

## 1. 모델 없이 사용해 보기

저장소 루트에서 Docker Engine과 Docker Compose v2.24 이상으로 실행한다. 아래 데모는 [공개 Luna 응답](../examples/natural/results/audit.jsonl)을 재생한다. 모델 호출이나 API 키 없이 실제 스케줄러, 검수, SQLite 기록과 JSONL 저장을 실행한다.

```sh
docker compose --profile demo up --build -d demo
docker compose --profile demo ps
```

[데모 열기](http://127.0.0.1:8788)에서 다음 순서로 확인한다.

1. **두-이미지-비교**를 선택하고 **생성 시작**을 누른다. 입력 3개, 동시 작업 2개로 실행한다. 파란 점선과 처리 건수가 현재 요청이 진행되는 노드를 나타낸다.
2. **생성 중지**를 선택한다. 중지됨으로 바뀌면 새로고침하고 동시 작업 수를 10으로 설정해 **생성 재개**를 누른다.
3. **멀티모달-QA → 샘플 및 결과**에서 `x-clocks`를 검색한다. 행을 누르면 시계 두 장과 SFT 풀이 한 건이 보인다. **이미지-캡션**에서 같은 ID를 검색하면 두 시계의 비교 캡션 한 건과 검수 결과를 확인할 수 있다.
4. **문서-OCR**에서 **실패** 건수를 누른다. 데모가 미리 만든 HTTP 503 오류 한 건이 보인다. 재개하면 해당 건만 다시 실행한다.
5. **멀티모달-QA → 파이프라인 편집 → 노드 추가**로 풀이 경로에 다듬기와 추가 검수를 넣는다. **샘플 테스트**에서 `x-clocks` 한 건을 비교한다. 데모는 기존 문장과 검수 응답을 재생한다. 실제 모델의 반응은 [Luna 테스트](editor.md)에서 확인할 수 있다.
6. **풀이 검수 → 노드 디버깅**에서 같은 실행의 `x-clocks`를 선택한다. **입력 고정 → 이 노드만 → 실행** 후 **실행 기록**에서 풀이 검수 한 단계만 호출됐는지 확인한다. [실행 범위와 캐시 관리](editor.md#노드-디버깅)

데모의 재생 서버와 작업 공간은 컨테이너 안에 있다. 데모 컨테이너를 종료하면 임시 기록이 사라진다. `docker compose --profile demo stop demo`로 중지한다. 실제 작업 공간은 아래 운영용 서비스를 사용한다.

## 2. Linux 서버에서 실제 데이터셋 연결

기본 서비스는 저장소의 `datasets/`를 컨테이너의 `/datasets`에 연결한다. 이미지에 개인 자료와 키를 포함하지 않는다. 작업 공간의 폴더를 추가하면 다음 갱신 때 자동으로 표시된다. 서버를 시작해도 생성은 자동으로 시작되지 않는다.

```sh
export VLM_UID="$(id -u)"
export VLM_GID="$(id -g)"
# 외부 데이터 경로를 쓸 때만 설정한다. 대상은 데이터셋 여러 개를 담은 상위 폴더다.
# export VLM_DATASETS_DIR=/srv/vlm/datasets
docker compose up --build -d monitor
docker compose ps
curl -fsS http://127.0.0.1:8787/healthz
```

[운영 화면 열기](http://127.0.0.1:8787) · `docker compose logs -f monitor` · `docker compose stop monitor`

기존 폴더가 없다면 아래 명령으로 하나 만든다. 컨테이너가 실행 중일 때도 가능하다.

```sh
docker compose exec monitor vlm-curator dataset init /datasets/수학23-SFT --kind sft
# 호스트의 해당 폴더에 이미지, train.jsonl, 모델 설정을 준비한 뒤 검사한다.
docker compose exec monitor vlm-curator dataset check /datasets/수학23-SFT
```

- [데이터셋 구조](datasets.md)에 맞게 `data/images/`, `data/train.jsonl`, `pipeline.toml`, `prompts/`를 준비한다. 기존 CLI에서 `dataset run`으로 만든 `runs/<실행명>/state.sqlite3`도 읽는다. 저장소 최상위의 일회성 `runs/`와 프롬프트 최적화용 `experiments/`는 대시보드 집계에서 제외한다.
- 기본 이미지는 **OpenAI 호환** API를 사용한다. `teacher`와 `judge`의 `base_url`에는 컨테이너에서 접근할 수 있는 모델 서버 주소를 넣는다. 컨테이너의 `127.0.0.1`은 해당 컨테이너 자신이다. 다른 컨테이너에 모델이 있다면 같은 네트워크의 서비스 이름을 사용할 수 있다.
- 선택 백엔드는 `VLM_EXTRA=designer docker compose up --build -d monitor` 또는 `VLM_EXTRA=curator docker compose up --build -d monitor`로 빌드한다. [NVIDIA 의존성](nvidia.md)과 해당 서버의 지원 아키텍처를 먼저 확인한다. 기본 이미지는 Codex CLI나 호스트의 로그인 정보를 포함하지 않는다.
- 기본 포트는 8787이다. `VLM_MONITOR_PORT`, `VLM_UID`, `VLM_GID`, `VLM_DATASETS_DIR`, `VLM_EXTRA`는 Compose 실행 환경이나 프로젝트의 `.env`에 지정한다. 기본 UID/GID는 1000이다. 실제 작업 공간은 재시작해도 유지되며 실행 계정에 쓰기 권한이 필요하다.

### 원격 접속과 인증

기본 포트는 루프백으로만 공개한다. 원격 Linux 서버는 로컬 컴퓨터에서 SSH 터널로 접속한다.

```sh
ssh -N -L 8787:127.0.0.1:8787 user@server
```

기본 로컬 모드에서는 별도 로그인을 요구하지 않는다. 공용 호스트에서는 실행 전에 저장소 루트의 `.env.monitor`에 `VLM_MONITOR_TOKEN`을 설정한다. 사용자 이름은 `curator`, 비밀번호는 설정한 토큰이다. 모델 인증 정보도 필요한 변수만 이 파일에 추가한다. 예를 들어 `api_key_env = "VLM_API_KEY"`이면 `VLM_API_KEY` 값을 설정한다. 파일을 Git에 추가하지 말고 읽기 권한을 제한한다. 변경 후 컨테이너를 다시 생성한다.

```sh
chmod 600 .env.monitor
docker compose up -d --force-recreate monitor
```

단일 운영자용 서비스로 접근 권한을 가진 사람은 원본 이미지와 결과를 읽을 수 있다. 인증을 설정해도 통신 암호화는 별도로 필요하다. 직접 외부로 포트를 노출하지 말고 SSH 또는 HTTPS를 사용한다. 프록시를 사용하면 브라우저의 원래 Host를 전달한다. 프로젝트 설정과 프롬프트는 신뢰할 수 있는 관리자가 준비한다.

## 3. 기존 Codex 로그인 또는 로컬 Python 사용

같은 시스템에 설치된 Codex CLI를 사용하려면 로그인된 계정으로 서버를 시작한다. Python 3.11~3.13과 Node.js 22.12 이상을 권장한다. 프런트엔드 소스를 변경했을 때만 다시 빌드한다.

```sh
npm --prefix web ci
npm --prefix web run build
codex login status
uv run --extra monitor vlm-curator monitor --root datasets --port 8789
```

[호스트 화면 열기](http://127.0.0.1:8789) · [Codex 실행 조건](codex-luna.md)

이 화면에서 Codex 데이터셋을 시작하면 서버 프로세스가 기존 CLI를 실행한다. 인증 파일을 컨테이너에 복사할 필요가 없다. 같은 폴더를 보는 Docker 화면에서도 실행 상태가 보인다. 중지는 생성 요청을 받은 서버에서 한다. CLI로 시작한 작업은 원래 터미널에서 Ctrl+C로 중지한다. 조회 전용 서버는 `--read-only`를 지정한다. 조회 전용으로도 학습 결과를 내려받을 수 있다.

## 4. 실행과 결과 읽기

CLI와 웹은 레시피와 [스냅샷](versions.md)을 공유한다. 웹의 노드 목록과 루브릭은 `/api/registry`에서 가져오므로 백엔드와 프런트엔드를 같은 코드 버전으로 배포한다. 필수 검수가 빠진 `production` 버전은 전체 실행이 차단된다. `experiment`에서는 결과를 검토할 수 있고 학습 파일 다운로드는 제공하지 않는다.

**생성 시작**에서 실행 이름, 워커 수, 입력 샘플 수, 파이프라인 버전, 출력 프로필을 정한다. 입력 수를 비워 두면 train 전체를 처리한다. 워커는 데이터셋별 동시 작업 수이며 웹에서 1~128개를 선택할 수 있다. 선택한 버전의 설정이 기본값이다. 새 작업 공간은 10개로 시작한다. 프로필의 기본값은 **샘플별 자동 선택**이다. **샘플당 모델 호출 최대 N회**와 모델별 요청 한도를 고려해 동시 작업 수를 조정한다.

| 화면 | 확인할 내용 |
|---|---|
| 대시보드 | 데이터셋별 최신 실행 기준으로 집계한다. 실행 중인 작업을 먼저 표시한다. 실행 기록에서 이전 버전과 중지한 실행도 볼 수 있다. |
| 파이프라인 | 실행 백엔드, 모델, 현재 단계별 처리 건수를 표시한다. 드래그, 확대, 전체 화면을 지원한다. 모바일에서는 노드를 세로로 배치한다. |
| 샘플 및 결과 | 상단의 대기·처리 중·채택·반려·실패 건수를 누르면 해당 작업만 열린다. ID, 생성 유형으로 좁힌 뒤 행을 눌러 입력, 출력과 검수 내역을 확인한다. |
| 타임라인 | [노드별 사용량](usage.md)에서 호출 수, 평균 시간, 토큰과 보고 비용을 확인한다. 처리 이력 그래프는 마지막 이벤트 기준 전체 기간, 10분, 1시간 단위로 전환한다. 각 기간을 32구간으로 나누며 재개 전 실패도 포함한다. 이벤트 목록에서 단계별로 필터링하고 ID를 클릭해 원본 샘플로 돌아간다. |

![두 이미지 비교 데이터셋의 단일 캡션 경로와 진행 중인 검수](monitor/running.png)

노드를 누르면 실행 당시의 **프롬프트와 모델 설정**이 보인다. 실행 전에는 활성 버전이 표시된다. 조회 화면의 드래그는 화면 배치에만 적용된다. [파이프라인 편집](editor.md)에서 연결선을 바꾼 뒤 새 버전을 저장하면 해당 버전으로 시작한 작업에 반영된다. 다듬기와 추가 검수는 타임라인에서 각 번호로 필터링할 수 있다. 샘플의 **검수 내역**에서 각 노드를 펼치면 중간 후보와 검수 결과를 확인할 수 있다.

![원본 이미지 두 장과 생성 결과를 비교하는 상세 화면](monitor/sample.png)

- **샘플 진행률**은 (채택 + 반려 + 실패) ÷ 중복 제거 후 원본 샘플 수다. 롤아웃 후보 수는 진행률 분모에 더하지 않는다. 완료 상태에서도 실패 건수가 있으면 재개할 수 있다.
- **검수 채택률**은 채택 ÷ (채택 + 반려)다. 실제 정답률과 다를 수 있다. 검수 모델이 놓친 오류는 표본을 직접 확인한다.
- 로컬 이미지는 체크포인트에 저장한 해시가 일치할 때만 표시한다. 원격 이미지는 서버에서 대신 가져오지 않는다. 화면에서 비공개 정답 필드, 힌트, 원격 이미지 URL은 제외한다. 생성 결과나 검수 문구에는 민감한 내용이 있을 수 있다.
- 실행 종료 후 **샘플 및 결과**에서 데이터셋에 맞는 `sft.jsonl` 또는 `pretrain.jsonl`을 내려받는다. 원본 학습 파일에는 이미지 경로나 서명된 URL도 포함될 수 있다. 파일을 공유하기 전에 확인한다. `audit.jsonl`과 `failed.jsonl`은 실행 폴더에 남긴다.

![시간별 처리 건수와 이벤트 목록](monitor/timeline.png)

### 중지, 재개와 장애 복구

- **생성 중지**는 새 요청 배정을 멈춘다. 이미 시작한 요청과 입력 검증, 결과 저장은 끝날 때까지 기다릴 수 있다. 강제로 연결을 끊지 않는다. Docker 종료 유예 시간은 5분이다.
- **생성 재개**는 대기와 실패 작업을 다시 처리한다. 미완료 작업은 처음부터 생성한다. 채택과 반려는 유지한다. 입력 또는 레시피가 바뀌면 체크포인트를 보호하기 위해 새 실행이 필요하다.
- 서버 재시작 뒤에도 기존 실행을 고를 수 있다. 비용을 발생시키는 자동 재개는 하지 않는다. 이전 혼합 실행은 조회용으로 보관한다. [작업 공간을 분리](datasets.md#기존-설정-이전하기)한 뒤 새 이름으로 실행한다.
- SQLite와 파일 잠금을 지원하는 로컬 디스크를 사용한다. 한 데이터셋에는 한 번에 한 서버에서만 생성을 시작한다. 서비스는 단일 ASGI 프로세스를 기준으로 한다. 서로 다른 데이터셋은 병렬 실행할 수 있다. 강제 종료 직후에는 마지막 실행 신호가 만료될 때까지 최대 12초가 걸린다.
- 브라우저는 대시보드를 3초, 실행 상세를 2.2초, 실행 중인 샘플을 1.5초 간격으로 조회한다. 짧은 단계는 지나간 뒤에도 타임라인에 남는다. 비활성 탭은 조회 간격을 늘린다.

## 5. 개발 및 검증

[Starlette API](../src/vlm_curator/monitor/app.py) · [실행 제어](../src/vlm_curator/monitor/controller.py) · [조회](../src/vlm_curator/monitor/queries.py) · [단계 기록](../src/vlm_curator/pipeline/telemetry.py) · [React 화면](../web/src/) · [브라우저 테스트](../web/tests/)

```sh
uv run --extra monitor pytest -q
npm --prefix web ci
npm --prefix web run build
docker compose --profile demo up --build -d demo
(cd web && npx playwright install chromium && npm run test:e2e)
```

Playwright는 데모 표시가 있는 서버만 대상으로 한다. 기본 주소는 `http://127.0.0.1:8788`이다. 다른 데모 주소는 `MONITOR_URL`로 지정한다. 프런트엔드 개발 중에는 API를 8787에서 실행하고 `npm --prefix web run dev`를 사용한다. Python wheel에 UI를 포함하려면 npm 빌드 후 `uv build --wheel`을 실행한다. Docker는 이 과정을 자동으로 수행한다.

### NeMo Curator와의 관계

[NVIDIA의 공식 모니터링 가이드](https://docs.nvidia.com/nemo/curator/reference/infra/monitoring)는 Ray, Prometheus, Grafana로 처리량과 자원 사용량을 추적하는 방법을 설명한다. 이 프로젝트에서는 Codex, OpenAI 호환 API, Data Designer, NeMo Curator가 공통으로 사용하는 SQLite 작업 기록을 읽어 개별 프롬프트와 검수 결과까지 연결한다. Ray 클러스터의 CPU·GPU 자원 측정이 필요하면 공식 모니터링 도구를 별도로 사용할 수 있다.
