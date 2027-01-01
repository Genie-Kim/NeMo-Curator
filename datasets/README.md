# 데이터셋 작업 공간

새 데이터셋마다 이 폴더 아래 독립적인 디렉터리를 만든다. 아래 명령은 저장소 루트에서 실행한다.

```sh
uv run vlm-curator dataset init datasets/geometry --kind sft --config configs/conditioned-luna.toml
uv run vlm-curator dataset init datasets/robot-scenes --kind caption
uv run vlm-curator dataset init datasets/charts-sft --kind sft
uv run vlm-curator dataset init datasets/charts-caption --kind caption
uv run vlm-curator dataset list
```

`--config`를 생략하면 로컬 OpenAI 호환 서버 설정으로 시작한다. 명령은 이미 있는 폴더를 덮어쓰지 않는다.

## 예제 네 개 준비하기

```sh
uv run python datasets/create_examples.py
uv run vlm-curator dataset check datasets/diagram-sft
uv run vlm-curator dataset status datasets/diagram-sft
```

[생성 스크립트](create_examples.py)는 [저장소 내 예시](../examples/natural/samples.jsonl)에서 필요한 입력과 이미지를 복사한다. 기존 폴더는 건너뛴다. 모델 호출 없이 실행되며 `--root`로 다른 위치를 선택할 수 있다. 예제의 실제 모델 실행 설정은 로그인된 Codex의 Luna를 사용한다.

| 폴더 | 용도 | 학습용 입력 | 개발용 입력 | 최종 검증용 입력 |
|---|---|---|---|---|
| `diagram-sft` | 도형·물리 풀이 | 직사각형 넓이 | 블록 투영 | 지레 평형 |
| `image-caption` | 사진 캡션 | 두 사진 비교 | 고양이 | 커피잔 |
| `document-sft` | 문서 풀이 | 메뉴와 주문서 | 자전거 대여 차트 | 영수증 |
| `document-caption` | 문서 캡션 | 메뉴와 주문서 | 자전거 대여 차트 | 영수증 |

같은 메뉴와 주문서에서도 `document-sft`는 결제액 풀이 한 건, `document-caption`은 두 문서를 함께 설명하는 캡션 한 건을 요청한다. 두 데이터셋은 파이프라인 버전과 체크포인트를 따로 관리한다.

예제 폴더는 스크립트로 다시 만들 수 있어 Git에서 제외한다. 실제 프로젝트는 다른 이름으로 초기화한다. 사용자 데이터셋에는 설정과 프롬프트를 버전 관리할 수 있도록 별도의 `.gitignore`가 생성된다.

[데이터셋 관리 위키](../docs/datasets.md) · [프롬프트 자동 최적화](../docs/optimizer.md) · [입력 규격](../docs/data.md)
