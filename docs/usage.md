# 노드별 모델 호출과 비용 확인

[위키 홈](README.md) · [실행과 복구](operations.md) · [롤아웃](rollouts.md) · [대시보드](monitor.md)

## CLI에서 확인하기

`usage`는 실행 폴더의 `state.sqlite3`를 읽기 전용으로 연다. 실행 중에도 마지막으로 저장한 호출까지 조회할 수 있다. 서버나 모델은 필요 없다.

```sh
uv run vlm-curator usage datasets/geometry/runs/pilot
uv run vlm-curator usage datasets/geometry/runs/pilot --sample tri-01
```

예제 데이터와 고정 응답으로 먼저 시험해 볼 수 있다. 이미 사용한 출력 폴더가 있으면 새 이름을 쓴다.

```sh
uv run python examples/offline.py --output runs/usage-demo
uv run vlm-curator usage runs/usage-demo --sample pair-01
```

이 예제에서는 `solve`와 `judge_solution`을 한 번씩 호출한다. 고정 응답에 토큰 수와 요금이 없어 두 필드는 `null`로 표시된다. 실제 실행에서도 제공자가 보고한 수치만 기록한다.

## 수치 해석

| JSON 경로 | 의미 |
|---|---|
| `totals.calls` | 완료하거나 오류를 반환한 모델 호출 수. 로컬 검사와 아직 끝나지 않은 요청은 제외한다. |
| `totals.errors` | 백엔드에서 예외가 발생한 호출 수. 검수 반려는 여기에 포함되지 않는다. |
| `totals.elapsed_ms` | 개별 모델 호출 시간의 합. 병렬 실행 시 실제 경과 시간보다 클 수 있다. |
| `totals.input_tokens`, `output_tokens`, `total_tokens` | 각 필드를 제공한 호출들의 합. 입력과 출력이 있어도 제공자가 총계를 생략하면 총계는 미제공으로 표시한다. |
| `totals.cost_usd` | 응답에 `cost_usd`가 명시된 호출의 USD 합계. 일부만 보고하면 부분 합계다. |
| `totals.reported` | 각 측정값을 제공한 논리 호출 수. `cost_usd`가 `calls`보다 작으면 일부 비용만 확인할 수 있다. |
| `cost_per_accepted_usd` | 호출별 비용이 모두 있고 채택 건수가 1 이상일 때만 계산한 전체 보고 비용 ÷ 채택 건수. 탈락한 후보와 재개 전 실패 비용도 포함한다. |
| `by_node` | 같은 항목을 노드 ID별로 집계한 값. 여러 구간에서 호출한 루브릭 Judge는 `score_rollout`에 모인다. |
| `history` | `--sample`을 지정할 때 보이는 호출별 상세 기록. 해당 샘플의 모든 후보와 재개 전 호출을 포함한다. |

- `history`의 `event_id`와 `ts`는 타임라인 이벤트 번호와 단계가 시작된 Unix 시각이다. `range_id`는 `시작노드..끝노드`, `draw_index`는 구간 안에서 1부터 시작하는 후보 번호다. 구간 밖이면 두 값은 `null`이다.
- 한 채점 단계에 Judge 루브릭이 여러 개 있으면 같은 이벤트에 호출이 각각 기록된다. 정답이나 길이만 채점하는 로컬 루브릭은 모델을 호출하지 않는다.
- 하나의 논리 호출 안에서 HTTP 요청을 재시도하면 실제 전송 횟수는 늘어난다. OpenAI 호환 백엔드는 재시도 중에도 읽은 사용량을 누적한다. Codex CLI는 종료 시 총 토큰을 출력할 경우에만 그 값을 기록한다. 과금 정보는 공급자의 청구 내역에서 확인한다.
- `null`은 해당 값이 제공되지 않았음을 뜻한다. 보고된 0은 0으로 유지한다. 비용을 임의 단가로 추정하지 않는다.

## 저장과 복구

- 실행을 종료하거나 정상적으로 중지하면 `summary.json`의 `usage`에 전체 집계가 저장된다. 재개해도 완료했던 호출 이력이 유지된다. 새 작업의 측정값은 기존 이력에 이어서 기록한다.
- 계측 기능이 없던 체크포인트는 `tracked: false`로 표시한다. 호환되는 이전 체크포인트를 재개하거나 강제 종료 흔적이 있는 실행을 재개하면 `partial_history: true`로 표시한다. 이 경우 누락된 요청이 있을 수 있으므로 채택당 비용은 계산하지 않는다.
- 사용량 테이블에는 단계별 호출 정보와 수치만 저장한다. 프롬프트나 정답이 필요한 품질 검토에는 접근 권한이 있는 실행 폴더의 감사 파일을 사용한다.
- 웹에서는 **타임라인 → 노드별 사용량**을 펼치면 각 단계의 평균 시간과 측정값이 보인다. 이벤트에서 개별 구간과 후보 번호를 확인하고, 샘플 ID를 눌러 원본과 결과를 대조한다. 브라우저의 샘플 테스트와 노드 디버깅은 본 실행 통계에서 제외된다.
