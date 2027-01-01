# GPT-6 Luna로 판매표 읽기

[위키 홈](README.md) · [예제 입력](../examples/luna/samples.jsonl) · [SFT 2건](../examples/luna/sft.jsonl) · [캡션 5건](../examples/luna/pretrain.jsonl) · [실험 통계](../examples/luna/metrics.json)

이미지의 항목 순서가 달라져도 같은 품목을 찾아 수량을 비교할 수 있는지 시험했다. 예제의 기준 경로는 `examples/luna/`다.

| 첫 번째 이미지 | 두 번째 이미지 |
|---|---|
| ![3월 문구 판매표](../examples/luna/march.png) | ![4월 문구 판매표](../examples/luna/april.png) |

## 정답과 대조

| 질문 | 원본으로 계산한 값 | v2의 최종 답 |
|---|---|---|
| 두 장에서 Notebook의 순판매량 증가분 | (157 − 13) − (124 − 9) = 29 | 29 |
| 4월 표에서 Pen과 Folder의 순판매량 합계 | (203 − 8) + (89 − 4) = 280 | 280 |

[예제 생성기](../examples/luna/build.py)가 데이터로부터 위 정답을 계산한다. 풀이 생성 시 모델에는 질문과 이미지만 주고, 프로그램이 정답을 대조한 뒤에 별도의 검수 요청을 보냈다. 검수와 생성에는 같은 `gpt-6-luna`를 썼다. 원본 이미지를 직접 살펴본 뒤 상세 캡션의 수치 16개와 비교 캡션의 수치 16개도 생성기 데이터와 각각 대조했다.

## 프롬프트 변경 결과

아래는 한 입력에서 여러 작업을 만들던 버전의 실험 기록이다. 현재 명령은 SFT와 캡션을 각각 실행하고, 각 실행에서 원본 한 건을 한 번만 처리한다.

| 실행 | 풀이 채택 | 캡션 채택 | 생성·검수 요청 합계 |
|---|---:|---:|---:|
| [v1 기본](../src/vlm_curator/prompts/v1/) | 1/2 | 3/5 | 13 |
| [v2 숫자와 품목명](../examples/luna/prompts/v2/) | 2/2 | 2/5 | 14 |
| [v3 표 캡션만](../examples/luna/prompts/v3/) | 재실행 생략 | 5/5 | 10 |

- v1의 첫 번째 풀이는 계산을 맞혔지만 숫자만 요구한 답에 ‘29개’를 반환했다. 정답 대조에서 탈락해 그 후보에는 모델 검수를 요청하지 않았다.
- v2는 질문의 마지막 줄 지시를 `answer`에 적용하도록 명시했다. 한국어로 번역하면서 달라지는 품목명을 막기 위해 원문을 유지했다. 검수 모델이 ‘Units’를 ‘개’로 해석한 일부 캡션을 거부해 세 건이 탈락했다. 검수 판정에도 오류가 있을 수 있다.
- v3는 [캡션 프롬프트](../examples/luna/prompts/v3/caption.txt)만 다시 바꿨다. 단위 표기는 원문으로 인용하고 수치는 열 이름과 연결했다. 검수 프롬프트는 세 실행에서 모두 동일하다.
- 최종 파일은 v2의 풀이와 v3의 캡션을 모았다. 출력 시 설명 끝에 이미 최종 답 한 줄이 있으면 중복으로 덧붙이지 않는다. 표 두 장으로 조정하고 같은 표로 재시험했으므로 별도의 검증 세트 성능을 나타내지 않는다.

## 현재 버전으로 실행하기

[Codex 비대화형 실행](https://developers.openai.com/codex/noninteractive/)을 사용하는 [어댑터](../src/vlm_curator/codex.py)다. Codex에 로그인된 환경에서 실행한다. 로컬 이미지를 입력 순서대로 첨부하며 원격 URL은 지원하지 않는다. 각 호출은 일회성 작업 폴더에서 읽기 전용으로 실행한다. 서버 주소나 OpenAI API 키를 이 설정에 적을 필요가 없다.

아래 `validate`는 오프라인 검사다. `run`은 실제로 이미지를 보내고 Codex 이용량을 사용한다. [설정](../configs/codex-luna.toml)은 동시 작업 2개, 문제당 후보 1개, 추론 강도 medium이다.

```sh
codex login status
uv run vlm-curator validate --config configs/codex-luna.toml \
  --input examples/luna/samples.jsonl --prompt-dir examples/luna/prompts/v3

uv run vlm-curator run --config configs/codex-luna.toml \
  --input examples/luna/samples.jsonl --prompt-dir examples/luna/prompts/v3 \
  --output runs/luna-sft

uv run vlm-curator run --config configs/codex-luna-captions.toml \
  --input examples/luna/samples.jsonl --prompt-dir examples/luna/prompts/v3 \
  --output runs/luna-caption
```

v3에는 v2와 같은 풀이 프롬프트가 들어 있다. SFT 실행은 문제 두 건을 처리하고 [캡션 전용 실행](../configs/codex-luna-captions.toml)은 두 표의 비교 캡션 한 건과 4월 표의 상세 캡션 한 건을 요청한다. 같은 입력이어도 생성 결과와 검수 판정은 달라질 수 있다.

저장소에는 [실험 통계](../examples/luna/metrics.json)와 채택한 예제가 포함된다. 직접 실행하면 지정한 출력 폴더의 `audit.jsonl`에서 탈락한 후보와 사유를 확인할 수 있다. 같은 입력과 작업을 사용한 두 실행은 [비교 명령](prompts.md)으로 대조한다.
