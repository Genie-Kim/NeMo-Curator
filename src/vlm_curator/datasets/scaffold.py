"""Portable defaults and a TOML snapshot of the validated pipeline settings."""

import json

from ..config import Config, Endpoint, PipelineSettings
from ..workflow import Workflow, resolve_workflow, steps_workflow
from ..workflow.registry import NODES

OPTIMIZER = """generations = 2
population = 3
# repeats = 2
max_calls = 300
seed = 42
"""

IGNORE = """/data/
/runs/
/experiments/
.env
.env.*
*.key
*.pem
secrets.*
private*.toml
"""

README = """# 데이터셋 작업 공간

이 작업 공간에서는 SFT 또는 캡션 중 하나를 생성합니다. 샘플별로 이미지 1~2장을
함께 처리하고, 루브릭을 지정한 롤아웃 구간만 반복합니다.

1. `pipeline.toml`에서 모델 이름과 서버 주소를 확인합니다. 인증이 필요하면
   `api_key_env`에 키가 저장된 환경 변수 이름을 적습니다.
2. 원본 이미지는 `data/images/`에 두고 `data/train.jsonl`, `data/dev.jsonl`,
   `data/holdout.jsonl`에 한 줄당 샘플 한 개를 기록합니다. 예를 들어 이미지 경로는
   `"images/figure.png"`입니다. 내려받은 작업 공간에 이 파일들이 없으면 새로 만드세요.
3. 각 샘플에는 고유한 `sample_id`와 이미지 1~2개의 경로를 담은 `images`가 필요합니다.
   풀이용으로는 `question`과 `gold_answer`를 짝지어 넣고 필요하면 `hints`를 더합니다.
   조건부 캡션의 필수 사실은 `caption_conditions`에 기록합니다.
4. 같은 이미지와 같은 `source_id`의 샘플은 한 파일에 모읍니다. 개발용 `dev`로
   프롬프트를 조정하고 `holdout`은 최종 평가용으로 분리합니다.
5. `prompts/base/`에서 프롬프트를 편집하고 `prompts/versions/`에 버전을 보관합니다.
   최적화 예산은 `optimizer.toml`에서 설정합니다.

대량 입력은 `data/train.jsonl`을 비운 뒤 `data/train/*.jsonl`로 나눌 수 있습니다.
웹의 배치 정제 설정 또는 `pipeline.toml`의 `[pipeline.curation]`으로 입력·출력 필터와 샤드 크기를 지정합니다.

학습 데이터 생성 결과는 `runs/`, 실험 기록은 `experiments/`에 보관합니다.
`data/`와 두 결과 폴더는 비공개 자료를 포함할 수 있어 Git에서 기본적으로 제외합니다.
"""


def default_config() -> Config:
    return Config(
        pipeline=PipelineSettings(conditioning="reference", workers=10),
        teacher=Endpoint(
            base_url="http://127.0.0.1:8000/v1",
            model="teacher-vlm",
            temperature=0.6,
            max_tokens=4096,
            timeout=180,
        ),
        judge=Endpoint(base_url="http://127.0.0.1:8001/v1", model="judge-vlm"),
    )


def scope(settings: PipelineSettings, kind: str) -> None:
    if settings.workflow is not None:
        settings.workflow.only("solve" if kind == "sft" else "caption")
    settings.sft = kind != "caption"
    if kind == "sft":
        settings.captions = []
    elif not settings.captions:
        settings.captions = ["dense", "comparative"]
    if settings.rollouts:
        # Each range has already been validated as belonging to a single path.
        active = {node.id for node in resolve_workflow(settings).nodes}
        settings.rollouts = [r for r in settings.rollouts if r.input in active]


def _value(value: object) -> str:
    # The config schema has only JSON scalars, arrays and nested inline tables.
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_value(k)} = {_value(v)}" for k, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(map(_value, value)) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False).replace("\x7f", "\\u007f")


def _steps(graph: Workflow) -> list | None:
    """Prefer the short form only if it preserves the layout and all node settings."""
    steps = []
    for node in next(iter(graph.paths().values())):
        if NODES[node.op].repeated:
            steps.append(node.model_dump(mode="json", exclude={"x", "y"}, exclude_none=True))
        else:
            steps.append(node.op)
    return steps if steps_workflow(steps) == graph else None


def pipeline_toml(config: Config) -> str:
    """Rebase paths and preserve profiles, discarding unrelated source comments."""
    data = config.model_dump(mode="json", exclude_none=True)
    pipeline = data["pipeline"]
    # Obsolete whole-path regeneration controls are only accepted at their inert values.
    for key in ("candidates", "blind_retry"):
        pipeline.pop(key)
    pipeline.update(image_root="data", prompt_dir="prompts/base")
    if not pipeline["node_models"]:
        pipeline.pop("node_models")
    rollouts = pipeline.pop("rollouts")
    curation = pipeline.pop("curation", None)
    profiles = pipeline.pop("profiles")
    if graph := config.pipeline.workflow:
        if steps := _steps(graph):
            pipeline.pop("workflow")
            pipeline["steps"] = steps

    def section(header, values):
        return "\n".join([header, *(f"{k} = {_value(v)}" for k, v in values.items())])

    sections = [section("[pipeline]", pipeline)]
    if curation:
        sections.append(section("[pipeline.curation]", curation))
    sections.extend(section("[[pipeline.rollouts]]", r) for r in rollouts)
    sections.extend(section("[[pipeline.profiles]]", p) for p in profiles)
    sections.extend(section(f"[{role}]", data[role]) for role in ("teacher", "judge"))
    return "\n\n".join(sections) + "\n"
