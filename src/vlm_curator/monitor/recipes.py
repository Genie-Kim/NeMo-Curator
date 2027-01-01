"""Dataset recipe editor shared by sample previews and version publication."""

from pydantic import BaseModel, ConfigDict, ValidationError

from ..config import Config
from ..datasets import Dataset
from ..recipe import Prompts, TemplateError
from ..recipes.versions import (
    Registry,
    StaleActivation,
    apply_settings,
    editable_settings,
    revision,
)
from ..workflow import default_workflow
from .controller import MAX_WORKERS, ConflictError


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    version: str
    revision: str
    templates: dict[str, str]
    settings: dict


def _source(ds: Dataset, version: str | None):
    try:
        registry = Registry(ds)
        active = registry.active
        version = active if version is None else version
        config, prompts = registry.load(version)
    except (ValueError, OSError):
        raise ConflictError("버전과 pipeline.toml 설정, 프롬프트 파일을 확인하세요.") from None
    return registry, active, version, config, prompts


def _history(registry: Registry) -> list[dict]:
    versions = []
    for name in registry.list()["versions"]:
        try:
            meta = registry.metadata(name)
        except (ValueError, OSError):
            # A damaged snapshot must not block rollback to another version.
            continue
        entry = {"name": name, "source": meta.get("source", "optimizer")}
        settings = meta.get("settings")
        pipeline = settings.get("pipeline") if isinstance(settings, dict) else None
        graph = pipeline.get("workflow") if isinstance(pipeline, dict) else None
        if isinstance(graph, dict) and isinstance(graph.get("nodes"), list):
            entry["node_count"] = len(graph["nodes"])
        for field in ("parent", "note", "created_at"):
            if field in meta:
                entry[field] = meta[field]
        versions.append(entry)
    return versions


def describe(ds: Dataset, version: str | None = None) -> dict:
    registry, active, version, config, prompts = _source(ds, version)
    pipeline = config.pipeline
    fields = {
        name: {"required": sorted(required), "optional": sorted(optional)}
        for name, (required, optional) in Prompts.fields(pipeline.conditioning).items()
    }
    if "guidance" in prompts.source_templates:
        fields["guidance"] = {"required": [], "optional": []}
    return {
        "version": version,
        "active": active,
        "revision": revision(config, prompts),
        "templates": prompts.source_templates,
        "settings": editable_settings(config),
        "default_workflow": default_workflow(pipeline).model_dump(mode="json", exclude_none=True),
        "fields": fields,
        "quality_mode": pipeline.quality_mode,
        # Read-only recipe context can differ from the currently active version.
        "task": pipeline.model_dump(
            mode="json", include={"backend", "sft", "conditioning", "captions"}
        ),
        "versions": _history(registry),
    }


def _settings_issue(exc: ValidationError) -> str:
    # Only use known field names. Pydantic locations can contain arbitrary input keys.
    issue = exc.errors(include_input=False, include_context=False)[0]
    path = issue["loc"]
    rollout_errors = {
        "rollout_path": "롤아웃 시작과 끝은 같은 경로에서 실행 순서대로 선택하세요.",
        "rollout_overlap": "두 롤아웃 구간은 시작과 끝을 포함해 같은 노드를 사용할 수 없습니다.",
        "rollout_answer": "정답 루브릭은 풀이 생성이나 풀이 다듬기 출력에만 사용할 수 있습니다.",
        "rollout_length": "길이 루브릭은 생성이나 다듬기 출력에만 사용할 수 있습니다.",
    }
    if issue["type"] in rollout_errors:
        return rollout_errors[issue["type"]]
    messages = {
        "curation": "배치 정제 엔진, 글자 수 범위, 중복 기준과 배치 크기를 확인하세요.",
        "count": "롤아웃 횟수는 1~64 사이의 정수로 지정하세요.",
        "min_score": "롤아웃 최소 점수는 0~100점으로 지정하세요.",
        "rubrics": (
            "롤아웃 루브릭은 1~8개, 가중치는 1~100 사이의 정수로 지정하세요. "
            "Judge에는 1~4,000자의 지시문, 길이 검사에는 최소 또는 최대 글자 수가 필요합니다."
        ),
        "filters": "구간별 필수 검사 항목을 확인하세요.",
        "rollouts": "롤아웃은 최대 두 구간까지 지정할 수 있습니다. 시작과 끝 노드를 확인하세요.",
        "workflow": (
            "노드와 연결을 확인하세요. 입력부터 저장까지 각 경로를 순환 없이 연결하고 "
            "추가 노드마다 지시문과 올바른 모델 설정을 지정하세요."
        ),
        "node_models": (
            "노드 이름과 모델 설정을 확인하세요. Codex는 model, effort가 필요하고 "
            "다른 백엔드는 model, temperature, max_tokens가 필요합니다."
        ),
        "profiles": "프로필 이름, 언어, 길이 범위, 용어와 effort 값을 확인하세요.",
        "profile_mode": "프로필 선택 방식은 sample을 사용하세요.",
        "workers": f"동시 작업 수는 1~{MAX_WORKERS} 사이의 정수로 지정하세요.",
        "candidates": "샘플마다 한 번만 실행합니다. 반복하려면 롤아웃 구간을 설정하세요.",
        "tolerance": "정답 허용 오차는 0 이상의 수로 지정하세요.",
        "temperature": "temperature는 0~2 사이의 수로 지정하세요.",
        "max_tokens": "max_tokens는 1 이상의 정수로 지정하세요.",
        "effort": "effort는 low, medium, high, xhigh 중에서 선택하세요.",
        "model": "모델 이름은 '-'로 시작할 수 없으며 제어 문자를 포함할 수 없습니다.",
    }
    for key, message in messages.items():
        if key in path:
            return message
    if path == ("pipeline",):
        return (
            "각 프로필의 이름은 고유해야 합니다.  "
            "여러 프로필이 있으면 sample 방식으로 하나를 선택하세요."
        )
    return "모델과 파이프라인 설정을 확인하세요."


def validated(ds: Dataset, draft: Draft) -> tuple[Config, Prompts]:
    _, _, _, base, original = _source(ds, draft.version)
    if draft.revision != revision(base, original):
        raise ConflictError("원본 버전이 변경되었습니다. 새로고침 후 다시 편집하세요.")
    if draft.templates.keys() != original.source_templates.keys():
        raise ConflictError("원본 버전의 프롬프트 항목을 모두 유지하세요.")
    try:
        config = apply_settings(base, draft.settings)
    except ValidationError as exc:
        raise ConflictError(_settings_issue(exc)) from None
    except ValueError:
        raise ConflictError(
            "현재 백엔드에서 수정 가능한 모델과 파이프라인 설정만 입력하세요."
        ) from None
    if config.pipeline.workers > MAX_WORKERS:
        raise ConflictError(f"동시 작업 수는 최대 {MAX_WORKERS}개입니다.")
    try:
        prompts = Prompts.from_settings(config.pipeline, templates=draft.templates)
        prompts.check_scopes(config.pipeline.profiles)
    except TemplateError as exc:
        if exc.missing:
            missing = ", ".join(f"${{{key}}}" for key in exc.missing)
            raise ConflictError(
                f"{exc.operation} 프롬프트에 {missing} 변수가 필요합니다."
            ) from None
        raise ConflictError(
            f"{exc.operation} 프롬프트의 허용 변수를 확인하세요. 달러 기호는 $$로 입력하세요."
        ) from None
    except ValueError:
        raise ConflictError(
            "guidance JSON의 solve, caption 항목에 등록된 프로필 이름 또는 *를 사용하세요."
        ) from None
    return config, prompts


def publish(ds: Dataset, draft: Draft, name: str, note: str = "") -> dict:
    config, prompts = validated(ds, draft)
    metadata = {"source": "manual", "parent": draft.version, "note": note.strip()}
    try:
        Registry(ds).publish(name, prompts, metadata, config=config)
    except FileExistsError:
        raise ConflictError("이미 존재하는 버전입니다. 새 이름을 지정하세요.") from None
    except ValueError:
        raise ConflictError(
            "base를 제외하고 문자, 숫자, 점, 하이픈, 밑줄로 버전 이름을 1~80자 입력하세요. "
            "점으로 시작할 수 없습니다."
        ) from None
    return describe(ds, name)


def activate(ds: Dataset, name: str, expected_active: str) -> dict:
    try:
        Registry(ds).activate(name, expected_active=expected_active)
    except StaleActivation:
        raise ConflictError("활성 버전이 변경되었습니다. 새로고침 후 다시 선택하세요.") from None
    except BlockingIOError:
        raise ConflictError(
            "다른 작업에서 버전을 전환 중입니다. 잠시 후 다시 시도하세요."
        ) from None
    except (ValueError, OSError):
        raise ConflictError("활성화할 버전의 이름, 파일 무결성과 설정을 확인하세요.") from None
    return describe(ds)
