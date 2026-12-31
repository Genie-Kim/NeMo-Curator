"""Optional NeMo Data Designer and Linux Curator execution for a single request."""

from __future__ import annotations

import math
import os
import sys
from threading import Lock
from typing import TYPE_CHECKING

from .backend import BackendError, EndpointError, Request
from .config import Endpoint

if TYPE_CHECKING:
    import data_designer.config as dd
    import pandas as pd


def _recipe(request: Request, endpoint: Endpoint) -> dd.DataDesignerConfigBuilder:
    import data_designer.config as dd

    # Data Designer merges extra_body into the provider's top-level request.
    options = {}
    if request.reasoning_effort is not None:
        if "extra_body" not in getattr(dd.ChatCompletionInferenceParams, "model_fields", {}):
            raise EndpointError("This Data Designer version cannot forward reasoning_effort.")
        options["extra_body"] = {"reasoning_effort": request.reasoning_effort}

    config = dd.ModelConfig(
        alias=request.role,
        model=endpoint.model,
        provider=request.role,
        skip_health_check=True,
        inference_parameters=dd.ChatCompletionInferenceParams(
            temperature=endpoint.temperature,
            max_tokens=endpoint.max_tokens,
            timeout=math.ceil(endpoint.timeout),
            max_parallel_requests=1,
            **options,
        ),
    )
    builder = dd.DataDesignerConfigBuilder(model_configs=[config])
    # Explicit URL mode forwards data URIs and extensionless HTTPS addresses alike.
    images = dd.ImageContext(column_name="images", data_type=dd.ModalityDataType.URL)
    builder.add_column(
        dd.LLMStructuredColumnConfig(
            name="result",
            model_alias=request.role,
            prompt="{{ task_text }}",
            multi_modal_context=[images],
            output_format=request.schema,
        )
    )
    return builder


class NvidiaBackend:
    """Use a single-row recipe so filtering, checkpoints and retries stay per request."""

    def __init__(self, teacher: Endpoint, judge: Endpoint, *, curator: bool = False):
        self._endpoints = {"teacher": teacher, "judge": judge}
        self._curator = curator
        self._init_lock = Lock()
        if curator and sys.platform != "linux":
            raise BackendError(
                "NeMo Curator requires Linux. Use the designer backend on this system."
            )
        # Data Designer resolves an unset environment name as a literal API key.
        for endpoint in self._endpoints.values():
            if key := endpoint.api_key_env:
                token = os.getenv(key, "")
                if not token.strip():
                    raise BackendError(f"Missing API key in {key}.")
                if not token.isascii() or not token.isprintable() or token.strip() != token:
                    raise BackendError(f"Invalid API key in {key}.")
        try:
            from data_designer.interface import DataDesigner

            self._designer = DataDesigner
            if curator:
                from nemo_curator.stages.synthetic.nemo_data_designer import DataDesignerStage

                self._stage = DataDesignerStage
        except ImportError as exc:
            extra = "curator" if curator else "designer"
            raise BackendError(f"Install the {extra} extra (missing {exc.name}).") from exc

    def generate(self, request: Request) -> dict:
        import data_designer.config as dd
        import pandas as pd

        endpoint = self._endpoints[request.role]
        provider = dd.ModelProvider(
            name=request.role,
            endpoint=str(endpoint.base_url),
            api_key=endpoint.api_key_env or None,
        )
        # Rendering a constant template makes even user-supplied Jinja syntax data.
        seed = pd.DataFrame([{"task_text": request.prompt, "images": list(request.images)}])
        run = dd.RunConfig(
            max_conversation_restarts=endpoint.retries,
            max_concurrent_row_groups=1,
            max_in_flight_tasks=1,
            non_inference_max_parallel_workers=1,
            otel_metrics_port=None,
        )
        try:
            builder = _recipe(request, endpoint)
            result = self._run(builder, seed, provider, run)
            if len(result) != 1 or not isinstance(result.iloc[0]["result"], dict):
                raise BackendError("Expected one structured NVIDIA result.")
            return request.schema.model_validate(result.iloc[0]["result"], strict=True).model_dump(
                mode="json"
            )
        except BackendError:
            raise
        except Exception as exc:
            # Provider exceptions may contain raw image data and signed URLs.
            raise BackendError(
                f"Data Designer {request.operation} failed ({type(exc).__name__})."
            ) from None

    def _run(
        self,
        builder: dd.DataDesignerConfigBuilder,
        seed: pd.DataFrame,
        provider: dd.ModelProvider,
        run: dd.RunConfig,
    ) -> pd.DataFrame:
        import data_designer.config as dd

        if self._curator:
            from nemo_curator.tasks import DocumentBatch

            # First SDK startup writes configuration files. Keep setup atomic
            # while independent previews run concurrently in the worker pool.
            # verbose=False changes a process-wide logger in Curator 1.4.
            with self._init_lock:
                stage = self._stage(
                    config_builder=builder, model_providers=[provider], verbose=True
                )
            stage.data_designer.set_run_config(run)
            return stage.process(DocumentBatch(dataset_name="vlm", data=seed)).to_pandas()

        with self._init_lock:
            designer = self._designer(model_providers=[provider], auto_configure_logging=False)
        designer.set_run_config(run)
        builder.with_seed_dataset(dd.DataFrameSeedSource(df=seed))
        return designer.preview(builder, num_records=1).dataset
