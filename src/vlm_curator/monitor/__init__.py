"""Optional monitor entry point; keep the generation-only CLI dependency-free."""

import os
from pathlib import Path


def register(commands, positive):
    monitor = commands.add_parser("monitor", help="serve the dataset dashboard and run controls")
    monitor.add_argument("--root", type=Path, default=Path("datasets"))
    monitor.add_argument("--host", default="127.0.0.1")
    monitor.add_argument("--port", type=positive, default=8787)
    monitor.add_argument("--read-only", action="store_true")


def serve(args):
    try:
        import uvicorn

        from .app import STATIC, create_app
    except ImportError as exc:
        raise ValueError("Install the monitor extra: uv sync --extra monitor") from exc
    if not (STATIC / "index.html").is_file():
        raise ValueError("Build the frontend first: cd web && npm ci && npm run build")
    app = create_app(
        args.root, token=os.environ.get("VLM_MONITOR_TOKEN", ""), read_only=args.read_only
    )
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
