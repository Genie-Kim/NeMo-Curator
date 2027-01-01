FROM node:22-bookworm-slim AS web
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim AS package
WORKDIR /build
COPY pyproject.toml ./
ARG VLM_EXTRA
# Resolve dependencies separately so UI and pipeline edits reuse the expensive install.
RUN --mount=type=cache,target=/root/.cache/pip <<'SH'
set -eu
python - > requirements.txt <<'PYTHON'
import os
import tomllib
with open("pyproject.toml", "rb") as f:
    project = tomllib.load(f)["project"]
print(*project["dependencies"], sep="\n")
for extra in ("monitor", os.getenv("VLM_EXTRA")):
    if extra:
        print(*project["optional-dependencies"][extra], sep="\n")
PYTHON
# The text stages run on CPU. Avoid pulling a full CUDA toolkit into the monitor.
if [ "${VLM_EXTRA:-}" = nemo ]; then
    pip install --timeout 120 --prefix=/install --index-url https://download.pytorch.org/whl/cpu torch
    export PYTHONPATH=/install/lib/python3.12/site-packages
fi
pip install --timeout 120 --prefix=/install -r requirements.txt
SH
COPY src/ ./src/
COPY --from=web /build/src/vlm_curator/monitor/static/ ./src/vlm_curator/monitor/static/
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps --prefix=/install .

FROM python:3.12-slim
COPY --from=package /install/ /usr/local/
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /app
USER 1000:1000
EXPOSE 8787
HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "from http.client import HTTPConnection; c = HTTPConnection('127.0.0.1', 8787, timeout=3); c.request('GET', '/healthz'); raise SystemExit(c.getresponse().status != 200)"]
CMD ["vlm-curator", "monitor", "--root", "/datasets", "--host", "0.0.0.0", "--port", "8787"]
