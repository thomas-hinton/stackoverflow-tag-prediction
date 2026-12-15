# syntax=docker/dockerfile:1

# The demo image: the Streamlit demo UI, a thin client of the HTTP API. It holds the so-tagger
# package and its `demo` extra only: no Tagger, no PyTorch. The API it calls is given at runtime
# by SO_TAGGER_API_URL.
#
#   docker build -f demo.Dockerfile -t so-tagger-demo .
#   docker run -p 8501:8501 -e SO_TAGGER_API_URL=http://host.docker.internal:8000 so-tagger-demo

FROM python:3.12-slim-trixie AS base

FROM ghcr.io/astral-sh/uv:0.13.1 AS uv

# --- Install the package and the `demo` extra into a virtual environment ----------------------
FROM base AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
# Dependencies first, in their own layer: it is reused as long as uv.lock does not change.
# --extra demo adds Streamlit and httpx; the `transformer` extra (PyTorch) is never installed.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra demo --no-install-project
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra demo --no-editable \
    && test -z "$(find /app/.venv -maxdepth 4 -name torch -print -quit)"

# --- Runtime -----------------------------------------------------------------------------------
FROM base AS runtime
ARG RELEASE_TAG=dev
ARG REPOSITORY=thomas-hinton/stackoverflow-tag-prediction
ARG COMMIT=unknown
LABEL org.opencontainers.image.title="so-tagger-demo" \
      org.opencontainers.image.description="Streamlit demo UI of the StackOverflow Tag Suggestion API." \
      org.opencontainers.image.source="https://github.com/${REPOSITORY}" \
      org.opencontainers.image.version="${RELEASE_TAG}" \
      org.opencontainers.image.revision="${COMMIT}"

RUN groupadd --system --gid 10001 demo \
    && useradd --system --uid 10001 --gid demo --no-create-home --shell /usr/sbin/nologin demo

COPY --from=builder /app/.venv /app/.venv

# HOME=/tmp: Streamlit writes its per-user files under $HOME, and the user has no home.
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    SO_TAGGER_API_URL=http://api:8000 \
    SO_TAGGER_DEMO_HOST=0.0.0.0 \
    SO_TAGGER_DEMO_PORT=8501 \
    SO_TAGGER_DEMO_HEADLESS=true

WORKDIR /app
USER demo:demo
EXPOSE 8501

# Streamlit's own health endpoint: 200 once its server is ready, whatever the API's state.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ['SO_TAGGER_DEMO_PORT']}/_stcore/health\", timeout=4)"]

ENTRYPOINT ["so-tagger", "demo"]
