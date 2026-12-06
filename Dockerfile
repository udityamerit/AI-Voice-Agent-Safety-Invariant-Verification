# syntax=docker/dockerfile:1
# Base image pinned by tag AND digest: the build cannot drift.
FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src
WORKDIR /app
COPY policies/ policies/
COPY src/ src/

# --- test stage: `docker build --target test .` runs the whole suite ----------
FROM base AS test
COPY requirements-dev.txt .
RUN pip install --no-cache-dir --require-hashes -r requirements-dev.txt
COPY pyproject.toml .
COPY tests/ tests/
RUN python -m pytest

# --- runtime: standard library only, non-root ---------------------------------
FROM base AS runtime
RUN useradd --create-home --uid 10001 audit && mkdir -p /app/out && chown audit /app/out
USER audit
ENTRYPOINT ["python", "-m", "voiceaudit"]
# default: the full end-to-end run (generate -> calibrate -> audit -> evaluate -> bench -> report)
CMD ["demo", "--out", "/app/out"]
