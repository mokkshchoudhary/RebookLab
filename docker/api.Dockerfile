# Base and uv image digests were read with `docker buildx imagetools inspect`.
FROM ghcr.io/astral-sh/uv:0.9.18@sha256:5713fa8217f92b80223bc83aac7db36ec80a84437dbc0d04bbc659cae030d8c9 AS uv
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS build
COPY --from=uv /uv /uvx /bin/
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_DEV=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY migrations ./migrations
COPY fixtures ./fixtures
RUN uv sync --locked --no-dev

FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS runtime
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 REBOOKLAB_HOST=0.0.0.0
WORKDIR /app
RUN groupadd --gid 10001 rebooklab && useradd --uid 10001 --gid 10001 --no-create-home rebooklab
COPY --from=build --chown=10001:10001 /app/.venv /app/.venv
COPY --from=build --chown=10001:10001 /app/src /app/src
COPY --from=build --chown=10001:10001 /app/migrations /app/migrations
COPY --from=build --chown=10001:10001 /app/fixtures /app/fixtures
USER 10001:10001
EXPOSE 8200 8210
