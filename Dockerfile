FROM ghcr.io/astral-sh/uv:python3.12-bookworm AS base

WORKDIR /app

COPY pyproject.toml uv.lock ./

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy


RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=/app/uv.lock \
    --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
    uv sync --frozen --no-dev

COPY src /app/src
COPY alembic.ini /app/alembic.ini
COPY migrations /app/migrations

FROM python:3.12.8-slim AS final

EXPOSE 8000

ENV PYTHONUNBUFFERED=1
# Worker processes. Each loads its own reranker and has its own LLM queue, so raise this
# only together with more memory and a faster model server.
ENV WEB_CONCURRENCY=1
ARG VERSION=0.1.0
ENV APP_VERSION=$VERSION

WORKDIR /app

COPY --from=base /app /app

ENV PATH="/app/.venv/bin:$PATH"

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"] 