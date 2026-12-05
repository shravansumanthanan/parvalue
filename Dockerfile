# Multi-stage production container for ParValue
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5.9 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra dev

COPY README.md DESIGN.md Makefile ./
COPY src ./src
COPY tests ./tests
RUN uv sync --frozen --extra dev

FROM python:3.12-slim AS runtime
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/tests /app/tests
COPY --from=builder /app/pyproject.toml /app/README.md /app/DESIGN.md /app/Makefile ./

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["uvicorn", "parvalue.api:app", "--host", "0.0.0.0", "--port", "8000"]
