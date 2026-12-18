# Use uv for fast, cached dependency installation
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install dependencies first (cached layer). uv.lock is committed for reproducible builds.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev --extra all-llm

# Copy source code
COPY src ./src
# JSON form is required for paths containing spaces (Dockerfile does not shell-unquote COPY).
COPY ["Restaurant chain dummy data Sep-Nov 2026.xlsx", "./"]
COPY README.md ./

RUN mkdir -p /app/data /app/exports

EXPOSE 8000
CMD ["sh", "-c", "uvicorn restaurant_agent.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
