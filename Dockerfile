FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY "Restaurant chain dummy data Sep-Nov 2026.xlsx" ./
COPY README.md ./

RUN mkdir -p /app/data /app/exports

EXPOSE 8000
CMD ["sh", "-c", "uvicorn restaurant_agent.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
