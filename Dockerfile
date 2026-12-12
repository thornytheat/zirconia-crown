FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    ZIRCONIA_DB_PATH=/app/data/zirconia_ledger.db \
    ZIRCONIA_HOST=0.0.0.0 \
    ZIRCONIA_PORT=18610

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 18610

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:18610/healthz', timeout=2)"

CMD ["python3", "-m", "zirconia_crown.cli", "serve", "--host", "0.0.0.0", "--port", "18610"]
