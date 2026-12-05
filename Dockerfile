FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock

COPY configs/ ./configs/
COPY src/ ./src/
COPY tests/ ./tests/

RUN mkdir -p /app/artifacts

CMD ["python", "-m", "src.cli", "run", "--config", "configs/default.yaml"]
