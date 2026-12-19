# python:3.13-slim, linux/amd64 + other platforms index digest resolved from Docker Hub 2026-12-19
FROM python:3.13-slim@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
COPY examples ./examples
COPY data ./data
RUN pip install --no-deps . && useradd --create-home --uid 10001 appuser && mkdir /app/out && chown appuser /app/out
USER appuser
# The CLI is a batch tool, so the healthcheck just proves the package imports and the CLI starts.
HEALTHCHECK --interval=60s --timeout=10s CMD ["rag-eval", "--version"]
ENTRYPOINT ["rag-eval"]
CMD ["--help"]
