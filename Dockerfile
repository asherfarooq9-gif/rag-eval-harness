FROM python:3.13-slim AS base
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
