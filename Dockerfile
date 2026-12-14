FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY server.py ./

RUN useradd -r -u 1000 app
USER app

ENV PATH="/app/.venv/bin:$PATH" \
    STOCKCALC_TRANSPORT=http \
    PORT=8000 \
    STOCKCALC_BASE_URL=https://stock-calc-be-v2.pupuk.in

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')" || exit 1

ENTRYPOINT ["python", "server.py"]
