FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY materials_agent ./materials_agent
RUN mkdir /data && chown 10001:10001 /data
ENV PATH="/app/.venv/bin:$PATH" MATERIALS_DATA_DIR=/data MPLCONFIGDIR=/data/matplotlib
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).close()"]
CMD ["uvicorn", "materials_agent.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
