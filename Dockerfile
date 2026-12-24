# docker build -t dia-llm .
# docker run --rm --gpus all -p 127.0.0.1:7860:7860 -v dia-data:/data dia-llm
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY dia ./dia
RUN uv sync --locked --no-dev
ENV DIA_HOME=/data/workspace HF_HOME=/data/huggingface
VOLUME /data
EXPOSE 7860
CMD ["uv", "run", "--no-sync", "dia", "serve", "--host", "0.0.0.0", "--no-browser"]
