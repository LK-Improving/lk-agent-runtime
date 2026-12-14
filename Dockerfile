# syntax=docker/dockerfile:1.7

# ============================================================================
# Stage 1: Builder (uv 多阶段构建，按 ARG EXTRAS 按需安装可选扩展依赖)
# 用法示例：
#   最小镜像：docker build -t lk-agent-runtime:min .
#   按需扩展：docker build --build-arg EXTRAS="mcp,rag" -t lk-agent-runtime:rag .
# ============================================================================
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.9.16 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

ARG EXTRAS=""

COPY pyproject.toml uv.lock ./

# 安全拆分逗号分隔的 EXTRAS 为多个 `--extra <name>` 传给 `uv sync --frozen --no-dev`
RUN set -eu; \
    extra_args=""; \
    if [ -n "${EXTRAS}" ]; then \
        OLD_IFS="${IFS}"; \
        IFS=","; \
        for raw_extra in ${EXTRAS}; do \
            ext="$(printf '%s' "${raw_extra}" | tr -d '[:space:]')"; \
            if [ -n "${ext}" ]; then \
                extra_args="${extra_args} --extra ${ext}"; \
            fi; \
        done; \
        IFS="${OLD_IFS}"; \
    fi; \
    echo "[builder] Installing dependencies with: uv sync --frozen --no-dev ${extra_args}"; \
    uv sync --frozen --no-dev ${extra_args}

# ============================================================================
# Stage 2: Runtime (仅保留 .venv 与运行时代码，非 root 用户 + 健康检查)
# ============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}" \
    AUTO_MIGRATE="false" \
    SERVER_HOST="0.0.0.0" \
    SERVER_PORT="8000"

# 创建非 root 运行用户
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

# 从 builder 阶段仅复制隔离好的虚拟环境
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

# 仅复制运行时代码与 Alembic 迁移脚本（排除 tests 与本地缓存）
COPY --chown=appuser:appuser pyproject.toml alembic.ini cli.py ./
COPY --chown=appuser:appuser alembic ./alembic
COPY --chown=appuser:appuser config ./config
COPY --chown=appuser:appuser core ./core
COPY --chown=appuser:appuser domain ./domain
COPY --chown=appuser:appuser extensions ./extensions
COPY --chown=appuser:appuser server ./server

# 预留可写持久化数据目录（供默认 SQLite / 文件上传 / 本地嵌入式 Qdrant / 日志挂载）
RUN mkdir -p /app/data /app/data/uploads /app/data/qdrant /app/logs \
    && chown -R appuser:appuser /app/data /app/logs

# 内联生成纯 LF 换行入口脚本（避免 Windows 宿主机 CRLF 导致容器无法执行）
# 默认 AUTO_MIGRATE=false，防止多 worker / 多副本并发迁移冲突；仅单实例显式开启时自动迁移
RUN printf '%s\n' \
    '#!/bin/sh' \
    'set -eu' \
    'if [ "${AUTO_MIGRATE:-false}" = "true" ]; then' \
    '    echo "[entrypoint] AUTO_MIGRATE=true: running alembic upgrade head..."' \
    '    alembic upgrade head' \
    'fi' \
    'exec "$@"' \
    > /usr/local/bin/docker-entrypoint.sh \
    && chmod 0755 /usr/local/bin/docker-entrypoint.sh

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
