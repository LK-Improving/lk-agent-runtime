# lk-agent-runtime 项目代理规则

## 项目事实

- 技术栈：Python 3.11+（`uv`）、`openai`（`AsyncOpenAI`）、`pydantic` v2 / `pydantic-settings`、`fastapi` + `uvicorn`、`sqlalchemy[asyncio]` + `aiosqlite` + `alembic`、`pyyaml` + `jinja2` + `rich`；可选重依赖按 `[project.optional-dependencies]` 隔离（`mcp`、`files`、`memory`、`rag`、`postgres`、`tracing`、`dev`）。
- 入口与主要目录：CLI 入口 `cli.py`、FastAPI 服务入口 `server/app.py`、全局配置 `config/settings.py`、自研图编排内核 `core/`、业务层 `domain/`、可插拔扩展层 `extensions/`、数据库迁移 `alembic/`、单元测试 `tests/`。
- 权威文档与契约：项目与架构总览 `README.md`、面向代理的架构索引 `.agents/repowiki.md`、HTTP/SSE 契约 `.agents/docs/API.md`（运行时 Swagger/OpenAPI 位于 `/openapi.json`）、数据模型与迁移 `.agents/docs/DATABASE.md`。

## 常用命令

- 安装核心 / 开发依赖：`uv sync` / `uv sync --extra dev`（按需扩展：`uv sync --extra <mcp|files|memory|rag|postgres|tracing>`）
- 数据库迁移与一致性校验：`uv run alembic upgrade head` / `uv run alembic check`
- 本地 CLI 调试（零 Key Mock / 实时）：`uv run python cli.py --mock` / `uv run python cli.py`
- 本地启动 FastAPI 服务：`uv run uvicorn server.app:app --host 127.0.0.1 --port 8000 --reload`
- 测试：`uv run pytest -v`
- Lint 检查：`uv run ruff check .`
- 容器编排校验：`docker compose --profile rag config`（更多快捷命令见 `Makefile`，Windows 如未安装 `make` 直接使用上述 `uv`/`docker` 命令）

## 最小上下文

- 先读取目标文件、直接调用处、关联测试与对应规则文件。
- 跨模块、图编排、接口、扩展隔离或架构变更前读取 `.agents/repowiki.md`（及 `README.md` 架构章节）。
- 涉及 HTTP/SSE 接口字段与错误码查阅 `.agents/docs/API.md`；涉及表结构、Checkpoint 或迁移查阅 `.agents/docs/DATABASE.md`。
- 保留现有未提交改动，只修改任务范围内文件；绝不向代码或文档写入真实密钥与生产连接串。

## 规则路由

- 修改 `core/**`、`config/**`、`domain/**`、`cli.py` 或 `tests/**` 时：读取 `.agents/rules/python-agent-runtime.md`。
- 修改 `extensions/**` 时：读取 `.agents/rules/extensions-plugins.md`。
- 修改 `server/**` 或 `core/events.py` 时：读取 `.agents/rules/api-contract.md`。
- 修改 `core/checkpoint.py` 或 `alembic/**` 时：读取 `.agents/rules/database-migrations.md`。

## 交付与验证

- 审查本次差异的范围、依赖方向（`core/` 零反向依赖）、权限边界、接口影响与回归风险。
- 运行与改动直接相关的最小检查（见「常用命令」）；涉及核心或跨层变更时运行全量 `pytest`、`ruff` 与 `alembic check`。
- 最终说明实际变更、已执行的验证命令及未验证风险。
