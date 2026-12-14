# lk-agent-runtime

生产级、轻量化、可按需裁剪的 Python AI Agent 项目模板仓库。  
**无 LangGraph / LangChain / CrewAI 重框架绑架**，基于 `openai` (`AsyncOpenAI`)、`pydantic`、`fastapi`、`sqlalchemy`、`alembic` 与 `uv` 自研极简图编排引擎。

---

## 核心特性与三层架构

```text
cli.py / server/  ──▶  domain/  ──▶  core/  ◀──  extensions/
                                       │
                                       ▼
                                    config/
```

- **`core/`（稳定极简底座）**：自研图引擎（`before_run` / `after_run` 钩子、`max_steps` 熔断 + `tools=None` 无工具兜底、HITL 人工审批暂停/恢复）、统一 `AsyncOpenAI` 流式封装、双重 RBAC 注册中心（自动隐藏 `ctx: RuntimeContext`）、统一 SSE 事件契约、异步 SQLAlchemy Checkpoint 与零依赖可降级可观测性（`TRACING_ENABLED=false` 自动退化为本地结构化日志）。**绝不反向依赖 `domain/` 或 `extensions/`。**
- **`extensions/`（可插拔扩展层）**：通过 `extensions/loader.py` 按 `.env` 的 `ENABLED_EXTENSIONS` 动态加载，重依赖隔离在 `pyproject.toml` 的 `[project.optional-dependencies]`，删除任意子目录绝不导致 `core/` 报 `ImportError`：
  - `extensions/mcp`：外部 MCP Server 工具桥接（默认 `admin` 最小权限、防 `ctx` 注入、支持 HITL 审批）。
  - `extensions/files` + `server/api/files.py`：附件沙箱上传（图片仅传 `AttachmentRef`，严禁 Base64 进 State）、只读 SQL 表格查询（优先 DuckDB + 锁死外部访问 + 行数硬上限）。
  - `extensions/skills`：渐进式披露技能目录（`before_run` 仅注名称+一句话简介，`load_skill` 按需读完整 `SKILL.md`，合并静态 `domain/skills/` 与按 `user_id` 隔离的个人动态技能，防路径穿越）。
  - `extensions/memory`：ToC 长期个性化记忆（严格 `tenant_id + user_id` 隔离、`before_run` Top-K 限长召回、`after_run` 异步非阻塞提取、冲突覆盖与去重、`recall_user_memory` 自动隐藏 `ctx`）。
  - `extensions/rag`：混合检索管线（BM25 + 向量 + RRF 融合 + 可选 Rerank）；默认纯 Python 零重依赖（`RAG_BACKEND=memory`），按需安装 `--extra rag` 后支持 **Qdrant** 远程服务（`QDRANT_URL` + `QDRANT_API_KEY`）与本地嵌入式文件模式（`QDRANT_PATH`），通过 `qdrant-client` 幂等初始化 Collection 及 `tenant_id` / `allowed_roles` KEYWORD Payload 索引，检索期强制 Filter 预过滤，通过 `plugin.py` 注册 `search_knowledge_base` 返回带 `doc_id/score/snippet` 来源引用的限长结果。
- **`domain/`（业务层）**：YAML + Jinja2 提示词、纯 Python 业务工具、静态 Skill 与图编排——新项目 **95% 仅改这里**。

详细规范见 [ARCHITECTURE.md](ARCHITECTURE.md)。

---

## 1. 快速启动

### 1.1 安装核心依赖（`uv`）
```bash
# 安装核心运行依赖（轻量化底座）
uv sync

# 安装核心 + 开发测试依赖（pytest / ruff / httpx）
uv sync --extra dev

# 按需安装单个扩展的重依赖（任选：mcp / files / memory / rag / postgres / tracing）
uv sync --extra files
uv sync --extra rag
```

### 1.2 配置环境变量
```bash
cp .env.example .env
# PowerShell: Copy-Item .env.example .env
```
- **零 API Key 本地演练**：在 `.env` 中设置 `LLM_MOCK_MODE=true`（或在命令行附加 `--mock`）。
- **接入真实 OpenAI 兼容模型**（OpenAI / DeepSeek / Qwen / OpenRouter / vLLM）：填入 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`，保持 `LLM_MOCK_MODE=false`。
- **开启扩展插件**：在 `.env` 中按需配置，例如：
  ```dotenv
  ENABLED_EXTENSIONS=mcp,files,skills,memory,rag
  ```

### 1.3 启动 FastAPI SSE 服务
先执行数据库迁移，再启动服务：
```bash
uv run alembic upgrade head
uv run uvicorn server.app:app --host 127.0.0.1 --port 8000 --reload
```
（或直接运行 `make migrate && make serve`）

核心 HTTP 接口速览：
| 接口 | 说明 |
| :--- | :--- |
| `GET /health` | 查看服务状态、追踪降级状态、已加载扩展及并发锁状态 |
| `POST /api/v1/chat` | SSE 流式对话（同 `session_id` 受纯 ASGI 并发锁保护，冲突返回 `409`） |
| `POST /api/v1/chat/sync` | 非流式 JSON 对话便捷接口 |
| `GET /api/v1/sessions/{session_id}` | 查看最新 Checkpoint 快照与挂起审批状态 |
| `GET /api/v1/approvals/{session_id}` | 查询高危工具待人工审批详情 |
| `POST /api/v1/resume` | 人工审批恢复接口（强制校验审批人 RBAC，支持批准/修改入参/拒绝） |
| `POST /api/v1/files/upload` | 附件上传（返回轻量 `AttachmentRef`，图片绝不返回/写入 Base64） |

---

## 2. CLI 本地优先调试

`cli.py` 直接消费图引擎事件流，默认以**低权限身份**（`local_guest` / `guest`）启动：

```bash
# 零 Key 本地演练（可搭配 --max-steps 4 快速测试熔断兜底，--raw-events 打印原始 SSE 帧）
uv run python cli.py --mock --max-steps 4

# 使用 .env 中的真实 LLM
uv run python cli.py
```

内置斜杠调试命令：
| 命令 | 用途 |
| :--- | :--- |
| `/as <role\|user roles>` | 切换身份测试双重 RBAC 越权，如 `/as admin`、`/as guest`、`/as alice user,admin` |
| `/tools [schema]` | 查看工具 RBAC 权限矩阵；加 `schema` 检视发给 LLM 的 OpenAI Schema（验证 `ctx` 自动隐藏） |
| `/approve [意见]` | 批准当前挂起的高危工具人工审批并恢复执行 |
| `/reject [原因]` | 拒绝当前挂起的高危工具人工审批并恢复执行 |
| `/state` | 查看 `RuntimeContext`、`AgentState`、Checkpoint ID 与最近消息历史 |
| `/reload` | 热重载 `domain/prompts/*.yaml` 提示词（无需重启进程） |
| `/reset` | 清空对话历史并分配新 `session_id`（保留当前身份） |
| `/help` / `/exit` | 查看帮助 / 退出终端 |

---

## 3. Alembic 数据库迁移

Alembic 通过 `alembic/env.py` 自动读取 `.env` 中的 `DATABASE_URL`（默认 `sqlite+aiosqlite:///./data/agent_checkpoints.db`，生产可无缝切换 `postgresql+asyncpg://...`）：

```bash
# 升级到最新版本（初始化 agent_checkpoints 与 agent_approvals 表）
uv run alembic upgrade head

# 查看当前数据库迁移版本
uv run alembic current

# 校验 ORM 模型与迁移脚本是否完全同步（无 schema 漂移）
uv run alembic check

# 回滚上一个版本 / 回滚至空库
uv run alembic downgrade -1
uv run alembic downgrade base

# 修改 ORM 模型后自动生成新迁移脚本
uv run alembic revision --autogenerate -m "describe your schema change"
```

---

## 4. 启用 Qdrant 可选向量检索后端

`extensions/rag` 默认使用零重依赖纯 Python 内存检索（`RAG_BACKEND=memory`），确保未安装 `qdrant-client` 时测试与核心运行零报错。如需接入真实 Qdrant 向量库：

### 4.1 安装可选依赖
```bash
uv sync --extra rag
```

### 4.2 两种运行模式（Collection 与 `tenant_id` / `allowed_roles` Payload 索引均由代码幂等初始化，不侵入 Alembic）
- **模式 A：远程 Qdrant 服务模式**（适合生产与 `docker compose --profile rag`）
  ```dotenv
  ENABLED_EXTENSIONS=rag
  RAG_BACKEND=qdrant
  QDRANT_URL=http://localhost:6333
  QDRANT_API_KEY=                  # 如开启鉴权则填写
  QDRANT_COLLECTION=agent_knowledge_base
  ```
- **模式 B：本地嵌入式文件模式**（单机持久化，无需启动单独 Qdrant 容器）
  ```dotenv
  ENABLED_EXTENSIONS=rag
  RAG_BACKEND=qdrant
  QDRANT_PATH=data/qdrant_local
  QDRANT_COLLECTION=agent_knowledge_base
  ```
> 如环境未安装 `qdrant-client`：默认交由 `extensions/loader.py` 安全跳过并提示 `uv sync --extra rag`；也可设置 `RAG_FALLBACK_TO_MEMORY=true` 优雅降级至纯 Python 内存检索。

---

## 5. 容器化一键部署（Docker & Docker Compose）

### 5.1 最小化镜像与按需扩展构建（`ARG EXTRAS`）
`Dockerfile` 基于 `python:3.12-slim` 与 `uv` 多阶段构建，仅打包 `.venv` 与运行时代码，以非 root 用户运行并内置 `/health` 健康检查：

```bash
# 1. 最小内核镜像（零可选重依赖）
docker build -t lk-agent-runtime:min .
# 或：make docker-build

# 2. 按需打包指定扩展（支持逗号分隔，自动拆分为多个 --extra）
docker build --build-arg EXTRAS="mcp,rag" -t lk-agent-runtime:mcp-rag .
# 或：make docker-build EXTRAS=mcp,rag

# 3. 生产全量基础设施依赖（Qdrant + PostgreSQL + Redis）
docker build --build-arg EXTRAS="rag,postgres,memory" -t lk-agent-runtime:infra .
```

> **迁移防并发冲突约定**：镜像默认 `AUTO_MIGRATE=false`，严禁在多 worker 并发启动路径中写死迁移；推荐由独立 `migrate` 服务（或 K8s InitContainer/Job）执行 `alembic upgrade head`。仅单实例演示场景可显式传 `-e AUTO_MIGRATE=true`。

### 5.2 Docker Compose 一键编排
```bash
# 1. 默认轻量启动（零外部组件：先由 migrate 跑完 SQLite 迁移，再启动 app）
docker compose up -d --build
# 或：make docker-up

# 2. 一键拉起应用 + Qdrant（需在 .env 或命令中传入 EXTRAS=rag、ENABLED_EXTENSIONS=rag、RAG_BACKEND=qdrant）
# Bash / Zsh:
EXTRAS=rag ENABLED_EXTENSIONS=rag RAG_BACKEND=qdrant docker compose --profile rag up -d --build
# PowerShell:
$env:EXTRAS="rag"; $env:ENABLED_EXTENSIONS="rag"; $env:RAG_BACKEND="qdrant"; docker compose --profile rag up -d --build
# 或（.env 配好后）：make docker-up-rag

# 3. 一键拉起完整基础设施（应用 + Qdrant + PostgreSQL + Redis）
# 在 .env 中设置 DATABASE_URL=postgresql+asyncpg://agent:agent@postgres:5432/agent 与 EXTRAS=rag,postgres,memory
docker compose --profile infra up -d --build
# 或：make docker-up-infra

# 4. 停止并清理全部 Profile 服务
docker compose --profile rag --profile infra down
# 或：make docker-down
```

---

## 6. Makefile 插件一键裁剪与常用命令

新项目无需全部 5 个插件时，可使用 `Makefile` 一键裁剪指定扩展（自动删除插件目录、对应单测与扩展路由，清理 `.env` 的 `ENABLED_EXTENSIONS`，并执行 `verify-core-isolation` 确认 `core/` 零反向依赖）：

```bash
# 查看全部 Make 命令
make help

# 一键裁剪单个插件
make prune-mcp
make prune-files
make prune-skills
make prune-memory
make prune-rag
# 或通用形式：
make prune-ext EXT=rag

# 一键裁剪全部 5 个可选扩展，只保留最精简内核
make prune-all-extensions

# 单独验证 core/ 零反向依赖（不导入 extensions 或 domain）
make verify-core-isolation
```

其他常用 Make 命令：
```bash
make sync            # 安装核心依赖
make sync-dev        # 安装开发测试依赖
make sync-ext EXT=rag  # 安装指定扩展重依赖
make migrate         # 执行 alembic upgrade head
make cli-mock        # 启动本地 Mock CLI
make serve           # 启动 FastAPI 热重载服务
make test            # 运行全部 pytest 单元测试
make lint            # 运行 ruff 代码检查
make docker-build    # 构建最小镜像（可追加 EXTRAS=mcp,rag）
make docker-up       # 默认轻量拉起 migrate + app
make docker-up-rag   # 拉起应用 + Qdrant (--profile rag)
make docker-down     # 停止全部 Compose 服务
```

---

## 7. 测试与代码检查

```bash
# 运行全部单元测试（无需外部数据库或重型向量库依赖即可直接跑通）
uv run pytest -v

# 运行静态代码风格与质量检查
uv run ruff check .
```
