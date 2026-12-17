# lk-agent-runtime

生产级、轻量化、可按需裁剪的 Python AI Agent 运行时模板。  
**无 LangGraph / LangChain / CrewAI 重框架绑架**，基于 `openai`（`AsyncOpenAI`）、`pydantic`、`fastapi`、`sqlalchemy`、`alembic` 与 `uv` 自研极简图编排引擎。

---

## 1. 核心架构与工程约束

### 1.1 设计原则与三层解耦

```text
cli.py / server/  ──▶  domain/  ──▶  core/  ◀──  extensions/
                                       │
                                       ▼
                                    config/
```

- **纯自研极简底座（`core/`）**：所有状态流转、事件发射、工具调度、熔断兜底与人工审批均为显式 Python 代码，拒绝黑盒魔法。**`core/` 严禁反向导入 `domain/` 或 `extensions/`。**
- **可插拔扩展层（`extensions/`）**：按需启用 `mcp`、`files`、`skills`、`memory`、`rag`。重依赖全部隔离在 `pyproject.toml` 的 `[project.optional-dependencies]`，运行时由 `extensions/loader.py` 根据 `.env` 的 `ENABLED_EXTENSIONS` 通过 `importlib` 延迟加载，缺目录或少依赖自动降级跳过；**删除任意扩展子目录绝不导致 `core/`、`cli.py` 或 `server/app.py` 报 `ImportError`。**
- **业务领域层（`domain/`）**：YAML + Jinja2 提示词、纯 Python 业务工具、静态 Skill 与图编排——基于本模板开发新项目时，**95% 的改动仅限 `domain/`**。

### 1.2 关键安全与可靠性机制

- **双重 RBAC 防越权与 `ctx` 自动隐藏**：业务工具通过 `@register_tool(roles=[...])` 注册并可声明 `ctx: RuntimeContext`；生成 OpenAI Tool JSON Schema 时自动剔除 `ctx`，在**发给 LLM 前过滤**（`get_openai_tools`）与**执行前强校验**（`execute_tool`，同时剥离模型试图伪造的 `ctx` 入参）两道防线做强拦截，违规发射 `permission_denied` 事件并拒绝执行。高危写操作支持 `requires_approval=True` 触发人工审批（HITL）暂停与鉴权恢复。
- **防死循环与优雅收尾**：图引擎统计单轮 `step_count`，达到 `max_steps` 立即熔断并自动发起一次显式 **`tools=None`** 的兜底总结请求，输出可读结果并以 `max_steps_fallback` 状态结束流式会话。
- **零依赖可降级可观测性**：`core/observability.py` 在 `TRACING_ENABLED=false`（或可选外部 SDK 缺失）时自动退化为本地结构化日志，零外部网络与依赖开销。
- **本地优先调试**：`cli.py` 默认以低权限本地身份启动，支持热重载 Prompt 和身份切换。HTTP 默认验证 JWT。

### 1.3 `RuntimeContext` 与 `AgentState` 信任边界

| 对象 | 语义 | 可变性与信任边界 |
| :--- | :--- | :--- |
| `RuntimeContext` | 单次请求身份与追踪上下文（`user_id`、`roles`、`tenant_id`、`session_id`、`trace_id`） | **只读可信边界**：仅由 `cli.py` 或网关中间件构造，绝不暴露给 LLM，绝不允许工具 JSON 参数覆盖。 |
| `AgentState` | 会话消息历史、当前节点与步数、共享槽位 `data`、挂起审批快照与最终输出 | **可变执行状态**：随图节点流转更新，由 `core/checkpoint.py` 持久化（严禁写入图片 Base64）。 |

### 1.4 统一 SSE 事件机制

引擎所有输出统一经 `core/events.py` 的 `AgentEvent.to_sse()` 序列化为标准 SSE 帧（`event: <type>\ndata: <json>\n\n`），覆盖全生命周期（`run_start`/`run_end`、`node_start`/`node_end`、`thinking`、`text_delta`/`text_done`、`tool_call`/`tool_result`）、安全审计（`permission_denied`）、人工审批（`approval_required`/`approval_resolved`）及熔断错误（`max_steps_fallback`/`error`）。服务端采用纯 ASGI 同会话并发锁中间件（不缓冲流，贯穿整个流式生命周期持锁防并发写冲突）。

> 完整 HTTP/SSE 字段、请求头、事件枚举与错误码见 [.agents/docs/API.md](.agents/docs/API.md)（运行时 Swagger/OpenAPI 位于 `/openapi.json`）；关系型 Checkpoint/审批表结构与存储边界见 [.agents/docs/DATABASE.md](.agents/docs/DATABASE.md)；面向代理的架构索引见 [.agents/repowiki.md](.agents/repowiki.md)。

### 1.5 源码目录一览

```text
lk-agent-runtime/
├── README.md                  # 项目架构总览与运行运维手册
├── AGENTS.md                  # AI 协同研发共享规则入口（CLAUDE.md 通过 @AGENTS.md 复用）
├── .agents/                   # 架构索引（repowiki.md）、规则路由（rules/）及 API/数据库契约（docs/）
├── Makefile                   # 常用开发、一键扩展裁剪与 Docker 编排命令
├── Dockerfile                 # uv 多阶段构建（支持 ARG EXTRAS 按需打包、非 root、HEALTHCHECK）
├── docker-compose.yml         # 默认 migrate+app 轻量编排 + rag(Qdrant) / infra(Postgres+Redis) Profile
├── pyproject.toml             # uv 依赖与 optional-dependencies 隔离配置
├── .env.example               # 环境变量模板
├── cli.py                     # 本地交互调试终端（消费引擎事件流）
├── config/settings.py         # Pydantic Settings 核心运行配置
├── core/                      # 稳定内核（events/context/registry/prompts/llm/engine/checkpoint/observability）
├── extensions/                # 可插拔扩展层（loader.py + mcp/files/skills/memory/rag）
├── domain/                    # 业务层（prompts/tools/skills/graphs）
├── server/                    # FastAPI 服务层（app/dependencies/middleware/chat/resume + api/files.py）
├── alembic/                   # 异步 Alembic 数据库迁移（兼容 SQLite 与 PostgreSQL）
└── tests/                     # 单元测试套件
```

### 1.6 可插拔扩展一览

- `extensions/mcp`：外部 MCP Server 工具桥接（默认 `admin` 最小权限、自动剥离 `ctx`、支持 HITL 审批）。
- `extensions/files` + `server/api/files.py`：附件沙箱上传（图片仅传 `AttachmentRef`，严禁 Base64 进 State）、只读 SQL 表格查询（优先 DuckDB + 锁死外部访问 + 行数硬上限）。
- `extensions/skills`：渐进式披露技能目录（`before_run` 仅注名称+一句话简介，`load_skill` 按需读完整 `SKILL.md`，合并静态 `domain/skills/` 与按 `user_id` 隔离的个人动态技能，防路径穿越）。
- `extensions/memory`：ToC 长期个性化记忆（严格 `tenant_id + user_id` 隔离、`before_run` Top-K 限长召回、`after_run` 异步非阻塞提取、冲突覆盖与去重、`recall_user_memory` 自动隐藏 `ctx`）。
- `extensions/rag`：混合检索管线（BM25 + 向量 + RRF 融合 + 可选 Rerank）；默认纯 Python 零重依赖（`RAG_BACKEND=memory`），按需安装 `--extra rag` 后支持 **Qdrant** 远程服务与本地嵌入式模式，通过 `qdrant-client` 幂等初始化 Collection 及 `tenant_id`/`allowed_roles` Payload 索引，强制预过滤并通过 `plugin.py` 注册 `search_knowledge_base`。

---

## 2. 快速启动

### 2.1 安装依赖（`uv`）
```bash
# 安装核心运行依赖（轻量化底座）
uv sync

# 安装核心 + 开发测试依赖（pytest / ruff / httpx）
uv sync --extra dev

# 按需安装单个扩展的重依赖（任选：mcp / files / memory / rag / postgres / tracing）
uv sync --extra files
uv sync --extra rag
```

### 2.2 配置环境变量
```bash
cp .env.example .env
# PowerShell: Copy-Item .env.example .env
```
- **零 API Key 本地演练**：在 `.env` 中设置 `LLM_MOCK_MODE=true`（或在命令行附加 `--mock`）。
- **接入真实 OpenAI 兼容模型**（OpenAI / DeepSeek / Qwen / OpenRouter / vLLM）：填入 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`，保持 `LLM_MOCK_MODE=false`。
- **开启扩展插件**：在 `.env` 中按需配置，例如 `ENABLED_EXTENSIONS=mcp,files,skills,memory,rag`。

### 2.3 启动 FastAPI SSE 服务

HTTP 默认使用 `AUTH_MODE=jwt`。在 .env 中设置 `AUTH_JWT_ISSUER`、专用 `AUTH_JWT_AUDIENCE` 和 `AUTH_JWT_PUBLIC_KEY_PATH`（至少 2048 位 RSA 公钥 PEM 文件，建议绝对路径）。Compose 固定使用 JWT，并将宿主机公钥只读挂载到应用容器。更换公钥后需重启。旧配置中若有 `SERVER_ALLOW_HEADER_IDENTITY=true`，请移除，否则服务拒绝启动。必须启用 ASGI lifespan。

只允许外部受信任的身份服务签发访问令牌。客户端按 [认证契约](.agents/docs/API.md) 传入 Bearer 凭证。仅 `GET /health` 匿名可用。Swagger 页面和 OpenAPI 请求也需要携带凭证，可用支持设置请求头的客户端读取。M1 只建立身份来源，现有会话和附件权限仍有跨租户风险，尤其不能将既有工具的 `admin` 当成已完成资源隔离的保证。

本地联调可显式设置 `APP_ENV=dev`、`AUTH_MODE=mock`，用 `uv run python -c "import secrets; print(secrets.token_urlsafe(32))"` 生成临时 `AUTH_MOCK_TOKEN`，作为 Bearer 凭证使用。该模式固定为测试租户的访客，独立于 `LLM_MOCK_MODE`。不要把凭证提交到仓库。

Mock 根据 ASGI 客户端地址判断请求是否来自本机。仅绑定回环地址，并按下方命令禁用代理头解析，避免转发头改变地址判断。不要通过反向代理或端口转发公开 Mock 服务。CLI 与 Alembic 共用配置校验，`AUTH_MODE` 只能填写 `jwt` 或 `mock`，无需为它们配置公钥。

```bash
uv run alembic upgrade head
uv run uvicorn server.app:app --host 127.0.0.1 --port 8000 --no-proxy-headers --reload
```
（完整接口契约与错误码见 [.agents/docs/API.md](.agents/docs/API.md)。）

---

## 3. CLI 本地优先调试

CLI 的身份来自可信本地配置和操作员调试命令，仅用于隔离环境，不得作为面向用户的认证入口。未来 Worker 必须由可信调度端验证服务身份或用户委托，再显式提供用户、单一租户与该租户角色。禁止从任务正文、历史快照或默认访客推断身份。未实现 Worker 认证和令牌签发服务。

`cli.py` 直接消费图引擎事件流，默认以**低权限身份**（`local_guest` / `guest`）启动，且内置使用内存版 `MemoryCheckpointStore`（新克隆仓库后无需先执行 `alembic upgrade head`，可直接运行）：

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

## 4. Alembic 数据库迁移

Alembic 通过 `alembic/env.py` 自动读取 `.env` 中的 `DATABASE_URL`（默认 SQLite，生产可无缝切换 PostgreSQL；表结构与存储边界见 [.agents/docs/DATABASE.md](.agents/docs/DATABASE.md)）：

```bash
uv run alembic upgrade head                                        # 升级到最新版本
uv run alembic current                                             # 查看当前迁移版本
uv run alembic check                                               # 校验 ORM 与迁移脚本一致性
uv run alembic downgrade -1                                        # 回滚上一版本
uv run alembic revision --autogenerate -m "describe schema change" # 生成新迁移脚本
```

---

## 5. 启用 Qdrant 可选向量检索后端

`extensions/rag` 默认使用零重依赖纯 Python 内存检索（`RAG_BACKEND=memory`），确保未安装 `qdrant-client` 时测试与核心运行零报错。如需接入真实 Qdrant 向量库：

```bash
uv sync --extra rag
```

支持两种模式（Collection 与 `tenant_id` / `allowed_roles` Payload 索引均由 `extensions/rag` 代码幂等初始化，不侵入 Alembic）：
- **远程 Qdrant 服务模式**（适合生产与 `docker compose --profile rag`）：
  ```dotenv
  ENABLED_EXTENSIONS=rag
  RAG_BACKEND=qdrant
  QDRANT_URL=http://localhost:6333
  QDRANT_API_KEY=
  QDRANT_COLLECTION=agent_knowledge_base
  ```
- **本地嵌入式文件模式**（单机持久化，无需单独启动 Qdrant 容器）：
  ```dotenv
  ENABLED_EXTENSIONS=rag
  RAG_BACKEND=qdrant
  QDRANT_PATH=data/qdrant_local
  QDRANT_COLLECTION=agent_knowledge_base
  ```
> 如环境未安装 `qdrant-client`：默认交由 `extensions/loader.py` 安全跳过并提示 `uv sync --extra rag`；也可设置 `RAG_FALLBACK_TO_MEMORY=true` 优雅降级至纯 Python 内存检索。

---

## 6. 容器化一键部署（Docker & Docker Compose）

### 6.1 最小化镜像与按需扩展构建（`ARG EXTRAS`）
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

> **迁移防并发冲突约定**：镜像默认 `AUTO_MIGRATE=false`，避免多 worker 并发启动迁移冲突；推荐由独立 `migrate` 服务执行 `alembic upgrade head`。仅单实例场景可显式传 `-e AUTO_MIGRATE=true`。

### 6.2 Docker Compose 一键编排

请先按 2.3 节配置 JWT 签发方、受众和宿主机上的公钥路径。Compose 不支持本地 Mock 身份。

```bash
# 1. 默认轻量启动（零外部组件：先由 migrate 跑完 SQLite 迁移，再启动 app）
docker compose up -d --build

# 2. 一键拉起应用 + Qdrant（--profile rag）
# Bash / Zsh:
EXTRAS=rag ENABLED_EXTENSIONS=rag RAG_BACKEND=qdrant docker compose --profile rag up -d --build
# PowerShell:
$env:EXTRAS="rag"; $env:ENABLED_EXTENSIONS="rag"; $env:RAG_BACKEND="qdrant"; docker compose --profile rag up -d --build

# 3. 一键拉起完整基础设施（应用 + Qdrant + PostgreSQL + Redis）
# 在 .env 中设置 DATABASE_URL=postgresql+asyncpg://agent:agent@postgres:5432/agent 与 EXTRAS=rag,postgres,memory
docker compose --profile infra up -d --build

# 4. 停止并清理全部 Profile 服务
docker compose --profile rag --profile infra down
```

---

## 7. Makefile 插件一键裁剪与常用命令

新项目无需全部 5 个插件时，可使用 `Makefile` 一键裁剪指定扩展（自动删除插件目录、对应单测与扩展路由，清理 `.env` 的 `ENABLED_EXTENSIONS`，并执行 `verify-core-isolation` 确认 `core/` 零反向依赖）：

```bash
make help                                             # 查看全部 Make 命令
make prune-mcp | prune-files | prune-skills | prune-memory | prune-rag
make prune-ext EXT=rag                                # 通用裁剪命令
make prune-all-extensions                             # 一键裁剪全部 5 个可选扩展，只保留极简内核
make verify-core-isolation                            # 验证 core/ 零反向依赖
```

常用开发与容器快捷目标：`make sync`、`make sync-dev`、`make sync-ext EXT=rag`、`make migrate`、`make cli-mock`、`make serve`、`make test`、`make lint`、`make docker-build`、`make docker-up`、`make docker-up-rag`、`make docker-down`。

> **Windows 提示**：如本地未安装 `make`，可在 Git Bash / WSL 中执行，或直接使用上方各节对应的 `uv` / `docker` 命令。

---

## 8. 测试与代码检查

```bash
uv run pytest -v      # 运行全部单元测试（无需外部数据库或重型向量库依赖）
uv run ruff check .   # 静态代码风格与质量检查
```
