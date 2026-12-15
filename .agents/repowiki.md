# lk-agent-runtime 架构 Wiki

> 根目录 [README.md](../README.md) 包含面向开发者的核心架构总览与运维手册；本文档提供面向代理的精简架构索引、依赖边界与运行时风险提示。

## 1. 项目定位与运行时

- **定位**：轻量、可按需裁剪的生产级 Python AI Agent 运行时模板，不依赖 LangGraph / LangChain / CrewAI。
- **核心栈**：Python 3.11+（`uv` 管理，`package = false` 应用模式）、`openai`（`AsyncOpenAI`）、`pydantic` v2 / `pydantic-settings`、`fastapi` / `uvicorn`、`sqlalchemy[asyncio]` + `aiosqlite` + `alembic`、`pyyaml` + `jinja2` + `rich`。
- **运行入口**：本地调试终端 `cli.py`、生产 HTTP/SSE 网关 `server/app.py`（ASGI `server.app:app`）、容器化多阶段镜像 `Dockerfile` 与按需 Profile 编排 `docker-compose.yml`（默认 `migrate` + `app`，可选 `rag`/`infra` Profile）。

## 2. 源码分层

```text
cli.py / server/  ──▶  domain/  ──▶  core/  ◀──  extensions/
                                       │
                                       ▼
                                    config/
```

- `core/`：稳定极简底座，**严禁导入 `domain/` 或 `extensions/`**。
- `extensions/`：完全可插拔扩展层，通过 `extensions/loader.py` 按 `.env` 的 `ENABLED_EXTENSIONS` 延迟加载；删除任意插件目录绝不能导致 `core/`、`cli.py` 或 `server/app.py` 报 `ImportError`。
- `domain/`：业务提示词、业务工具、静态 Skill 与图编排；基于本模板派生新项目时 95% 仅改此层。

## 3. 模块与核心路径

| 模块 | 文件/目录 | 职责 |
| --- | --- | --- |
| 全局配置 | `config/settings.py` | 加载 `.env`，管理 LLM、引擎、Checkpoint、可观测性与 `ENABLED_EXTENSIONS` |
| 图编排与事件 | `core/engine.py`, `core/events.py`, `core/context.py` | 自研 `StateGraph`/`GraphEngine`、`before_run`/`after_run` 钩子、步级 Checkpoint、优雅取消与 `paused` 无损续跑、`max_steps` 无工具熔断、HITL 审批暂停/恢复、不可变 `RuntimeContext` 与 SSE `AgentEvent` |
| 工具与 LLM | `core/registry.py`, `core/llm.py`, `core/prompts.py` | 双重 RBAC 与自动隐藏 `ctx`、`register_dynamic_tool`、`AsyncOpenAI` 流式与可插拔 Mock 后端、YAML+Jinja2 热重载 |
| 持久化与追踪 | `core/checkpoint.py`, `core/observability.py` | 异步 SQLAlchemy Checkpoint/审批存储（单调递增 UTC 时间戳）、`TRACING_ENABLED=false` 退化为本地结构化日志 |
| 服务与中间件 | `server/app.py`, `server/middleware.py`, `server/chat.py`, `server/resume.py`, `server/api/files.py` | FastAPI 应用工厂、纯 ASGI 同会话并发锁与在途取消管理器、SSE 对话/显式暂停/暂停态续跑、人工审批恢复与附件上传（按需挂载） |
| 扩展加载与插件 | `extensions/loader.py`, `extensions/{mcp,files,skills,memory,rag}/` | 动态生命周期加载、MCP 桥接、只读 SQL 表格/附件引用、渐进式技能、长期记忆与混合检索 |
| 业务示例 | `domain/prompts/`, `domain/tools/`, `domain/skills/`, `domain/graphs/` | 示例订单客服双节点图、RBAC+HITL 工具与静态 SOP Skill |
| 数据库迁移 | `alembic.ini`, `alembic/env.py`, `alembic/versions/` | 关系型 Checkpoint 与审批表版本迁移（详见 `.agents/docs/DATABASE.md`） |

## 4. 数据、接口与鉴权

- **信任边界**：`RuntimeContext` 仅由 `cli.py` 或 `server/dependencies.py` 构造，默认最低权限（`local_guest` / `guest`）；工具 JSON Schema 自动剔除 `ctx`，执行前再次校验 RBAC 并由内核强制注入 `ctx`。
- **HTTP/SSE 接口与错误码**：唯一来源见 `.agents/docs/API.md` 与 FastAPI 运行时 `/openapi.json`。
- **数据库与索引归属**：关系型表与迁移见 `.agents/docs/DATABASE.md`；Qdrant Collection 与 Payload 索引由 `extensions/rag` 幂等初始化，不入 Alembic。

## 5. 异步、流式与第三方边界

- **SSE 流式、并发锁与主动取消**：`server/middleware.py` 采用纯 ASGI 中间件（非 `BaseHTTPMiddleware`），不缓冲 SSE 块，并贯穿整个 `StreamingResponse` 生命周期持锁，冲突返回 `409`；`POST /api/v1/sessions/{session_id}/cancel` 不受写锁拦截，触发 `BaseSessionCancelManager` 信号后由引擎落盘 `paused` Checkpoint，并在流结束/断连时通过中间件 `finally` 立即释放锁。
- **旁路异步任务**：`extensions/memory` 的 `after_run` 通过 `asyncio.create_task` + `asyncio.to_thread` 非阻塞执行记忆抽取与落盘，并在 `shutdown()` 时 `flush_pending_tasks()`。
- **可选重依赖边界**：`mcp`、`duckdb`/`pypdf`/`python-docx`/`openpyxl`、`qdrant-client`、`asyncpg`、`redis`、`opentelemetry-*` 全部置于 `[project.optional-dependencies]` 并延迟导入，缺失时安全降级或跳过。

## 6. 已知风险与待确认

- **生产鉴权接入（待确认）**：`SERVER_ALLOW_HEADER_IDENTITY=true` 仅适用于本地开发联调；上线前须置为 `false` 并在 `server/dependencies.py` 接入统一 JWT / 网关鉴权。
- **多实例分布式锁与取消广播（待确认）**：当前 `server/middleware.py` 默认使用 `InMemorySessionLockManager` 与 `InMemorySessionCancelManager`（单进程）；多副本部署需基于 `BaseSessionLockManager` / `BaseSessionCancelManager` 接入 Redis 分布式锁与 Pub/Sub 取消广播。
- **外部追踪导出器（待确认）**：`core/observability.py` 的 `otel` / `langfuse` 后端当前保留 SDK 探测与本地镜像骨架，如需真实 OTLP/Langfuse 远端上报需补充具体 exporter 实现。
- **真实 Embedding / LLM 记忆抽取（待确认）**：`extensions/rag` 默认使用零依赖特征哈希向量，`extensions/memory` 默认使用规则抽取器；生产语义精度要求较高时可按 `BaseEmbeddingProvider` / `BaseMemoryExtractor` 替换为模型实现。
