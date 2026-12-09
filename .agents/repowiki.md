# lk-agent-runtime 架构 Wiki

> 本仓库定位为受控 Agent 工程基座模板仓，模板化与多业务托管设计详见 [.agents/docs/proposals/2026-12-06-14-11-模板仓与多业务Agent托管架构设计.md](docs/proposals/2026-12-06-14-11-模板仓与多业务Agent托管架构设计.md)；根目录历史架构方案稿（`2026-10-24-19-21-Agent-Harness工程基座架构方案.md`）仅作本地背景资料，不随 Git 分发。本文档仅记录当前代码库已落地的真实结构与边界。

## 1. 项目定位与运行时

`lk-agent-runtime` 是面向业务应用的受控 Agent 工程基座（Python 3.13，采用 `uv` + `hatchling` 构建），将 API 接入与异步图执行解耦为两个独立进程：

- **API 进程（`apps/api`）**：FastAPI + Uvicorn（`127.0.0.1:18080`），通过 `bootstrap/shared.py`（`build_api_assembly`）装配共享存储、鉴权、发布与版本校验，负责限流准入、请求去重、创建会话/运行、人工审批、结果核对、产物分页读回与 SSE 事件回放；不创建也不执行 LangGraph。
- **Worker 进程（`apps/worker`）**：通过 `bootstrap/execution.py`（`build_worker_assembly`）按 `AGENT_RUNTIME_AGENT_PROFILES`（或兼容单值 `AGENT_RUNTIME_AGENT_PROFILE`）与 `AGENT_RUNTIME_PLUGIN_MODULES` 逐 Agent 装配独立执行引擎并注册到 `AgentRegistry`；领取 PostgreSQL 中的 `queued` run 后按 `agent_id` 隔离路由，管理状态提交、写操作回执与异常恢复；单进程默认并发槽位为 `1`（可通过 `AGENT_RUNTIME_WORKER_MAX_CONCURRENT_RUNS` 配置 `1~64`）。
- **业务扩展隔离区（`domains/`）**：每个业务 Agent 独立成目录（当前包含 `assistant`、`knowledge`、`ticket_demo`），通过 `AgentPlugin` 挂载专属配置、提示词、工具、守卫与校验器，无需修改底座核心代码。
- **外部依赖**：PostgreSQL 17（必选）；Milvus、DashScope、DeepSeek、Langfuse 均需显式配置，未配置时不自动发起请求或探测。
- **本地编排**：根目录 `docker-compose.yml` 管理 PostgreSQL、`migrate`、API 和 Worker。独立 `migrate` 服务在数据库就绪后调用核心迁移和 Checkpoint CLI，成功后启动两个应用服务。宿主机仅绑定 `127.0.0.1:18080` 和 `127.0.0.1:15435`。

## 2. 源码分层

```text
apps/ (api, worker 薄入口)
  └── packages/agent_runtime/bootstrap/ (组合根：shared/versioning 共享装配、execution 执行装配、API 路由与显式 CLI)
        ├── domains/                             (业务扩展插件隔离区：assistant、knowledge、ticket_demo)
        ├── packages/agent_runtime/runtime/      (运行协调、Worker、AgentRegistry、插件加载、事件投影、发布与扩展)
        ├── packages/agent_runtime/graphs/       (LangGraph Agent 执行图与模型桥接)
        ├── packages/agent_runtime/context/      (上下文组装、边界、投影、产物与保留)
        ├── packages/agent_runtime/tools/        (只读/写工具、产物、MCP、准备阶段)
        ├── packages/agent_runtime/knowledge/    (知识上下文、检索与完成校验)
        ├── packages/agent_runtime/ingestion/    (文档入库、解析子进程、索引与生命周期)
        ├── packages/agent_runtime/retrieval/    (混合检索流水线)
        ├── packages/agent_runtime/evaluation/   (评测收集、指标、Judge、门禁与报告)
        ├── packages/agent_runtime/providers/    (模型/检索提供商目录、注册与解析)
        └── packages/agent_runtime/adapters/     (PG/Milvus/HTTP/认证/Langfuse 具体实现)
              └── packages/agent_runtime/contracts/ (不可变 Pydantic 契约、AgentPlugin 纯契约与端口 Protocol，零外部依赖)
tests/ (单元、装配、双业务端到端与真实 PostgreSQL 集成回归)
```

## 3. 模块与入口

| 模块 / 入口 | 路径 | 职责 |
| --- | --- | --- |
| API 入口 | `apps/api/__main__.py` | 启动 Uvicorn，加载 `agent_runtime.bootstrap.server:application` 与 `postgres_loop` |
| Worker 入口 | `apps/worker/__main__.py` | 启动执行 Worker（`agent_runtime.bootstrap.worker:main`） |
| 组合根与 CLI | `packages/agent_runtime/bootstrap/` | 装配门面（`assembly.py`）、共享装配（`shared.py`、`versioning.py`）、Worker 执行装配（`execution.py`）、服务与鉴权（`server.py`、`api.py`、`auth.py`）及显式 CLI：`migrate`、`migrate_retrieval`、`migrate_user_memory`、`checkpoints`、`control`、`evaluate`、`indexing`、`ingestion`、`knowledge_lifecycle`、`retention`、`worker` |
| 业务扩展区 | `domains/` | 各独立业务 Agent 插件包（`assistant/`、`knowledge/`、`ticket_demo/`），提供 `AgentPlugin` 与业务读写工具 |
| 契约与端口 | `packages/agent_runtime/contracts/` | 冻结的 Pydantic `Contract` 模型、`AgentPlugin` 纯契约、错误类型（`RuntimeFault`）与存储/执行端口定义 |
| 核心运行态 | `packages/agent_runtime/runtime/` | Worker 调度、多 Agent 注册表（`registry.py`）、插件加载（`plugins.py`）、事件投影、扩展点、模型与发布管理 |
| 图与工具 | `packages/agent_runtime/graphs/`、`tools/` | LangGraph Agent 循环、只读/写入/用户记忆提议（`Effect.PROPOSE`）工具执行、MCP 与产物读写 |
| 上下文与记忆 | `packages/agent_runtime/context/` | 上下文裁剪、投影、摘要、记忆边界（默认 `session-only@1`，可选 `user-memory@1`）与产物保留策略 |
| 知识与 RAG | `packages/agent_runtime/ingestion/`、`retrieval/`、`knowledge/` | 可选文档解析入库、索引快照构建、检索流水线与知识问答校验 |
| 评测与观测 | `packages/agent_runtime/evaluation/`、`providers/` | 离线/在线评测、Judge、版本门禁、多模型提供商解析 |
| 基础设施适配 | `packages/agent_runtime/adapters/` | PostgreSQL 持久化（`adapters/postgres/` 及各域 `*_postgres.py`）、Milvus、DashScope/OpenAI 兼容 HTTP、JWT/开发鉴权、Langfuse |
| 配置与迁移 | `config/`、`migrations/` | Agent Profile、提示词模板、执行配置与 SQL 迁移 |
| 本地容器 | `docker-compose.yml`、`Dockerfile` | 本地服务编排与共享运行时镜像构建 |
| 自动化测试 | `tests/` | 契约、API 鉴权/SSE、插件装配、Worker 提交、双业务端到端及真实 PostgreSQL 集成测试（`pytest`，共 7 个测试模块） |

## 4. 数据、接口与鉴权

- **HTTP / SSE 接口**：全部端点、错误结构与 SSE 协议详见 `.agents/docs/API.md`。
- **数据库与迁移**：PostgreSQL 四套独立 Schema（必选 `runtime`、`runtime_checkpoint`，可选 `runtime_rag`、`runtime_user_memory`）与显式迁移约定详见 `.agents/docs/DATABASE.md`。
- **鉴权模式**：由 `AGENT_RUNTIME_AUTH_MODE` 控制（见 `packages/agent_runtime/bootstrap/auth.py`）：
  - `development`：读取 `AGENT_RUNTIME_DEV_IDENTITY_FILE` 本地 JSON 映射，支持运行时动态复查（`LiveDevelopmentAuthenticator`）。
  - `jwt`：生产模式（`AGENT_RUNTIME_ENVIRONMENT=production` 配合使用），基于 `AGENT_RUNTIME_JWT_SECRET` 进行 HS256 验签，支持可选 `iss`/`aud` 校验。

## 5. 异步、流式与第三方边界

- **API 与 Worker 解耦**：API 将 run 写入 PostgreSQL，Worker 异步领取并执行；事件持久化到 `runtime.events`，API 通过 `GET /api/v1/runs/{run_id}/events` 以 SSE 流式回放。
- **SSE 安全与租约**：支持 `Last-Event-ID` 断点续传，每批与每条事件发送前都会复查鉴权与 SSE 连接租约；断线时使用 `anyio.CancelScope(shield=True)` 限时释放连接名额。
- **Checkpoint 隔离**：LangGraph `AsyncPostgresSaver` 固定使用独立 Schema `runtime_checkpoint`，与业务表 `runtime` 分离，不共享跨组件事务。
- **可选第三方与可选能力边界**：RAG（`AGENT_RUNTIME_RAG_ENABLED` + Milvus + 检索模型配置）、用户长期记忆（`AGENT_RUNTIME_USER_MEMORY_ENABLED` 默认关闭，配合发布级 `memory_profile_ref=user-memory@1` 与独立迁移 `migrate_user_memory` 启用，不进入 `/api/health/ready`）、多模型提供商（DashScope/DeepSeek）、Langfuse 观测均为显式开启，未配置或未启用时不自动发起外部请求或探测。

## 6. 已知风险与待确认

- **集成测试前置条件**：`tests/` 已建立单元测试、双业务端到端与真实 PostgreSQL 回归基线（`tests/test_dual_business_postgres.py`）；真实 PG 回归需显式提供专用隔离库 `AGENT_RUNTIME_DUAL_BUSINESS_TEST_DSN`，可选 RAG/Milvus 链路验证按需独立执行。
- **模型能力实测状态**：`.env.example` 与 `config/execution-profile.json` 中模型能力默认标记为未验证，不能在未实测情况下自填已验证证据。
- **本地非跟踪残留**：根目录历史架构稿仅作本地资料留存，不纳入模板仓 Git 跟踪；若工作区出现 `harness/__pycache__` 为早期重构遗留缓存，非源码目录。
