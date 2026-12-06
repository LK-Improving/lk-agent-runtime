# lk-agent-runtime 架构 Wiki

> 总体架构设计背景与分阶段规划见根目录 [2026-10-24-19-21-Agent-Harness工程基座架构方案.md](../2026-10-24-19-21-Agent-Harness工程基座架构方案.md)。本文档仅记录当前代码库已落地的真实结构与边界。

## 1. 项目定位与运行时

`lk-agent-runtime` 是面向业务应用的受控 Agent 工程基座（Python 3.13，采用 `uv` + `hatchling` 构建），将 API 接入与异步图执行解耦为两个独立进程：

- **API 进程（`apps/api`）**：FastAPI + Uvicorn（`127.0.0.1:18080`），负责鉴权、限流准入、请求去重、创建会话/运行、人工审批、结果核对、产物分页读回与 SSE 事件回放；不创建也不执行 LangGraph。
- **Worker 进程（`apps/worker`）**：领取 PostgreSQL 中的 `queued` run，装配执行图、上下文、工具与模型提供商，管理状态提交、写操作回执与异常恢复；单进程默认并发槽位为 `1`（可通过 `HARNESS_WORKER_MAX_CONCURRENT_RUNS` 配置 `1~64`）。
- **外部依赖**：PostgreSQL 17（必选，见 `deploy/compose.core.yaml`）；Milvus、DashScope、DeepSeek、Langfuse 均为显式按需启用，未配置时不自动连接或探针。

## 2. 源码分层

```text
apps/ (api, worker 薄入口)
  └── packages/agent_runtime/bootstrap/ (组合根、配置加载、API 路由、CLI 入口)
        ├── packages/agent_runtime/runtime/      (运行协调、Worker、事件投影、发布与扩展)
        ├── packages/agent_runtime/graphs/       (LangGraph Agent 执行图与模型桥接)
        ├── packages/agent_runtime/context/      (上下文组装、边界、投影、产物与保留)
        ├── packages/agent_runtime/tools/        (只读/写工具、产物、MCP、准备阶段)
        ├── packages/agent_runtime/knowledge/    (知识上下文、检索与完成校验)
        ├── packages/agent_runtime/ingestion/    (文档入库、解析子进程、索引与生命周期)
        ├── packages/agent_runtime/retrieval/    (混合检索流水线)
        ├── packages/agent_runtime/evaluation/   (评测收集、指标、Judge、门禁与报告)
        ├── packages/agent_runtime/providers/    (模型/检索提供商目录、注册与解析)
        └── packages/agent_runtime/adapters/     (PG/Milvus/HTTP/认证/Langfuse 具体实现)
              └── packages/agent_runtime/contracts/ (不可变 Pydantic 契约与端口 Protocol，零外部依赖)
```

## 3. 模块与入口

| 模块 / 入口 | 路径 | 职责 |
| --- | --- | --- |
| API 入口 | `apps/api/__main__.py` | 启动 Uvicorn，加载 `agent_runtime.bootstrap.server:application` 与 `postgres_loop` |
| Worker 入口 | `apps/worker/__main__.py` | 启动执行 Worker（`agent_runtime.bootstrap.worker:main`） |
| 组合根与 CLI | `packages/agent_runtime/bootstrap/` | 服务装配（`server.py`、`assembly.py`、`api.py`、`auth.py`）及显式 CLI：`migrate`、`migrate_retrieval`、`checkpoints`、`control`、`evaluate`、`indexing`、`ingestion`、`knowledge_lifecycle`、`retention`、`worker` |
| 契约与端口 | `packages/agent_runtime/contracts/` | 冻结的 Pydantic `Contract` 模型、错误类型（`RuntimeFault`）与存储/执行端口定义 |
| 核心运行态 | `packages/agent_runtime/runtime/` | Worker 调度、事件投影、扩展点、模型与发布管理 |
| 图与工具 | `packages/agent_runtime/graphs/`、`tools/` | LangGraph Agent 循环、只读/写入工具执行、MCP 与产物读写 |
| 上下文与记忆 | `packages/agent_runtime/context/` | 上下文裁剪、投影、摘要与产物保留策略 |
| 知识与 RAG | `packages/agent_runtime/ingestion/`、`retrieval/`、`knowledge/` | 可选文档解析入库、索引快照构建、检索流水线与知识问答校验 |
| 评测与观测 | `packages/agent_runtime/evaluation/`、`providers/` | 离线/在线评测、Judge、版本门禁、多模型提供商解析 |
| 基础设施适配 | `packages/agent_runtime/adapters/` | PostgreSQL 持久化（`adapters/postgres/` 及各域 `*_postgres.py`）、Milvus、DashScope/OpenAI 兼容 HTTP、JWT/开发鉴权、Langfuse |
| 配置与迁移 | `config/`、`migrations/`、`deploy/` | Agent Profile（`assistant.json`、`knowledge.json`）、Prompt 模板、执行 Profile、SQL 迁移与本地 Postgres Compose |

## 4. 数据、接口与鉴权

- **HTTP / SSE 接口**：全部端点、错误结构与 SSE 协议详见 `.agents/docs/API.md`。
- **数据库与迁移**：PostgreSQL 三套独立 Schema（`harness`、`harness_rag`、`harness_checkpoint`）与显式迁移约定详见 `.agents/docs/DATABASE.md`。
- **鉴权模式**：由 `HARNESS_AUTH_MODE` 控制（见 `packages/agent_runtime/bootstrap/auth.py`）：
  - `development`：读取 `HARNESS_DEV_IDENTITY_FILE` 本地 JSON 映射，支持运行时动态复查（`LiveDevelopmentAuthenticator`）。
  - `jwt`：生产模式（`HARNESS_ENVIRONMENT=production` 配合使用），基于 `HARNESS_JWT_SECRET` 进行 HS256 验签，支持可选 `iss`/`aud` 校验。

## 5. 异步、流式与第三方边界

- **API 与 Worker 解耦**：API 将 run 写入 PostgreSQL，Worker 异步领取并执行；事件持久化到 `harness.events`，API 通过 `GET /api/v1/runs/{run_id}/events` 以 SSE 流式回放。
- **SSE 安全与租约**：支持 `Last-Event-ID` 断点续传，每批与每条事件发送前都会复查鉴权与 SSE 连接租约；断线时使用 `anyio.CancelScope(shield=True)` 限时释放连接名额。
- **Checkpoint 隔离**：LangGraph `AsyncPostgresSaver` 固定使用独立 Schema `harness_checkpoint`，与业务表 `harness` 分离，不共享跨组件事务。
- **可选第三方服务**：RAG（`HARNESS_RAG_ENABLED` + Milvus + 检索模型配置）、多模型提供商（DashScope/DeepSeek）、Langfuse 观测均为显式开启，未提供可信能力证据或密钥时不会自动发起外部请求。

## 6. 已知风险与待确认

- **版本控制**：当前工作区未初始化 `.git` 仓库，变更追踪需人工留意。
- **自动化测试目录缺失**：`pyproject.toml` 已配置 `pytest` 与 `testpaths = ["tests"]` 及 `integration` / `poc` / `rag` markers，但当前工作区缺少 `tests/` 目录，回归测试基线待确认。
- **模型能力实测状态**：`.env.example` 与 `config/execution-profile.json` 中模型能力默认标记为未验证，不能在未实测情况下自填已验证证据。
