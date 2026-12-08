<div align="center">

# lk-agent-runtime

**面向业务应用的 Agent 运行时模板**

提供异步执行、工具调用治理和多业务插件接入。基于 Python 3.13、FastAPI、LangGraph 和 PostgreSQL 17。

[项目概览](#项目概览) · [技术架构](#技术架构) · [核心工程机制](#核心工程机制) · [快速开始](#快速开始) · [业务 Agent 接入](#业务-agent-接入) · [接口概览](#接口概览) · [可选能力](#可选能力) · [测试与验证](#测试与验证)

</div>

## 项目概览

`lk-agent-runtime` 面向需要将 Agent 接入业务系统的后端项目。底座负责身份校验、任务排队、模型与工具调用，以及运行结果和事件的持久化。业务代码通过插件接入，单独维护工具、提示词和业务规则，不必修改运行时核心。

### 当前能力

| 能力 | 当前实现 |
| --- | --- |
| 会话与异步执行 | API 创建会话和运行记录（Run）；Worker 从 PostgreSQL 领取待执行任务，并运行对应的 LangGraph 执行图。 |
| 多 Agent 托管 | 同一套 API 和 Worker 可承载多个业务 Agent，按 `agent_id` 加载各自的配置、提示词和工具。 |
| 工具调用治理 | 工具通过统一执行器调用；受控写操作需审批，执行后保存回执，结果不明时可核对。 |
| 运行结果与进度 | 提供运行状态查询、产物分页读取，以及可断线续传的 SSE 事件流。 |
| 服务端鉴权 | 支持本地开发身份映射和 JWT。租户、用户、应用及权限范围以服务端识别的身份为准。 |

## 技术架构

```mermaid
flowchart LR
    Client["业务客户端"] -->|"HTTP 请求"| API["API · FastAPI"]
    API -->|"SSE 事件流"| Client
    API -->|"任务入队 / 读取事件"| PG[("PostgreSQL 17")]
    PG -->|"Worker 领取待执行任务"| Worker["Worker · LangGraph"]
    Worker -->|"写入检查点、事件与结果"| PG
    Plugins["业务插件 · AgentPlugin"] -->|"提供工具与业务规则"| Worker
    Worker -->|"统一模型网关"| Model["模型服务"]
```

API 处理鉴权、请求去重、审批和事件回放，不创建或执行 LangGraph 图。Worker 根据 `agent_id` 选择执行图和工具，模型调用统一经由模型网关。PostgreSQL 分别保存业务运行数据和 LangGraph 检查点；检索数据使用独立的可选 Schema。

| 层次 | 技术 | 用途 |
| --- | --- | --- |
| 服务与契约 | FastAPI、Pydantic v2 | HTTP API、SSE、请求与配置校验 |
| 执行编排 | LangGraph | 驱动模型与工具，保存和恢复执行进度 |
| 数据与状态 | PostgreSQL 17、psycopg | 任务队列、运行记录、审批回执、事件和检查点 |
| 工程管理 | Python 3.13、uv、Docker Compose | 依赖管理与本地开发数据库 |

### 项目目录

```text
apps/api/                 # HTTP API 入口
apps/worker/              # 异步执行入口
packages/agent_runtime/   # 运行时核心、工具执行器、存储与模型适配
domains/                  # 业务 Agent 插件
config/                   # Agent 配置、提示词与执行策略
migrations/               # PostgreSQL 迁移
docker-compose.yml        # 本地服务编排
Dockerfile                # 运行时镜像构建
tests/                    # 单元、装配与集成测试
.agents/                  # 架构、接口和数据库文档
```

## 核心工程机制

### 写操作审批与结果核对

审批绑定具体操作、工具和参数；参数变更后不能沿用原审批。写入使用稳定的 `operation_id` 和幂等标识，并保存执行回执。外部系统若未返回可确认的结果，操作进入 `unknown`，需先核对实际结果，不会自动重发。取消或超时也不会提前解除同一业务动作的并发限制。

运行时不会在持有数据库锁时调用外部模型或工具。业务工具仍需提供可信的结果核对方式；示例工单的内存存储不能作为跨进程的权威记录。

### 事件持久化与断线续传

服务端先保存事件，再通过 SSE 推送。客户端重连时提交 `Last-Event-ID`，服务端重新校验权限和连接租约后，继续发送该游标之后的事件。首个公开输出片段持久化后，运行时不再自动重新生成回答，避免重试改变客户端已收到的内容。

### 检查点与事务提交

LangGraph 检查点记录执行进度，不代表业务任务已成功。成功轮次、会话版本、结果与终态事件在同一个业务事务中提交；检查点保存在独立的 `runtime_checkpoint` Schema，不与业务表共享这笔事务。相关状态和锁序见[数据库设计](.agents/docs/DATABASE.md)。

## 快速开始

命令均在仓库根目录执行。运行示例测试需要 Python 3.13 和 `uv`；一键启动本地服务只需 Docker 和 Docker Compose（v2.20.0 或更新版本）。

### 1. 运行双业务示例

```bash
uv run --locked --group dev pytest -q tests/test_dual_business_e2e.py
```

[双业务示例](tests/test_dual_business_e2e.py)在同一套 API 下验证两个流程：FAQ 查询直接完成；创建工单时先进入 `waiting_approval`，审批前不写入，批准后仅写入一次，并可读取审批和完成事件。该示例使用内存存储和测试执行引擎，无需数据库、模型密钥或真实工单系统。

### 2. 启动本地 API 与 Worker

首次启动前，将 [`.env.example`](.env.example) 复制为 `.env`（PowerShell：`Copy-Item .env.example .env`；Bash：`cp .env.example .env`）。已有 `.env` 时不要覆盖，只补充必要配置。

- **数据库**：只填写 `AGENT_RUNTIME_CORE_PG_PASSWORD`，使用本地专用密码。Compose 管理库名、用户、端口和容器内连接地址，无需填写 `AGENT_RUNTIME_DATABASE_DSN`。复用已有数据卷时，使用数据库当前的密码。
- **开发身份**：创建 `.runtime/development-identities.json`，或使用 `AGENT_RUNTIME_DEV_IDENTITY_FILE` 指向已有的项目内文件。使用随机、至少 32 字符的 Token 作为 JSON 的键。不要提交 `.env` 或身份文件。
- **模型**：按 `.env.example` 配置真实凭据，将[执行配置样例](config/execution-profile.json)复制到 `.runtime/`，用 `AGENT_RUNTIME_EXECUTION_PROFILE_FILE` 指定路径。工具调用能力与上下文窗口须以实测结果为准；仅填写 API Key 不会使 Worker 就绪。

开发身份文件示例：

```json
{
  "替换为随机 Token": {
    "tenant_id": "local-dev",
    "subject_id": "developer",
    "application_id": "demo",
    "roles": ["user"],
    "resource_scopes": ["synthetic"]
  }
}
```

完成前置配置后，运行：

```bash
docker compose up -d
```

Compose 等 PostgreSQL 就绪后运行一次独立的 `migrate` 服务。该服务执行仓库 SQL 迁移并初始化 LangGraph 检查点，成功后才启动 API 和 Worker；已有库由迁移命令检查版本，不需要重建数据卷。API 接收请求并回放事件，Worker 独立执行 Agent，两者不需要手动分开启动。

所有核心服务都定义在根目录的 [`docker-compose.yml`](docker-compose.yml)。API 只向宿主机开放 `127.0.0.1:18080`。`GET /api/health/live` 检查进程存活，`GET /api/health/ready` 还检查数据库、Worker 和模型配置。用 `docker compose ps -a` 查看服务状态，用 `docker compose logs migrate api worker` 排查启动问题。调用业务接口前，按[接口文档](.agents/docs/API.md)准备 Agent 发布配置和对应角色。

只需数据库时运行 `docker compose up -d postgres`；在宿主机调试 API / Worker 所需的连接和迁移命令见[数据库文档](.agents/docs/DATABASE.md)。

## 业务 Agent 接入

| 示例 | 实现 | 适用场景 |
| --- | --- | --- |
| [FAQ 助手](domains/assistant/plugin.py) | `lookup_faq` | 只读查询，无需审批 |
| [工单助手](domains/ticket_demo/plugin.py) | `get_ticket`、`create_ticket` | 验证审批、写入回执及结果核对；工单数据保存在内存沙箱 |
| [知识问答](domains/knowledge/plugin.py) | `retrieve_knowledge` | 启用 RAG 后进行知识检索 |

新增业务时，在 `domains/<业务>/` 用 `AgentPlugin` 注册工具；在 `config/agents/` 配置允许的工具，在 `config/prompts/` 维护提示词。写工具还需定义审批与结果核对方式。可以参考[工单配置](config/agents/ticket_demo.json)和[工单提示词](config/prompts/ticket_demo/system.txt)。

通过 `.env` 选择要运行的 Agent 并挂载插件。例如，同一套部署可同时运行 FAQ 和工单助手：

```env
AGENT_RUNTIME_AGENT_PROFILES=assistant,ticket_demo
AGENT_RUNTIME_PLUGIN_MODULES=domains.assistant.plugin:plugin,domains.ticket_demo.plugin:plugin
```

## 接口概览

以下路径省略统一前缀 `/api/v1`。接口通过 `Authorization: Bearer <token>` 识别调用者，租户与角色由服务端校验。

| 类别 | 方法与路径 | 用途 |
| --- | --- | --- |
| 会话 | `POST /sessions` | 创建指定 Agent 的会话 |
| 运行 | `POST /sessions/{session_id}/runs` | 提交异步任务，返回运行记录与事件流地址 |
| 状态 | `GET /runs/{run_id}` | 查询运行状态与结果 |
| 事件 | `GET /runs/{run_id}/events` | 订阅 SSE，支持通过 `Last-Event-ID` 续传 |
| 审批 | `GET /approvals`、`POST /approvals/{approval_id}/decisions` | 获取待审批操作并提交决定 |
| 核对 | `POST /runs/{run_id}/reconciliations` | 核对结果不确定的写操作 |

发布、产物、评测接口及请求字段见 [HTTP / SSE 接口文档](.agents/docs/API.md)。

## 可选能力

| 能力 | 启用条件 |
| --- | --- |
| RAG / Milvus | 安装 `rag` 扩展（`uv sync --group dev --extra rag`），设置 `AGENT_RUNTIME_RAG_ENABLED=true`，执行 `uv run python -m agent_runtime.bootstrap.migrate_retrieval`，并配置 Milvus、检索模型和索引。 |
| Langfuse | 设置 `AGENT_RUNTIME_LANGFUSE_ENABLED=true`，配置服务端地址与凭据，并在保留策略中允许外部追踪副本。 |
| 多模型提供商 | 默认接入 DashScope。使用提供商配置入口（如 DeepSeek）时，需显式配置模型档案、能力证据与对应凭据。 |

基础运行不要求启动 Milvus 或 Langfuse。检索和提供商配置入口见 [`.env.example`](.env.example)，更多装配条件见[架构 Wiki](.agents/repowiki.md)。

## 测试与验证

| 验证层次 | 覆盖范围 |
| --- | --- |
| 内存示例 | 双业务路由、工单审批与单次写入、事件回放。不调用外部模型。 |
| PostgreSQL 集成测试 | 使用真实数据库验证双业务审批、重复提交审批决定及 SSE 续传；模型由测试替身提供。 |
| 真实模型验证 | 须针对实际提供商、模型和配置验证。仓库默认能力未验证，测试通过不表示外部模型已就绪。 |

```bash
uv run pytest -m "not integration and not rag"
uv run ruff check .
uv run mypy
```

运行[真实 PostgreSQL 集成测试](tests/test_dual_business_postgres.py)前，将 `AGENT_RUNTIME_DUAL_BUSINESS_TEST_DSN` 指向预先创建的本机专用库 `agent_runtime_dual_business_test`（主机使用 `127.0.0.1`），再执行 `uv run pytest -m integration`。不要使用日常开发库或生产库。

[架构 Wiki](.agents/repowiki.md) · [接口文档](.agents/docs/API.md) · [数据库设计](.agents/docs/DATABASE.md) · [工程规范](AGENTS.md)
