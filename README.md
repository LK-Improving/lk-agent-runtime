# lk-agent-runtime

> 面向业务应用的受控 Agent 工程基座（模板仓）

`lk-agent-runtime` 是一套基于 **Python 3.13 + FastAPI + LangGraph + PostgreSQL 17** 构建的受控 Agent 运行时底座。它面向多业务托管和生产级工程治理场景，将请求接入、异步图执行、人工审批、写操作幂等核对、SSE 持久化回放、评测证据与可选 RAG 能力收口到统一的工程基座中，业务方只需以插件形式在 `domains/` 中接入工具与配置，无需修改底座核心代码。

---

## 核心设计特性

- **API 与 Worker 进程彻底隔离**：
  - `apps/api` 仅负责鉴权、准入限流、请求去重、会话/运行管理、审批、核对、产物分页读回与 SSE 回放，不创建也不执行 LangGraph。
  - `apps/worker` 从 PostgreSQL 领取 `queued` 状态的 Run，按 `agent_id` 路由到对应执行引擎运行，支持单进程 `1~64` 并发槽位（`AGENT_RUNTIME_WORKER_MAX_CONCURRENT_RUNS`）。
- **业务与底座解耦（多业务插件托管）**：
  - 每个业务 Agent 独立存放在 `domains/<biz>/` 与 `config/`，通过 `AgentPlugin` 注册读写工具、提示词、任务守卫与完成校验器，并由 `AgentRegistry` 隔离调度。
  - `packages/agent_runtime/` 底座核心不含具体业务 `agent_id` 的硬编码分支。
- **写操作治理与并发一致性**：
  - 写工具具备精确人工审批、稳定 `operation / idempotency` 身份、持久回执与业务 `action guard`。
  - 面对 `unknown` 状态遵循“先核对、不盲目重放”原则，不因取消或超时提前释放业务锁。
  - 跨实体事务遵循 `session -> run -> operation/approval` 锁序，不持有数据库锁调用外部模型、工具或 Judge。
- **状态一致与可恢复的流式协议**：
  - PostgreSQL 按职责划分为三套独立 Schema：`runtime`（核心运行治理，32 张表）、`runtime_checkpoint`（LangGraph 状态检查点）、`runtime_rag`（可选 RAG，24 张表）。
  - Checkpoint 不等同于业务提交；成功 Turn、Revision、Commit、结果与终态事件同事务落库。
  - SSE 事件先持久化到 `runtime.events` 再推送，支持 `Last-Event-ID` 断点续传与实时权限/租约复查；首个公开 Delta 落库后禁止自动重生成。
- **统一收口与服务端鉴权**：
  - 所有模型调用经由统一模型网关，所有工具调用经由统一读写协调器。
  - 租户/用户/应用范围严格来源于服务端鉴权生成的 `Principal`，支持本地开发映射（`development`）与生产 HS256 JWT（`jwt`）。
- **可选能力显式隔离**：
  - RAG / Milvus、Langfuse 观测以及多模型提供商（DashScope、DeepSeek）均按配置显式开启；未启用时不自动建连、不探针、不混入核心就绪条件。

---

## 总体架构

```text
Client / Business App
        │  HTTP / SSE (Authorization, Last-Event-ID)
        ▼
┌──────────────────────────────┐
│  apps/api (FastAPI, :18080)  │  鉴权 / 准入 / 会话与 Run 创建 / 审批 / 核对 / SSE 回放
└──────────────┬───────────────┘
               │ 共享装配 (SharedRuntimeAssembly)
               ▼
┌──────────────────────────────────────────────────────────┐
│                     PostgreSQL 17                        │
│  runtime (核心治理) │ runtime_checkpoint │ runtime_rag   │
└──────────────┬───────────────────────────────────────────┘
               │ 领取 queued Run / 持久化事件与提交
               ▼
┌──────────────────────────────┐      挂载      ┌──────────────────────────┐
│  apps/worker (执行进程)       │ ◄──────────── │ domains/<biz>/           │
│  WorkerExecutionAssembly     │   AgentPlugin │  - assistant (只读助手)   │
│  AgentRegistry / LangGraph   │               │  - ticket_demo (审批工单) │
│  统一模型网关 & 工具执行器     │               │  - knowledge (RAG 问答)   │
└──────────────────────────────┘               └──────────────────────────┘
```

---

## 技术栈

- **运行时与打包**：Python 3.13（`>=3.13,<3.14`）、`uv`、`hatchling`
- **Web 与契约**：FastAPI、Uvicorn、Pydantic v2、AnyIO、HTTPX
- **编排与状态**：LangChain、LangGraph、`langgraph-checkpoint-postgres`
- **存储与依赖**：PostgreSQL 17（`psycopg` v3 驱动与连接池）
- **可选扩展**：`pymilvus`（RAG 向量检索）、Langfuse（外部观测）、DashScope / DeepSeek 模型提供商
- **质量保障**：`pytest`、`pytest-asyncio`、`ruff`、`mypy`（strict）

---

## 目录结构

```text
.
├── apps/                        # 进程薄入口
│   ├── api/                     # FastAPI 服务入口 (127.0.0.1:18080)
│   └── worker/                  # 异步图执行 Worker 入口
├── packages/agent_runtime/      # 底座核心包
│   ├── bootstrap/               # 组合根：共享装配、Worker 装配、API 路由、鉴权与运维 CLI
│   ├── contracts/               # 冻结的 Pydantic 契约、AgentPlugin 纯契约与端口 Protocol
│   ├── runtime/                 # Worker 调度、AgentRegistry、插件加载、事件投影、模型与发布
│   ├── graphs/                  # LangGraph 执行图与模型桥接
│   ├── context/                 # 上下文组装、裁剪、摘要与产物保留
│   ├── tools/                   # 只读/写工具协调器、产物读回与 MCP 接入
│   ├── knowledge/               # 知识上下文、检索与完成校验（可选）
│   ├── ingestion/               # 文档入库、解析子进程与索引构建（可选）
│   ├── retrieval/               # 混合检索流水线（可选）
│   ├── evaluation/              # 评测收集、指标、Judge 与门禁报告
│   ├── providers/               # 模型与检索提供商目录及解析
│   └── adapters/                # PostgreSQL、Milvus、HTTP、鉴权与 Langfuse 适配器
├── domains/                     # 业务扩展隔离区（通过 AgentPlugin 挂载）
│   ├── assistant/               # 示例 1：只读 FAQ 助手（lookup_faq）
│   ├── ticket_demo/             # 示例 2：需审批的工单读写业务（get_ticket / create_ticket）
│   └── knowledge/               # 示例 3：RAG 知识问答业务（retrieve_knowledge）
├── config/                      # Agent Profile、Prompt 模板与执行 Profile
├── migrations/                  # PostgreSQL SQL 迁移脚本（core 与 rag）
├── deploy/                      # 本地依赖编排（compose.core.yaml）
├── tests/                       # 单元、装配、双业务端到端与真实 PG 集成测试
└── .agents/                     # 架构 Wiki、API/DB 事实文档与工程代理规则
```

---

## 快速开始

### 1. 环境要求

- Python `3.13`
- [uv](https://docs.astral.sh/uv/)
- Docker（用于启动本地 PostgreSQL 17）

### 2. 安装依赖

```bash
# 安装核心与开发依赖
uv sync --group dev

# 如需启用可选 RAG / Milvus 能力
uv sync --group dev --extra rag
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env`，并按本地环境填写必要字段（`.env` 不会被 Git 跟踪）：

```bash
cp .env.example .env
```

核心必填项示例：

```env
AGENT_RUNTIME_ENVIRONMENT=development
AGENT_RUNTIME_AUTH_MODE=development
AGENT_RUNTIME_DEV_IDENTITY_FILE=config/development-identities.json

# 本地开发 PG 密码与业务连接串（端口由 deploy/compose.core.yaml 映射到 15435）
AGENT_RUNTIME_CORE_PG_PASSWORD=your_local_dev_password
AGENT_RUNTIME_DATABASE_DSN=postgresql://agent_runtime:your_local_dev_password@127.0.0.1:15435/agent_runtime

# 单 Agent 或多 Agent 装配（逗号分隔）
AGENT_RUNTIME_AGENT_PROFILE=assistant
# AGENT_RUNTIME_AGENT_PROFILES=assistant,ticket_demo
# AGENT_RUNTIME_PLUGIN_MODULES=domains.assistant.plugin:plugin,domains.ticket_demo.plugin:plugin
AGENT_RUNTIME_WORKER_MAX_CONCURRENT_RUNS=1
```

> 提示：
> - 模型调用默认安全关闭，未填写真实 API Key 与经过实测的能力证据前不会向外部模型服务发起请求。
> - `AGENT_RUNTIME_DEV_IDENTITY_FILE` 指向本地开发身份映射 JSON，生产环境请切换为 `AGENT_RUNTIME_ENVIRONMENT=production` 与 `AGENT_RUNTIME_AUTH_MODE=jwt` 并配置 `AGENT_RUNTIME_JWT_SECRET`。

### 4. 启动本地 PostgreSQL

```bash
docker compose -f deploy/compose.core.yaml up -d
```

### 5. 显式初始化数据库

API 与 Worker 启动时**禁止**自动执行建表或迁移，需通过显式 CLI 初始化：

```bash
# 初始化核心业务表 (runtime Schema)
uv run python -m agent_runtime.bootstrap.migrate

# 初始化 LangGraph Checkpoint 表 (runtime_checkpoint Schema)
uv run python -m agent_runtime.bootstrap.checkpoints

# 可选：启用 RAG 时初始化检索与入库表 (runtime_rag Schema)
uv run python -m agent_runtime.bootstrap.migrate_retrieval
```

### 6. 启动 API 与 Worker

在两个终端中分别启动 API 进程与 Worker 进程：

```bash
# 终端 1：启动 HTTP / SSE API（默认监听 http://127.0.0.1:18080）
uv run python -m apps.api

# 终端 2：启动异步图执行 Worker
uv run python -m apps.worker
```

### 7. 验证服务探针

```bash
curl http://127.0.0.1:18080/api/health/live
curl http://127.0.0.1:18080/api/health/ready
```

---

## 接入新业务 Agent

接入一个新的业务 Agent 无需改动 `packages/agent_runtime/`，按以下四步即可完成：

1. **新增业务配置**：在 `config/agents/<biz>.json` 中声明 `agent_id`、`graph_template`、`allowed_tools`、策略与预算配置（可参考 `config/agents/ticket_demo.json`）。
2. **新增提示词模板**：在 `config/prompts/<biz>/system.txt` 中编写业务系统提示词。
3. **实现业务插件**：在 `domains/<biz>/` 下实现业务工具与 `AgentPlugin` 实例（可参考 `domains/ticket_demo/plugin.py`）：
   ```python
   from agent_runtime.contracts.plugins import AgentPlugin

   plugin = AgentPlugin(
       name="my-biz-domain",
       agent_id="my_biz",
       config_path="config/agents/my_biz.json",
       prompt_dir="config/prompts/my_biz",
       read_tools=(...),
       write_tools=(...),
   )
   ```
4. **通过环境变量挂载**：在 `.env` 中配置多业务托管：
   ```env
   AGENT_RUNTIME_AGENT_PROFILES=assistant,my_biz
   AGENT_RUNTIME_PLUGIN_MODULES=domains.assistant.plugin:plugin,domains.my_biz.plugin:plugin
   ```

---

## 开发与验证命令

### 运行测试

```bash
# 运行核心单元测试与装配测试（不依赖外部 PG / Milvus）
uv run pytest -m "not integration and not rag"

# 运行真实 PostgreSQL 集成测试（需指定独立隔离测试库，切勿指向正式开发库）
# PowerShell: $env:AGENT_RUNTIME_DUAL_BUSINESS_TEST_DSN="postgresql://..."
# Bash:       export AGENT_RUNTIME_DUAL_BUSINESS_TEST_DSN="postgresql://..."
uv run pytest -m integration
```

### 代码风格与类型检查

```bash
uv run ruff check .
uv run mypy
```

### 显式运维 CLI 入口

底座通过 `packages/agent_runtime/bootstrap/` 提供以下显式命令行工具（均通过 `uv run python -m agent_runtime.bootstrap.<module>` 调用）：

| 模块 | 用途 |
| --- | --- |
| `migrate` | 迁移核心 `runtime` Schema |
| `checkpoints` | 初始化 LangGraph `runtime_checkpoint` Schema |
| `migrate_retrieval` | 迁移可选 `runtime_rag` Schema |
| `worker` | 启动异步执行 Worker |
| `control` | 发布控制与受控运行恢复 |
| `evaluate` | 离线/在线评测与版本门禁 |
| `retention` | 会话与产物保留策略清理 |
| `ingestion` / `indexing` / `knowledge_lifecycle` | 可选 RAG 文档入库、索引快照构建与生命周期管理 |

---

## 文档导航

更详细的架构契约、接口协议与数据库设计请参考仓库内事实源文档：

- **架构总览**：[.agents/repowiki.md](.agents/repowiki.md)
- **HTTP / SSE 接口文档**：[.agents/docs/API.md](.agents/docs/API.md)
- **数据库与迁移说明**：[.agents/docs/DATABASE.md](.agents/docs/DATABASE.md)
- **项目工程规范**：[AGENTS.md](AGENTS.md)
