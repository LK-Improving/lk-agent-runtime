# lk-agent-runtime 架构规范与全局开发约定 (`ARCHITECTURE.md`)

> 本文档定义 `lk-agent-runtime` 的核心架构原则、分层边界、目录规划与工程安全规范，作为后续所有 Phase 迭代与业务开发的全局唯一真相源。

---

## 1. 核心架构原则

1. **纯自研极简底座**
   - 不引入 LangGraph / LangChain / CrewAI 等重型编排框架。
   - 仅基于 `openai` (`AsyncOpenAI`)、`pydantic` / `pydantic-settings`、`fastapi`、`pyyaml`、`jinja2` 与 `uv` 构建极简、可读、可控的图编排引擎。
   - 所有核心流转逻辑（状态变更、事件发射、工具调用、熔断兜底）均为显式 Python 代码，拒绝黑盒魔法。

2. **三层彻底解耦（严格单向依赖）**
   ```text
   cli.py / server/  ──▶  domain/  ──▶  core/  ◀──  extensions/
                                          │
                                          ▼
                                       config/
   ```
   - **`core/`（稳定底座层）**：图编排引擎、统一 LLM 封装、工具与子 Agent 注册中心、YAML+Jinja2 提示词加载器、统一 SSE 事件契约、State/RuntimeContext、Checkpoint 状态持久化、零依赖可降级可观测性（`observability.py`）。**绝不导入 `domain/` 或 `extensions/` 中的任何模块。**
   - **`extensions/`（可插拔扩展层）**：`rag`、`mcp`、`memory`、`skills`、`files`。重依赖通过 `pyproject.toml` 的 `[project.optional-dependencies]` 隔离，运行时通过 `.env` 的 `ENABLED_EXTENSIONS` 动态加载。**删除 `extensions/` 下任意子目录，绝不能导致 `core/` 报 `ImportError`。**
   - **`domain/`（业务层）**：YAML+Jinja2 提示词、纯 Python 业务工具、静态 Skill、业务图编排与子 Agent。后续基于本模板创建新项目时，**95% 的改动仅限 `domain/`**。

3. **关键工程安全与可靠性约束**
   - **双重 RBAC 防越权 & `ctx` 自动隐藏**：
     - 业务工具通过 `@register_tool(roles=[...])` 注册，可声明 `ctx: RuntimeContext` 参数接收可信运行时身份。
     - 生成 OpenAI Tool JSON Schema 时，必须**自动剔除 `ctx: RuntimeContext` 参数**（不出现在 `properties` 与 `required` 中），且执行前禁止模型参数覆盖/注入 `ctx`。
     - **第一重拦截（发给 LLM 前过滤）**：`ToolRegistry.get_openai_tools(ctx)` 仅向模型暴露当前 `ctx.roles` 有权限调用的工具。
     - **第二重拦截（执行前强校验）**：`ToolRegistry.execute_tool(name, args, ctx)` 在真正调用工具函数前再次校验 `ctx.roles`，防止模型幻觉、Prompt 注入或越权直调；校验失败发射 `permission_denied` 事件并拒绝执行。
   - **防死循环与优雅收尾（`max_steps` 熔断）**：
     - `GraphEngine` 严格统计单轮执行步数 `step_count`，达到 `max_steps` 立即熔断。
     - 熔断后自动发起一次**不携带 `tools` 参数**的兜底总结请求，强制模型基于当前已采集上下文输出可读结果，并以 `max_steps_fallback` 状态优雅结束流式会话。
   - **本地优先调试**：
     - `cli.py` 直接消费引擎异步事件流（与未来 FastAPI SSE 接口共用同一 `AgentEvent` 契约）。
     - 默认以**低权限身份**（`local_guest` / `guest`）启动，内置 `/as`、`/state`、`/reload`、`/reset`、`/tools` 调试命令。

---

## 2. 完整目录规划与分阶段路线图

```text
lk-agent-runtime/
├── ARCHITECTURE.md            # [Phase 1] 全局架构规范与目录规划
├── README.md                  # [Phase 3] 快速上手、CLI 调试、Alembic 迁移、Qdrant 与容器部署手册
├── Makefile                   # [Phase 3] 常用开发、一键扩展裁剪与 Docker 编排命令
├── .dockerignore              # [Phase 3] 容器构建上下文排除规则
├── Dockerfile                 # [Phase 3] uv 多阶段构建（支持 ARG EXTRAS 按需打包、非 root、HEALTHCHECK）
├── docker-compose.yml         # [Phase 3] 默认 migrate+app 轻量编排 + rag(Qdrant) / infra(Postgres+Redis) Profile
├── pyproject.toml             # [Phase 1] uv 依赖与 optional-dependencies 隔离配置
├── .env.example               # [Phase 1] 环境变量模板
├── cli.py                     # [Phase 1] 本地交互调试终端（消费引擎事件流）
│
├── config/
│   ├── __init__.py            # [Phase 1]
│   └── settings.py            # [Phase 1] Pydantic Settings 全局配置
│
├── core/                      # [稳定底座] 零重框架依赖，禁止反向依赖 domain/extensions
│   ├── __init__.py            # [Phase 1] 核心公共导出
│   ├── events.py              # [Phase 1] 统一 SSE / 流式事件契约 (AgentEvent, EventType)
│   ├── context.py             # [Phase 1] RuntimeContext (可信隔离身份) & AgentState & PendingApproval
│   ├── registry.py            # [Phase 1] Tool & Sub-Agent 注册中心 + 双重 RBAC + 自动隐藏 ctx + 人工审批标记
│   ├── prompts.py             # [Phase 1] YAML + Jinja2 提示词加载与热重载管理器
│   ├── llm.py                 # [Phase 1] 统一 AsyncOpenAI 封装（流式/工具/无工具兜底/Mock模式）
│   ├── engine.py              # [Phase 1/2] 极简图编排引擎（节点/边/条件路由/max_steps 熔断/HITL 暂停恢复）
│   ├── checkpoint.py          # [Phase 2] 会话状态与审批记录持久化（Memory / SQLite / SQLAlchemy）
│   └── observability.py       # [Phase 2] 零依赖可降级追踪（TRACING_ENABLED=false 退化为本地日志）
│
├── extensions/                # [可插拔扩展层] 任意删除不破坏 core/
│   ├── __init__.py            # [Phase 3] 仅导出 loader 接口，严禁静态导入插件子目录
│   ├── loader.py              # [Phase 3] 按 ENABLED_EXTENSIONS 安全动态加载/启动/关闭扩展
│   ├── mcp/                   # [Phase 3] MCP Client 桥接至 core.registry（RBAC + ctx 隔离, extra: mcp）
│   ├── files/                 # [Phase 3] 附件引用 AttachmentRef、只读 SQL 表格查询 (DuckDB) 与文档解析 (extra: files)
│   ├── skills/                # [Phase 3] 渐进式披露技能目录 (before_run Hook)、load_skill 与个人动态技能隔离仓储
│   ├── memory/                # [Phase 3] ToC 长期记忆（tenant+user 隔离、before_run Top-K 限长召回、after_run 异步提取、冲突覆盖与去重）
│   └── rag/                   # [Phase 3] 混合检索管线（BM25+向量+RRF+可选Rerank，内置纯Python内存与Qdrant双模式，幂等建索引，extra: rag）
│
├── domain/                    # [业务层] 新项目 95% 改动集中于此
│   ├── __init__.py            # [Phase 1]
│   ├── prompts/
│   │   └── assistant.yaml     # [Phase 1] 示例 YAML+Jinja2 业务提示词
│   ├── tools/
│   │   ├── __init__.py        # [Phase 1]
│   │   └── sample_tools.py    # [Phase 1] 示例 Mock 业务工具（含 RBAC 校验、ctx 注入、人工审批标记）
│   ├── skills/                # [Phase 3] 静态领域 Skill 包
│   │   └── order_refund_sop/
│   │       └── SKILL.md       # [Phase 3] 示例静态 Skill（YAML Frontmatter + 完整 SOP 正文）
│   └── graphs/
│       ├── __init__.py        # [Phase 1]
│       └── sample_graph.py    # [Phase 1] 示例双节点图（intent_router -> agent_executor）
│
├── server/                    # [Phase 2] FastAPI 服务层（纯 ASGI 同会话并发锁、SSE 对话、人工审批恢复）
│   ├── __init__.py
│   ├── app.py                 # FastAPI 应用工厂与 lifespan 生命周期管理
│   ├── dependencies.py        # 应用依赖容器与身份上下文解析
│   ├── middleware.py          # 同会话并发锁纯 ASGI 中间件（支持 SSE 全生命周期持锁防冲突）
│   ├── chat.py                # SSE 流式对话接口 (/api/v1/chat) 与会话状态查询
│   ├── resume.py              # 人工审批恢复接口 (/api/v1/resume) 与待审批查询
│   └── api/
│       ├── __init__.py
│       └── files.py           # [Phase 3] 附件上传/查询/删除接口（图片仅返回 AttachmentRef，不落 Base64）
│
├── alembic.ini                # [Phase 2] Alembic 数据库迁移配置
├── alembic/                   # [Phase 2] 异步 Alembic 迁移脚本目录
│   ├── env.py
│   ├── script.py.mako
│   └── versions/
│       └── 0001_init_checkpoints.py
│
└── tests/                     # [Phase 2/3] 核心契约、RBAC 安全、熔断、审批与并发锁测试
```

---

## 3. 核心契约规范

### 3.1 `RuntimeContext` vs `AgentState`
| 对象 | 语义 | 可变性/信任边界 |
| :--- | :--- | :--- |
| `RuntimeContext` | 单次请求身份与追踪上下文（`user_id`, `roles`, `tenant_id`, `session_id`, `trace_id`） | **可信边界**：只能由网关/CLI 构造，绝不暴露给 LLM，绝不允许工具 JSON 参数覆盖。 |
| `AgentState` | 会话消息历史、图执行步数、节点共享槽位 `data`、最终输出 | **执行状态**：随图节点流转更新，可在 Phase 2 由 `Checkpoint` 持久化。 |

### 3.2 统一 SSE 事件契约 (`core/events.py`)
所有引擎输出均通过 `AgentEvent(type, data, trace_id, session_id, node, timestamp)` 表达，并通过 `event.to_sse()` 输出标准 SSE 文本：
- `run_start` / `run_end`：单轮图执行生命周期
- `node_start` / `node_end`：图节点进入/退出与耗时
- `thinking`：路由决策或中间推理提示
- `text_delta` / `text_done`：LLM 流式文本增量与最终正文
- `tool_call` / `tool_result`：工具调用请求与执行结果
- `permission_denied`：RBAC 越权拦截审计事件
- `approval_required` / `approval_resolved`：高危工具人工审批中断与审批恢复事件
- `max_steps_fallback`：达到最大步数触发无工具兜底总结事件
- `error`：可恢复或终止错误事件

### 3.3 扩展层隔离约定（强约束）
- `pyproject.toml` 将 `rag`、`mcp`、`memory`、`files` 重依赖全部置于 `[project.optional-dependencies]`。
- `extensions/loader.py` 读取 `settings.enabled_extensions_list`，使用 `importlib.import_module(f"extensions.{ext}")` 延迟加载，捕获缺失目录或缺失可选依赖并安全降级跳过，绝不让 `core/` 崩溃。
- 通过 `Makefile` 提供 `make prune-<ext>` / `make prune-all-extensions` 一键裁剪命令并自动执行 `make verify-core-isolation` 校验。

---

## 4. 阶段演进计划
- **Phase 1（已完成）**：架构文档、项目配置、`core/` 最小闭环（`events/context/registry/prompts/llm/engine`）、`config/settings.py`、`domain/` 双节点+RBAC 示例、`cli.py` 本地调试闭环。
- **Phase 2（已完成）**：`core/checkpoint.py`、`core/observability.py`（支持 `TRACING_ENABLED=false` 退化为本地日志）、引擎 HITL 暂停/恢复、FastAPI `server/`（SSE `chat.py`、人工审批 `resume.py`、同会话并发锁纯 ASGI 中间件）、以及 `alembic` 数据库迁移初始化。
- **Phase 3（已完成）**：`extensions/loader.py` 动态加载机制、`Makefile` 一键裁剪命令、`README.md`，以及全部 5 个可插拔扩展（`mcp`、`files` + `server/api/files.py`、`skills` + `domain/skills/`、`memory`、`rag`）及其单元测试。
