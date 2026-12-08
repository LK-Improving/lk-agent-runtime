# lk-agent-runtime 项目代理规则

## 项目事实

- 技术栈：Python 3.13（`>=3.13,<3.14`，`uv` + `hatchling`）、FastAPI、Pydantic v2、LangGraph、PostgreSQL 17；可选 RAG（`pymilvus`）、Langfuse。
- 入口与主要目录：`apps/api` 与 `apps/worker`（薄入口）、`packages/agent_runtime/`（底座核心）、`domains/`（业务扩展隔离区：`assistant`、`knowledge`、`ticket_demo`）、`config/`、`migrations/`、`tests/`；容器编排和镜像构建使用根目录的 `docker-compose.yml` 与 `Dockerfile`。
- 架构与契约事实源：`.agents/repowiki.md`、`.agents/docs/API.md`、`.agents/docs/DATABASE.md`。

## 常用命令

- 安装依赖：`uv sync --group dev`（启用 RAG 时追加 `--extra rag`）
- 一键启动本地核心服务：`docker compose up -d`（使用独立迁移服务；前置配置见 README）
- 仅启动本地 PostgreSQL：`docker compose up -d postgres`
- 显式初始化数据库：`uv run python -m agent_runtime.bootstrap.migrate` 与 `uv run python -m agent_runtime.bootstrap.checkpoints`（可选 RAG：`uv run python -m agent_runtime.bootstrap.migrate_retrieval`）
- 本地启动服务：`uv run python -m apps.api`、`uv run python -m apps.worker`
- 测试：`uv run pytest -m "not integration and not rag"`（真实 PG 集成测试需设置专用隔离库 `AGENT_RUNTIME_DUAL_BUSINESS_TEST_DSN` 后运行 `uv run pytest -m integration`）
- Lint / 类型检查：`uv run ruff check .`、`uv run mypy`

## 最小上下文

- 先读取目标文件、直接调用处、关联测试与对应规则。
- 跨模块、装配、接口、数据或架构变更前读取 `.agents/repowiki.md`；按需查阅 `.agents/docs/API.md`、`.agents/docs/DATABASE.md`。
- 保留现有未提交改动，只修改任务范围内文件。

## 规则路由

- 修改 `packages/agent_runtime/**`、`apps/**`、`domains/**` 或 `config/**` 时：读取 `.agents/rules/python-backend.md`。
- 修改 `packages/agent_runtime/bootstrap/api.py`、`packages/agent_runtime/bootstrap/auth.py` 或 `packages/agent_runtime/contracts/**` 中接口契约时：读取 `.agents/rules/api-contract.md`。

## 核心架构红线

- **API 与 Worker 隔离**：API 仅负责鉴权、准入、请求转发与 SSE 回放，禁止创建或执行 LangGraph；Worker 从 PostgreSQL 领取 `queued` run 执行。
- **业务与底座解耦**：业务工具、提示词、守卫与完成校验器放在 `domains/<biz>/` 与 `config/`，通过 `AgentPlugin` 挂载；`packages/agent_runtime/` 不按具体业务 `agent_id` 硬编码分支。
- **统一收口与服务端鉴权**：所有模型调用走统一模型网关，所有工具派发走统一执行器；`tenant/user/application` 范围仅取自服务端鉴权 `Principal`，每次读取、产物分页、SSE、审批、核对与评测必须复查权限。
- **写操作与并发一致性**：写操作必须具备精确审批、稳定 `operation/idempotency` 身份与持久回执；`unknown` 状态先核对不盲目重放，不因取消/超时释放业务 `action guard`。跨 `session/run/operation` 事务按 `session -> run -> operation/approval` 加锁并以唯一约束/CAS 保幂等；不持数据库锁调用模型、外部工具或 Judge。
- **提交与流式边界**：checkpoint 不等于成功提交，成功 turn、revision、commit、结果与终态事件须同事务提交；SSE 事件先持久化再推送，首个公开 delta 持久化后禁止自动重生成。
- **可选能力隔离**：RAG/Milvus、Langfuse 与未验证模型提供商均按配置显式启用，未启用时不连接、不探针、不混入核心就绪条件；禁止自填未实测的能力证据。

## 文档与版本控制约定

- 项目治理与架构文档（`AGENTS.md`、`CLAUDE.md`、`.agents/repowiki.md`、`.agents/rules/`、`.agents/docs/`）随模板仓纳入 Git 跟踪，随代码变更同步维护。
- 本地历史设计稿（如根目录 `2026-10-24-19-21-Agent-Harness工程基座架构方案.md`）、本地凭据（`.env`）、运行产物（`.runtime/`）与个人草稿仅保留本地，不暂存、不提交；提交前检查暂存区，不使用 `git add .`。

## 交付与验证

- 新增/修改注释、docstring 与工程说明使用中文；标识符、协议字段与错误码使用清晰英文。
- 改动后运行与变更范围直接相关的最小检查（见「常用命令」）；幂等、锁序、事务提交与写操作审批/核对需结合真实 PostgreSQL 集成测试验证，不以 mock 替代端到端结论。
- 最终说明改动内容、实际验证结果与未验证风险；禁止声称未运行的测试或构建已通过。
