# Python 后端与分层约束规则

修改 `packages/agent_runtime/**`、`apps/**`、`domains/**` 或 `config/**` 时读取本规则。

## 项目约定

- 运行时与类型：Python 3.13（`>=3.13,<3.14`），`packages/agent_runtime` 强制 `mypy --strict`；代码风格遵循 `ruff`（行宽 100，规则集 `E, F, I, UP, B, ASYNC`）。
- 契约模型：配置与边界 DTO 继承 `agent_runtime.contracts.specs.Contract`（`extra="forbid", frozen=True`），标识符使用 `Identifier`、正整数上限使用 `PositiveLimit`。
- 显式装配与无副作用：模块导入及服务启动不得自动执行数据库迁移、不得自动启动 Worker、不得连接未启用的外部服务（如 RAG、Milvus、Langfuse 或未提供可信能力证据的模型提供商）。

## 分层与边界

- `apps/`：仅作薄启动入口，不承载业务逻辑或装配细节。
- `domains/`：业务扩展隔离区；新业务在 `domains/<biz>/` 下通过 `AgentPlugin` 声明专属 `agent_id`、配置、提示词、读写工具、守卫与校验器，禁止将业务分支写入 `packages/agent_runtime/` 核心。
- `packages/agent_runtime/contracts/`：仅定义契约模型、`AgentPlugin` 纯契约、错误类型与端口 `Protocol`，禁止读取环境变量/配置文件或依赖 `runtime`/`tools`/适配器与供应商 SDK。
- `packages/agent_runtime/bootstrap/`：唯一组合根与 CLI 入口；`bootstrap/shared.py` 与 `bootstrap/versioning.py` 供 API 与 Worker 共用，不得构造 `AgentEngine` 或执行组件；`bootstrap/execution.py` 仅由 Worker 与受控恢复使用；`bootstrap/api.py` 禁止创建或执行 LangGraph。
- `packages/agent_runtime/graphs/` 与 `tools/`：有界执行模板不得绕过工具运行时直接写数据库或调用外部业务系统；写操作必须遵守审批、幂等与核对边界（`WriteLedger`）。
- `packages/agent_runtime/adapters/`：封装 PostgreSQL、Milvus、HTTP 模型网关、JWT/开发认证与 Langfuse 等外部 I/O，通过端口对接上层。

## 安全与凭据

- 密钥、Token 与数据库 DSN 必须使用 `pydantic.SecretStr` 承载，禁止输出到日志、异常响应、Run Manifest 或版本控制文件。
- 业务配置与插件通过 `.env`（参见 `.env.example`，如 `AGENT_RUNTIME_AGENT_PROFILE` / `AGENT_RUNTIME_AGENT_PROFILES`、`AGENT_RUNTIME_PLUGIN_MODULES`）和 `config/agents/{profile}.json` 显式选择；`AGENT_RUNTIME_DATABASE_DSN` 不得静默回退到测试库。
- 禁止在未实测验证时自填模型或检索能力证据文件。

## 验证

- 改动后至少运行与变更范围相关的 `ruff` 与 `mypy` 检查；验证命令见 `AGENTS.md`「常用命令」。
