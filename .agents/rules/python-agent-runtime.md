# Python Agent 内核与业务层规范

在修改 `core/**`、`config/**`、`domain/**`、`cli.py` 或 `tests/**` 时读取本规则。

## 架构与依赖边界

- 保持纯自研极简底座，禁止引入 LangGraph、LangChain、CrewAI 等重型编排框架。
- 严格遵守单向依赖：`core/` 绝不导入 `domain/` 或 `extensions/` 中的任何模块；`config/settings.py` 仅保留核心配置，不混入单个扩展插件的专属字段。
- 业务改动优先收敛在 `domain/`（提示词 YAML+Jinja2、业务工具、静态 Skill、业务图），不轻易改动稳定内核契约。

## 安全与可靠性约束

- **双重 RBAC 与 `ctx` 自动隐藏**：
  - 业务工具通过 `@register_tool(roles=[...])` 注册；生成 OpenAI Tool Schema 时必须自动剔除 `ctx: RuntimeContext` 参数（`properties` 与 `required` 均不可出现）。
  - 执行前强制经 `ToolRegistry.get_openai_tools(ctx)`（发给 LLM 前过滤）与 `ToolRegistry.execute_tool(...)`（执行前强校验并剥离入参伪造的 `ctx`，由内核注入只读 `RuntimeContext`）。
  - 高危写操作需标记 `requires_approval=True`，恢复审批时在引擎层再次校验审批人角色。
- **防死循环与优雅收尾**：
  - 图引擎必须维持 `max_steps` 熔断；触发熔断后的兜底总结请求必须显式传 `tools=None`（且普通请求在无可用工具时禁止传空列表 `tools=[]`）。
- **可观测性可降级**：`core/observability.py` 在 `TRACING_ENABLED=false` 或可选外部 SDK 缺失时，必须退化为本地结构化日志，绝不因缺依赖崩溃。
- **本地优先调试**：`cli.py` 默认以低权限身份（`local_guest` / `guest`）启动，保持 `/as`、`/tools`、`/approve`、`/reject`、`/state`、`/reload`、`/reset` 调试能力可用。

## 代码风格与测试约定

- 遵循 Python 3.11+ 类型注解（`from __future__ import annotations`、`StrEnum`、`datetime.UTC`）与 `pyproject.toml` 中的 `ruff` 规则（`E, F, I, UP, B, SIM`，行宽 100）。
- 单元测试不得污染全局单例 `core.registry.registry`，每个用例构造独立的 `ToolRegistry()`，使用 `tmp_path` 或内存后端确保无外部服务依赖即可通过。
- 提示词存放于 `domain/prompts/*.yaml`（YAML + Jinja2），支持运行时 `/reload` 热重载。

## 验证清单

- 确认独立子进程 `import core` 后 `sys.modules` 不含 `extensions` 或 `domain`。
- 覆盖双重 RBAC（含伪造 `ctx` 攻击）、`max_steps` 无工具兜底与 HITL 暂停/恢复回归路径。
- 验证命令见 `AGENTS.md`「常用命令」。
