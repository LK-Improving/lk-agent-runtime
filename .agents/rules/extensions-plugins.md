# 可插拔扩展插件规范

在修改 `extensions/**` 时读取本规则。

## 隔离与动态加载约定

- `extensions/__init__.py` 严禁静态导入具体插件子目录（`mcp`、`files`、`skills`、`memory`、`rag`），确保删除任意目录绝不导致 `core/`、`cli.py` 或 `server/app.py` 报 `ImportError`。
- 所有重型可选依赖（如 `mcp`、`duckdb`、`pypdf`、`python-docx`、`openpyxl`、`qdrant-client`、`redis`）必须隔离在 `pyproject.toml` 的 `[project.optional-dependencies]`，并在插件内通过 `importlib.import_module` 延迟导入；缺依赖时抛出明确的 `ModuleNotFoundError` 子类或按开关优雅降级，不阻断主服务启动。
- 插件专属环境变量在各自插件的 `Config.from_env()` 中独立解析，不向 `config/settings.py` 扩散。
- 每个插件提供标准入口：`EXTENSION_NAME`、`EXTENSION_VERSION`、`setup(ext_ctx)`，以及按需提供 `async def startup(ext_ctx)` 与 `async def shutdown(ext_ctx)`；卸载时必须回收连接、移除已注册的 `before_run`/`after_run` 钩子并注销工具。

## 各插件关键安全与边界约束

- **`extensions/mcp`**：外部 MCP 工具默认最小权限 `roles=["admin"]`，通过 `register_dynamic_tool` 自动剔除外部 Schema 中的 `ctx`，转发调用远端 MCP 时绝不泄露内部 `RuntimeContext`。
- **`extensions/files`**：
  - `query_table` 仅允许单条只读 SQL（`SELECT`/`WITH`），拦截 DML/DDL、分号多语句及文件读取函数；DuckDB 加载单表 `data` 后立即锁定 `enable_external_access = false`，并强制执行行数硬上限与总字符截断。
  - 图片与文件仅通过 `AttachmentRef`（`storage_uri="attachment://<id>"`）进入 State，严禁存储或返回 Base64。
- **`extensions/skills`**：遵循渐进式披露——`before_run` Hook 仅注入名称与一句话简介，完整 `SKILL.md` 仅由 `load_skill` 按需读取；`skill_name` 必须经白名单正则与 `Path.resolve().is_relative_to()` 双重防路径穿越校验；个人动态技能按 `tenant_id + user_id` 严格隔离。
- **`extensions/memory`**：所有读写必须强校验非空 `tenant_id + user_id`；`before_run` 召回同时限制 Top-K 条数与总字数上限；`after_run` 必须通过后台异步 Task 非阻塞抽取，支持内容去重与同 `memory_key` 冲突覆盖，并在 `shutdown()` 时刷盘；`recall_user_memory` 自动隐藏 `ctx` 且不暴露 `user_id`/`tenant_id` 入参。
- **`extensions/rag`**：默认纯 Python 零重依赖（BM25 + 向量 + RRF + 可选 Rerank）；强制在底层检索器与管线层双重按 `ctx.tenant_id + ctx.roles` 过滤（即使 `admin` 亦不可跨租户）；Qdrant Collection 及 `tenant_id`/`allowed_roles` Payload 索引通过 `qdrant-client` 幂等初始化，不入 Alembic；`search_knowledge_base` 自动隐藏 `ctx` 并受 `top_k` 与总字数上限约束。

## 验证清单

- 不安装任何可选重依赖的情况下，对应插件单测必须全绿（对可选 SDK 使用 Mock 验证降级与 Filter 逻辑）。
- 同步核对 `Makefile` 对应 `prune-<ext>` 裁剪命令是否能完整清理插件目录、单测及关联路由。
- 验证命令见 `AGENTS.md`「常用命令」。
