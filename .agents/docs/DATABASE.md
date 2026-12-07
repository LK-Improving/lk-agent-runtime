# lk-agent-runtime 数据库与迁移文档

> 事实来源：`deploy/compose.core.yaml`、`migrations/0001_core.sql`、`migrations/rag/0001_rag.sql`、`packages/agent_runtime/bootstrap/migrate.py`、`packages/agent_runtime/bootstrap/migrate_retrieval.py`、`packages/agent_runtime/bootstrap/checkpoints.py`。

## 1. 数据库实例与连接

- **引擎**：PostgreSQL 17。
- **本地开发容器**：`deploy/compose.core.yaml`（项目名 `agent-runtime-core`，数据库/用户均为 `agent_runtime`，监听 `127.0.0.1:15435`，密码取自 `.env` 中的 `AGENT_RUNTIME_CORE_PG_PASSWORD`）。
- **应用连接配置**：统一读取 `AGENT_RUNTIME_DATABASE_DSN`（见 `.env.example`）；不会自动回退到测试 DSN，也不会由 Compose 密码自动拼接。

## 2. Schema 划分

本项目在同一 PostgreSQL 实例下通过三个独立 Schema 隔离职责，彼此不共享跨组件事务：

| Schema | 迁移/初始化来源 | 并发锁 / 隔离机制 | 适用范围 |
| --- | --- | --- | --- |
| `runtime` | `migrations/0001_core.sql`（CLI：`agent_runtime.bootstrap.migrate`） | `pg_advisory_xact_lock(184031, 1)`，版本表 `runtime.schema_versions` | 核心运行治理（必选） |
| `runtime_checkpoint` | LangGraph `AsyncPostgresSaver.setup()`（CLI：`agent_runtime.bootstrap.checkpoints`） | 连接选项 `-c search_path=runtime_checkpoint -c statement_timeout=5000` | LangGraph 状态持久化（必选） |
| `runtime_rag` | `migrations/rag/0001_rag.sql`（CLI：`agent_runtime.bootstrap.migrate_retrieval`） | `pg_advisory_xact_lock(184031, 7)`，版本表 `runtime_rag.schema_versions` | 检索模型账本与知识入库/快照/清理（可选 RAG） |

## 3. 核心表清单（`runtime` Schema，32 张表）

- **版本与准入**：`schema_versions`、`tenant_admission`、`request_windows`、`read_windows`、`sse_connections`
- **发布与评测**：`releases`、`active_releases`、`evaluation_contexts`、`evaluation_revocations`
- **会话与运行**：`sessions`、`runs`、`events`、`commits`、`turns`、`cancel_requests`、`answer_drafts`、`extension_decisions`
- **Worker 与审计**：`worker_registration`、`terminated_workers`、`audit`
- **工具、审批与核对**：`operations`、`approvals`、`business_action_guards`、`tool_attempts`、`reconciliation_records`、`read_operations`、`model_calls`
- **产物、摘要与清理**：`artifacts`、`artifact_deletion_requests`、`summary_candidates`、`session_summaries`、`cleanup_jobs`

## 4. 可选 RAG 表清单（`runtime_rag` Schema，24 张表）

- **版本与检索模型账本**：`schema_versions`、`model_contexts`、`model_calls`
- **知识库与文档入库**：`knowledge_bases`、`knowledge_grants`、`documents`、`ingestion_jobs`、`document_versions`、`chunks`
- **索引与快照**：`index_jobs`、`generation_members`、`knowledge_snapshots`、`snapshot_members`、`active_snapshots`、`index_audit`
- **权限与检索审计**：`knowledge_read_grants`、`document_access`、`document_read_grants`、`retrieval_requests`、`retrieval_stages`
- **保留与清理**：`cleanup_jobs`、`cleanup_steps`、`retention_holds`、`source_releases`

## 5. 变更与迁移约束

- API 与 Worker 启动时禁止自动执行迁移或 `AsyncPostgresSaver.setup()`；所有 Schema 初始化必须通过 `AGENTS.md`「常用命令」中的独立 CLI 显式运行。
- 存量旧库升级：`migrate.py`、`migrate_retrieval.py` 与 `checkpoints.py` 在目标 `runtime*` Schema 尚不存在且检测到旧版 `harness*` Schema 时，会在事务锁内自动执行 `ALTER SCHEMA ... RENAME TO ...`、重建触发器函数体中的 Schema 引用，并迁移 `runtime_checkpoint` 中的 `thread_id`（`harness-` -> `runtime-`）；若新旧 Schema 同时存在则快速失败阻断。
- `migrate.py` 与 `migrate_retrieval.py` 会严格校验 `schema_versions` 列表；新增迁移文件时需同步更新对应 CLI 中的版本元组与允许版本校验。
- 业务表与 `runtime_checkpoint` 分属不同组件，修改状态提交或恢复逻辑时不得假设二者在单事务内原子一致。
