# lk-agent-runtime 数据库与迁移文档

> 事实来源：`docker-compose.yml`、`migrations/0001_core.sql`、`migrations/rag/0001_rag.sql`、`migrations/user_memory/0001_user_memory.sql`、`packages/agent_runtime/bootstrap/migrate.py`、`packages/agent_runtime/bootstrap/migrate_retrieval.py`、`packages/agent_runtime/bootstrap/migrate_user_memory.py`、`packages/agent_runtime/bootstrap/checkpoints.py`。

## 1. 数据库实例与连接

- **引擎**：PostgreSQL 17。
- **本地开发容器**：`docker-compose.yml`（项目名 `agent-runtime-core`，数据库/用户均为 `agent_runtime`，监听 `127.0.0.1:15435`，密码取自 `.env` 中的 `AGENT_RUNTIME_CORE_PG_PASSWORD`）。
- **完整本地 Compose**：根目录执行 `docker compose up -d`。迁移、API、Worker 都使用容器内地址 `postgres:5432`，并通过 libpq 的 `PGPASSWORD` 接收同一密码，无需在 `.env` 中重复写连接串或编码密码。项目名和卷名不变，可复用之前创建的 `agent-runtime-core_core_postgres` 数据卷。
- **宿主机手动启动**：在 `.env` 中填写 `AGENT_RUNTIME_DATABASE_DSN`，连接本地专用数据库（使用容器时连接 `127.0.0.1:15435`）；不会自动回退到测试 DSN。

## 2. Schema 划分

本项目在同一 PostgreSQL 实例下通过四个独立 Schema 隔离职责，彼此不共享跨组件事务：

| Schema | 迁移/初始化来源 | 并发锁 / 隔离机制 | 适用范围 |
| --- | --- | --- | --- |
| `runtime` | `migrations/0001_core.sql`（CLI：`agent_runtime.bootstrap.migrate`） | `pg_advisory_xact_lock(184031, 1)`，版本表 `runtime.schema_versions` | 核心运行治理（必选） |
| `runtime_checkpoint` | LangGraph `AsyncPostgresSaver.setup()`（CLI：`agent_runtime.bootstrap.checkpoints`） | 连接选项 `-c search_path=runtime_checkpoint -c statement_timeout=5000` | LangGraph 状态持久化（必选） |
| `runtime_rag` | `migrations/rag/0001_rag.sql`（CLI：`agent_runtime.bootstrap.migrate_retrieval`） | `pg_advisory_xact_lock(184031, 7)`，版本表 `runtime_rag.schema_versions` | 检索模型账本与知识入库/快照/清理（可选 RAG） |
| `runtime_user_memory` | `migrations/user_memory/0001_user_memory.sql`（CLI：`agent_runtime.bootstrap.migrate_user_memory`） | `pg_advisory_xact_lock(184031, 8)`，版本表 `runtime_user_memory.schema_versions` | 结构化用户档案、提议与 run 内冻结快照（可选用户长期记忆） |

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

## 5. 可选用户长期记忆表清单（`runtime_user_memory` Schema，4 张表）

- **版本表**：`schema_versions`（独立于 `runtime.schema_versions`，不改动核心版本门禁）
- **结构化档案**：`user_memory_items`（按 `tenant_id + subject_id + application_id` 隔离，含 `(scope, idempotency_key)` 唯一约束与活跃 `item_key` 部分唯一索引；删除即置空 `text` 并写入 `deleted_at`/`purged_at`）
- **模型提议**：`user_memory_proposals`（含 `(run_id, logical_call_id)` 唯一约束和 `request_fingerprint`；拒绝、过期或授权会话清理后置空 `text`，指纹仍用于同一逻辑调用的重放校验）
- **run 内冻结快照**：`run_user_memory_snapshots`（`run_id` 主键引用 `runtime.runs(run_id)`；触发器 `protect_snapshot_content` 禁止 `DELETE` 与非授权 `UPDATE`，仅允许授权 `PostgresRetention` 会话清理通过 `runtime.cleanup_job` 将 `payload` 置为 `NULL` 并记录 `purged_at`）

## 6. 变更与迁移约束

- API 与 Worker 不执行迁移或 `AsyncPostgresSaver.setup()`。完整本地 Compose 先等待数据库就绪，再由一次性 `migrate` 服务依次调用核心迁移和 Checkpoint CLI；任一步失败都不启动依赖它的应用服务。只启动数据库可运行 `docker compose up -d postgres`，此时由操作者显式调用 CLI；可选检索迁移（`migrate_retrieval`）与用户长期记忆迁移（`migrate_user_memory`）均不在核心 Compose 启动流程中。
- 存量旧库升级：`migrate.py`、`migrate_retrieval.py` 与 `checkpoints.py` 在目标 `runtime*` Schema 尚不存在且检测到旧版 `harness*` Schema 时，会在事务锁内自动执行 `ALTER SCHEMA ... RENAME TO ...`、重建触发器函数体中的 Schema 引用，并迁移 `runtime_checkpoint` 中的 `thread_id`（`harness-` -> `runtime-`）；若新旧 Schema 同时存在则快速失败阻断。
- `migrate.py`、`migrate_retrieval.py` 与 `migrate_user_memory.py` 会严格校验各自 `schema_versions` 列表；新增迁移文件时需同步更新对应 CLI 中的版本元组与允许版本校验。
- 业务表与 `runtime_checkpoint` 分属不同组件，修改状态提交或恢复逻辑时不得假设二者在单事务内原子一致。
