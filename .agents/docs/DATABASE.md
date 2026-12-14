# 数据存储与迁移规范 (`.agents/docs/DATABASE.md`)

> 本文档为 `lk-agent-runtime` 关系型表结构、Alembic 迁移边界、扩展独立存储及向量索引归属的唯一文档来源。

## 1. 核心关系型存储（SQLAlchemy 2.0 + Alembic）

- **ORM 定义**：`core/checkpoint.py`（`Base`、`CheckpointORM`、`ApprovalORM`）。
- **连接配置**：`config/settings.py` 的 `DATABASE_URL` → `resolved_database_url`：
  - 默认开发库：`sqlite+aiosqlite:///./data/agent_checkpoints.db`（连接时自动开启 `PRAGMA foreign_keys=ON`）。
  - 生产推荐：`postgresql+asyncpg://...`（需安装 `--extra postgres`）；标准 `postgresql://` / `postgres://` 与 `sqlite:///` 前缀会被自动规范化为异步驱动。
- **迁移目录**：`alembic.ini`、`alembic/env.py`、`alembic/versions/0001_init_checkpoints.py`（当前 `head`：`0001_init_checkpoints`）。

### 1.1 `agent_checkpoints`

| 列名 | 类型 | 约束 / 索引 | 说明 |
| --- | --- | --- | --- |
| `checkpoint_id` | `String(64)` | PK | 快照唯一 ID（`ckpt_<hex>`） |
| `parent_checkpoint_id` | `String(64)` | Nullable, Index | 上一条快照 ID，形成状态链 |
| `session_id` | `String(128)` | Not Null, Index | 会话 ID |
| `graph_name` | `String(128)` | Not Null | 图名称 |
| `user_id` | `String(128)` | Not Null, Index | 触发用户 ID |
| `tenant_id` | `String(128)` | Not Null, Default `'default'` | 租户 ID |
| `status` | `String(32)` | Not Null, Index | `awaiting_approval` / `completed` / `max_steps_fallback` / `error` |
| `step_count` | `Integer` | Not Null, Default `0` | 本轮执行步数 |
| `state_json` | `Text` | Not Null | `AgentState` 序列化 JSON（严禁含图片 Base64） |
| `metadata_json` | `Text` | Not Null, Default `'{}'` | 附加元数据 JSON |
| `created_at` | `DateTime(timezone=True)` | Not Null, Index | UTC 创建时间 |

### 1.2 `agent_approvals`

| 列名 | 类型 | 约束 / 索引 | 说明 |
| --- | --- | --- | --- |
| `approval_id` | `String(64)` | PK | 审批单号（`appr_<hex>`） |
| `session_id` | `String(128)` | Not Null, Index | 会话 ID |
| `checkpoint_id` | `String(64)` | FK → `agent_checkpoints.checkpoint_id` (`ON DELETE CASCADE`), Index | 关联中断快照 |
| `tool_call_id` | `String(128)` | Not Null | 对应 LLM `tool_call_id` |
| `tool_name` | `String(128)` | Not Null | 挂起工具名 |
| `arguments_json` | `Text` | Not Null, Default `'{}'` | 原始入参 JSON |
| `requested_by` | `String(128)` | Not Null | 发起用户 ID |
| `required_roles_json` | `Text` | Not Null, Default `'[]'` | 允许审批的角色列表 JSON |
| `status` | `String(32)` | Not Null, Default `'pending'`, Index | `pending` / `approved` / `rejected` / `expired` |
| `reviewer_id` | `String(128)` | Nullable | 审批人 ID |
| `review_comment` | `Text` | Nullable | 审批意见/拒绝原因 |
| `created_at` | `DateTime(timezone=True)` | Not Null, Index | UTC 创建时间 |
| `resolved_at` | `DateTime(timezone=True)` | Nullable | UTC 处理时间 |

---

## 2. 扩展层独立存储（不纳入核心 Alembic，确保可一键裁剪）

| 扩展 | 默认路径 / 后端 | 表 / 索引结构 | 隔离键 |
| --- | --- | --- | --- |
| `extensions/files` | 本地沙箱目录 `data/uploads/` | `<attachment_id><ext>` + `<attachment_id>.meta.json` | `owner_tenant_id` + `owner_user_id` + `allowed_roles` |
| `extensions/skills` | `data/personal_skills.db`（`sqlite3`）或内存 | `personal_skills`（PK: `tenant_id, user_id, name`） | `tenant_id` + `user_id` |
| `extensions/memory` | `data/user_memories.db`（`sqlite3`）或内存 | `user_memories`（索引：`scope_active`, `scope_hash`；含 `is_active`, `superseded_by`） | `tenant_id` + `user_id` |
| `extensions/rag` | 纯 Python 内存，或 Qdrant（远程 `QDRANT_URL` / 本地 `QDRANT_PATH`） | Collection + 幂等 `KEYWORD` Payload 索引：`tenant_id`、`allowed_roles` | `tenant_id` + `allowed_roles` |

> **边界原则**：Qdrant Collection 与 Payload 索引由 `extensions/rag/engines.py` 的 `QdrantRetriever.ensure_collection_and_indexes()` 幂等管理，严禁写入 Alembic。
