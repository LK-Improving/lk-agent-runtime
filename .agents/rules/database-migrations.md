# 数据库与迁移规范

在修改 `core/checkpoint.py` 或 `alembic/**` 时读取本规则。

## 项目约定

- 关系型表结构与存储边界文档：`.agents/docs/DATABASE.md`。
- ORM 基类与迁移元数据：`core/checkpoint.py` 导出 `Base`，`alembic/env.py` 将其绑定为 `target_metadata` 并动态读取 `config/settings.py` 的 `resolved_database_url`。
- `alembic.ini` 必须保持纯 ASCII 字符（不含中文注释），避免 Windows GBK 区域设置下 `configparser` 解码报错。

## 约束

- **ORM 与迁移强同步**：任何对 `CheckpointORM` 或 `ApprovalORM` 列、约束或索引的变更，必须配套新增或更新 Alembic 迁移脚本，并同时实现可回滚的 `upgrade()` 与 `downgrade()`。
- **双库方言兼容（SQLite + PostgreSQL）**：
  - 迁移脚本仅使用 SQLAlchemy 跨方言通用类型（避免硬编码 SQLite 或 Postgres 专有 DDL），SQLite 下启用 `render_as_batch=True`。
  - `alembic/env.py` 写入 `sqlalchemy.url` 时必须转义 `%` 为 `%%`（防止含 URL 编码密码的 PostgreSQL 连接串触发插值异常）。
- **防并发迁移冲突**：禁止在应用多 worker 启动路径中硬编码 `alembic upgrade head`；容器化部署默认 `AUTO_MIGRATE=false`，由独立 `migrate` 服务先行完成迁移。
- **存储职责隔离**：Qdrant Collection 及 Payload 索引由 `extensions/rag` 幂等管理，扩展层的独立 SQLite 存储由各扩展自行管理，均不写入核心 Alembic 迁移。

## 验证清单

- 变更 ORM 或迁移脚本后，必须验证 SQLite `upgrade head` → `check`（无漂移）→ `downgrade` → `upgrade head`，以及 PostgreSQL `DATABASE_URL` 离线 SQL 生成无报错。
- 验证命令见 `AGENTS.md`「常用命令」。
