"""显式安装可选检索模型账本；无导入时副作用，不随core迁移自动运行。"""

from pathlib import Path
from typing import Any

from psycopg import AsyncConnection

from agent_runtime.bootstrap.event_loop import run
from agent_runtime.bootstrap.providers import model_values

_PROTECT_CHUNK_REDACTION_SQL = """
CREATE OR REPLACE FUNCTION runtime_rag.protect_chunk_redaction() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.body IS NOT NULL AND NEW.body IS NULL AND NEW.purged_at IS NOT NULL
       AND (to_jsonb(OLD) - ARRAY['body','purged_at']) = (to_jsonb(NEW) - ARRAY['body','purged_at'])
       AND EXISTS(SELECT 1 FROM runtime_rag.ingestion_jobs j JOIN runtime_rag.documents d
           USING(tenant_id,application_id,knowledge_base_id,document_id)
           WHERE j.version_id=OLD.version_id AND d.revoked_at IS NOT NULL) THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION 'immutable chunk except revoked body redaction';
END;
$$;
"""


async def _upgrade_legacy_rag_schema(conn: AsyncConnection[Any]) -> None:
    """将存量旧版 harness_rag Schema 原地平滑升级为 runtime_rag，并更新触发器函数体。"""
    rows = await (
        await conn.execute(
            "SELECT nspname FROM pg_namespace WHERE nspname IN ('harness_rag', 'runtime_rag')"
        )
    ).fetchall()
    existing = {row[0] for row in rows}
    if "harness_rag" not in existing:
        return
    if "runtime_rag" in existing:
        raise ValueError("同时存在旧版 harness_rag 与新版 runtime_rag Schema，请先人工核对并清理后再迁移")
    core_row = await (
        await conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'runtime'")
    ).fetchone()
    if core_row is None:
        raise ValueError("请先运行 core 迁移将 harness 升级为 runtime，再执行检索迁移")
    legacy_versions = await (
        await conn.execute("SELECT to_regclass('harness_rag.schema_versions')")
    ).fetchone()
    if legacy_versions is None or legacy_versions[0] is None:
        raise ValueError("检测到不完整的旧版 harness_rag Schema，请先人工确认后再迁移")
    rows = await (
        await conn.execute("SELECT version FROM harness_rag.schema_versions ORDER BY version")
    ).fetchall()
    if [row[0] for row in rows] not in ([], [1]):
        raise ValueError("可选检索迁移版本不匹配")
    await conn.execute("ALTER SCHEMA harness_rag RENAME TO runtime_rag")
    await conn.execute(_PROTECT_CHUNK_REDACTION_SQL, prepare=False)


async def migrate_retrieval(root: Path) -> None:
    dsn = model_values(root).get("AGENT_RUNTIME_DATABASE_DSN", "")
    if not dsn:
        raise ValueError("可选检索迁移需要本项目AGENT_RUNTIME_DATABASE_DSN")
    async with await AsyncConnection.connect(
        dsn, connect_timeout=5
    ) as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(184031,7)")
            await _upgrade_legacy_rag_schema(conn)
            exists = await (await conn.execute(
                "SELECT to_regclass('runtime_rag.schema_versions')"
            )).fetchone()
            if exists is not None and exists[0] is not None:
                rows = await (await conn.execute(
                    "SELECT version FROM runtime_rag.schema_versions ORDER BY version"
                )).fetchall()
                versions = [row[0] for row in rows]
                if versions not in ([], [1]):
                    raise ValueError("可选检索迁移版本不匹配")
            else:
                versions = []
            for version, filename in ((1, "0001_rag.sql"),):
                if version not in versions:
                    await conn.execute(
                        (root / "migrations/rag" / filename).read_text("utf-8"), prepare=False,
                    )


if __name__ == "__main__":
    run(migrate_retrieval(Path.cwd().resolve()))
