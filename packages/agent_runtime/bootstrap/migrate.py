"""显式安装本项目业务迁移；不会自动执行或修改官方 saver。"""

from pathlib import Path
from typing import Any

from psycopg import AsyncConnection

from agent_runtime.bootstrap.event_loop import run
from agent_runtime.bootstrap.server import load_server_settings

_PROTECT_ARTIFACT_CONTENT_SQL = """
CREATE OR REPLACE FUNCTION runtime.protect_artifact_content() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(NEW)-ARRAY['revoked_at','purged_at','body']) IS DISTINCT FROM
       (to_jsonb(OLD)-ARRAY['revoked_at','purged_at','body'])
       OR (OLD.revoked_at IS NOT NULL AND NEW.revoked_at IS DISTINCT FROM OLD.revoked_at)
       OR (OLD.purged_at IS NOT NULL AND NEW IS DISTINCT FROM OLD) THEN
        RAISE EXCEPTION 'artifact content is immutable';
    END IF;
    IF NEW.body IS DISTINCT FROM OLD.body OR NEW.purged_at IS DISTINCT FROM OLD.purged_at THEN
        IF NEW.body IS NOT NULL OR NEW.purged_at IS NULL OR NOT EXISTS (
            SELECT 1 FROM runtime.cleanup_jobs j WHERE j.job_id=current_setting('runtime.cleanup_job',true)
              AND j.session_id=OLD.session_id AND j.state='running' AND j.phase='payloads'
              AND (j.kind='session' OR (j.kind='artifact' AND j.request->>'artifact_ref'=OLD.artifact_ref))
        ) THEN
            RAISE EXCEPTION 'authorized cleanup required';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;
"""


async def _upgrade_legacy_core_schema(conn: AsyncConnection[Any]) -> None:
    """将存量旧版 harness Schema 原地平滑升级为 runtime，并更新函数体内部 Schema 引用。"""
    rows = await (
        await conn.execute(
            "SELECT nspname FROM pg_namespace WHERE nspname IN ('harness', 'runtime')"
        )
    ).fetchall()
    existing = {row[0] for row in rows}
    if "harness" not in existing:
        return
    if "runtime" in existing:
        raise ValueError("同时存在旧版 harness 与新版 runtime Schema，请先人工核对并清理后再迁移")
    legacy_versions = await (
        await conn.execute("SELECT to_regclass('harness.schema_versions')")
    ).fetchone()
    if legacy_versions is None or legacy_versions[0] is None:
        raise ValueError("检测到不完整的旧版 harness Schema，请先人工确认后再迁移")
    installed = await (
        await conn.execute("SELECT version FROM harness.schema_versions ORDER BY version")
    ).fetchall()
    if [row[0] for row in installed] not in ([], [1]):
        raise ValueError("业务迁移版本不匹配；请使用兼容构建")
    await conn.execute("ALTER SCHEMA harness RENAME TO runtime")
    await conn.execute(_PROTECT_ARTIFACT_CONTENT_SQL, prepare=False)


async def migrate(root: Path) -> None:
    settings = load_server_settings(root)
    async with await AsyncConnection.connect(
        settings.database_dsn.get_secret_value(), connect_timeout=5
    ) as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(184031,1)")
            await _upgrade_legacy_core_schema(conn)
            exists = await (
                await conn.execute("SELECT to_regclass('runtime.schema_versions')")
            ).fetchone()
            versions: list[int] = []
            if exists is not None and exists[0] is not None:
                installed = await (
                    await conn.execute(
                        "SELECT version FROM runtime.schema_versions ORDER BY version"
                    )
                ).fetchall()
                versions = [row[0] for row in installed]
                if versions not in ([], [1]):
                    raise ValueError("业务迁移版本不匹配；请使用兼容构建")
            for version, name in ((1, "0001_core.sql"),):
                if version not in versions:
                    await conn.execute(
                        (root / "migrations" / name).read_text(encoding="utf-8"), prepare=False
                    )


if __name__ == "__main__":
    run(migrate(Path.cwd().resolve()))
