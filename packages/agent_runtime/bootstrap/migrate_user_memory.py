"""显式安装可选用户长期记忆表；无导入时副作用，不随 core 迁移自动运行。"""

from pathlib import Path

from psycopg import AsyncConnection

from agent_runtime.bootstrap.event_loop import run
from agent_runtime.bootstrap.providers import model_values


async def migrate_user_memory(root: Path, *, dsn: str | None = None) -> None:
    target_dsn = dsn or model_values(root).get("AGENT_RUNTIME_DATABASE_DSN", "")
    if not target_dsn:
        raise ValueError("可选用户记忆迁移需要本项目 AGENT_RUNTIME_DATABASE_DSN")
    async with await AsyncConnection.connect(target_dsn, connect_timeout=5) as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(184031, 8)")
            core_exists = await (
                await conn.execute("SELECT to_regclass('runtime.schema_versions')")
            ).fetchone()
            if core_exists is None or core_exists[0] is None:
                raise ValueError("请先运行 core 迁移，再执行用户记忆可选迁移")
            core_rows = await (
                await conn.execute("SELECT version FROM runtime.schema_versions ORDER BY version")
            ).fetchall()
            if 1 not in [row[0] for row in core_rows]:
                raise ValueError("core 业务迁移版本不完整，请先完成 core 迁移")
            exists = await (
                await conn.execute("SELECT to_regclass('runtime_user_memory.schema_versions')")
            ).fetchone()
            versions: list[int] = []
            if exists is not None and exists[0] is not None:
                rows = await (
                    await conn.execute(
                        "SELECT version FROM runtime_user_memory.schema_versions ORDER BY version"
                    )
                ).fetchall()
                versions = [row[0] for row in rows]
                if versions not in ([], [1]):
                    raise ValueError("可选用户记忆迁移版本不匹配")
            for version, filename in ((1, "0001_user_memory.sql"),):
                if version not in versions:
                    await conn.execute(
                        (root / "migrations" / "user_memory" / filename).read_text("utf-8"),
                        prepare=False,
                    )


if __name__ == "__main__":
    run(migrate_user_memory(Path.cwd().resolve()))
