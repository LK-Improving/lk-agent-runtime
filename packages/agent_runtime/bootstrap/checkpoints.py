"""官方saver独立schema与显式setup；启动Worker时不自动迁移。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.conninfo import make_conninfo

from agent_runtime.bootstrap.event_loop import run
from agent_runtime.bootstrap.server import load_server_settings


@asynccontextmanager
async def saver(dsn: str) -> AsyncIterator[AsyncPostgresSaver]:
    scoped = make_conninfo(
        dsn,
        options="-c search_path=runtime_checkpoint -c statement_timeout=5000",
        connect_timeout=5,
    )
    async with AsyncPostgresSaver.from_conn_string(scoped) as checkpoint:
        yield checkpoint


async def _upgrade_legacy_checkpoint_schema(conn: AsyncConnection[Any]) -> None:
    """将存量旧版 harness_checkpoint Schema 原地平滑升级为 runtime_checkpoint。"""
    rows = await (
        await conn.execute(
            "SELECT nspname FROM pg_namespace WHERE nspname IN ('harness_checkpoint', 'runtime_checkpoint')"
        )
    ).fetchall()
    existing = {row[0] for row in rows}
    if "harness_checkpoint" not in existing:
        return
    if "runtime_checkpoint" in existing:
        raise ValueError(
            "同时存在旧版 harness_checkpoint 与新版 runtime_checkpoint Schema，请先人工核对并清理后再迁移"
        )
    await conn.execute("ALTER SCHEMA harness_checkpoint RENAME TO runtime_checkpoint")
    for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
        installed = await (
            await conn.execute(f"SELECT to_regclass('runtime_checkpoint.{table}')")
        ).fetchone()
        if installed is not None and installed[0] is not None:
            await conn.execute(
                f"UPDATE runtime_checkpoint.{table} "
                "SET thread_id = 'runtime-' || substr(thread_id, 9) "
                "WHERE thread_id ~ '^harness-[a-f0-9]{64}$'"
            )


async def setup(root: Path) -> None:
    dsn = load_server_settings(root).database_dsn.get_secret_value()
    async with await AsyncConnection.connect(dsn, connect_timeout=5) as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(184031,2)")
            await _upgrade_legacy_checkpoint_schema(conn)
    async with await AsyncConnection.connect(dsn, autocommit=True, connect_timeout=5) as conn:
        await conn.execute("CREATE SCHEMA IF NOT EXISTS runtime_checkpoint")
    async with saver(dsn) as checkpoint:
        await checkpoint.setup()


if __name__ == "__main__":
    run(setup(Path.cwd().resolve()))
