from __future__ import annotations

import asyncio
import logging
import os
import time
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import context
from config.settings import get_settings
from core.checkpoint import Base, _ensure_sqlite_parent_dir

logger = logging.getLogger("alembic.env")

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# 从全局 Settings 动态读取 DATABASE_URL（支持 SQLite 与 PostgreSQL，自动转义 % 防 configparser 报错）
settings = get_settings()
resolved_url = settings.resolved_database_url
config.set_main_option("sqlalchemy.url", resolved_url.replace("%", "%%"))

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """离线模式：仅生成目标方言 SQL 脚本而不连接真实数据库。"""
    context.configure(
        url=resolved_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=resolved_url.startswith("sqlite"),
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=connection.dialect.name == "sqlite",
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """在线异步模式：兼容 sqlite+aiosqlite 与 postgresql+asyncpg，支持容器启动期可选等库重试。"""
    _ensure_sqlite_parent_dir(resolved_url)
    wait_seconds = max(0.0, float(os.getenv("ALEMBIC_WAIT_FOR_DB_SECONDS", "0")))
    deadline = time.monotonic() + wait_seconds

    connectable = create_async_engine(resolved_url, poolclass=pool.NullPool)
    try:
        while True:
            try:
                async with connectable.connect() as connection:
                    await connection.run_sync(do_run_migrations)
                return
            except Exception as exc:
                if resolved_url.startswith("sqlite") or time.monotonic() >= deadline:
                    raise
                logger.warning("数据库尚未就绪，1 秒后重试迁移: %s", exc)
                await asyncio.sleep(1.0)
    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
