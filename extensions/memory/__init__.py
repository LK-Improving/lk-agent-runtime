from __future__ import annotations

import logging

from extensions.loader import ExtensionContext
from extensions.memory.extractor import BaseMemoryExtractor, HeuristicMemoryExtractor
from extensions.memory.models import (
    MemoryCandidate,
    MemoryCategory,
    MemoryConfig,
    MemoryItem,
    UpsertAction,
)
from extensions.memory.service import MemoryService, register_memory_tools
from extensions.memory.store import BaseMemoryStore, InMemoryMemoryStore, SQLiteMemoryStore

EXTENSION_NAME = "memory"
EXTENSION_VERSION = "0.1.0"

logger = logging.getLogger("agent.extensions.memory")


def create_memory_service(
    config: MemoryConfig | None = None,
    *,
    store: BaseMemoryStore | None = None,
    extractor: BaseMemoryExtractor | None = None,
) -> MemoryService:
    effective = config or MemoryConfig.from_env()
    effective_store = store or (
        InMemoryMemoryStore()
        if effective.backend == "memory"
        else SQLiteMemoryStore(effective.resolved_db_path)
    )
    return MemoryService(
        store=effective_store,
        extractor=extractor or HeuristicMemoryExtractor(),
        config=effective,
    )


def setup(ext_ctx: ExtensionContext) -> MemoryService:
    """扩展装配入口：注册 before_run Top-K 召回、after_run 非阻塞提取与 recall_user_memory 工具。"""
    config = MemoryConfig.from_env()
    service = create_memory_service(config)
    before_hook = service.make_before_run_hook()
    after_hook = service.make_after_run_hook()
    tool_names = register_memory_tools(ext_ctx.registry, service)

    ext_ctx.add_before_run_hook(before_hook)
    ext_ctx.add_after_run_hook(after_hook)
    ext_ctx.metadata["memory_service"] = service
    ext_ctx.metadata["memory_before_run_hook"] = before_hook
    ext_ctx.metadata["memory_after_run_hook"] = after_hook
    ext_ctx.metadata["memory_tools"] = tool_names
    logger.info(
        "memory 扩展已加载（backend=%s, top_k=%d, max_chars=%d, tools=%s）",
        config.backend,
        config.before_run_top_k,
        config.before_run_max_chars,
        tool_names,
    )
    return service


async def shutdown(ext_ctx: ExtensionContext) -> None:
    """扩展卸载钩子：等待在途异步记忆任务刷盘，移除钩子并注销工具。"""
    service = ext_ctx.metadata.get("memory_service")
    if isinstance(service, MemoryService):
        await service.flush_pending_tasks(timeout=5.0)

    before_hook = ext_ctx.metadata.pop("memory_before_run_hook", None)
    if before_hook is not None:
        ext_ctx.remove_before_run_hook(before_hook)

    after_hook = ext_ctx.metadata.pop("memory_after_run_hook", None)
    if after_hook is not None:
        ext_ctx.remove_after_run_hook(after_hook)

    tool_names = ext_ctx.metadata.pop("memory_tools", [])
    for name in tool_names:
        ext_ctx.registry.unregister_tool(name)


__all__ = [
    "EXTENSION_NAME",
    "EXTENSION_VERSION",
    "BaseMemoryExtractor",
    "BaseMemoryStore",
    "HeuristicMemoryExtractor",
    "InMemoryMemoryStore",
    "MemoryCandidate",
    "MemoryCategory",
    "MemoryConfig",
    "MemoryItem",
    "MemoryService",
    "SQLiteMemoryStore",
    "UpsertAction",
    "create_memory_service",
    "register_memory_tools",
    "setup",
    "shutdown",
]
