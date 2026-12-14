from __future__ import annotations

import logging

from extensions.files.models import (
    AttachmentKind,
    AttachmentRef,
    FilesConfig,
    contains_inline_base64,
)
from extensions.files.storage import FileStore
from extensions.files.table_query import (
    ReadOnlySQLViolationError,
    execute_readonly_table_query,
    validate_readonly_sql,
)
from extensions.files.tools import register_file_tools
from extensions.loader import ExtensionContext

EXTENSION_NAME = "files"
EXTENSION_VERSION = "0.1.0"

logger = logging.getLogger("agent.extensions.files")


def setup(ext_ctx: ExtensionContext) -> FileStore:
    """扩展装配入口：初始化沙箱 FileStore 并注册只读表格/文档/图片引用工具。"""
    config = FilesConfig.from_env()
    store = FileStore(config)
    tool_names = register_file_tools(ext_ctx.registry, store)
    ext_ctx.metadata["files_store"] = store
    ext_ctx.metadata["files_tools"] = tool_names
    logger.info(
        "files 扩展已加载（upload_dir=%s, table_hard_max_rows=%d, tools=%s）",
        config.upload_path,
        config.table_hard_max_rows,
        tool_names,
    )
    return store


async def shutdown(ext_ctx: ExtensionContext) -> None:
    """扩展卸载钩子：注销全部文件类工具。"""
    tool_names = ext_ctx.metadata.pop("files_tools", [])
    for name in tool_names:
        ext_ctx.registry.unregister_tool(name)


__all__ = [
    "EXTENSION_NAME",
    "EXTENSION_VERSION",
    "AttachmentKind",
    "AttachmentRef",
    "FileStore",
    "FilesConfig",
    "ReadOnlySQLViolationError",
    "contains_inline_base64",
    "execute_readonly_table_query",
    "register_file_tools",
    "setup",
    "shutdown",
    "validate_readonly_sql",
]
