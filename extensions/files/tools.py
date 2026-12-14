from __future__ import annotations

import importlib
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from core.context import RuntimeContext
from core.registry import ToolRegistry
from extensions.files.storage import FileStore
from extensions.files.table_query import execute_readonly_table_query


def _extract_document_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            pypdf = importlib.import_module("pypdf")
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "解析 PDF 需要可选依赖 `pypdf`，请执行 `uv sync --extra files`。",
                name="pypdf",
            ) from exc
        reader = pypdf.PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if ext == ".docx":
        try:
            docx = importlib.import_module("docx")
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "解析 DOCX 需要可选依赖 `python-docx`，请执行 `uv sync --extra files`。",
                name="docx",
            ) from exc
        document = docx.Document(str(path))
        return "\n".join(p.text for p in document.paragraphs if p.text)

    return path.read_text(encoding="utf-8", errors="replace")


def register_file_tools(registry: ToolRegistry, store: FileStore) -> list[str]:
    """将文件/表格/图片引用工具注册到 ToolRegistry，均自动隐藏 ctx 并受双重 RBAC 保护。"""
    registered: list[str] = []

    @registry.register_tool(
        name="list_attachments",
        description="列出当前用户有权限访问的附件引用清单（仅返回 AttachmentRef，不含文件字节或 Base64）。",
        roles=["guest", "user", "admin"],
        tags=["files", "read"],
    )
    def list_attachments(
        ctx: RuntimeContext,
        session_id: Annotated[
            str | None,
            Field(description="可选按会话 ID 过滤附件；不传则列出当前用户全部可访问附件"),
        ] = None,
    ) -> dict[str, Any]:
        refs = store.list_refs(ctx, session_id=session_id)
        return {
            "count": len(refs),
            "attachments": [r.to_state_dict() for r in refs],
        }

    registered.append("list_attachments")

    @registry.register_tool(
        name="inspect_image",
        description="查看图片附件的 AttachmentRef 引用元信息（宽高/大小/MIME），严禁返回或注入 Base64 到 State。",
        roles=["guest", "user", "admin"],
        tags=["files", "image", "read"],
    )
    def inspect_image(
        ctx: RuntimeContext,
        attachment_id: Annotated[str, Field(description="图片附件 ID，例如 att_0123456789ab")],
    ) -> dict[str, Any]:
        ref, _ = store.resolve_blob(attachment_id, ctx)
        if ref.kind != "image":
            return {
                "ok": False,
                "error": f"附件 '{attachment_id}' 类型为 '{ref.kind}'，不是图片附件。",
            }
        return {
            "ok": True,
            "attachment_ref": ref.to_state_dict(),
            "base64_omitted": True,
            "note": "遵循架构约束，图片仅以 AttachmentRef 引用形态流转，未将 Base64 写入 State。",
        }

    registered.append("inspect_image")

    @registry.register_tool(
        name="read_document",
        description="分页读取文本/Markdown/PDF/DOCX 文档内容（受字符上限保护，防止长文档撑爆上下文）。",
        roles=["user", "admin"],
        tags=["files", "document", "read"],
    )
    def read_document(
        ctx: RuntimeContext,
        attachment_id: Annotated[str, Field(description="文档附件 ID，例如 att_0123456789ab")],
        offset: Annotated[int, Field(ge=0, description="起始字符偏移量，用于分页继续阅读")] = 0,
        max_chars: Annotated[
            int,
            Field(ge=100, le=12000, description="单次最多返回字符数（默认 4000，硬上限 12000）"),
        ] = 4000,
    ) -> dict[str, Any]:
        ref, blob_path = store.resolve_blob(attachment_id, ctx)
        if ref.kind not in {"document", "text"}:
            return {
                "ok": False,
                "error": (
                    f"附件 '{attachment_id}' 类型为 '{ref.kind}'，"
                    "表格请使用 query_table，图片请使用 inspect_image。"
                ),
            }
        full_text = _extract_document_text(blob_path)
        total = len(full_text)
        slice_end = min(total, offset + max_chars)
        return {
            "ok": True,
            "attachment_id": ref.attachment_id,
            "filename": ref.filename,
            "offset": offset,
            "returned_chars": max(0, slice_end - offset),
            "total_chars": total,
            "truncated": slice_end < total,
            "content": full_text[offset:slice_end],
        }

    registered.append("read_document")

    @registry.register_tool(
        name="query_table",
        description=(
            "使用只读 SQL（优先 DuckDB）查询 CSV/TSV/Parquet/Excel 表格（默认表名固定为 data），"
            "自动限制最大返回行数与体积，避免大表撑爆上下文。"
        ),
        roles=["user", "admin"],
        tags=["files", "table", "sql", "read"],
    )
    def query_table(
        ctx: RuntimeContext,
        attachment_id: Annotated[str, Field(description="表格附件 ID，例如 att_0123456789ab")],
        sql: Annotated[
            str,
            Field(description="单条只读 SQL（仅限 SELECT/WITH，表名为 data），例如 SELECT * FROM data LIMIT 10"),
        ] = "SELECT * FROM data LIMIT 20",
        max_rows: Annotated[
            int,
            Field(ge=1, description="最大返回行数（超过系统硬上限会自动截断）"),
        ] = store.config.table_max_rows,
    ) -> dict[str, Any]:
        ref, blob_path = store.resolve_blob(attachment_id, ctx)
        if ref.kind != "table":
            return {
                "ok": False,
                "error": f"附件 '{attachment_id}' 类型为 '{ref.kind}'，仅表格附件支持 query_table。",
            }
        result = execute_readonly_table_query(
            blob_path,
            sql,
            max_rows=max_rows,
            hard_max_rows=store.config.table_hard_max_rows,
            cell_max_chars=store.config.cell_max_chars,
            max_response_chars=store.config.max_response_chars,
        )
        return {
            "ok": True,
            "attachment_id": ref.attachment_id,
            "filename": ref.filename,
            **result,
        }

    registered.append("query_table")
    return registered
