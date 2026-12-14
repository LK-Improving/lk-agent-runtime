from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from extensions.files.models import AttachmentRef
from extensions.files.storage import FileStore
from server.dependencies import ContainerDep, RuntimeContextDep

router = APIRouter(prefix="/api/v1/files", tags=["files"])

_UPLOAD_CHUNK_SIZE = 64 * 1024  # 64 KiB 流式分块读取，超限立即 413 拒绝避免 OOM


def _resolve_file_store(request: Request, container: ContainerDep) -> FileStore:
    """优先复用已加载 extensions/files 插件的 FileStore，确保上传与工具查询共享同一沙箱目录。"""
    ext_mgr = container.extension_manager
    if ext_mgr is not None:
        store = ext_mgr.context.metadata.get("files_store")
        if isinstance(store, FileStore):
            return store

    cached = getattr(request.app.state, "files_store", None)
    if isinstance(cached, FileStore):
        return cached

    store = FileStore()
    request.app.state.files_store = store
    return store


@router.post("/upload", response_model=AttachmentRef, status_code=201)
async def upload_file(
    request: Request,
    container: ContainerDep,
    ctx: RuntimeContextDep,
    file: Annotated[UploadFile, File(description="待上传的表格、文档或图片文件")],
    session_id: Annotated[
        str | None,
        Form(description="可选绑定会话 ID，便于同会话工具检索"),
    ] = None,
) -> AttachmentRef:
    """上传附件并返回轻量 AttachmentRef 引用（图片仅落盘并返回引用元数据，绝不返回或写入 Base64）。"""
    store = _resolve_file_store(request, container)
    max_bytes = store.config.max_upload_bytes

    chunks: list[bytes] = []
    total_size = 0
    try:
        while True:
            chunk = await file.read(_UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail={
                        "error": "FILE_TOO_LARGE",
                        "message": f"上传文件超过大小上限（最大 {store.config.max_upload_mb} MB）。",
                        "max_upload_mb": store.config.max_upload_mb,
                    },
                )
            chunks.append(chunk)
    finally:
        await file.close()

    if total_size == 0:
        raise HTTPException(
            status_code=400,
            detail={"error": "EMPTY_FILE", "message": "上传文件不能为空。"},
        )

    effective_session = (session_id or "").strip() or (request.headers.get("X-Session-Id") or "").strip() or None
    data = b"".join(chunks)
    try:
        ref = store.save_bytes(
            data,
            filename=file.filename or "unnamed_file",
            content_type=file.content_type,
            ctx=ctx,
            session_id=effective_session,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "INVALID_ATTACHMENT", "message": str(exc)},
        ) from exc

    return ref


@router.get("")
async def list_files(
    request: Request,
    container: ContainerDep,
    ctx: RuntimeContextDep,
    session_id: str | None = None,
) -> dict[str, Any]:
    """列出当前身份有权访问的附件 AttachmentRef 清单。"""
    store = _resolve_file_store(request, container)
    refs = store.list_refs(ctx, session_id=session_id)
    return {
        "count": len(refs),
        "attachments": [r.model_dump(mode="json") for r in refs],
    }


@router.get("/{attachment_id}", response_model=AttachmentRef)
async def get_file_ref(
    attachment_id: str,
    request: Request,
    container: ContainerDep,
    ctx: RuntimeContextDep,
) -> AttachmentRef:
    """获取单个附件的 AttachmentRef 引用详情（含权限隔离校验）。"""
    store = _resolve_file_store(request, container)
    ref = store.get_ref(attachment_id)
    if ref is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "ATTACHMENT_NOT_FOUND", "message": f"未找到附件 '{attachment_id}'。"},
        )
    if not store.check_access(ref, ctx):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "ATTACHMENT_FORBIDDEN",
                "message": f"权限不足：无权访问附件 '{attachment_id}'。",
            },
        )
    return ref


@router.delete("/{attachment_id}")
async def delete_file(
    attachment_id: str,
    request: Request,
    container: ContainerDep,
    ctx: RuntimeContextDep,
) -> dict[str, Any]:
    """删除附件（仅限上传者本人或 admin 角色）。"""
    store = _resolve_file_store(request, container)
    try:
        deleted = store.delete(attachment_id, ctx)
    except PermissionError as exc:
        raise HTTPException(
            status_code=403,
            detail={"error": "ATTACHMENT_FORBIDDEN", "message": str(exc)},
        ) from exc

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail={"error": "ATTACHMENT_NOT_FOUND", "message": f"未找到附件 '{attachment_id}'。"},
        )
    return {"attachment_id": attachment_id, "deleted": True}
