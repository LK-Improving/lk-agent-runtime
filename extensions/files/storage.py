from __future__ import annotations

import base64
import csv
import hashlib
import json
import mimetypes
import re
import struct
import uuid
from pathlib import Path
from typing import Any

from core.context import RuntimeContext
from extensions.files.models import AttachmentKind, AttachmentRef, FilesConfig

_ATTACHMENT_ID_RE = re.compile(r"^att_[a-f0-9]{12}$")

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"}
_TABLE_EXTS = {".csv", ".tsv", ".parquet", ".xlsx", ".xls"}
_DOC_EXTS = {".pdf", ".docx"}
_TEXT_EXTS = {".txt", ".md", ".markdown", ".json", ".jsonl", ".yaml", ".yml", ".log", ".xml"}


def _sanitize_filename(raw_name: str) -> str:
    base = Path(raw_name.replace("\\", "/")).name.strip()
    cleaned = re.sub(r"[^\w.\-()\u4e00-\u9fff ]+", "_", base).strip(" .")
    return cleaned or "unnamed_file"


def _classify_kind(filename: str, content_type: str) -> AttachmentKind:
    ext = Path(filename).suffix.lower()
    ct = content_type.lower()
    if ext in _IMAGE_EXTS or ct.startswith("image/"):
        return "image"
    if ext in _TABLE_EXTS or ct in {
        "text/csv",
        "text/tab-separated-values",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.apache.parquet",
    }:
        return "table"
    if ext in _DOC_EXTS or ct in {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }:
        return "document"
    if ext in _TEXT_EXTS or ct.startswith("text/") or ct in {"application/json", "application/x-yaml"}:
        return "text"
    return "binary"


def _sniff_image_dimensions(data: bytes) -> dict[str, int]:
    """纯标准库解析常见图片头部宽高（PNG/GIF/JPEG/WEBP），零 Pillow 依赖且绝不生成 Base64。"""
    # PNG: 8-byte signature + IHDR chunk (width, height at bytes 16..24)
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        return {"width": int(width), "height": int(height)}

    # GIF87a / GIF89a: width, height at bytes 6..10 (little-endian)
    if len(data) >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        width, height = struct.unpack("<HH", data[6:10])
        return {"width": int(width), "height": int(height)}

    # JPEG: scan SOF0/SOF1/SOF2 markers
    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        idx = 2
        while idx + 9 < len(data):
            if data[idx] != 0xFF:
                idx += 1
                continue
            marker = data[idx + 1]
            idx += 2
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if idx + 2 > len(data):
                break
            seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
            if seg_len < 2 or idx + seg_len > len(data):
                break
            if marker in (0xC0, 0xC1, 0xC2) and seg_len >= 7:
                height, width = struct.unpack(">HH", data[idx + 3 : idx + 7])
                return {"width": int(width), "height": int(height)}
            idx += seg_len

    # WEBP (VP8X)
    if len(data) >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP" and data[12:16] == b"VP8X":
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return {"width": width, "height": height}

    return {}


def _sniff_csv_preview(data: bytes, delimiter: str) -> dict[str, Any]:
    """仅读取首行表头用于轻量元数据预览（不扫描大文件全文）。"""
    first_line = data.splitlines()[0] if data else b""
    try:
        decoded = first_line.decode("utf-8-sig", errors="replace")
        headers = next(csv.reader([decoded], delimiter=delimiter), [])
        return {"columns_preview": headers[:50], "column_count_preview": len(headers)}
    except Exception:
        return {}


class FileStore:
    """沙箱化本地附件存储：磁盘保存原始字节，内存中仅流转无 Base64 的 AttachmentRef。"""

    def __init__(self, config: FilesConfig | None = None) -> None:
        self.config = config or FilesConfig.from_env()
        self.base_dir = self.config.upload_path
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _safe_child_path(self, filename: str) -> Path:
        candidate = (self.base_dir / filename).resolve()
        if not candidate.is_relative_to(self.base_dir):
            raise PermissionError("检测到非法路径穿越，已拒绝访问。")
        return candidate

    def _meta_path(self, attachment_id: str) -> Path:
        if not _ATTACHMENT_ID_RE.match(attachment_id):
            raise ValueError(f"非法 attachment_id 格式: {attachment_id!r}")
        return self._safe_child_path(f"{attachment_id}.meta.json")

    def _blob_path_for_ref(self, ref: AttachmentRef) -> Path:
        ext = Path(ref.filename).suffix.lower()
        safe_ext = ext if re.match(r"^\.[a-z0-9]{1,10}$", ext) else ".bin"
        return self._safe_child_path(f"{ref.attachment_id}{safe_ext}")

    def save_bytes(
        self,
        data: bytes,
        *,
        filename: str,
        content_type: str | None,
        ctx: RuntimeContext,
        session_id: str | None = None,
        allowed_roles: list[str] | None = None,
    ) -> AttachmentRef:
        if len(data) > self.config.max_upload_bytes:
            raise ValueError(
                f"文件大小 {len(data)} bytes 超过单文件上限 {self.config.max_upload_mb} MB。"
            )

        safe_name = _sanitize_filename(filename)
        guessed_ct = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
        resolved_ct = (content_type or "").strip() or guessed_ct
        kind = _classify_kind(safe_name, resolved_ct)
        attachment_id = f"att_{uuid.uuid4().hex[:12]}"
        sha256 = hashlib.sha256(data).hexdigest()

        metadata: dict[str, Any] = {}
        if kind == "image":
            dims = _sniff_image_dimensions(data)
            if dims:
                metadata.update(dims)
            metadata["base64_in_state"] = False
        elif kind == "table":
            ext = Path(safe_name).suffix.lower()
            if ext == ".csv":
                metadata.update(_sniff_csv_preview(data, ","))
            elif ext == ".tsv":
                metadata.update(_sniff_csv_preview(data, "\t"))

        ref = AttachmentRef(
            attachment_id=attachment_id,
            filename=safe_name,
            content_type=resolved_ct,
            kind=kind,
            size_bytes=len(data),
            sha256=sha256,
            storage_uri=f"attachment://{attachment_id}",
            session_id=(session_id or "").strip() or None,
            owner_user_id=ctx.user_id,
            owner_tenant_id=ctx.tenant_id,
            allowed_roles=[r.strip().lower() for r in (allowed_roles or []) if r.strip()],
            metadata=metadata,
        )

        blob_path = self._blob_path_for_ref(ref)
        meta_path = self._meta_path(attachment_id)
        blob_path.write_bytes(data)
        meta_path.write_text(ref.model_dump_json(indent=2), encoding="utf-8")
        return ref

    def get_ref(self, attachment_id: str) -> AttachmentRef | None:
        try:
            meta_path = self._meta_path(attachment_id)
        except ValueError:
            return None
        if not meta_path.is_file():
            return None
        return AttachmentRef.model_validate_json(meta_path.read_text(encoding="utf-8"))

    @staticmethod
    def check_access(ref: AttachmentRef, ctx: RuntimeContext) -> bool:
        """附件级访问控制：管理员放行、上传者同租户放行、或命中显式 allowed_roles 放行。"""
        if ctx.has_role("admin"):
            return True
        if ref.owner_user_id == ctx.user_id and ref.owner_tenant_id == ctx.tenant_id:
            return True
        return bool(ref.allowed_roles and ctx.has_any_role(ref.allowed_roles))

    def resolve_blob(self, attachment_id: str, ctx: RuntimeContext) -> tuple[AttachmentRef, Path]:
        ref = self.get_ref(attachment_id)
        if ref is None:
            raise FileNotFoundError(f"未找到附件 '{attachment_id}'。")
        if not self.check_access(ref, ctx):
            raise PermissionError(
                f"权限不足：用户 '{ctx.user_id}' 无权访问附件 '{attachment_id}'。"
            )
        blob_path = self._blob_path_for_ref(ref)
        if not blob_path.is_file():
            raise FileNotFoundError(f"附件 '{attachment_id}' 底层文件已丢失。")
        return ref, blob_path

    def list_refs(
        self,
        ctx: RuntimeContext,
        *,
        session_id: str | None = None,
    ) -> list[AttachmentRef]:
        refs: list[AttachmentRef] = []
        if not self.base_dir.exists():
            return refs
        for meta_file in self.base_dir.glob("att_*.meta.json"):
            try:
                ref = AttachmentRef.model_validate_json(meta_file.read_text(encoding="utf-8"))
            except (ValueError, json.JSONDecodeError):
                continue
            if not self.check_access(ref, ctx):
                continue
            if session_id and ref.session_id != session_id:
                continue
            refs.append(ref)
        refs.sort(key=lambda r: r.created_at, reverse=True)
        return refs

    def delete(self, attachment_id: str, ctx: RuntimeContext) -> bool:
        ref = self.get_ref(attachment_id)
        if ref is None:
            return False
        if not (ctx.has_role("admin") or ref.owner_user_id == ctx.user_id):
            raise PermissionError(
                f"权限不足：用户 '{ctx.user_id}' 无权删除附件 '{attachment_id}'。"
            )
        blob_path = self._blob_path_for_ref(ref)
        meta_path = self._meta_path(attachment_id)
        if blob_path.exists():
            blob_path.unlink()
        if meta_path.exists():
            meta_path.unlink()
        return True

    def load_image_data_url_ephemeral(self, attachment_id: str, ctx: RuntimeContext) -> str:
        """仅在向多模态 Vision API 实时发请求瞬间临时编码图片；调用方严禁将返回值写回 AgentState！"""
        ref, blob_path = self.resolve_blob(attachment_id, ctx)
        if ref.kind != "image":
            raise ValueError(f"附件 '{attachment_id}' 类型为 '{ref.kind}'，并非图片。")
        encoded = base64.b64encode(blob_path.read_bytes()).decode("ascii")
        return f"data:{ref.content_type};base64,{encoded}"
