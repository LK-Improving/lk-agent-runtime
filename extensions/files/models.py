from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

AttachmentKind = Literal["image", "table", "document", "text", "binary"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

_DATA_URI_B64_RE = re.compile(r"data:[a-zA-Z0-9/+.-]+;base64,", re.IGNORECASE)
_FORBIDDEN_BASE64_KEYS = frozenset(
    {"base64", "image_base64", "b64", "b64_json", "data_url", "raw_bytes", "content_base64"}
)
_B64_CHARS_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")


def contains_inline_base64(value: Any, *, min_raw_b64_len: int = 512) -> bool:
    """递归检测对象中是否夹带图片/文件 Base64 或 data:URI，防止大体积二进制污染 State。"""
    if isinstance(value, str):
        if _DATA_URI_B64_RE.search(value):
            return True
        stripped = value.strip()
        return bool(
            len(stripped) >= min_raw_b64_len
            and " " not in stripped
            and _B64_CHARS_RE.match(stripped)
        )

    if isinstance(value, dict):
        for k, v in value.items():
            if str(k).strip().lower() in _FORBIDDEN_BASE64_KEYS:
                return True
            if contains_inline_base64(v, min_raw_b64_len=min_raw_b64_len):
                return True
        return False

    if isinstance(value, (list, tuple)):
        return any(contains_inline_base64(item, min_raw_b64_len=min_raw_b64_len) for item in value)

    return False


class FilesConfig(BaseModel):
    """extensions/files 独立配置（直接从环境变量读取，裁剪目录不污染 config/settings.py）。"""

    upload_dir: str = Field(default="data/uploads")
    max_upload_mb: int = Field(default=20, ge=1, le=500)
    table_max_rows: int = Field(default=50, ge=1, le=500)
    table_hard_max_rows: int = Field(default=200, ge=1, le=1000)
    cell_max_chars: int = Field(default=500, ge=50, le=5000)
    max_response_chars: int = Field(default=16000, ge=1000, le=100000)

    @classmethod
    def from_env(cls) -> FilesConfig:
        return cls(
            upload_dir=os.getenv("FILES_UPLOAD_DIR", "data/uploads"),
            max_upload_mb=int(os.getenv("FILES_MAX_UPLOAD_MB", "20")),
            table_max_rows=int(os.getenv("FILES_TABLE_MAX_ROWS", "50")),
            table_hard_max_rows=int(os.getenv("FILES_TABLE_HARD_MAX_ROWS", "200")),
        )

    @property
    def upload_path(self) -> Path:
        raw = Path(self.upload_dir)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


class AttachmentRef(BaseModel):
    """轻量附件引用契约（图片与文件仅以引用形态进入 State，严禁内联 Base64 或宿主机绝对路径）。"""

    attachment_id: str = Field(..., pattern=r"^att_[a-f0-9]{12}$")
    filename: str = Field(..., min_length=1, max_length=255)
    content_type: str = Field(default="application/octet-stream")
    kind: AttachmentKind
    size_bytes: int = Field(..., ge=0)
    sha256: str = Field(..., min_length=16, max_length=128)
    storage_uri: str = Field(..., description="内部逻辑引用 URI，格式为 attachment://<id>")
    session_id: str | None = None
    owner_user_id: str
    owner_tenant_id: str = "default"
    allowed_roles: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)

    @model_validator(mode="after")
    def _enforce_no_base64_or_raw_path(self) -> AttachmentRef:
        expected_uri = f"attachment://{self.attachment_id}"
        if self.storage_uri != expected_uri:
            raise ValueError(f"storage_uri 必须为标准逻辑引用 '{expected_uri}'，禁止传入 Base64 或磁盘路径。")
        if contains_inline_base64(self.metadata):
            raise ValueError("AttachmentRef.metadata 严禁包含 Base64 或 data:URI 内容，请仅保留轻量引用元数据。")
        return self

    def to_state_dict(self) -> dict[str, Any]:
        """返回适合写入 AgentState.data['attachments'] 的紧凑无 Base64 引用字典。"""
        return {
            "attachment_id": self.attachment_id,
            "filename": self.filename,
            "content_type": self.content_type,
            "kind": self.kind,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "storage_uri": self.storage_uri,
            "session_id": self.session_id,
            "metadata": dict(self.metadata),
        }
