from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

MemoryCategory = Literal["profile", "preference", "fact", "constraint"]
UpsertAction = Literal["created", "updated_conflict", "deduplicated"]


def normalize_memory_text(text: str) -> str:
    """规范化记忆文本用于内容去重与哈希计算。"""
    collapsed = " ".join(text.strip().split())
    return collapsed


def compute_content_hash(text: str) -> str:
    canonical = re.sub(r"[\s，。,.!！?？;；:：]+", "", normalize_memory_text(text).lower())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


class MemoryConfig(BaseModel):
    """extensions/memory 独立配置（按需从环境变量读取，裁剪目录不污染 config/settings.py）。"""

    backend: Literal["sqlite", "memory"] = Field(default="sqlite")
    db_path: str = Field(default="data/user_memories.db")
    before_run_top_k: int = Field(default=5, ge=1, le=20)
    before_run_max_chars: int = Field(default=800, ge=80, le=4000)
    recall_default_top_k: int = Field(default=5, ge=1, le=20)
    recall_hard_max_k: int = Field(default=20, ge=1, le=50)
    async_extraction_enabled: bool = Field(default=True)

    @classmethod
    def from_env(cls) -> MemoryConfig:
        raw_backend = os.getenv("MEMORY_BACKEND", "sqlite").strip().lower()
        backend: Literal["sqlite", "memory"] = "memory" if raw_backend == "memory" else "sqlite"
        async_raw = os.getenv("MEMORY_ASYNC_EXTRACTION", "true").strip().lower()
        async_enabled = async_raw not in {"0", "false", "no", "off"}
        return cls(
            backend=backend,
            db_path=os.getenv("MEMORY_DB_PATH", "data/user_memories.db"),
            before_run_top_k=int(os.getenv("MEMORY_BEFORE_RUN_TOP_K", "5")),
            before_run_max_chars=int(os.getenv("MEMORY_BEFORE_RUN_MAX_CHARS", "800")),
            async_extraction_enabled=async_enabled,
        )

    @property
    def resolved_db_path(self) -> Path:
        raw = Path(self.db_path)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()


class MemoryCandidate(BaseModel):
    """提取器产出的待写入长期记忆候选条目。"""

    content: str = Field(..., min_length=1, max_length=1000)
    category: MemoryCategory = "preference"
    memory_key: str | None = Field(
        default=None,
        description="可选冲突槽位键（例如 pref:language / profile:city），同键新值自动覆盖旧值",
    )
    importance: float = Field(default=0.75, ge=0.0, le=1.0)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)


class MemoryItem(BaseModel):
    """持久化用户长期记忆实体（严格归属于 tenant_id + user_id）。"""

    memory_id: str
    tenant_id: str
    user_id: str
    category: MemoryCategory = "preference"
    memory_key: str | None = None
    content: str
    content_hash: str
    importance: float = Field(default=0.75, ge=0.0, le=1.0)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    is_active: bool = True
    superseded_by: str | None = None
    source_session_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    def to_compact_dict(self) -> dict[str, object]:
        return {
            "memory_id": self.memory_id,
            "category": self.category,
            "memory_key": self.memory_key,
            "content": self.content,
            "importance": round(self.importance, 2),
            "tags": list(self.tags),
            "updated_at": self.updated_at,
        }
