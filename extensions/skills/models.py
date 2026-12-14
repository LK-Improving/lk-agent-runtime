from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

SkillSource = Literal["static", "personal"]

# 严格白名单：仅允许字母、数字、下划线与连字符，杜绝 ../、/、\、空字节及隐藏文件穿越
_SAFE_SKILL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


class InvalidSkillNameError(ValueError):
    """非法的 skill_name（含路径穿越字符或不符合命名白名单）。"""


def validate_skill_name(skill_name: str) -> str:
    """严格校验 skill_name 防路径穿越并返回规范化小写名称。"""
    if not isinstance(skill_name, str):
        raise InvalidSkillNameError("skill_name 必须为字符串。")

    raw = skill_name.strip()
    if not raw:
        raise InvalidSkillNameError("skill_name 不能为空。")

    if "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw or raw.startswith("."):
        raise InvalidSkillNameError(
            f"检测到非法路径字符，已拒绝 skill_name={skill_name!r}（仅允许字母、数字、下划线与连字符）。"
        )

    if not _SAFE_SKILL_NAME_RE.match(raw):
        raise InvalidSkillNameError(
            f"skill_name={skill_name!r} 不符合安全命名规范（须匹配 ^[a-zA-Z0-9][a-zA-Z0-9_-]{{0,63}}$）。"
        )

    return raw.lower()


def compact_one_line(text: str, max_chars: int = 120) -> str:
    """压缩为极简一句话描述（用于 before_run 渐进式目录，防止撑大系统提示词）。"""
    single = " ".join(text.split())
    if len(single) > max_chars:
        return single[: max_chars - 3].rstrip() + "..."
    return single


class SkillsConfig(BaseModel):
    """extensions/skills 独立配置（按需从环境变量读取，裁剪目录不污染 config/settings.py）。"""

    static_dir: str = Field(default="domain/skills")
    dynamic_backend: Literal["sqlite", "memory"] = Field(default="sqlite")
    dynamic_db_path: str = Field(default="data/personal_skills.db")
    catalog_desc_max_chars: int = Field(default=120, ge=30, le=300)
    max_skill_content_chars: int = Field(default=32000, ge=500, le=200000)

    @classmethod
    def from_env(cls) -> SkillsConfig:
        backend_raw = os.getenv("SKILLS_DYNAMIC_BACKEND", "sqlite").strip().lower()
        backend: Literal["sqlite", "memory"] = "memory" if backend_raw == "memory" else "sqlite"
        return cls(
            static_dir=os.getenv("SKILLS_STATIC_DIR", "domain/skills"),
            dynamic_backend=backend,
            dynamic_db_path=os.getenv("SKILLS_DYNAMIC_DB_PATH", "data/personal_skills.db"),
        )

    @property
    def static_path(self) -> Path:
        raw = Path(self.static_dir)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()

    @property
    def db_path(self) -> Path:
        raw = Path(self.dynamic_db_path)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()


class SkillCatalogEntry(BaseModel):
    """渐进式披露目录项：仅包含名称与一句话描述（绝不携带完整 SKILL.md 正文）。"""

    name: str
    description: str
    source: SkillSource
    version: str = "1.0.0"
    tags: list[str] = Field(default_factory=list)


class SkillDocument(BaseModel):
    """按需通过 load_skill 加载的完整技能文档（含完整 SKILL.md 指令正文）。"""

    name: str
    description: str
    content: str
    source: SkillSource
    version: str = "1.0.0"
    roles: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    owner_user_id: str | None = None
    owner_tenant_id: str | None = None
    updated_at: float = Field(default_factory=time.time)

    def to_catalog_entry(self, *, max_desc_chars: int = 120) -> SkillCatalogEntry:
        return SkillCatalogEntry(
            name=self.name,
            description=compact_one_line(self.description, max_chars=max_desc_chars),
            source=self.source,
            version=self.version,
            tags=list(self.tags),
        )
