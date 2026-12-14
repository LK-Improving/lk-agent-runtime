from __future__ import annotations

import json
import sqlite3
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import yaml

from core.context import RuntimeContext
from extensions.skills.models import (
    InvalidSkillNameError,
    SkillCatalogEntry,
    SkillDocument,
    SkillsConfig,
    compact_one_line,
    validate_skill_name,
)


def _parse_skill_markdown(raw_text: str, fallback_name: str) -> tuple[dict[str, Any], str]:
    """解析 SKILL.md 的 YAML Frontmatter 与 Markdown 正文（兼容 LF/CRLF）。"""
    normalized = raw_text.replace("\r\n", "\n").lstrip("\ufeff")
    meta: dict[str, Any] = {}
    body = normalized

    if normalized.startswith("---\n"):
        end_idx = normalized.find("\n---\n", 4)
        if end_idx != -1:
            frontmatter_raw = normalized[4:end_idx]
            parsed = yaml.safe_load(frontmatter_raw)
            if isinstance(parsed, dict):
                meta = parsed
            body = normalized[end_idx + 5 :]

    meta.setdefault("name", fallback_name)
    return meta, body.strip()


class StaticSkillLoader:
    """只读加载 domain/skills/<skill_name>/SKILL.md 静态技能，附带符号链接逃逸防护。"""

    def __init__(self, static_dir: Path | str, *, desc_max_chars: int = 120) -> None:
        self.base_dir = Path(static_dir).resolve()
        self.desc_max_chars = desc_max_chars

    def _safe_skill_md_path(self, safe_name: str) -> Path:
        skill_dir = (self.base_dir / safe_name).resolve()
        if not skill_dir.is_relative_to(self.base_dir) or skill_dir == self.base_dir:
            raise InvalidSkillNameError(f"技能目录越界，已拒绝加载: {safe_name!r}")
        skill_md = (skill_dir / "SKILL.md").resolve()
        if not skill_md.is_relative_to(self.base_dir):
            raise InvalidSkillNameError(f"SKILL.md 符号链接指向沙箱外部，已拒绝加载: {safe_name!r}")
        return skill_md

    def _read_document(self, safe_name: str, skill_md: Path) -> SkillDocument:
        raw_text = skill_md.read_text(encoding="utf-8")
        meta, body = _parse_skill_markdown(raw_text, fallback_name=safe_name)

        declared_name = validate_skill_name(str(meta.get("name") or safe_name))
        description = str(meta.get("description") or declared_name)
        raw_roles = meta.get("roles") or []
        roles = [str(r).strip().lower() for r in raw_roles if str(r).strip()]
        raw_tags = meta.get("tags") or []
        tags = [str(t).strip().lower() for t in raw_tags if str(t).strip()]
        version = str(meta.get("version") or "1.0.0")

        return SkillDocument(
            name=declared_name,
            description=description,
            content=body,
            source="static",
            version=version,
            roles=roles,
            tags=tags,
            updated_at=skill_md.stat().st_mtime,
        )

    def list_catalog(self, ctx: RuntimeContext) -> list[SkillCatalogEntry]:
        """仅扫描静态目录并输出当前身份可见的极简目录项（不含正文）。"""
        entries: list[SkillCatalogEntry] = []
        if not self.base_dir.is_dir():
            return entries

        for child in sorted(self.base_dir.iterdir()):
            if not child.is_dir():
                continue
            try:
                safe_name = validate_skill_name(child.name)
                skill_md = self._safe_skill_md_path(safe_name)
            except InvalidSkillNameError:
                continue
            if not skill_md.is_file():
                continue
            doc = self._read_document(safe_name, skill_md)
            if not ctx.has_any_role(doc.roles):
                continue
            entries.append(doc.to_catalog_entry(max_desc_chars=self.desc_max_chars))
        return entries

    def load(self, skill_name: str, ctx: RuntimeContext) -> SkillDocument | None:
        safe_name = validate_skill_name(skill_name)
        if not self.base_dir.is_dir():
            return None
        skill_md = self._safe_skill_md_path(safe_name)
        if not skill_md.is_file():
            return None
        doc = self._read_document(safe_name, skill_md)
        if not ctx.has_any_role(doc.roles):
            raise PermissionError(
                f"权限不足：静态技能 '{safe_name}' 需要角色 {doc.roles}，"
                f"当前用户 '{ctx.user_id}' 角色为 {list(ctx.roles)}。"
            )
        return doc


class BaseDynamicSkillRepository(ABC):
    """按 (tenant_id, user_id) 严格隔离的个人动态技能仓储抽象。"""

    @abstractmethod
    def list_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        desc_max_chars: int = 120,
    ) -> list[SkillCatalogEntry]:
        """列出指定用户的全部个人动态技能目录项（仅名称+一句话描述）。"""

    @abstractmethod
    def get_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        skill_name: str,
    ) -> SkillDocument | None:
        """按名称读取指定用户的个人动态技能完整指令。"""

    @abstractmethod
    def upsert_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        skill_name: str,
        description: str,
        content: str,
        tags: list[str] | None = None,
        version: str = "1.0.0",
    ) -> SkillDocument:
        """新增或更新指定用户的个人动态技能。"""

    @abstractmethod
    def delete_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        skill_name: str,
    ) -> bool:
        """删除指定用户的个人动态技能。"""


class MemoryDynamicSkillRepository(BaseDynamicSkillRepository):
    """零 I/O 内存版个人动态技能仓储（适合单测与临时会话）。"""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str, str], SkillDocument] = {}

    def list_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        desc_max_chars: int = 120,
    ) -> list[SkillCatalogEntry]:
        docs = [
            doc
            for (tid, uid, _), doc in self._store.items()
            if tid == tenant_id and uid == user_id
        ]
        docs.sort(key=lambda d: d.name)
        return [d.to_catalog_entry(max_desc_chars=desc_max_chars) for d in docs]

    def get_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        skill_name: str,
    ) -> SkillDocument | None:
        safe_name = validate_skill_name(skill_name)
        doc = self._store.get((tenant_id, user_id, safe_name))
        return doc.model_copy(deep=True) if doc else None

    def upsert_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        skill_name: str,
        description: str,
        content: str,
        tags: list[str] | None = None,
        version: str = "1.0.0",
    ) -> SkillDocument:
        safe_name = validate_skill_name(skill_name)
        doc = SkillDocument(
            name=safe_name,
            description=compact_one_line(description, max_chars=240),
            content=content.strip(),
            source="personal",
            version=version,
            tags=[t.strip().lower() for t in (tags or []) if t.strip()],
            owner_user_id=user_id,
            owner_tenant_id=tenant_id,
            updated_at=time.time(),
        )
        self._store[(tenant_id, user_id, safe_name)] = doc
        return doc.model_copy(deep=True)

    def delete_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        skill_name: str,
    ) -> bool:
        safe_name = validate_skill_name(skill_name)
        return self._store.pop((tenant_id, user_id, safe_name), None) is not None


class SQLiteDynamicSkillRepository(BaseDynamicSkillRepository):
    """基于标准库 sqlite3 的个人动态技能持久化仓储（零外部依赖，严格按 tenant_id + user_id 隔离）。"""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS personal_skills (
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    content TEXT NOT NULL,
                    version TEXT NOT NULL DEFAULT '1.0.0',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (tenant_id, user_id, name)
                )
                """
            )
            conn.commit()

    def list_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        desc_max_chars: int = 120,
    ) -> list[SkillCatalogEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT name, description, version, tags_json
                FROM personal_skills
                WHERE tenant_id = ? AND user_id = ?
                ORDER BY name ASC
                """,
                (tenant_id, user_id),
            ).fetchall()
        return [
            SkillCatalogEntry(
                name=str(r["name"]),
                description=compact_one_line(str(r["description"]), max_chars=desc_max_chars),
                source="personal",
                version=str(r["version"]),
                tags=json.loads(str(r["tags_json"])) if r["tags_json"] else [],
            )
            for r in rows
        ]

    def get_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        skill_name: str,
    ) -> SkillDocument | None:
        safe_name = validate_skill_name(skill_name)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT name, description, content, version, tags_json, updated_at
                FROM personal_skills
                WHERE tenant_id = ? AND user_id = ? AND name = ?
                """,
                (tenant_id, user_id, safe_name),
            ).fetchone()
        if row is None:
            return None
        return SkillDocument(
            name=str(row["name"]),
            description=str(row["description"]),
            content=str(row["content"]),
            source="personal",
            version=str(row["version"]),
            tags=json.loads(str(row["tags_json"])) if row["tags_json"] else [],
            owner_user_id=user_id,
            owner_tenant_id=tenant_id,
            updated_at=float(row["updated_at"]),
        )

    def upsert_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        skill_name: str,
        description: str,
        content: str,
        tags: list[str] | None = None,
        version: str = "1.0.0",
    ) -> SkillDocument:
        safe_name = validate_skill_name(skill_name)
        cleaned_desc = compact_one_line(description, max_chars=240)
        cleaned_content = content.strip()
        cleaned_tags = [t.strip().lower() for t in (tags or []) if t.strip()]
        now = time.time()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO personal_skills (
                    tenant_id, user_id, name, description, content, version, tags_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, user_id, name) DO UPDATE SET
                    description = excluded.description,
                    content = excluded.content,
                    version = excluded.version,
                    tags_json = excluded.tags_json,
                    updated_at = excluded.updated_at
                """,
                (
                    tenant_id,
                    user_id,
                    safe_name,
                    cleaned_desc,
                    cleaned_content,
                    version,
                    json.dumps(cleaned_tags, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()

        return SkillDocument(
            name=safe_name,
            description=cleaned_desc,
            content=cleaned_content,
            source="personal",
            version=version,
            tags=cleaned_tags,
            owner_user_id=user_id,
            owner_tenant_id=tenant_id,
            updated_at=now,
        )

    def delete_for_user(
        self,
        *,
        tenant_id: str,
        user_id: str,
        skill_name: str,
    ) -> bool:
        safe_name = validate_skill_name(skill_name)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                DELETE FROM personal_skills
                WHERE tenant_id = ? AND user_id = ? AND name = ?
                """,
                (tenant_id, user_id, safe_name),
            )
            conn.commit()
            return cursor.rowcount > 0


class SkillService:
    """技能聚合服务：合并静态 domain/skills/ 与按 ctx.user_id 隔离的个人动态技能。"""

    def __init__(
        self,
        *,
        static_loader: StaticSkillLoader,
        dynamic_repo: BaseDynamicSkillRepository,
        config: SkillsConfig | None = None,
    ) -> None:
        self.static_loader = static_loader
        self.dynamic_repo = dynamic_repo
        self.config = config or SkillsConfig()

    def list_catalog(self, ctx: RuntimeContext) -> list[SkillCatalogEntry]:
        """合并静态技能与当前用户个人技能（同名时个人技能优先覆盖），仅返回极简目录项。"""
        merged: dict[str, SkillCatalogEntry] = {}
        for entry in self.static_loader.list_catalog(ctx):
            merged[entry.name] = entry
        for entry in self.dynamic_repo.list_for_user(
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            desc_max_chars=self.config.catalog_desc_max_chars,
        ):
            merged[entry.name] = entry
        return [merged[k] for k in sorted(merged.keys())]

    def render_catalog_prompt(self, ctx: RuntimeContext) -> str:
        """渲染极简渐进式披露目录文本（仅名称 + 一句话描述，绝不含完整 SKILL.md 正文）。"""
        entries = self.list_catalog(ctx)
        if not entries:
            return ""
        lines = [
            "## 可用技能目录（渐进式按需披露）",
            "以下仅列出技能名称与一句话简介；仅当任务确实需要某项技能的完整 SOP 时，再调用 `load_skill(skill_name)` 加载完整指令：",
        ]
        for entry in entries:
            lines.append(f"- `{entry.name}` [{entry.source}]: {entry.description}")
        return "\n".join(lines)

    def load_skill(self, skill_name: str, ctx: RuntimeContext) -> SkillDocument:
        """按需加载完整 SKILL.md 指令（先做防路径穿越校验，再按个人技能 -> 静态技能顺序查找）。"""
        safe_name = validate_skill_name(skill_name)

        personal = self.dynamic_repo.get_for_user(
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            skill_name=safe_name,
        )
        if personal is not None:
            return personal

        static_doc = self.static_loader.load(safe_name, ctx)
        if static_doc is not None:
            return static_doc

        raise FileNotFoundError(f"未找到名为 '{safe_name}' 的静态技能或个人技能。")

    def save_personal_skill(
        self,
        *,
        ctx: RuntimeContext,
        skill_name: str,
        description: str,
        content: str,
        tags: list[str] | None = None,
    ) -> SkillDocument:
        safe_name = validate_skill_name(skill_name)
        if len(content) > self.config.max_skill_content_chars:
            raise ValueError(
                f"技能内容长度 {len(content)} 超过上限 {self.config.max_skill_content_chars} 字符。"
            )
        return self.dynamic_repo.upsert_for_user(
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            skill_name=safe_name,
            description=description,
            content=content,
            tags=tags,
        )

    def delete_personal_skill(self, *, ctx: RuntimeContext, skill_name: str) -> bool:
        safe_name = validate_skill_name(skill_name)
        return self.dynamic_repo.delete_for_user(
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            skill_name=safe_name,
        )
