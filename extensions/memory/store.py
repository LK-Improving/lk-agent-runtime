from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from extensions.memory.models import (
    MemoryCandidate,
    MemoryCategory,
    MemoryItem,
    UpsertAction,
    compute_content_hash,
    normalize_memory_text,
)


def _require_scope(tenant_id: str, user_id: str) -> tuple[str, str]:
    tid = tenant_id.strip()
    uid = user_id.strip()
    if not tid or not uid:
        raise ValueError("tenant_id 与 user_id 均不能为空，严禁跨用户或无归属读写记忆。")
    return tid, uid


def _tokenize_for_matching(text: str) -> set[str]:
    """零依赖中英文轻量分词（英文单词 + 中文单字/双字 bigram），无需重型向量库或 jieba。"""
    lowered = text.lower()
    tokens: set[str] = set(re.findall(r"[a-z0-9_]{2,}", lowered))
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    for run in cjk_runs:
        for ch in run:
            tokens.add(ch)
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


def _score_memory_relevance(item: MemoryItem, query: str) -> tuple[float, float, float]:
    """计算排序分值：(相关性 + 类别权重 + 重要度, 重要度, 更新时间)。"""
    category_bonus = {
        "profile": 0.25,
        "preference": 0.22,
        "constraint": 0.20,
        "fact": 0.10,
    }.get(item.category, 0.1)

    query_clean = query.strip()
    if not query_clean:
        return (category_bonus + item.importance, item.importance, item.updated_at)

    q_tokens = _tokenize_for_matching(query_clean)
    doc_text = " ".join([item.content, item.memory_key or "", " ".join(item.tags)])
    d_tokens = _tokenize_for_matching(doc_text)
    overlap = len(q_tokens & d_tokens)
    lexical = overlap / max(1, len(q_tokens))
    # 词法命中优先，未命中时仍以画像/偏好重要度与时间保底排序
    score = lexical * 2.0 + category_bonus + item.importance * 0.5
    return (score, item.importance, item.updated_at)


class BaseMemoryStore(ABC):
    """用户长期记忆持久化存储抽象接口（所有读写必须显式限定 tenant_id + user_id）。"""

    @abstractmethod
    def upsert_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        candidate: MemoryCandidate,
        source_session_id: str | None = None,
    ) -> tuple[MemoryItem, UpsertAction]:
        """写入长期记忆：支持内容哈希去重（deduplicated）与同 memory_key 冲突覆盖（updated_conflict）。"""

    @abstractmethod
    def recall(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str = "",
        top_k: int = 5,
        categories: Sequence[MemoryCategory] | None = None,
    ) -> list[MemoryItem]:
        """仅召回指定 (tenant_id, user_id) 的活跃 Top-K 长期记忆。"""

    @abstractmethod
    def list_active(
        self,
        *,
        tenant_id: str,
        user_id: str,
        limit: int = 50,
    ) -> list[MemoryItem]:
        """列出指定用户的全部活跃记忆（按更新时间倒序）。"""

    @abstractmethod
    def list_all_including_inactive(
        self,
        *,
        tenant_id: str,
        user_id: str,
        limit: int = 100,
    ) -> list[MemoryItem]:
        """列出指定用户的全部记忆（含被冲突覆盖失效的历史记录，用于审计与验证）。"""

    @abstractmethod
    def delete_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        memory_id: str,
    ) -> bool:
        """按归属删除单条记忆（无法删除其他租户或用户的记忆）。"""

    @abstractmethod
    def clear_user(self, *, tenant_id: str, user_id: str) -> int:
        """清空指定用户的全部记忆，返回删除条数。"""


class InMemoryMemoryStore(BaseMemoryStore):
    """零依赖内存长期记忆存储实现（适合单测与无盘快速演练）。"""

    def __init__(self) -> None:
        self._items: dict[str, MemoryItem] = {}

    def upsert_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        candidate: MemoryCandidate,
        source_session_id: str | None = None,
    ) -> tuple[MemoryItem, UpsertAction]:
        tid, uid = _require_scope(tenant_id, user_id)
        normalized = normalize_memory_text(candidate.content)
        content_hash = compute_content_hash(normalized)
        norm_key = candidate.memory_key.strip().lower() if candidate.memory_key else None
        now = time.time()

        active_user_items = [
            it
            for it in self._items.values()
            if it.tenant_id == tid and it.user_id == uid and it.is_active
        ]

        # 1. 内容哈希去重（同内容不重复入库，刷新时间戳与重要度）
        for existing in active_user_items:
            if existing.content_hash == content_hash:
                updated = existing.model_copy(
                    update={
                        "updated_at": now,
                        "importance": min(1.0, max(existing.importance, candidate.importance)),
                        "confidence": min(1.0, max(existing.confidence, candidate.confidence)),
                        "source_session_id": source_session_id or existing.source_session_id,
                    }
                )
                self._items[existing.memory_id] = updated
                return updated.model_copy(deep=True), "deduplicated"

        # 2. 冲突覆盖（同 tenant_id + user_id + memory_key 的旧活跃记录标记失效，写入新记录）
        new_id = f"mem_{uuid.uuid4().hex[:12]}"
        action: UpsertAction = "created"
        if norm_key:
            for existing in active_user_items:
                if existing.memory_key == norm_key:
                    self._items[existing.memory_id] = existing.model_copy(
                        update={
                            "is_active": False,
                            "superseded_by": new_id,
                            "updated_at": now,
                        }
                    )
                    action = "updated_conflict"

        new_item = MemoryItem(
            memory_id=new_id,
            tenant_id=tid,
            user_id=uid,
            category=candidate.category,
            memory_key=norm_key,
            content=normalized,
            content_hash=content_hash,
            importance=candidate.importance,
            confidence=candidate.confidence,
            is_active=True,
            source_session_id=source_session_id,
            tags=[t.strip().lower() for t in candidate.tags if t.strip()],
            created_at=now,
            updated_at=now,
        )
        self._items[new_id] = new_item
        return new_item.model_copy(deep=True), action

    def recall(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str = "",
        top_k: int = 5,
        categories: Sequence[MemoryCategory] | None = None,
    ) -> list[MemoryItem]:
        tid, uid = _require_scope(tenant_id, user_id)
        cat_set = set(categories) if categories else None
        candidates = [
            it
            for it in self._items.values()
            if it.tenant_id == tid
            and it.user_id == uid
            and it.is_active
            and (cat_set is None or it.category in cat_set)
        ]
        candidates.sort(key=lambda it: _score_memory_relevance(it, query), reverse=True)
        return [it.model_copy(deep=True) for it in candidates[: max(0, top_k)]]

    def list_active(
        self,
        *,
        tenant_id: str,
        user_id: str,
        limit: int = 50,
    ) -> list[MemoryItem]:
        tid, uid = _require_scope(tenant_id, user_id)
        items = [
            it
            for it in self._items.values()
            if it.tenant_id == tid and it.user_id == uid and it.is_active
        ]
        items.sort(key=lambda it: it.updated_at, reverse=True)
        return [it.model_copy(deep=True) for it in items[:limit]]

    def list_all_including_inactive(
        self,
        *,
        tenant_id: str,
        user_id: str,
        limit: int = 100,
    ) -> list[MemoryItem]:
        tid, uid = _require_scope(tenant_id, user_id)
        items = [
            it for it in self._items.values() if it.tenant_id == tid and it.user_id == uid
        ]
        items.sort(key=lambda it: it.updated_at, reverse=True)
        return [it.model_copy(deep=True) for it in items[:limit]]

    def delete_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        memory_id: str,
    ) -> bool:
        tid, uid = _require_scope(tenant_id, user_id)
        item = self._items.get(memory_id)
        if item is None or item.tenant_id != tid or item.user_id != uid:
            return False
        del self._items[memory_id]
        return True

    def clear_user(self, *, tenant_id: str, user_id: str) -> int:
        tid, uid = _require_scope(tenant_id, user_id)
        target_ids = [
            mid
            for mid, it in self._items.items()
            if it.tenant_id == tid and it.user_id == uid
        ]
        for mid in target_ids:
            self._items.pop(mid, None)
        return len(target_ids)


class SQLiteMemoryStore(BaseMemoryStore):
    """基于标准库 sqlite3 的轻量持久化长期记忆存储（零外部向量库依赖，强 tenant+user 隔离）。"""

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
                CREATE TABLE IF NOT EXISTS user_memories (
                    memory_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    memory_key TEXT,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 0.75,
                    confidence REAL NOT NULL DEFAULT 0.85,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    superseded_by TEXT,
                    source_session_id TEXT,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS ix_user_memories_scope_active
                ON user_memories (tenant_id, user_id, is_active, memory_key)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS ix_user_memories_scope_hash
                ON user_memories (tenant_id, user_id, is_active, content_hash)
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            memory_id=str(row["memory_id"]),
            tenant_id=str(row["tenant_id"]),
            user_id=str(row["user_id"]),
            category=str(row["category"]),  # type: ignore[arg-type]
            memory_key=str(row["memory_key"]) if row["memory_key"] is not None else None,
            content=str(row["content"]),
            content_hash=str(row["content_hash"]),
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            is_active=bool(row["is_active"]),
            superseded_by=str(row["superseded_by"]) if row["superseded_by"] is not None else None,
            source_session_id=(
                str(row["source_session_id"]) if row["source_session_id"] is not None else None
            ),
            tags=json.loads(str(row["tags_json"])) if row["tags_json"] else [],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def upsert_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        candidate: MemoryCandidate,
        source_session_id: str | None = None,
    ) -> tuple[MemoryItem, UpsertAction]:
        tid, uid = _require_scope(tenant_id, user_id)
        normalized = normalize_memory_text(candidate.content)
        content_hash = compute_content_hash(normalized)
        norm_key = candidate.memory_key.strip().lower() if candidate.memory_key else None
        now = time.time()

        with self._connect() as conn:
            # 1. 内容哈希去重
            dup_row = conn.execute(
                """
                SELECT * FROM user_memories
                WHERE tenant_id = ? AND user_id = ? AND is_active = 1 AND content_hash = ?
                LIMIT 1
                """,
                (tid, uid, content_hash),
            ).fetchone()
            if dup_row is not None:
                existing = self._row_to_item(dup_row)
                new_imp = min(1.0, max(existing.importance, candidate.importance))
                new_conf = min(1.0, max(existing.confidence, candidate.confidence))
                sess = source_session_id or existing.source_session_id
                conn.execute(
                    """
                    UPDATE user_memories
                    SET updated_at = ?, importance = ?, confidence = ?, source_session_id = ?
                    WHERE tenant_id = ? AND user_id = ? AND memory_id = ?
                    """,
                    (now, new_imp, new_conf, sess, tid, uid, existing.memory_id),
                )
                conn.commit()
                return (
                    existing.model_copy(
                        update={
                            "updated_at": now,
                            "importance": new_imp,
                            "confidence": new_conf,
                            "source_session_id": sess,
                        }
                    ),
                    "deduplicated",
                )

            # 2. 同 memory_key 冲突覆盖（标记旧记录失效并记录 superseded_by）
            new_id = f"mem_{uuid.uuid4().hex[:12]}"
            action: UpsertAction = "created"
            if norm_key:
                cur = conn.execute(
                    """
                    UPDATE user_memories
                    SET is_active = 0, superseded_by = ?, updated_at = ?
                    WHERE tenant_id = ? AND user_id = ? AND is_active = 1 AND memory_key = ?
                    """,
                    (new_id, now, tid, uid, norm_key),
                )
                if cur.rowcount and cur.rowcount > 0:
                    action = "updated_conflict"

            tags_clean = [t.strip().lower() for t in candidate.tags if t.strip()]
            conn.execute(
                """
                INSERT INTO user_memories (
                    memory_id, tenant_id, user_id, category, memory_key,
                    content, content_hash, importance, confidence,
                    is_active, superseded_by, source_session_id, tags_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, NULL, ?, ?, ?, ?)
                """,
                (
                    new_id,
                    tid,
                    uid,
                    candidate.category,
                    norm_key,
                    normalized,
                    content_hash,
                    candidate.importance,
                    candidate.confidence,
                    source_session_id,
                    json.dumps(tags_clean, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.commit()

        return (
            MemoryItem(
                memory_id=new_id,
                tenant_id=tid,
                user_id=uid,
                category=candidate.category,
                memory_key=norm_key,
                content=normalized,
                content_hash=content_hash,
                importance=candidate.importance,
                confidence=candidate.confidence,
                is_active=True,
                source_session_id=source_session_id,
                tags=tags_clean,
                created_at=now,
                updated_at=now,
            ),
            action,
        )

    def recall(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str = "",
        top_k: int = 5,
        categories: Sequence[MemoryCategory] | None = None,
    ) -> list[MemoryItem]:
        tid, uid = _require_scope(tenant_id, user_id)
        with self._connect() as conn:
            if categories:
                placeholders = ", ".join(["?"] * len(categories))
                rows = conn.execute(
                    f"""
                    SELECT * FROM user_memories
                    WHERE tenant_id = ? AND user_id = ? AND is_active = 1
                      AND category IN ({placeholders})
                    """,
                    (tid, uid, *categories),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM user_memories
                    WHERE tenant_id = ? AND user_id = ? AND is_active = 1
                    """,
                    (tid, uid),
                ).fetchall()

        items = [self._row_to_item(r) for r in rows]
        items.sort(key=lambda it: _score_memory_relevance(it, query), reverse=True)
        return items[: max(0, top_k)]

    def list_active(
        self,
        *,
        tenant_id: str,
        user_id: str,
        limit: int = 50,
    ) -> list[MemoryItem]:
        tid, uid = _require_scope(tenant_id, user_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM user_memories
                WHERE tenant_id = ? AND user_id = ? AND is_active = 1
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (tid, uid, limit),
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def list_all_including_inactive(
        self,
        *,
        tenant_id: str,
        user_id: str,
        limit: int = 100,
    ) -> list[MemoryItem]:
        tid, uid = _require_scope(tenant_id, user_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM user_memories
                WHERE tenant_id = ? AND user_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (tid, uid, limit),
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def delete_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        memory_id: str,
    ) -> bool:
        tid, uid = _require_scope(tenant_id, user_id)
        with self._connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM user_memories
                WHERE tenant_id = ? AND user_id = ? AND memory_id = ?
                """,
                (tid, uid, memory_id),
            )
            conn.commit()
            return bool(cur.rowcount and cur.rowcount > 0)

    def clear_user(self, *, tenant_id: str, user_id: str) -> int:
        tid, uid = _require_scope(tenant_id, user_id)
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM user_memories WHERE tenant_id = ? AND user_id = ?",
                (tid, uid),
            )
            conn.commit()
            return int(cur.rowcount or 0)
