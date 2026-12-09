"""结构化用户档案、待确认提议与 run 内冻结快照的 PostgreSQL 仓储。"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import psycopg.errors
from psycopg.types.json import Jsonb

from agent_runtime.adapters.postgres.connection import Connection, Row
from agent_runtime.context.boundary import require_memory_boundary
from agent_runtime.contracts.hashing import canonical_hash, canonical_json
from agent_runtime.contracts.runtime import ClaimedRun, Principal, RuntimeFault
from agent_runtime.contracts.user_memory import (
    ConfirmMemoryProposalRequest,
    CreateUserMemoryRequest,
    DeleteUserMemoryRequest,
    MemoryKind,
    MemoryProposalState,
    UpdateUserMemoryRequest,
    UserMemoryItem,
    UserMemoryProfile,
    UserMemoryProposal,
    UserMemorySnapshot,
    UserMemorySnapshotEntry,
    memory_content_hash,
    snapshot_content_hash,
)

if TYPE_CHECKING:
    from agent_runtime.adapters.execution_postgres import PostgresExecutionStore


def _scope_lock_key(principal: Principal) -> int:
    """将服务端主体范围映射为稳定的 64 位有符号咨询锁键。"""
    raw = canonical_json(
        {
            "lock": "user_memory_scope",
            "tenant_id": principal.tenant_id,
            "subject_id": principal.subject_id,
            "application_id": principal.application_id,
        }
    )
    return int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest()[:8], "big", signed=True)


def _item_from_row(row: Row) -> UserMemoryItem:
    return UserMemoryItem.model_validate(
        {
            "memory_id": row["memory_id"],
            "kind": row["kind"],
            "item_key": row["item_key"],
            "text": row["text"],
            "content_hash": row["content_hash"],
            "source_kind": row["source_kind"],
            "source_ref": row["source_ref"] or {},
            "revision": row["revision"],
            "state": row["state"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "deleted_at": row["deleted_at"],
            "purged_at": row["purged_at"],
        }
    )


def _proposal_from_row(row: Row) -> UserMemoryProposal:
    return UserMemoryProposal.model_validate(
        {
            "proposal_id": row["proposal_id"],
            "run_id": row["run_id"],
            "session_id": row["session_id"],
            "operation_id": row["operation_id"],
            "logical_call_id": row["logical_call_id"],
            "kind": row["kind"],
            "item_key": row["item_key"],
            "text": row["text"],
            "state": row["state"],
            "expires_at": row["expires_at"],
            "memory_id": row["memory_id"],
            "created_at": row["created_at"],
            "decided_at": row["decided_at"],
            "purged_at": row["purged_at"],
        }
    )


def _snapshot_from_row(row: Row) -> UserMemorySnapshot:
    payload = row["payload"]
    constraints: tuple[UserMemorySnapshotEntry, ...] = ()
    preferences: tuple[UserMemorySnapshotEntry, ...] = ()
    if isinstance(payload, dict):
        constraints = tuple(
            UserMemorySnapshotEntry.model_validate(entry)
            for entry in payload.get("constraints", [])
        )
        preferences = tuple(
            UserMemorySnapshotEntry.model_validate(entry)
            for entry in payload.get("preferences", [])
        )
    return UserMemorySnapshot(
        run_id=row["run_id"],
        constraints=constraints,
        preferences=preferences,
        content_hash=row["content_hash"],
        captured_at=row["captured_at"],
        purged_at=row["purged_at"],
    )


class PostgresUserMemory:
    """基于独立 Schema `runtime_user_memory` 的用户档案仓储。"""

    def __init__(
        self, store: PostgresExecutionStore, profile: UserMemoryProfile | None = None
    ) -> None:
        self.store = store
        self.profile = profile or UserMemoryProfile()

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[Connection]:
        try:
            async with self.store._transaction() as conn:
                yield conn
        except (psycopg.errors.UndefinedTable, psycopg.errors.InvalidSchemaName):
            raise RuntimeFault("USER_MEMORY_SCHEMA_NOT_INSTALLED", 503) from None

    async def require_schema(self) -> None:
        """校验可选用户记忆 Schema 与版本已显式迁移安装。"""
        async with self._transaction() as conn:
            exists = await (
                await conn.execute("SELECT to_regclass('runtime_user_memory.schema_versions')")
            ).fetchone()
            if exists is None or exists["to_regclass"] is None:
                raise RuntimeFault("USER_MEMORY_SCHEMA_NOT_INSTALLED", 503)
            rows = await (
                await conn.execute(
                    "SELECT version FROM runtime_user_memory.schema_versions ORDER BY version"
                )
            ).fetchall()
            if [row["version"] for row in rows] != [1]:
                raise RuntimeFault("USER_MEMORY_SCHEMA_NOT_INSTALLED", 503)

    async def _lock_scope(self, conn: Connection, principal: Principal) -> None:
        await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_scope_lock_key(principal),))

    async def _authorize_run_in_tx(
        self, conn: Connection, run: ClaimedRun, owner: str
    ) -> tuple[Row, Row]:
        """复用核心执行授权（session->run 锁、撤权、生命周期、取消与清单绑定），并拒绝评测会话。"""
        row, manifest = await self.store.authorize_extension_in_transaction(
            conn, run.principal, owner, run.run_id
        )
        if row["session_id"] != run.session_id:
            raise RuntimeFault("EXTENSION_SESSION_MISMATCH", 409)
        if manifest.content_hash() != run.manifest.content_hash():
            raise RuntimeFault("USER_MEMORY_PROFILE_MISMATCH", 409)
        if not isinstance(require_memory_boundary(manifest), UserMemoryProfile):
            raise RuntimeFault("USER_MEMORY_PROFILE_MISMATCH", 409)
        session = await self.store._one(
            conn,
            "SELECT * FROM runtime.sessions WHERE session_id = %s",
            (run.session_id,),
        )
        if session["evaluation_context_id"] is not None:
            raise RuntimeFault("USER_MEMORY_EVALUATION_FORBIDDEN", 422)
        return session, row

    async def _check_quota(
        self,
        conn: Connection,
        principal: Principal,
        *,
        kind: MemoryKind,
        delta_items: int,
        delta_chars: int,
        profile: UserMemoryProfile,
    ) -> None:
        stats = await self.store._one(
            conn,
            """SELECT
                   count(*) FILTER (WHERE kind = %s) AS kind_count,
                   coalesce(sum(length(text)), 0) AS total_chars
               FROM runtime_user_memory.user_memory_items
               WHERE tenant_id = %s AND subject_id = %s AND application_id = %s
                 AND state = 'active'""",
            (kind, principal.tenant_id, principal.subject_id, principal.application_id),
        )
        if (
            int(stats["kind_count"]) + delta_items > profile.max_items_for(kind)
            or int(stats["total_chars"]) + delta_chars > profile.max_total_chars
        ):
            raise RuntimeFault("USER_MEMORY_LIMIT_EXCEEDED", 422)

    async def _ensure_item_key_available(
        self, conn: Connection, principal: Principal, kind: MemoryKind, item_key: str | None
    ) -> None:
        if item_key is None:
            return
        conflict = await (
            await conn.execute(
                """SELECT 1 FROM runtime_user_memory.user_memory_items
                   WHERE tenant_id = %s AND subject_id = %s AND application_id = %s
                     AND kind = %s AND item_key = %s AND state = 'active'""",
                (
                    principal.tenant_id,
                    principal.subject_id,
                    principal.application_id,
                    kind,
                    item_key,
                ),
            )
        ).fetchone()
        if conflict is not None:
            raise RuntimeFault("USER_MEMORY_KEY_CONFLICT", 409)

    async def list_active(
        self, principal: Principal, kind: MemoryKind | None = None
    ) -> tuple[UserMemoryItem, ...]:
        self.store._role(principal, "user")
        async with self._transaction() as conn:
            sql = (
                "SELECT * FROM runtime_user_memory.user_memory_items "
                "WHERE tenant_id = %s AND subject_id = %s AND application_id = %s "
                "AND state = 'active'"
            )
            params: list[Any] = [
                principal.tenant_id,
                principal.subject_id,
                principal.application_id,
            ]
            if kind is not None:
                sql += " AND kind = %s"
                params.append(kind)
            sql += " ORDER BY memory_id"
            rows = await (await conn.execute(sql, tuple(params))).fetchall()
            return tuple(_item_from_row(row) for row in rows)

    async def create(
        self, principal: Principal, request: CreateUserMemoryRequest
    ) -> UserMemoryItem:
        self.store._role(principal, "user")
        if len(request.text) > self.profile.max_chars_for(request.kind):
            raise RuntimeFault("USER_MEMORY_LIMIT_EXCEEDED", 422)
        fingerprint = canonical_hash(
            {
                "op": "create",
                "kind": request.kind,
                "text": request.text,
                "item_key": request.item_key,
            }
        )
        async with self._transaction() as conn:
            await self.store._admit(conn, principal)
            await self._lock_scope(conn, principal)
            existing = await (
                await conn.execute(
                    """SELECT * FROM runtime_user_memory.user_memory_items
                       WHERE tenant_id = %s AND subject_id = %s AND application_id = %s
                         AND idempotency_key = %s""",
                    (
                        principal.tenant_id,
                        principal.subject_id,
                        principal.application_id,
                        request.idempotency_key,
                    ),
                )
            ).fetchone()
            if existing is not None:
                if existing["request_fingerprint"] != fingerprint:
                    raise RuntimeFault("USER_MEMORY_IDEMPOTENCY_CONFLICT", 409)
                return _item_from_row(existing)
            await self._ensure_item_key_available(conn, principal, request.kind, request.item_key)
            await self._check_quota(
                conn,
                principal,
                kind=request.kind,
                delta_items=1,
                delta_chars=len(request.text),
                profile=self.profile,
            )
            memory_id = f"mem_{uuid4().hex}"
            digest = memory_content_hash(
                tenant_id=principal.tenant_id,
                subject_id=principal.subject_id,
                application_id=principal.application_id,
                kind=request.kind,
                item_key=request.item_key,
                text=request.text,
                source_kind="user_api",
                source_ref={},
            )
            inserted = await self.store._one(
                conn,
                """INSERT INTO runtime_user_memory.user_memory_items
                   (memory_id, tenant_id, subject_id, application_id, kind, item_key, text,
                    content_hash, source_kind, source_ref, revision, state, idempotency_key,
                    request_fingerprint)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'user_api', '{}'::jsonb, 1, 'active',
                           %s, %s)
                   RETURNING *""",
                (
                    memory_id,
                    principal.tenant_id,
                    principal.subject_id,
                    principal.application_id,
                    request.kind,
                    request.item_key,
                    request.text,
                    digest,
                    request.idempotency_key,
                    fingerprint,
                ),
            )
            await self.store._audit(conn, principal, "user_memory.created", memory_id)
            return _item_from_row(inserted)

    async def update(
        self, principal: Principal, memory_id: str, request: UpdateUserMemoryRequest
    ) -> UserMemoryItem:
        self.store._role(principal, "user")
        async with self._transaction() as conn:
            await self.store._admit(conn, principal)
            await self._lock_scope(conn, principal)
            row = await (
                await conn.execute(
                    """SELECT * FROM runtime_user_memory.user_memory_items
                       WHERE memory_id = %s AND tenant_id = %s AND subject_id = %s
                         AND application_id = %s FOR UPDATE""",
                    (
                        memory_id,
                        principal.tenant_id,
                        principal.subject_id,
                        principal.application_id,
                    ),
                )
            ).fetchone()
            if row is None:
                raise RuntimeFault("USER_MEMORY_NOT_FOUND", 404)
            if row["state"] != "active" or row["revision"] != request.expected_revision:
                raise RuntimeFault("USER_MEMORY_REVISION_CONFLICT", 409)
            kind: MemoryKind = row["kind"]
            if len(request.text) > self.profile.max_chars_for(kind):
                raise RuntimeFault("USER_MEMORY_LIMIT_EXCEEDED", 422)
            await self._check_quota(
                conn,
                principal,
                kind=kind,
                delta_items=0,
                delta_chars=len(request.text) - len(row["text"]),
                profile=self.profile,
            )
            digest = memory_content_hash(
                tenant_id=principal.tenant_id,
                subject_id=principal.subject_id,
                application_id=principal.application_id,
                kind=kind,
                item_key=row["item_key"],
                text=request.text,
                source_kind=row["source_kind"],
                source_ref=row["source_ref"] or {},
            )
            updated = await (
                await conn.execute(
                    """UPDATE runtime_user_memory.user_memory_items
                       SET text = %s, content_hash = %s, revision = revision + 1,
                           updated_at = clock_timestamp()
                       WHERE memory_id = %s AND revision = %s
                       RETURNING *""",
                    (request.text, digest, memory_id, request.expected_revision),
                )
            ).fetchone()
            if updated is None:
                raise RuntimeFault("USER_MEMORY_REVISION_CONFLICT", 409)
            await self.store._audit(conn, principal, "user_memory.updated", memory_id)
            return _item_from_row(updated)

    async def delete(
        self, principal: Principal, memory_id: str, request: DeleteUserMemoryRequest
    ) -> UserMemoryItem:
        self.store._role(principal, "user")
        async with self._transaction() as conn:
            await self.store._admit(conn, principal)
            await self._lock_scope(conn, principal)
            row = await (
                await conn.execute(
                    """SELECT * FROM runtime_user_memory.user_memory_items
                       WHERE memory_id = %s AND tenant_id = %s AND subject_id = %s
                         AND application_id = %s FOR UPDATE""",
                    (
                        memory_id,
                        principal.tenant_id,
                        principal.subject_id,
                        principal.application_id,
                    ),
                )
            ).fetchone()
            if row is None:
                raise RuntimeFault("USER_MEMORY_NOT_FOUND", 404)
            if row["state"] != "active" or row["revision"] != request.expected_revision:
                raise RuntimeFault("USER_MEMORY_REVISION_CONFLICT", 409)
            updated = await (
                await conn.execute(
                    """UPDATE runtime_user_memory.user_memory_items
                       SET state = 'deleted', text = NULL, revision = revision + 1,
                           updated_at = clock_timestamp(), deleted_at = clock_timestamp(),
                           purged_at = clock_timestamp()
                       WHERE memory_id = %s AND revision = %s
                       RETURNING *""",
                    (memory_id, request.expected_revision),
                )
            ).fetchone()
            if updated is None:
                raise RuntimeFault("USER_MEMORY_REVISION_CONFLICT", 409)
            await self.store._audit(conn, principal, "user_memory.deleted", memory_id)
            return _item_from_row(updated)

    async def list_proposals(
        self,
        principal: Principal,
        *,
        state: MemoryProposalState | None = None,
        session_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[UserMemoryProposal, ...]:
        self.store._role(principal, "user")
        async with self._transaction() as conn:
            # 先取主体范围咨询锁并按主键确定顺序跳过已锁行，避免与并发确认/会话清理死锁。
            await self._lock_scope(conn, principal)
            await conn.execute(
                """UPDATE runtime_user_memory.user_memory_proposals
                   SET state = 'expired', text = NULL,
                       decided_at = coalesce(decided_at, clock_timestamp()),
                       purged_at = coalesce(purged_at, clock_timestamp())
                   WHERE proposal_id IN (
                       SELECT proposal_id
                       FROM runtime_user_memory.user_memory_proposals
                       WHERE tenant_id = %s AND subject_id = %s AND application_id = %s
                         AND state = 'pending' AND expires_at <= clock_timestamp()
                       ORDER BY proposal_id
                       FOR UPDATE SKIP LOCKED
                   )""",
                (principal.tenant_id, principal.subject_id, principal.application_id),
            )
            sql = (
                "SELECT *, clock_timestamp() AS observed_at "
                "FROM runtime_user_memory.user_memory_proposals "
                "WHERE tenant_id = %s AND subject_id = %s AND application_id = %s"
            )
            params: list[Any] = [
                principal.tenant_id,
                principal.subject_id,
                principal.application_id,
            ]
            if session_id is not None:
                sql += " AND session_id = %s"
                params.append(session_id)
            if run_id is not None:
                sql += " AND run_id = %s"
                params.append(run_id)
            sql += " ORDER BY created_at DESC, proposal_id DESC"
            rows = await (await conn.execute(sql, tuple(params))).fetchall()
            visible: list[UserMemoryProposal] = []
            for row in rows:
                current = dict(row)
                # 跳过锁未写上的过期行不能把正文返回给客户端。
                if current["state"] == "pending" and current["expires_at"] <= current["observed_at"]:
                    current["state"] = "expired"
                    current["text"] = None
                    current["decided_at"] = current["observed_at"]
                    current["purged_at"] = current["observed_at"]
                if state is not None and current["state"] != state:
                    continue
                visible.append(_proposal_from_row(current))
            return tuple(visible)

    async def stage_proposal(
        self,
        run: ClaimedRun,
        owner: str,
        operation_id: str,
        logical_call_id: str,
        kind: MemoryKind,
        text: str,
        item_key: str | None = None,
    ) -> UserMemoryProposal:
        boundary = require_memory_boundary(run.manifest)
        if not isinstance(boundary, UserMemoryProfile):
            raise RuntimeFault("USER_MEMORY_PROFILE_MISMATCH", 409)
        if not text.strip():
            raise RuntimeFault("INVALID_REQUEST", 422)
        if len(text) > boundary.max_chars_for(kind):
            raise RuntimeFault("USER_MEMORY_LIMIT_EXCEEDED", 422)
        binding = next(
            (b for b in run.manifest.spec.allowed_tools if b.name == "user_memory_propose"),
            None,
        )
        if binding is None:
            raise RuntimeFault("TOOL_NOT_ALLOWED", 403)
        fingerprint = canonical_hash({"kind": kind, "item_key": item_key, "text": text})
        async with self._transaction() as conn:
            _, row = await self._authorize_run_in_tx(conn, run, owner)
            existing = await (
                await conn.execute(
                    """SELECT * FROM runtime_user_memory.user_memory_proposals
                       WHERE run_id = %s AND logical_call_id = %s""",
                    (run.run_id, logical_call_id),
                )
            ).fetchone()
            if existing is not None:
                if existing["request_fingerprint"] != fingerprint:
                    raise RuntimeFault("LOGICAL_CALL_CONFLICT", 409)
                return _proposal_from_row(existing)
            used = await self.store._one(
                conn,
                "SELECT count(*) AS count FROM runtime_user_memory.user_memory_proposals "
                "WHERE run_id = %s",
                (run.run_id,),
            )
            if (
                int(used["count"]) >= binding.max_operations_per_run
                or row["tool_dispatches"] >= run.manifest.spec.execution_limits.max_tool_dispatches
            ):
                raise RuntimeFault("TOOL_DISPATCH_LIMIT", 429)
            await conn.execute(
                "UPDATE runtime.runs SET tool_dispatches = tool_dispatches + 1 WHERE run_id = %s",
                (run.run_id,),
            )
            proposal_id = f"mprop_{uuid4().hex}"
            expires_at = row["now"] + timedelta(seconds=boundary.proposal_ttl_seconds)
            inserted = await self.store._one(
                conn,
                """INSERT INTO runtime_user_memory.user_memory_proposals
                   (proposal_id, tenant_id, subject_id, application_id, run_id, session_id,
                    operation_id, logical_call_id, kind, item_key, text, request_fingerprint, state, expires_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending', %s)
                   RETURNING *""",
                (
                    proposal_id,
                    run.principal.tenant_id,
                    run.principal.subject_id,
                    run.principal.application_id,
                    run.run_id,
                    run.session_id,
                    operation_id,
                    logical_call_id,
                    kind,
                    item_key,
                    text,
                    fingerprint,
                    expires_at,
                ),
            )
            await self.store._event(
                conn,
                run.run_id,
                "user_memory.proposed",
                {
                    "proposal_id": proposal_id,
                    "kind": kind,
                    "item_key": item_key,
                    "expires_at": inserted["expires_at"].isoformat(),
                },
            )
            await self.store._audit(conn, run.principal, "user_memory.proposed", proposal_id)
            return _proposal_from_row(inserted)

    async def confirm(
        self, principal: Principal, proposal_id: str, request: ConfirmMemoryProposalRequest
    ) -> tuple[UserMemoryProposal, UserMemoryItem]:
        self.store._role(principal, "user")
        fingerprint = canonical_hash({"op": "confirm", "proposal_id": proposal_id})
        expired_to_close = False
        async with self._transaction() as conn:
            await self.store._admit(conn, principal)
            await self._lock_scope(conn, principal)
            proposal = await (
                await conn.execute(
                    """SELECT *, clock_timestamp() AS now
                       FROM runtime_user_memory.user_memory_proposals
                       WHERE proposal_id = %s AND tenant_id = %s AND subject_id = %s
                         AND application_id = %s FOR UPDATE""",
                    (
                        proposal_id,
                        principal.tenant_id,
                        principal.subject_id,
                        principal.application_id,
                    ),
                )
            ).fetchone()
            if proposal is None:
                raise RuntimeFault("USER_MEMORY_PROPOSAL_NOT_FOUND", 404)
            existing = await (
                await conn.execute(
                    """SELECT * FROM runtime_user_memory.user_memory_items
                       WHERE tenant_id = %s AND subject_id = %s AND application_id = %s
                         AND idempotency_key = %s""",
                    (
                        principal.tenant_id,
                        principal.subject_id,
                        principal.application_id,
                        request.idempotency_key,
                    ),
                )
            ).fetchone()
            if existing is not None:
                if (
                    existing["request_fingerprint"] == fingerprint
                    and proposal["state"] == "confirmed"
                    and proposal["memory_id"] == existing["memory_id"]
                ):
                    return _proposal_from_row(proposal), _item_from_row(existing)
                raise RuntimeFault("USER_MEMORY_IDEMPOTENCY_CONFLICT", 409)
            if proposal["state"] != "pending":
                raise RuntimeFault("USER_MEMORY_PROPOSAL_CLOSED", 409)
            if proposal["now"] >= proposal["expires_at"] or proposal["text"] is None:
                await conn.execute(
                    """UPDATE runtime_user_memory.user_memory_proposals
                       SET state = 'expired', text = NULL,
                           decided_at = coalesce(decided_at, clock_timestamp()),
                           purged_at = coalesce(purged_at, clock_timestamp())
                       WHERE proposal_id = %s""",
                    (proposal_id,),
                )
                expired_to_close = True
            else:
                kind: MemoryKind = proposal["kind"]
                text: str = proposal["text"]
                if len(text) > self.profile.max_chars_for(kind):
                    raise RuntimeFault("USER_MEMORY_LIMIT_EXCEEDED", 422)
                await self._ensure_item_key_available(conn, principal, kind, proposal["item_key"])
                await self._check_quota(
                    conn,
                    principal,
                    kind=kind,
                    delta_items=1,
                    delta_chars=len(text),
                    profile=self.profile,
                )
                memory_id = f"mem_{uuid4().hex}"
                source_ref: dict[str, Any] = {
                    "proposal_id": proposal_id,
                    "session_id": proposal["session_id"],
                    "run_id": proposal["run_id"],
                }
                digest = memory_content_hash(
                    tenant_id=principal.tenant_id,
                    subject_id=principal.subject_id,
                    application_id=principal.application_id,
                    kind=kind,
                    item_key=proposal["item_key"],
                    text=text,
                    source_kind="confirmed_proposal",
                    source_ref=source_ref,
                )
                inserted_item = await self.store._one(
                    conn,
                    """INSERT INTO runtime_user_memory.user_memory_items
                       (memory_id, tenant_id, subject_id, application_id, kind, item_key, text,
                        content_hash, source_kind, source_ref, revision, state, idempotency_key,
                        request_fingerprint)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'confirmed_proposal', %s, 1,
                               'active', %s, %s)
                       RETURNING *""",
                    (
                        memory_id,
                        principal.tenant_id,
                        principal.subject_id,
                        principal.application_id,
                        kind,
                        proposal["item_key"],
                        text,
                        digest,
                        Jsonb(source_ref),
                        request.idempotency_key,
                        fingerprint,
                    ),
                )
                updated_proposal = await self.store._one(
                    conn,
                    """UPDATE runtime_user_memory.user_memory_proposals
                       SET state = 'confirmed', memory_id = %s, decided_at = clock_timestamp()
                       WHERE proposal_id = %s
                       RETURNING *""",
                    (memory_id, proposal_id),
                )
                await self.store._audit(
                    conn, principal, "user_memory.proposal_confirmed", proposal_id
                )
                await self.store._audit(conn, principal, "user_memory.created", memory_id)
                return _proposal_from_row(updated_proposal), _item_from_row(inserted_item)
        if expired_to_close:
            raise RuntimeFault("USER_MEMORY_PROPOSAL_CLOSED", 409)
        raise RuntimeFault("USER_MEMORY_PROPOSAL_CLOSED", 409)

    async def reject(self, principal: Principal, proposal_id: str) -> UserMemoryProposal:
        self.store._role(principal, "user")
        expired_to_close = False
        async with self._transaction() as conn:
            await self.store._admit(conn, principal)
            await self._lock_scope(conn, principal)
            proposal = await (
                await conn.execute(
                    """SELECT *, clock_timestamp() AS now
                       FROM runtime_user_memory.user_memory_proposals
                       WHERE proposal_id = %s AND tenant_id = %s AND subject_id = %s
                         AND application_id = %s FOR UPDATE""",
                    (
                        proposal_id,
                        principal.tenant_id,
                        principal.subject_id,
                        principal.application_id,
                    ),
                )
            ).fetchone()
            if proposal is None:
                raise RuntimeFault("USER_MEMORY_PROPOSAL_NOT_FOUND", 404)
            if proposal["state"] != "pending":
                raise RuntimeFault("USER_MEMORY_PROPOSAL_CLOSED", 409)
            if proposal["now"] >= proposal["expires_at"]:
                await conn.execute(
                    """UPDATE runtime_user_memory.user_memory_proposals
                       SET state = 'expired', text = NULL,
                           decided_at = coalesce(decided_at, clock_timestamp()),
                           purged_at = coalesce(purged_at, clock_timestamp())
                       WHERE proposal_id = %s""",
                    (proposal_id,),
                )
                expired_to_close = True
            else:
                updated = await self.store._one(
                    conn,
                    """UPDATE runtime_user_memory.user_memory_proposals
                       SET state = 'rejected', text = NULL, decided_at = clock_timestamp(),
                           purged_at = clock_timestamp()
                       WHERE proposal_id = %s
                       RETURNING *""",
                    (proposal_id,),
                )
                await self.store._audit(
                    conn, principal, "user_memory.proposal_rejected", proposal_id
                )
                return _proposal_from_row(updated)
        if expired_to_close:
            raise RuntimeFault("USER_MEMORY_PROPOSAL_CLOSED", 409)
        raise RuntimeFault("USER_MEMORY_PROPOSAL_CLOSED", 409)

    async def capture_snapshot(self, run: ClaimedRun, owner: str) -> UserMemorySnapshot:
        boundary = require_memory_boundary(run.manifest)
        if not isinstance(boundary, UserMemoryProfile):
            raise RuntimeFault("USER_MEMORY_PROFILE_MISMATCH", 409)
        async with self._transaction() as conn:
            await self._authorize_run_in_tx(conn, run, owner)
            existing = await (
                await conn.execute(
                    "SELECT * FROM runtime_user_memory.run_user_memory_snapshots "
                    "WHERE run_id = %s",
                    (run.run_id,),
                )
            ).fetchone()
            if existing is not None:
                return _snapshot_from_row(existing)
            rows = await (
                await conn.execute(
                    """SELECT memory_id, kind, text
                       FROM runtime_user_memory.user_memory_items
                       WHERE tenant_id = %s AND subject_id = %s AND application_id = %s
                         AND state = 'active'
                       ORDER BY memory_id""",
                    (
                        run.principal.tenant_id,
                        run.principal.subject_id,
                        run.principal.application_id,
                    ),
                )
            ).fetchall()
            constraints = tuple(
                UserMemorySnapshotEntry(memory_id=r["memory_id"], text=r["text"])
                for r in rows
                if r["kind"] == "constraint"
            )
            preferences = tuple(
                UserMemorySnapshotEntry(memory_id=r["memory_id"], text=r["text"])
                for r in rows
                if r["kind"] == "preference"
            )
            digest = snapshot_content_hash(constraints, preferences)
            payload = {
                "constraints": [entry.model_dump(mode="json") for entry in constraints],
                "preferences": [entry.model_dump(mode="json") for entry in preferences],
            }
            inserted = await self.store._one(
                conn,
                """INSERT INTO runtime_user_memory.run_user_memory_snapshots
                   (run_id, session_id, payload, content_hash)
                   VALUES (%s, %s, %s, %s)
                   RETURNING *""",
                (run.run_id, run.session_id, Jsonb(payload), digest),
            )
            await self.store._audit(
                conn, run.principal, "user_memory.snapshot_captured", digest
            )
            return _snapshot_from_row(inserted)
