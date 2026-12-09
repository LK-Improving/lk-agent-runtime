"""在同一事务内比较并切换 active 指针、保存精确发布审计。"""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

from agent_runtime.adapters.evaluation_files import bounded_read, read_freeze
from agent_runtime.adapters.postgres.evaluations import PostgresEvaluationContexts
from agent_runtime.adapters.runtime_postgres import PostgresRuntimeStore
from agent_runtime.context.boundary import require_memory_boundary
from agent_runtime.contracts.activation import ActivationPolicy, ActivationRequest
from agent_runtime.contracts.evaluation_versions import ExecutionVersion
from agent_runtime.contracts.release import EvaluationContext, ReleaseManifest
from agent_runtime.contracts.runtime import Principal, RuntimeFault
from agent_runtime.contracts.user_memory import UserMemoryProfile
from agent_runtime.evaluation.activation import verify_report
from agent_runtime.evaluation.assets import decode


def require_publisher(actor: Principal, agent_id: str) -> None:
    if "publisher" not in actor.roles or f"agent:{agent_id}:publish" not in actor.resource_scopes:
        raise RuntimeFault("FORBIDDEN", 403)


class PostgresReleaseActivation:
    def __init__(
        self, store: PostgresRuntimeStore, directory: Path,
        observe: Callable[[ReleaseManifest], ExecutionVersion],
        current_identity: Callable[[Principal], Principal],
        *,
        user_memory_enabled: bool = False,
    ) -> None:
        self.store = store
        self.directory = directory
        self.observe = observe
        self.current_identity = current_identity
        self.user_memory_enabled = user_memory_enabled

    def _resolve_directory(self, agent_id: str) -> Path:
        """多 Agent 共存时优先读取 {directory}/{agent_id}/，否则向后兼容单 Agent 平面目录。"""
        scoped = self.directory / agent_id
        if scoped.is_dir() and (scoped / "policy.json").is_file():
            return scoped
        return self.directory

    def _verify(
        self, actor: Principal, agent_id: str, request: ActivationRequest, candidate: ReleaseManifest,
    ) -> tuple[ActivationPolicy, EvaluationContext]:
        target_dir = self._resolve_directory(agent_id)
        try:
            policy = ActivationPolicy.model_validate_json(bounded_read(target_dir / "policy.json"))
            if (policy.tenant_id, policy.application_id, policy.agent_id, policy.report_hash) != (
                actor.tenant_id, actor.application_id, agent_id, request.report_hash
            ):
                raise RuntimeFault("ACTIVATION_REPORT_NOT_APPROVED", 403)
            frozen, blobs = read_freeze(target_dir / "freeze")
            report = decode(bounded_read(target_dir / "report.json"))
            collection = decode(bounded_read(target_dir / "collection.json"))
            if not isinstance(collection, dict) or not isinstance(report, dict):
                raise ValueError("发布材料必须是 JSON 对象")
            context = verify_report(policy, candidate, frozen, blobs, collection, report)
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            raise RuntimeFault("ACTIVATION_EVIDENCE_UNAVAILABLE", 503) from None
        if self.observe(candidate).differences(candidate):
            raise RuntimeFault("ACTIVATION_INSTALLED_VERSION_MISMATCH")
        return policy, context

    async def activate(self, actor: Principal, agent_id: str, request: ActivationRequest) -> dict[str, str]:
        require_publisher(actor, agent_id)
        async with self.store._transaction() as conn:
            await self.store._admit(conn, actor)
            row = await self.store._release(conn, actor, request.release_id)
            candidate = ReleaseManifest.model_validate(row["manifest"])
            if (
                candidate.spec.agent_id != agent_id or row["agent_id"] != agent_id
                or candidate.spec.release_id != request.release_id
                or row["manifest_hash"] != request.manifest_hash
                or candidate.content_hash() != request.manifest_hash
            ):
                raise RuntimeFault("ACTIVATION_CANDIDATE_MISMATCH")
            boundary = require_memory_boundary(candidate)
            if isinstance(boundary, UserMemoryProfile) and not self.user_memory_enabled:
                raise RuntimeFault("USER_MEMORY_NOT_INSTALLED", 503)

        # 回放和工作树取证均在数据库事务外完成。
        policy, context = await asyncio.to_thread(self._verify, actor, agent_id, request, candidate)
        scope = (actor.tenant_id, actor.application_id, agent_id)
        async with self.store._transaction() as conn:
            await self.store._lock_tenant(conn, actor)
            require_publisher(await asyncio.to_thread(self.current_identity, actor), agent_id)
            row = await self.store._one(
                conn,
                """SELECT manifest_hash, manifest, agent_id FROM runtime.releases
                   WHERE tenant_id=%s AND application_id=%s AND release_id=%s FOR SHARE""",
                (*scope[:2], request.release_id),
            )
            if (row["manifest_hash"] != request.manifest_hash or row["agent_id"] != agent_id
                    or row["manifest"] != candidate.model_dump(mode="json")):
                raise RuntimeFault("ACTIVATION_CANDIDATE_MISMATCH")
            evidence = await self.store._one(
                conn,
                """SELECT *, expires_at > clock_timestamp() AS live
                   FROM runtime.evaluation_contexts
                   WHERE tenant_id=%s AND application_id=%s AND release_id=%s AND context_id=%s FOR SHARE""",
                (*scope[:2], request.release_id, context.context_id),
            )
            if (evidence["revoked_at"] is not None or not evidence["live"]
                    or PostgresEvaluationContexts.binding(evidence) != context):
                raise RuntimeFault("ACTIVATION_EVALUATION_CONTEXT_INVALID")
            current = await (await conn.execute(
                """SELECT release_id FROM runtime.active_releases
                   WHERE tenant_id=%s AND application_id=%s AND agent_id=%s FOR UPDATE""", scope,
            )).fetchone()
            previous = current["release_id"] if current else None
            if previous != request.expected_active_release_id:
                raise RuntimeFault("ACTIVATION_ACTIVE_RELEASE_CONFLICT")
            await conn.execute(
                """INSERT INTO runtime.active_releases (tenant_id, application_id, agent_id, release_id)
                   VALUES (%s,%s,%s,%s) ON CONFLICT (tenant_id, application_id, agent_id)
                   DO UPDATE SET release_id=EXCLUDED.release_id""", (*scope, request.release_id),
            )
            await self.store._audit(conn, actor, "release.activated", json.dumps({
                **policy.model_dump(mode="json"), "context_id": context.context_id,
                "release_id": request.release_id, "manifest_hash": request.manifest_hash,
                "previous_release_id": previous,
            }, sort_keys=True))
        return {"release_id": request.release_id, "manifest_hash": request.manifest_hash,
                "report_hash": request.report_hash}
