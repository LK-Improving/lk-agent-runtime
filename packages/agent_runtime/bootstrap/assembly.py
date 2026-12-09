"""组合根门面：区分 API 共享装配与 Worker 逐 Agent 执行装配，保留 DevelopmentAssembly 兼容入口。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_runtime.bootstrap.execution import WorkerExecutionAssembly
from agent_runtime.bootstrap.providers import load_model_runtime
from agent_runtime.bootstrap.shared import SharedRuntimeAssembly
from agent_runtime.bootstrap.versioning import (
    AgentReleaseRecord,
    DependencySnapshot,
    ReleaseVerifier,
    file_hash,
    inspect_dependencies,
    source_hash,
)
from agent_runtime.contracts.evaluation_versions import ExecutionVersion
from agent_runtime.contracts.plugins import AgentPlugin
from agent_runtime.contracts.release import ReleaseManifest
from agent_runtime.contracts.runtime import AnswerCandidate, ClaimedRun, Principal, RuntimeFault
from agent_runtime.contracts.state import ValidationReport
from agent_runtime.contracts.writes import ReconcileRequest, WriteOperation
from agent_runtime.graphs.agent import AgentEngine
from agent_runtime.runtime.extensions import RegisteredExtension

__all__ = [
    "AgentReleaseRecord",
    "DependencySnapshot",
    "DevelopmentAssembly",
    "ReleaseVerifier",
    "SharedRuntimeAssembly",
    "WorkerExecutionAssembly",
    "build_api_assembly",
    "build_worker_assembly",
    "file_hash",
    "inspect_dependencies",
    "load_model_runtime",
    "source_hash",
]


def build_api_assembly(
    root: Path,
    *,
    extensions: tuple[RegisteredExtension, ...] = (),
    expected_release: ReleaseManifest | None = None,
    plugins: tuple[AgentPlugin, ...] = (),
) -> SharedRuntimeAssembly:
    """装配 API 与只读/发布运维命令所需的共享资源、权限、发布清单与版本校验器。"""
    return SharedRuntimeAssembly(
        root,
        extensions=extensions,
        expected_release=expected_release,
        plugins=plugins,
        model_loader=load_model_runtime,
    )


def build_worker_assembly(
    root: Path,
    *,
    owner: str,
    checkpointer: Any,
    extensions: tuple[RegisteredExtension, ...] = (),
    expected_release: ReleaseManifest | None = None,
    plugins: tuple[AgentPlugin, ...] = (),
) -> DevelopmentAssembly:
    """装配 Worker 与受控恢复所需的完整运行时（共享装配 + 逐 Agent 执行装配）。"""
    return DevelopmentAssembly(
        root,
        owner=owner,
        checkpointer=checkpointer,
        extensions=extensions,
        expected_release=expected_release,
        plugins=plugins,
    )


class DevelopmentAssembly:
    """完整开发/Worker 装配门面：组合 SharedRuntimeAssembly 与 WorkerExecutionAssembly。"""

    def __init__(
        self,
        root: Path,
        *,
        owner: str,
        checkpointer: Any,
        extensions: tuple[RegisteredExtension, ...] = (),
        expected_release: ReleaseManifest | None = None,
        plugins: tuple[AgentPlugin, ...] = (),
    ) -> None:
        self.shared = build_api_assembly(
            root,
            extensions=extensions,
            expected_release=expected_release,
            plugins=plugins,
        )
        self.execution = WorkerExecutionAssembly(
            self.shared,
            owner=owner,
            checkpointer=checkpointer,
        )

        # 共享层属性透传
        self.root = self.shared.root
        self.settings = self.shared.settings
        self.plugins = self.shared.plugins
        self.authenticator = self.shared.authenticator
        self.store = self.shared.store
        self.artifacts = self.shared.artifacts
        self.retention = self.shared.retention
        self.artifact_retention = self.shared.artifact_retention
        self.summary_commit_profile = self.shared.summary_commit_profile
        self.user_memory = self.shared.user_memory
        self.retrieval = self.shared.retrieval
        self.releases = self.shared.releases
        self.verifier = self.shared.verifier
        self.manifests = self.shared.manifests

        # 执行层属性透传
        self.summary_store = self.execution.summary_store
        self.knowledge_validator = self.execution.knowledge_validator
        self.registry = self.execution.registry

        # 向后兼容属性：指向首个已注册 Agent（单 Agent 模式下与原行为完全一致）。
        primary = self.registry.bundles[0]
        primary_record = self.shared.record_for(primary.agent_id)
        self.manifest = primary.manifest
        self.engine = self.execution.engine_for(primary.agent_id)
        self.reads = primary.reads
        self.writes = primary.writes
        self.extensions = primary.extensions
        self.context_profile = primary.context_profile
        self.context_pipeline = self.execution.context_pipelines[primary.agent_id]
        self.knowledge_context = self.execution.knowledge_contexts.get(primary.agent_id)
        self.model_runtime = primary_record.model_runtime
        self.profile = primary_record.model_profile

    @property
    def has_writes(self) -> bool:
        return self.shared.has_writes

    def engine_for(self, agent_id: str) -> AgentEngine:
        return self.execution.engine_for(agent_id)

    def attach_checkpointer(self, checkpointer: Any) -> None:
        self.execution.attach_checkpointer(checkpointer)

    async def reconcile(
        self, actor: Principal, run_id: str, request: ReconcileRequest
    ) -> WriteOperation:
        agent_id = await self.shared.resolve_agent_id_for_run(actor, run_id)
        writes = self.registry.get(agent_id).writes
        if writes is None:
            raise RuntimeFault("RECONCILIATION_ADAPTER_NOT_INSTALLED", 503)
        return await writes.reconcile(actor, run_id, request)

    async def authorize_model_context(self, run: ClaimedRun, owner: str) -> None:
        await self.execution.authorize_model_context(run, owner)

    def assert_compatible(self, release: ReleaseManifest) -> None:
        self.shared.assert_compatible(release)

    @property
    def model_ready(self) -> bool:
        return self.shared.model_ready

    def observe_execution_version(self, release: ReleaseManifest) -> ExecutionVersion:
        return self.shared.observe_execution_version(release)

    async def validate(self, run: ClaimedRun, candidate: AnswerCandidate) -> ValidationReport:
        return await self.execution.validate(run, candidate)

    async def authorize_answer(
        self, conn: Any, owner: str, run: ClaimedRun, candidate: AnswerCandidate
    ) -> None:
        await self.execution.authorize_answer(conn, owner, run, candidate)

    async def require_optional_schema(self) -> None:
        await self.shared.require_optional_schema()
