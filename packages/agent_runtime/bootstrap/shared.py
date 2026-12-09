"""API 与 Worker 共用的共享装配：负责存储、权限、发布清单、版本校验与只读核对路由。

本模块不构造 AgentEngine、GovernedModelGateway、ContextPipeline、ReadCoordinator
或任何绑定 Worker 身份/checkpointer 的执行组件。
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from agent_runtime.adapters.artifact_retention_postgres import PostgresArtifactRetention
from agent_runtime.adapters.artifacts_postgres import PostgresArtifacts
from agent_runtime.adapters.recovery_postgres import PostgresRecoveryStore
from agent_runtime.adapters.retention_postgres import PostgresRetention
from agent_runtime.adapters.user_memory_postgres import PostgresUserMemory
from agent_runtime.bootstrap.auth import IdentityProvider, build_authenticator
from agent_runtime.bootstrap.providers import ModelRuntime, load_model_runtime
from agent_runtime.bootstrap.server import ServerSettings, load_server_settings
from agent_runtime.bootstrap.versioning import (
    AgentReleaseRecord,
    DependencySnapshot,
    ReleaseVerifier,
    file_hash,
    inspect_dependencies,
    source_hash,
)
from agent_runtime.context.boundary import require_memory_boundary
from agent_runtime.contracts.artifacts import ArtifactProfile, ArtifactRetentionPolicy
from agent_runtime.contracts.context import (
    ContextProfile,
    MemoryBoundaryProfile,
    SummaryCommitProfile,
)
from agent_runtime.contracts.evaluation_versions import ExecutionVersion
from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.plugins import AgentPlugin
from agent_runtime.contracts.release import ReleaseManifest
from agent_runtime.contracts.runtime import Principal, RuntimeFault
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import AgentSpec, KnowledgeBinding
from agent_runtime.contracts.user_memory import UserMemoryProfile
from agent_runtime.contracts.writes import ReconcileRequest, WriteOperation
from agent_runtime.runtime.extensions import ExtensionChain, RegisteredExtension
from agent_runtime.runtime.plugins import load_plugins, plugins_for_agent
from agent_runtime.runtime.releases import InstalledReleases, build_development_release
from agent_runtime.tools.artifacts import registered_artifact_reader
from agent_runtime.tools.reads import RegisteredRead, validate_read_entries
from agent_runtime.tools.user_memory import (
    USER_MEMORY_PROPOSE_TOOL_NAME,
    RegisteredMemoryProposal,
    registered_user_memory_propose,
    user_memory_propose_binding,
    validate_user_memory_entries,
)
from agent_runtime.tools.writes import RegisteredWrite, WriteCoordinator, WriteRegistry

if TYPE_CHECKING:
    from agent_runtime.bootstrap.retrieval import RetrievalRuntime


SUMMARY_PROMPT_PATH = "config/prompts/context/summary.txt"


class ModelRuntimeLoader(Protocol):
    def __call__(
        self,
        root: Path,
        *,
        model_profile_ref: str,
        environment_profile_hash: str,
        now: datetime,
    ) -> ModelRuntime: ...


@dataclass(frozen=True, slots=True)
class _RawAgentTarget:
    profile_name: str
    agent_path: str
    plugin_prompt_dir: str | None
    agent_bytes: bytes
    original: AgentSpec
    rag_enabled: bool


class SharedRuntimeAssembly:
    """API 与 Worker 共用的共享资源、权限、发布清单与版本校验装配。"""

    def __init__(
        self,
        root: Path,
        *,
        extensions: tuple[RegisteredExtension, ...] = (),
        expected_release: ReleaseManifest | None = None,
        plugins: tuple[AgentPlugin, ...] = (),
        model_loader: ModelRuntimeLoader | None = None,
    ) -> None:
        loader = model_loader or load_model_runtime
        self.root = root
        self.settings: ServerSettings = load_server_settings(root)
        self.plugins: tuple[AgentPlugin, ...] = (
            *load_plugins(self.settings.plugin_modules, search_root=root),
            *plugins,
        )
        self.summary_prompt_path = SUMMARY_PROMPT_PATH
        self.summary_prompt = (root / self.summary_prompt_path).read_text("utf-8")
        self.summary_file_hash = file_hash(root / self.summary_prompt_path)

        self.store = PostgresRecoveryStore(
            self.settings.database_dsn.get_secret_value(), self.settings.admission
        )
        self.store.max_concurrent_runs = self.settings.worker_max_concurrent_runs
        authenticator, identity_source_ref = build_authenticator(self.settings)
        self.authenticator: IdentityProvider = authenticator
        self.store.identity_source = authenticator
        self._identity_source_ref = identity_source_ref

        self.artifacts = PostgresArtifacts(self.store, ArtifactProfile())
        self.store.retention_policy = self.settings.retention
        # API 只登记/查看；实际副本清理端口仅由显式运维命令安装。
        self.retention = PostgresRetention(self.store)
        self.artifact_retention = PostgresArtifactRetention(
            self.artifacts, ArtifactRetentionPolicy(), executor_installed=True
        )
        self.summary_commit_profile = SummaryCommitProfile()
        self.user_memory: PostgresUserMemory | None = (
            PostgresUserMemory(self.store) if self.settings.user_memory_enabled else None
        )

        raw_specs = self._load_raw_specs()
        has_rag = any(item.rag_enabled for item in raw_specs)
        self.retrieval: RetrievalRuntime | None = None
        if has_rag:
            self._install_retrieval_runtime()
        self.dependencies: DependencySnapshot = inspect_dependencies(root, include_rag=has_rag)

        source = source_hash(root)
        lock_digest = file_hash(root / "uv.lock")
        records_by_id: dict[str, AgentReleaseRecord] = {}
        reconcile_writes: dict[str, WriteCoordinator] = {}
        release_to_agent: dict[str, str] = {}
        delegated_hashes: set[str] = set()

        for target in raw_specs:
            record, agent_delegated = self._build_agent_record(
                target,
                source=source,
                lock_digest=lock_digest,
                extra_extensions=extensions,
                model_loader=loader,
            )
            if record.agent_id in records_by_id:
                raise ValueError(f"重复注册 agent_id: {record.agent_id}")
            records_by_id[record.agent_id] = record
            release_to_agent[record.manifest.spec.release_id] = record.agent_id
            delegated_hashes.update(agent_delegated)
            if record.write_registry is not None:
                # API 侧仅需要写工具注册表完成只读核对，不装配图执行扩展链或守卫。
                reconcile_writes[record.agent_id] = WriteCoordinator(
                    self.store, record.write_registry
                )

        self._records: dict[str, AgentReleaseRecord] = records_by_id
        self.records: tuple[AgentReleaseRecord, ...] = tuple(records_by_id.values())
        self._reconcile_writes: dict[str, WriteCoordinator] = reconcile_writes
        self._release_to_agent: dict[str, str] = release_to_agent
        self.delegated_read_hashes: frozenset[str] = frozenset(delegated_hashes)

        self.releases = InstalledReleases(tuple(record.manifest for record in self.records))
        if expected_release is not None:
            self.releases.require(expected_release)

        self.verifier = ReleaseVerifier(
            root=root,
            settings=self.settings,
            releases=self.releases,
            records=self._records,
            summary_prompt_path=self.summary_prompt_path,
            summary_file_hash=self.summary_file_hash,
            dependencies=self.dependencies,
            store=self.store,
            artifacts=self.artifacts,
            artifact_retention=self.artifact_retention,
            summary_commit_profile=self.summary_commit_profile,
            retrieval=self.retrieval,
        )

        self.store.installed_manifest_hashes = self.releases.hashes
        self.store.new_run_ready = lambda: self.model_ready

        self.manifests: dict[str, ReleaseManifest] = {
            record.agent_id: record.manifest for record in self.records
        }
        self.primary_record = self.records[0]
        self.manifest = self.primary_record.manifest
        self.profile = self.primary_record.model_profile

    def _load_raw_specs(self) -> list[_RawAgentTarget]:
        # 收集待装配的 Agent 目标（环境变量配置 + 携带 config_path 的业务插件），按真实路径去重。
        targets: list[tuple[str, str, str | None]] = [
            (profile_name, f"config/agents/{profile_name}.json", None)
            for profile_name in self.settings.agent_profiles
        ]
        seen_agent_paths = {(self.root / item[1]).resolve() for item in targets}
        for plugin in self.plugins:
            if plugin.agent_id and plugin.config_path:
                resolved_path = (self.root / plugin.config_path).resolve()
                if resolved_path not in seen_agent_paths:
                    targets.append((plugin.agent_id, plugin.config_path, plugin.prompt_dir))
                    seen_agent_paths.add(resolved_path)

        raw_specs: list[_RawAgentTarget] = []
        for profile_name, agent_path, plugin_prompt_dir in targets:
            agent_bytes = (self.root / agent_path).read_bytes()
            original = AgentSpec.model_validate_json(agent_bytes)
            agent_rag = (
                original.graph_template == "rag_chat"
                or bool(original.knowledge_bindings)
                or (self.settings.rag_enabled and len(targets) == 1)
            )
            raw_specs.append(
                _RawAgentTarget(
                    profile_name=profile_name,
                    agent_path=agent_path,
                    plugin_prompt_dir=plugin_prompt_dir,
                    agent_bytes=agent_bytes,
                    original=original,
                    rag_enabled=agent_rag,
                )
            )
        return raw_specs

    def _install_retrieval_runtime(self) -> None:
        from agent_runtime.bootstrap.retrieval import load_retrieval

        self.retrieval = load_retrieval(
            self.root,
            enabled=True,
            execution=self.store,
            current_identity=self.authenticator.current,
        )
        if self.retrieval is None:
            raise RuntimeFault("KNOWLEDGE_RUNTIME_REQUIRED", 503)
        # API 与 Worker 共用的只读/评测材料/检索证据权限挂接；答案发布复查由 Worker 执行装配安装。
        self.store.resource_authority = self.retrieval.repository.authorize_public_read
        self.store.resource_authority_ref = "knowledge-read@1"
        self.store.judge_material_authority = self.retrieval.repository.judge_reference_material
        self.store.judge_material_authority_ref = "knowledge-read@1"
        self.store.retrieval_evidence_authority = (
            self.retrieval.repository.evaluation_retrieval_evidence
        )

    def _build_agent_record(
        self,
        target: _RawAgentTarget,
        *,
        source: str,
        lock_digest: str,
        extra_extensions: tuple[RegisteredExtension, ...],
        model_loader: ModelRuntimeLoader,
    ) -> tuple[AgentReleaseRecord, frozenset[str]]:
        original = target.original
        agent_id = original.agent_id
        agent_rag = target.rag_enabled
        scoped_plugins = plugins_for_agent(self.plugins, agent_id)

        if sum(1 for plugin in scoped_plugins if plugin.validator is not None) > 1:
            raise ValueError(f"Agent {agent_id} 仅允许注册一个自定义完成校验器插件")

        plugin_extensions: tuple[RegisteredExtension, ...] = tuple(
            ext for plugin in scoped_plugins for ext in plugin.extensions
        )
        extension_registrations = (*plugin_extensions, *extra_extensions)
        # 仅用纯扩展链校验注册表并冻结 manifest 快照，不绑定 Worker 身份或决策账本。
        extensions_snapshot = ExtensionChain(extension_registrations).snapshot

        plugin_reads: tuple[RegisteredRead, ...] = tuple(
            tool for plugin in scoped_plugins for tool in plugin.read_tools
        )
        read_entries: tuple[RegisteredRead, ...] = (
            *plugin_reads,
            registered_artifact_reader(self.artifacts),
        )
        if agent_rag:
            from agent_runtime.knowledge.retrieval import registered_knowledge

            if self.retrieval is None:
                raise RuntimeFault("KNOWLEDGE_RUNTIME_REQUIRED", 503)
            read_entries = (registered_knowledge(self.retrieval.service), *read_entries)

        if original.memory_profile_ref == "session-only@1":
            context_boundary: MemoryBoundaryProfile | UserMemoryProfile = MemoryBoundaryProfile()
            agent_user_memory = False
        elif original.memory_profile_ref == "user-memory@1":
            if not self.settings.user_memory_enabled:
                raise RuntimeFault("USER_MEMORY_NOT_INSTALLED", 503)
            context_boundary = UserMemoryProfile()
            agent_user_memory = True
        else:
            raise RuntimeFault("MEMORY_PROFILE_NOT_INSTALLED", 422)

        user_memory_entries: tuple[RegisteredMemoryProposal, ...] = (
            (registered_user_memory_propose(),) if agent_user_memory else ()
        )
        user_memory_entries_by_name = validate_user_memory_entries(user_memory_entries)

        read_entries_by_name = validate_read_entries(read_entries)
        write_entries: tuple[RegisteredWrite, ...] = tuple(
            tool for plugin in scoped_plugins for tool in plugin.write_tools
        )
        write_registry = WriteRegistry(write_entries) if write_entries else None

        entries: list[RegisteredRead | RegisteredWrite | RegisteredMemoryProposal] = [
            *read_entries_by_name.values(),
            *write_entries,
            *user_memory_entries_by_name.values(),
        ]
        agent_delegated = frozenset(
            item.spec.content_hash
            for item in read_entries_by_name.values()
            if item.accounting_ref is not None
        )

        allowed: dict[str, RegisteredRead | RegisteredWrite | RegisteredMemoryProposal] = {}
        for item in entries:
            tool_name = str(item.spec.as_object()["name"])
            if tool_name in allowed:
                raise ValueError(f"Agent {agent_id} 不允许跨类型重名注册工具: {tool_name}")
            allowed[tool_name] = item
        allowed_bindings = [item for item in original.allowed_tools if item.name in allowed]
        if agent_user_memory and all(
            item.name != USER_MEMORY_PROPOSE_TOOL_NAME for item in allowed_bindings
        ):
            allowed_bindings.append(user_memory_propose_binding())
        release_prefix = f"{target.profile_name}-development"
        spec = original.model_copy(
            update={
                "release_id": f"{release_prefix}@1",
                "graph_version": "rag-chat-governed@1" if agent_rag else "create-agent-governed@1",
                "allowed_tools": tuple(allowed_bindings),
            }
        )
        if agent_rag:
            if self.retrieval is None:
                raise RuntimeFault("KNOWLEDGE_RUNTIME_REQUIRED", 503)
            pins = {p.knowledge_base_id: p for p in self.retrieval.release.snapshots}
            if set(pins) != {b.knowledge_base_id for b in spec.knowledge_bindings}:
                raise ValueError("Agent知识库与部署pin集合必须完全一致")
            spec = AgentSpec.model_validate(
                {
                    **spec.model_dump(mode="python"),
                    "knowledge_bindings": tuple(
                        KnowledgeBinding(
                            knowledge_base_id=b.knowledge_base_id,
                            snapshot_id=pins[b.knowledge_base_id].snapshot_id,
                            retrieval_profile_ref=b.retrieval_profile_ref,
                        )
                        for b in spec.knowledge_bindings
                    ),
                }
            )
            if any(
                b.retrieval_profile_ref not in {p.ref for p in self.retrieval.release.profiles}
                for b in spec.knowledge_bindings
            ):
                raise ValueError("Agent引用的检索profile未安装")

        system_prompt_dir = target.plugin_prompt_dir
        if system_prompt_dir is None:
            for plugin in scoped_plugins:
                if plugin.agent_id == agent_id and plugin.prompt_dir:
                    system_prompt_dir = plugin.prompt_dir
                    break
        system_prompt_path = (
            f"{system_prompt_dir.rstrip('/')}/system.txt"
            if system_prompt_dir
            else f"config/prompts/{target.profile_name}/system.txt"
        )
        prompt_paths = (
            system_prompt_path,
            "config/prompts/knowledge/protocol.txt"
            if agent_rag
            else "config/prompts/runtime/protocol.txt",
        )
        prompt = "\n".join((self.root / name).read_text("utf-8") for name in prompt_paths)
        prompt_files = {name: file_hash(self.root / name) for name in prompt_paths}

        agent_context_profile = ContextProfile(
            history_mode="current_only" if agent_rag else "success_history",
            summary_prompt_hash=hashlib.sha256(self.summary_prompt.encode("utf-8")).hexdigest(),
        )
        env: dict[str, Any] = {
            "environment": self.settings.environment,
            "auth_mode": self.settings.auth_mode,
            "identity_source_ref": self._identity_source_ref,
            "python": sys.version.split()[0],
            "installed_runtime_versions": dict(self.dependencies.installed),
            "execution_worker_replicas": 1,
            "max_active_runs_per_worker": self.settings.worker_max_concurrent_runs,
            "sandbox_enabled": False,
            "read_source": "authorized-knowledge@1" if agent_rag else "core-runtime@1",
            "agent_profile": target.profile_name,
            "plugins": [plugin.name for plugin in scoped_plugins],
            "admission": self.settings.admission.model_dump(mode="json"),
        }
        model_runtime = model_loader(
            self.root,
            model_profile_ref=spec.model_profile_ref,
            environment_profile_hash=canonical_hash(env),
            now=datetime.now(UTC),
        )
        execution_profile = model_runtime.profile
        if (
            execution_profile.budget.execution_budget_ms
            != self.settings.admission.execution_timeout_seconds * 1000
        ):
            raise ValueError("执行预算与准入profile时限必须一致")

        profiles: dict[str, Any] = {
            "execution": execution_profile.model_dump(mode="json"),
            "environment": env,
            "retention": self.settings.retention.model_dump(mode="json"),
            "artifacts": self.artifacts.profile.model_dump(mode="json"),
            "artifact_retention": self.artifact_retention.policy.model_dump(mode="json"),
            "context": agent_context_profile.model_dump(mode="json"),
            "context_boundary": context_boundary.model_dump(mode="json"),
            "summary_commit": self.summary_commit_profile.model_dump(mode="json"),
            "extensions": extensions_snapshot.as_object(),
        }
        if model_runtime.binding_snapshot is not None:
            profiles["model_binding"] = model_runtime.binding_snapshot.as_object()
        if agent_rag and self.retrieval is not None:
            profiles["retrieval"] = self.retrieval.release.model_dump(mode="json")
            profiles["resource_authority_ref"] = "knowledge-read@1"
            profiles["read_accounting"] = {
                digest: "child-model-ledger@1" for digest in agent_delegated
            }

        manifest = build_development_release(
            spec=spec,
            source_hash=source,
            lock_hash=lock_digest,
            prompt=prompt,
            tool_hashes={
                f"{item.name}@{item.version}": allowed[item.name].spec.content_hash
                for item in spec.allowed_tools
            },
            model_profile=JsonSnapshot.capture(execution_profile.route.model_dump(mode="json")),
            profiles=JsonSnapshot.capture(profiles),
            environment_hash=canonical_hash(env),
            release_prefix=release_prefix,
        )
        spec = manifest.spec
        require_memory_boundary(manifest)

        record = AgentReleaseRecord(
            agent_id=agent_id,
            profile_name=target.profile_name,
            manifest=manifest,
            context_profile=agent_context_profile,
            agent_path=target.agent_path,
            agent_file_hash=hashlib.sha256(target.agent_bytes).hexdigest(),
            prompt_paths=prompt_paths,
            prompt_files=prompt_files,
            prompts={spec.release_id: prompt},
            rag_enabled=agent_rag,
            plugins=scoped_plugins,
            extension_registrations=extension_registrations,
            extensions_snapshot=extensions_snapshot,
            read_entries=read_entries,
            read_entries_by_name=read_entries_by_name,
            write_registry=write_registry,
            model_runtime=model_runtime,
            model_profile=execution_profile,
            model_binding_snapshot=model_runtime.binding_snapshot,
            user_memory_enabled=agent_user_memory,
            user_memory_entries=user_memory_entries,
            user_memory_entries_by_name=user_memory_entries_by_name,
        )
        return record, agent_delegated

    @property
    def agent_ids(self) -> tuple[str, ...]:
        return tuple(self._records.keys())

    @property
    def release_manifests(self) -> tuple[ReleaseManifest, ...]:
        return self.releases.manifests

    @property
    def agent_records(self) -> Mapping[str, AgentReleaseRecord]:
        return self._records

    def record_for(self, agent_id: str) -> AgentReleaseRecord:
        record = self._records.get(agent_id)
        if record is None:
            raise RuntimeFault("AGENT_NOT_REGISTERED", 503)
        return record

    def manifest_for(self, agent_id: str) -> ReleaseManifest:
        return self.record_for(agent_id).manifest

    @property
    def has_writes(self) -> bool:
        return bool(self._reconcile_writes)

    async def resolve_agent_id_for_run(self, actor: Principal, run_id: str) -> str:
        run_view = await self.store.get_run(actor, run_id)
        agent_id = self._release_to_agent.get(run_view.release_id)
        if agent_id is None:
            # 历史发布版本的 Run 通过存储层查询原始 ReleaseManifest 获取真实 agent_id，禁止静默回退到主 Agent。
            release = await self.store.release_for_run(actor, run_id)
            agent_id = release.spec.agent_id
        if agent_id not in self._records:
            raise RuntimeFault("AGENT_NOT_REGISTERED", 503)
        return agent_id

    async def reconcile(
        self, actor: Principal, run_id: str, request: ReconcileRequest
    ) -> WriteOperation:
        agent_id = await self.resolve_agent_id_for_run(actor, run_id)
        writes = self._reconcile_writes.get(agent_id)
        if writes is None:
            raise RuntimeFault("RECONCILIATION_ADAPTER_NOT_INSTALLED", 503)
        return await writes.reconcile(actor, run_id, request)

    def assert_compatible(self, release: ReleaseManifest) -> None:
        self.verifier.assert_compatible(release)

    @property
    def model_ready(self) -> bool:
        return self.verifier.model_ready

    def observe_execution_version(self, release: ReleaseManifest) -> ExecutionVersion:
        return self.verifier.observe_execution_version(release)

    async def require_optional_schema(self) -> None:
        if self.retrieval is not None:
            await self.retrieval.repository.require_schema()
        if self.user_memory is not None:
            await self.user_memory.require_schema()
