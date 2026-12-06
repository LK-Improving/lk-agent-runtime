"""唯一开发装配：配置、实际可执行清单与独立manifest，不读取其他项目文件。"""

from __future__ import annotations

import hashlib
import sys
import tomllib
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import JsonValue

from agent_runtime.adapters.artifact_retention_postgres import PostgresArtifactRetention
from agent_runtime.adapters.artifacts_postgres import PostgresArtifacts
from agent_runtime.adapters.context_postgres import PostgresContextSource
from agent_runtime.adapters.recovery_postgres import PostgresRecoveryStore
from agent_runtime.adapters.retention_postgres import PostgresRetention
from agent_runtime.adapters.summaries_postgres import PostgresSummaryStore
from agent_runtime.bootstrap.auth import build_authenticator
from agent_runtime.bootstrap.providers import load_model_runtime
from agent_runtime.bootstrap.server import load_server_settings
from agent_runtime.context.boundary import require_memory_boundary
from agent_runtime.context.pipeline import ContextPipeline
from agent_runtime.contracts.artifacts import ArtifactProfile, ArtifactRetentionPolicy
from agent_runtime.contracts.context import (
    ContextProfile,
    MemoryBoundaryProfile,
    SummaryCommitProfile,
)
from agent_runtime.contracts.evaluation_versions import ExecutionVersion
from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.plugins import (
    AgentPlugin,
    CompletionValidator,
    TaskGuard,
    load_plugins,
)
from agent_runtime.contracts.release import ReleaseManifest
from agent_runtime.contracts.runtime import AnswerCandidate, ClaimedRun, RuntimeFault
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import AgentSpec, KnowledgeBinding, ToolSpec
from agent_runtime.contracts.state import ValidationReport
from agent_runtime.graphs.agent import AgentEngine
from agent_runtime.runtime.extensions import ExtensionChain, RegisteredExtension
from agent_runtime.runtime.models import GovernedModelGateway
from agent_runtime.runtime.releases import InstalledReleases, build_development_release
from agent_runtime.tools.artifacts import registered_artifact_reader
from agent_runtime.tools.reads import ReadCoordinator, RegisteredRead
from agent_runtime.tools.writes import RegisteredWrite, WriteCoordinator, WriteRegistry

if TYPE_CHECKING:
    from agent_runtime.bootstrap.retrieval import RetrievalRuntime
    from agent_runtime.knowledge.completion import KnowledgeCompletionValidator
    from agent_runtime.knowledge.context import KnowledgeContext


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash(root: Path) -> str:
    files = {
        path.relative_to(root).as_posix(): file_hash(path)
        for folder in ("packages", "apps", "migrations")
        for path in (root / folder).rglob("*")
        if path.is_file() and path.suffix in {".py", ".sql"}
    }
    files["pyproject.toml"] = file_hash(root / "pyproject.toml")
    return canonical_hash(files)


class DevelopmentAssembly:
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
        self.root = root
        self.settings = load_server_settings(root)
        self.plugins: tuple[AgentPlugin, ...] = (
            *load_plugins(self.settings.plugin_modules),
            *plugins,
        )
        knowledge = self.settings.rag_enabled
        self._agent_path = f"config/agents/{self.settings.agent_profile}.json"
        self._prompt_paths = (
            f"config/prompts/{self.settings.agent_profile}/system.txt",
            "config/prompts/knowledge/protocol.txt" if knowledge else "config/prompts/runtime/protocol.txt",
        )
        self._summary_prompt_path = "config/prompts/context/summary.txt"
        self._summary_prompt = (root / self._summary_prompt_path).read_text("utf-8")
        self._summary_file_hash = file_hash(root / self._summary_prompt_path)
        self.context_profile = ContextProfile(
            history_mode="current_only" if knowledge else "success_history",
            summary_prompt_hash=hashlib.sha256(self._summary_prompt.encode("utf-8")).hexdigest(),
        )
        self.store = PostgresRecoveryStore(
            self.settings.database_dsn.get_secret_value(), self.settings.admission
        )
        self.store.max_concurrent_runs = self.settings.worker_max_concurrent_runs
        auth_provider, identity_source_ref = build_authenticator(self.settings)
        self.store.identity_source = auth_provider
        self._identity_source_ref = identity_source_ref
        self.artifacts = PostgresArtifacts(self.store, ArtifactProfile())
        self.store.retention_policy = self.settings.retention
        # API只登记/查看；实际副本清理端口仅由显式运维命令安装。
        self.retention = PostgresRetention(self.store)
        self.artifact_retention = PostgresArtifactRetention(self.artifacts, ArtifactRetentionPolicy(), executor_installed=True)
        self.summary_store = PostgresSummaryStore(self.store)
        self.summary_commit_profile = SummaryCommitProfile()
        self.store.summary_authority = self.summary_store.commit_in_transaction
        self.store.summary_authority_ref = self.summary_commit_profile.version
        plugin_extensions = tuple(
            ext for plugin in self.plugins for ext in plugin.extensions
        )
        self.extensions = ExtensionChain(
            (*plugin_extensions, *extensions),
            record_decision=partial(self.store.record_extension, owner),
        )
        locked = {
            item["name"]: item.get("version")
            for item in tomllib.loads((root / "uv.lock").read_text("utf-8"))["package"]
        }
        installed = {}
        for name in (
            "langchain",
            "langchain-core",
            "langgraph",
            "langgraph-checkpoint",
            "langgraph-prebuilt",
            "langgraph-checkpoint-postgres",
            "langsmith",
            "psycopg",
            "psycopg-pool",
            "fastapi",
            "pydantic",
            "httpx",
            "httpcore",
            "h11",
            "anyio",
            "psutil",
            "uvicorn",
        ):
            try:
                installed[name] = version(name)
            except PackageNotFoundError:
                installed[name] = "not-installed"
        dependencies_match = all(locked.get(name) == actual for name, actual in installed.items())
        self.retrieval: RetrievalRuntime | None = None
        self.knowledge_validator: KnowledgeCompletionValidator | None = None
        self.knowledge_context: KnowledgeContext | None = None
        plugin_validators: list[CompletionValidator] = [
            p.validator for p in self.plugins if p.validator is not None
        ]
        if len(plugin_validators) > 1:
            raise ValueError("同一装配仅允许注册一个自定义完成校验器插件")
        self._plugin_validator: CompletionValidator | None = (
            plugin_validators[0] if plugin_validators else None
        )
        plugin_guards: list[TaskGuard] = [
            p.task_guard for p in self.plugins if p.task_guard is not None
        ]
        task_guard: Callable[[ClaimedRun, ToolSpec, dict[str, Any]], None] | None = None
        if plugin_guards:
            def _combined_guard(run: ClaimedRun, spec: ToolSpec, args: dict[str, Any]) -> None:
                for guard in plugin_guards:
                    guard(run, spec, args)
            task_guard = _combined_guard
        plugin_reads = tuple(tool for plugin in self.plugins for tool in plugin.read_tools)
        read_entries: tuple[RegisteredRead, ...] = (
            *plugin_reads,
            registered_artifact_reader(self.artifacts),
        )
        if knowledge:
            from agent_runtime.bootstrap.retrieval import load_retrieval
            from agent_runtime.knowledge.retrieval import registered_knowledge, require_query

            self.retrieval = load_retrieval(root, enabled=True, execution=self.store,
                                            current_identity=self.store.identity_source.current)
            if self.retrieval is None:
                raise RuntimeFault("KNOWLEDGE_RUNTIME_REQUIRED", 503)
            read_entries = (registered_knowledge(self.retrieval.service), *read_entries)
            if task_guard is None:
                task_guard = require_query
            installed["pymilvus"] = version("pymilvus")
            dependencies_match = dependencies_match and locked.get("pymilvus") == installed["pymilvus"]
        write_entries: tuple[RegisteredWrite, ...] = tuple(
            tool for plugin in self.plugins for tool in plugin.write_tools
        )
        self.reads = ReadCoordinator(
            self.store, read_entries,
            extensions=self.extensions, task_guard=task_guard
        )
        self.writes: WriteCoordinator | None = (
            WriteCoordinator(
                self.store,
                WriteRegistry(write_entries),
                extensions=self.extensions,
                task_guard=task_guard,
            )
            if write_entries
            else None
        )
        entries: list[RegisteredRead | RegisteredWrite] = [
            *self.reads.entries.values(),
            *write_entries,
        ]
        self.store.delegated_read_hashes = frozenset(
            item.spec.content_hash for item in self.reads.entries.values() if item.accounting_ref is not None
        )
        if knowledge:
            from agent_runtime.knowledge.completion import KnowledgeCompletionValidator
            from agent_runtime.knowledge.context import KnowledgeContext

            if self.retrieval is None:
                raise RuntimeFault("KNOWLEDGE_RUNTIME_REQUIRED", 503)
            self.knowledge_validator = KnowledgeCompletionValidator(self.store, self.retrieval.service)
            self.knowledge_context = KnowledgeContext(self.reads, self.knowledge_validator, self.artifacts)
            self.store.answer_authority = self.authorize_answer
            self.store.resource_authority = self.retrieval.repository.authorize_public_read
            self.store.resource_authority_ref = "knowledge-read@1"
            self.store.judge_material_authority = self.retrieval.repository.judge_reference_material
            self.store.judge_material_authority_ref = "knowledge-read@1"
            self.store.retrieval_evidence_authority = self.retrieval.repository.evaluation_retrieval_evidence
        agent_source = (root / self._agent_path).read_bytes()
        self._agent_file_hash = hashlib.sha256(agent_source).hexdigest()
        original = AgentSpec.model_validate_json(agent_source)
        allowed = {item.spec.as_object()["name"]: item for item in entries}
        release_prefix = f"{self.settings.agent_profile}-development"
        spec = original.model_copy(
            update={
                "release_id": f"{release_prefix}@1",
                "graph_version": "rag-chat-governed@1" if knowledge else "create-agent-governed@1",
                "allowed_tools": tuple(
                    item for item in original.allowed_tools if item.name in allowed
                ),
            }
        )
        if knowledge:
            if self.retrieval is None:
                raise RuntimeFault("KNOWLEDGE_RUNTIME_REQUIRED", 503)
            pins = {p.knowledge_base_id: p for p in self.retrieval.release.snapshots}
            if set(pins) != {b.knowledge_base_id for b in spec.knowledge_bindings}:
                raise ValueError("Agent知识库与部署pin集合必须完全一致")
            spec = AgentSpec.model_validate({**spec.model_dump(mode="python"), "knowledge_bindings": tuple(
                KnowledgeBinding(knowledge_base_id=b.knowledge_base_id, snapshot_id=pins[b.knowledge_base_id].snapshot_id,
                                  retrieval_profile_ref=b.retrieval_profile_ref) for b in spec.knowledge_bindings)})
            if any(b.retrieval_profile_ref not in {p.ref for p in self.retrieval.release.profiles} for b in spec.knowledge_bindings):
                raise ValueError("Agent引用的检索profile未安装")
        prompt = "\n".join((root / name).read_text("utf-8") for name in self._prompt_paths)
        env = {
            "environment": self.settings.environment,
            "auth_mode": self.settings.auth_mode,
            "identity_source_ref": self._identity_source_ref,
            "python": sys.version.split()[0],
            "installed_runtime_versions": installed,
            "execution_worker_replicas": 1,
            "max_active_runs_per_worker": self.settings.worker_max_concurrent_runs,
            "sandbox_enabled": False,
            "read_source": "authorized-knowledge@1" if knowledge else "core-runtime@1",
            "agent_profile": self.settings.agent_profile,
            "plugins": [plugin.name for plugin in self.plugins],
            "admission": self.settings.admission.model_dump(mode="json"),
        }
        self.model_runtime = load_model_runtime(
            root,
            model_profile_ref=spec.model_profile_ref,
            environment_profile_hash=canonical_hash(env),
            now=datetime.now(UTC),
        )
        self.profile = self.model_runtime.profile
        if (
            self.profile.budget.execution_budget_ms
            != self.settings.admission.execution_timeout_seconds * 1000
        ):
            raise ValueError("执行预算与准入profile时限必须一致")
        self._dependencies_match = dependencies_match
        self._installed_versions = installed
        self.store.new_run_ready = lambda: self.model_ready
        profiles: dict[str, Any] = {
            "execution": self.profile.model_dump(mode="json"),
            "environment": env,
            "retention": self.settings.retention.model_dump(mode="json"),
        }
        profiles["artifacts"] = self.artifacts.profile.model_dump(mode="json")
        profiles["artifact_retention"] = self.artifact_retention.policy.model_dump(mode="json")
        profiles["context"] = self.context_profile.model_dump(mode="json")
        profiles["context_boundary"] = MemoryBoundaryProfile().model_dump(mode="json")
        profiles["summary_commit"] = self.summary_commit_profile.model_dump(mode="json")
        profiles["extensions"] = self.extensions.snapshot.as_object()
        if self.model_runtime.binding_snapshot is not None:
            profiles["model_binding"] = self.model_runtime.binding_snapshot.as_object()
        if self.retrieval is not None:
            profiles["retrieval"] = self.retrieval.release.model_dump(mode="json")
            profiles["resource_authority_ref"] = "knowledge-read@1"
            profiles["read_accounting"] = {digest: "child-model-ledger@1" for digest in self.store.delegated_read_hashes}
        source = source_hash(root)
        manifest = build_development_release(
            spec=spec,
            source_hash=source,
            lock_hash=file_hash(root / "uv.lock"),
            prompt=prompt,
            tool_hashes={
                f"{item.name}@{item.version}": allowed[item.name].spec.content_hash
                for item in spec.allowed_tools
            },
            model_profile=JsonSnapshot.capture(self.profile.route.model_dump(mode="json")),
            profiles=JsonSnapshot.capture(profiles),
            environment_hash=canonical_hash(env),
            release_prefix=release_prefix,
        )
        spec = manifest.spec
        require_memory_boundary(manifest)
        self.releases = InstalledReleases((manifest,))
        if expected_release is not None:
            self.releases.require(expected_release)
        self.store.installed_manifest_hashes = self.releases.hashes
        self._prompt_files = {
            name: file_hash(root / name)
            for name in self._prompt_paths
        }
        self.manifest = manifest
        gateway = GovernedModelGateway(
            self.store, self.model_runtime.transport, self.profile, self.extensions,
            release_guard=self.assert_compatible, context_authority=self.authorize_model_context)
        self.context_pipeline = ContextPipeline(PostgresContextSource(self.store), self.artifacts,
            gateway.complete_summary, self.profile, self.context_profile, self._summary_prompt, self.summary_store)
        gateway.context_builder = self.context_pipeline
        self.engine = AgentEngine(
            self.store,
            gateway,
            self.reads,
            self.writes,
            checkpointer,
            owner,
            {spec.release_id: manifest},
            {spec.release_id: prompt},
            self.validate,
            task_guard,
            self.extensions,
            release_guard=self.assert_compatible,
            prepare_context=self.knowledge_context.prepare if self.knowledge_context else None,
            authorize_context=self.authorize_model_context,
            artifact_projector=self.artifacts,
        )

    async def authorize_model_context(self, run: ClaimedRun, owner: str) -> None:
        await self.artifacts.authorize_context(run, owner)
        await self.context_pipeline.authorize(run, owner)
        if self.knowledge_context is not None:
            await self.knowledge_context.authorize(run, owner)

    def assert_compatible(self, release: ReleaseManifest) -> None:
        self.releases.require(release)
        try:
            if (
                source_hash(self.root) != self.manifest.source_tree_hash
                or file_hash(self.root / self._summary_prompt_path) != self._summary_file_hash
                or file_hash(self.root / "uv.lock") != self.manifest.dependency_lock_hash
                or file_hash(self.root / self._agent_path) != self._agent_file_hash
                or any(
                    file_hash(self.root / name) != digest
                    for name, digest in self._prompt_files.items()
                )
                or load_server_settings(self.root) != self.settings
                or hashlib.sha256(
                    "\n".join(
                        (self.root / name).read_text("utf-8") for name in self._prompt_files
                    ).encode("utf-8")
                ).hexdigest()
                != self.manifest.prompt_hash
                or any(version(name) != actual for name, actual in self._installed_versions.items())
            ):
                raise RuntimeFault("INSTALLED_RELEASE_DRIFT", 503)
            if self.retrieval is not None:
                self.retrieval.configuration_guard()
        except (OSError, ValueError, PackageNotFoundError):
            raise RuntimeFault("INSTALLED_RELEASE_DRIFT", 503) from None
        if not self._dependencies_match or not self.model_runtime.ready():
            raise RuntimeFault("RELEASE_MODEL_CONFIGURATION_UNAVAILABLE", 503)

    @property
    def model_ready(self) -> bool:
        try:
            self.assert_compatible(self.manifest)
            return True
        except RuntimeFault:
            return False

    def observe_execution_version(self, release: ReleaseManifest) -> ExecutionVersion:
        """由Worker在线程中调用；重新读取本项目文件/安装信息，不访问模型或PG。"""
        installed = self.releases.require(release)
        consistent = True
        try:
            self.assert_compatible(installed)
        except RuntimeFault:
            consistent = False
        tool_hashes = {}
        for binding in installed.spec.allowed_tools:
            entry = self.reads.entries.get(binding.name)
            if entry is None:
                if self.writes is None:
                    raise RuntimeFault("TOOL_NOT_REGISTERED", 503)
                entry_spec = self.writes.registry.get(binding.name).spec
            else:
                entry_spec = entry.spec
            tool_hashes[f"{binding.name}@{binding.version}"] = entry_spec.content_hash
        profiles = installed.profiles.as_object()
        raw_environment = profiles.get("environment")
        if not isinstance(raw_environment, dict):
            raise RuntimeFault("EXECUTION_ENVIRONMENT_EVIDENCE_MISSING", 503)
        environment = dict(raw_environment)
        versions: dict[str, JsonValue] = {}
        for name in self._installed_versions:
            try:
                versions[name] = version(name)
            except PackageNotFoundError:
                versions[name] = "not-installed"
        environment["python"] = sys.version.split()[0]
        environment["installed_runtime_versions"] = versions
        environment["admission"] = self.store.profile.model_dump(mode="json")
        profiles["environment"] = environment
        profiles["execution"] = self.profile.model_dump(mode="json")
        profiles["extensions"] = self.extensions.snapshot.as_object()
        profiles["artifacts"] = self.artifacts.profile.model_dump(mode="json")
        profiles["context"] = self.context_profile.model_dump(mode="json")
        profiles["summary_commit"] = self.summary_commit_profile.model_dump(mode="json")
        profiles["artifact_retention"] = self.artifact_retention.policy.model_dump(mode="json")
        profiles["retention"] = self.store.retention_policy.model_dump(mode="json")
        if self.model_runtime.binding_snapshot is not None:
            profiles["model_binding"] = self.model_runtime.binding_snapshot.as_object()
        if self.retrieval is not None:
            profiles["retrieval"] = self.retrieval.release.model_dump(mode="json")
        prompt = self.engine.prompts[installed.spec.release_id]
        observed = ReleaseManifest.model_validate({**installed.model_dump(mode="json"),
            "source_tree_hash": source_hash(self.root), "dependency_lock_hash": file_hash(self.root / "uv.lock"),
            "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "tool_schema_hashes": tool_hashes, "model_profile": self.profile.route.model_dump(mode="json"),
            "profiles": profiles, "environment_profile_hash": canonical_hash(environment)})
        return ExecutionVersion(observed_at=datetime.now(UTC), observed_manifest_hash=observed.content_hash(),
            source_tree_hash=observed.source_tree_hash, dependency_lock_hash=observed.dependency_lock_hash,
            prompt_hash=observed.prompt_hash, tool_schema_hashes_hash=canonical_hash(tool_hashes),
            model_profile_hash=canonical_hash(observed.model_profile.as_object()), profiles_hash=canonical_hash(profiles),
            environment_profile_hash=observed.environment_profile_hash, configuration_consistent=consistent)

    async def validate(self, run: ClaimedRun, candidate: AnswerCandidate) -> ValidationReport:
        if self._plugin_validator is not None:
            return await self._plugin_validator(run, candidate)
        if self.knowledge_validator is not None:
            return await self.knowledge_validator.validate(run, self.engine.owner, candidate)
        receipts = await self.store.write_receipts(run.principal, run.run_id)
        reads = await self.store.read_receipts(run.principal, run.run_id)
        checks = {"task_source": candidate.task.source_turn_id == run.run_id}
        if candidate.task_outcome == "achieved":
            checks["answer_present"] = candidate.answer_kind == "answer" and bool(candidate.answer.strip())
        else:
            checks["no_unreported_write"] = not receipts
            checks["outcome_consistent"] = (candidate.answer_kind, candidate.task_outcome) in {
                ("clarification", "needs_input"),
                ("abstention", "not_achieved"),
            }
        passed = all(checks.values())
        return ValidationReport(
            validator_ref=run.manifest.spec.completion_validator_ref,
            input_hash=canonical_hash(candidate.validation_input()),
            verdict=("needs_clarification" if candidate.answer_kind == "clarification" else "pass")
            if passed
            else "fail",
            checks=checks,
            evidence_refs=tuple(item.operation_id for item in reads),
            checked_at=datetime.now(UTC),
        )

    async def authorize_answer(self, conn: Any, owner: str, run: ClaimedRun, candidate: AnswerCandidate) -> None:
        """答案公开与业务commit事务内复查；只执行本地PG查询和纯完成校验。"""
        if self.retrieval is None:
            raise RuntimeFault("KNOWLEDGE_AUTHORITY_NOT_INSTALLED", 503)
        from agent_runtime.adapters.postgres.queries import PostgresEvidenceQueries
        from agent_runtime.knowledge.completion import knowledge_receipts, validate_knowledge
        from agent_runtime.knowledge.retrieval import receipt_output

        receipts = knowledge_receipts(await PostgresEvidenceQueries.read_receipts(conn, run.run_id))
        outputs = tuple(receipt_output(run, receipt) for receipt in receipts)
        for output in outputs:
            for result in output.results:
                await self.retrieval.repository.authorize_result_in_transaction(conn, run.principal, owner, run.run_id, result)
        report = validate_knowledge(run, candidate, outputs, receipts)
        if (report.verdict not in {"pass", "needs_clarification"} or not all(report.checks.values())
            or report.input_hash != candidate.validation.input_hash or report.checks != candidate.validation.checks
            or report.evidence_refs != candidate.validation.evidence_refs):
            raise RuntimeFault("KNOWLEDGE_COMPLETION_AUTHORITY_CHANGED", 403)

    async def require_optional_schema(self) -> None:
        if self.retrieval is not None:
            await self.retrieval.repository.require_schema()
