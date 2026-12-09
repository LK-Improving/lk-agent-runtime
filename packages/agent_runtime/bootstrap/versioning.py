"""发布版本校验与执行版本取证：供 API、Worker 与运维命令共用，不装配图或执行引擎。"""

from __future__ import annotations

import hashlib
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from pydantic import JsonValue

from agent_runtime.bootstrap.server import ServerSettings, load_server_settings
from agent_runtime.contracts.context import (
    ContextProfile,
    MemoryBoundaryProfile,
    SummaryCommitProfile,
)
from agent_runtime.contracts.evaluation_versions import ExecutionVersion
from agent_runtime.contracts.execution import ExecutionProfile
from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.plugins import AgentPlugin
from agent_runtime.contracts.release import ReleaseManifest
from agent_runtime.contracts.runtime import RuntimeFault
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.user_memory import UserMemoryProfile

if TYPE_CHECKING:
    from agent_runtime.adapters.artifact_retention_postgres import PostgresArtifactRetention
    from agent_runtime.adapters.artifacts_postgres import PostgresArtifacts
    from agent_runtime.adapters.recovery_postgres import PostgresRecoveryStore
    from agent_runtime.bootstrap.providers import ModelRuntime
    from agent_runtime.bootstrap.retrieval import RetrievalRuntime
    from agent_runtime.runtime.extensions import RegisteredExtension
    from agent_runtime.runtime.releases import InstalledReleases
    from agent_runtime.tools.reads import RegisteredRead
    from agent_runtime.tools.user_memory import RegisteredMemoryProposal
    from agent_runtime.tools.writes import WriteRegistry


CORE_LOCKED_PACKAGES: tuple[str, ...] = (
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
)


def file_hash(path: Path) -> str:
    """计算单个文件的 SHA-256 摘要。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash(root: Path) -> str:
    """计算当前工作区受控源码与迁移文件的规范哈希。"""
    files = {
        path.relative_to(root).as_posix(): file_hash(path)
        for folder in ("packages", "apps", "migrations", "domains")
        if (root / folder).is_dir()
        for path in (root / folder).rglob("*")
        if path.is_file() and path.suffix in {".py", ".sql"}
    }
    files["pyproject.toml"] = file_hash(root / "pyproject.toml")
    return canonical_hash(files)


@dataclass(frozen=True, slots=True)
class DependencySnapshot:
    """工作区锁定依赖与当前环境实际安装版本的比对快照。"""

    locked: Mapping[str, str | None]
    installed: Mapping[str, str]
    dependencies_match: bool


def inspect_dependencies(root: Path, *, include_rag: bool = False) -> DependencySnapshot:
    """读取 uv.lock 并核对当前运行环境的已安装依赖版本。"""
    locked: dict[str, str | None] = {
        item["name"]: item.get("version")
        for item in tomllib.loads((root / "uv.lock").read_text("utf-8"))["package"]
    }
    installed: dict[str, str] = {}
    for name in CORE_LOCKED_PACKAGES:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = "not-installed"
    dependencies_match = all(locked.get(name) == actual for name, actual in installed.items())
    if include_rag:
        try:
            installed["pymilvus"] = version("pymilvus")
        except PackageNotFoundError:
            installed["pymilvus"] = "not-installed"
        dependencies_match = dependencies_match and locked.get("pymilvus") == installed["pymilvus"]
    return DependencySnapshot(
        locked=locked,
        installed=installed,
        dependencies_match=dependencies_match,
    )


@dataclass(frozen=True, slots=True)
class AgentReleaseRecord:
    """单个业务 Agent 的共享发布元数据；不含 Worker 专属执行图或网关。"""

    agent_id: str
    profile_name: str
    manifest: ReleaseManifest
    context_profile: ContextProfile
    agent_path: str
    agent_file_hash: str
    prompt_paths: tuple[str, ...]
    prompt_files: dict[str, str]
    prompts: dict[str, str]
    rag_enabled: bool
    plugins: tuple[AgentPlugin, ...]
    extension_registrations: tuple[RegisteredExtension, ...]
    extensions_snapshot: JsonSnapshot
    read_entries: tuple[RegisteredRead, ...]
    read_entries_by_name: Mapping[str, RegisteredRead]
    write_registry: WriteRegistry | None
    model_runtime: ModelRuntime
    model_profile: ExecutionProfile
    model_binding_snapshot: JsonSnapshot | None = None
    user_memory_enabled: bool = False
    user_memory_entries: tuple[RegisteredMemoryProposal, ...] = ()
    user_memory_entries_by_name: Mapping[str, RegisteredMemoryProposal] = field(
        default_factory=lambda: MappingProxyType({})
    )


class ReleaseVerifier:
    """独立发布版本兼容性检查与执行版本取证器。"""

    def __init__(
        self,
        *,
        root: Path,
        settings: ServerSettings,
        releases: InstalledReleases,
        records: Mapping[str, AgentReleaseRecord],
        summary_prompt_path: str,
        summary_file_hash: str,
        dependencies: DependencySnapshot,
        store: PostgresRecoveryStore,
        artifacts: PostgresArtifacts,
        artifact_retention: PostgresArtifactRetention,
        summary_commit_profile: SummaryCommitProfile,
        retrieval: RetrievalRuntime | None = None,
    ) -> None:
        self.root = root
        self.settings = settings
        self.releases = releases
        self._records = records
        self._summary_prompt_path = summary_prompt_path
        self._summary_file_hash = summary_file_hash
        self._installed_versions = dict(dependencies.installed)
        self._dependencies_match = dependencies.dependencies_match
        self.store = store
        self.artifacts = artifacts
        self.artifact_retention = artifact_retention
        self.summary_commit_profile = summary_commit_profile
        self.retrieval = retrieval

    def _record_for(self, agent_id: str) -> AgentReleaseRecord:
        record = self._records.get(agent_id)
        if record is None:
            raise RuntimeFault("AGENT_NOT_REGISTERED", 503)
        return record

    def assert_compatible(self, release: ReleaseManifest) -> None:
        """校验目标发布清单与当前工作区源码、提示词、配置、依赖及模型凭据完全一致。"""
        installed = self.releases.require(release)
        record = self._record_for(installed.spec.agent_id)
        try:
            if (
                source_hash(self.root) != record.manifest.source_tree_hash
                or file_hash(self.root / self._summary_prompt_path) != self._summary_file_hash
                or file_hash(self.root / "uv.lock") != record.manifest.dependency_lock_hash
                or file_hash(self.root / record.agent_path) != record.agent_file_hash
                or any(
                    file_hash(self.root / name) != digest
                    for name, digest in record.prompt_files.items()
                )
                or load_server_settings(self.root) != self.settings
                or hashlib.sha256(
                    "\n".join(
                        (self.root / name).read_text("utf-8") for name in record.prompt_files
                    ).encode("utf-8")
                ).hexdigest()
                != record.manifest.prompt_hash
                or any(version(name) != actual for name, actual in self._installed_versions.items())
            ):
                raise RuntimeFault("INSTALLED_RELEASE_DRIFT", 503)
            if record.rag_enabled and self.retrieval is not None:
                self.retrieval.configuration_guard()
            if record.user_memory_enabled and not self.settings.user_memory_enabled:
                raise RuntimeFault("USER_MEMORY_NOT_INSTALLED", 503)
        except (OSError, ValueError, PackageNotFoundError):
            raise RuntimeFault("INSTALLED_RELEASE_DRIFT", 503) from None
        if not self._dependencies_match or not record.model_runtime.ready():
            raise RuntimeFault("RELEASE_MODEL_CONFIGURATION_UNAVAILABLE", 503)

    @property
    def model_ready(self) -> bool:
        """所有已装配 Agent 的版本与模型凭据均就绪时返回 True。"""
        try:
            for manifest in self.releases.manifests:
                self.assert_compatible(manifest)
            return True
        except RuntimeFault:
            return False

    def observe_execution_version(self, release: ReleaseManifest) -> ExecutionVersion:
        """由 Worker 或发布激活在线程中调用；重新读取本项目文件/安装信息，不访问模型或 PG。"""
        installed = self.releases.require(release)
        record = self._record_for(installed.spec.agent_id)
        consistent = True
        try:
            self.assert_compatible(installed)
        except RuntimeFault:
            consistent = False
        tool_hashes: dict[str, str] = {}
        for binding in installed.spec.allowed_tools:
            read_entry = record.read_entries_by_name.get(binding.name)
            if read_entry is not None:
                entry_spec = read_entry.spec
            elif (
                mem_entry := record.user_memory_entries_by_name.get(binding.name)
            ) is not None:
                entry_spec = mem_entry.spec
            else:
                if record.write_registry is None:
                    raise RuntimeFault("TOOL_NOT_REGISTERED", 503)
                entry_spec = record.write_registry.get(binding.name).spec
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
        profiles["execution"] = record.model_profile.model_dump(mode="json")
        profiles["extensions"] = record.extensions_snapshot.as_object()
        profiles["artifacts"] = self.artifacts.profile.model_dump(mode="json")
        profiles["context"] = record.context_profile.model_dump(mode="json")
        profiles["context_boundary"] = (
            UserMemoryProfile() if record.user_memory_enabled else MemoryBoundaryProfile()
        ).model_dump(mode="json")
        profiles["summary_commit"] = self.summary_commit_profile.model_dump(mode="json")
        profiles["artifact_retention"] = self.artifact_retention.policy.model_dump(mode="json")
        profiles["retention"] = self.store.retention_policy.model_dump(mode="json")
        if record.model_binding_snapshot is not None:
            profiles["model_binding"] = record.model_binding_snapshot.as_object()
        if record.rag_enabled and self.retrieval is not None:
            profiles["retrieval"] = self.retrieval.release.model_dump(mode="json")
        prompt = record.prompts[installed.spec.release_id]
        observed = ReleaseManifest.model_validate(
            {
                **installed.model_dump(mode="json"),
                "source_tree_hash": source_hash(self.root),
                "dependency_lock_hash": file_hash(self.root / "uv.lock"),
                "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "tool_schema_hashes": tool_hashes,
                "model_profile": record.model_profile.route.model_dump(mode="json"),
                "profiles": profiles,
                "environment_profile_hash": canonical_hash(environment),
            }
        )
        return ExecutionVersion(
            observed_at=datetime.now(UTC),
            observed_manifest_hash=observed.content_hash(),
            source_tree_hash=observed.source_tree_hash,
            dependency_lock_hash=observed.dependency_lock_hash,
            prompt_hash=observed.prompt_hash,
            tool_schema_hashes_hash=canonical_hash(tool_hashes),
            model_profile_hash=canonical_hash(observed.model_profile.as_object()),
            profiles_hash=canonical_hash(profiles),
            environment_profile_hash=observed.environment_profile_hash,
            configuration_consistent=consistent,
        )
