"""多独立业务 Agent 注册表：按 agent_id 隔离工具集、Prompt、上下文策略与执行引擎。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agent_runtime.contracts.context import ContextProfile
from agent_runtime.contracts.plugins import AgentPlugin
from agent_runtime.contracts.release import ReleaseManifest
from agent_runtime.contracts.runtime import RunEngine, RuntimeFault

if TYPE_CHECKING:
    from agent_runtime.runtime.extensions import ExtensionChain
    from agent_runtime.tools.reads import ReadCoordinator
    from agent_runtime.tools.writes import WriteCoordinator


@dataclass(frozen=True)
class AgentBundle:
    """单个业务 Agent 的独立运行时装配包。"""

    agent_id: str
    profile_name: str
    manifest: ReleaseManifest
    engine: RunEngine
    reads: ReadCoordinator
    writes: WriteCoordinator | None
    extensions: ExtensionChain
    context_profile: ContextProfile
    agent_path: str
    agent_file_hash: str
    prompt_paths: tuple[str, ...]
    prompt_files: dict[str, str]
    prompts: dict[str, str]
    rag_enabled: bool
    plugins: tuple[AgentPlugin, ...]
    model_profile: Any
    model_binding_snapshot: Any = None


class AgentRegistry:
    """按 agent_id 索引的轻量注册表，供 Assembly 与 Worker 路由执行。"""

    def __init__(self, bundles: tuple[AgentBundle, ...] = ()) -> None:
        self._bundles: dict[str, AgentBundle] = {}
        for bundle in bundles:
            self.register(bundle)

    def register(self, bundle: AgentBundle) -> None:
        if bundle.agent_id in self._bundles:
            raise ValueError(f"重复注册 agent_id: {bundle.agent_id}")
        self._bundles[bundle.agent_id] = bundle

    def get(self, agent_id: str) -> AgentBundle:
        bundle = self._bundles.get(agent_id)
        if bundle is None:
            raise RuntimeFault("AGENT_NOT_REGISTERED", 503)
        return bundle

    def engine_for(self, agent_id: str) -> RunEngine:
        return self.get(agent_id).engine

    @property
    def agent_ids(self) -> tuple[str, ...]:
        return tuple(self._bundles.keys())

    @property
    def bundles(self) -> tuple[AgentBundle, ...]:
        return tuple(self._bundles.values())

    @property
    def manifests(self) -> tuple[ReleaseManifest, ...]:
        return tuple(bundle.manifest for bundle in self._bundles.values())

    def __len__(self) -> int:
        return len(self._bundles)

    def __contains__(self, agent_id: object) -> bool:
        return isinstance(agent_id, str) and agent_id in self._bundles
