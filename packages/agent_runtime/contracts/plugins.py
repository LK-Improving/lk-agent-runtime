"""业务插件纯契约：不依赖 runtime 或 tools 具体实现，供业务域声明扩展能力。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from agent_runtime.contracts.runtime import AnswerCandidate, ClaimedRun
from agent_runtime.contracts.specs import ToolSpec
from agent_runtime.contracts.state import ValidationReport

TaskGuard = Callable[[ClaimedRun, ToolSpec, dict[str, Any]], None]
CompletionValidator = Callable[[ClaimedRun, AnswerCandidate], Awaitable[ValidationReport]]


@dataclass(frozen=True)
class AgentPlugin:
    """单个业务领域插件包：统一承载工具、守卫、完成校验器与扩展。

    当 agent_id 为 None 时视为全局公共插件；指定 agent_id 时仅对该 Agent 生效。
    """

    name: str
    agent_id: str | None = None
    config_path: str | None = None
    prompt_dir: str | None = None
    read_tools: tuple[Any, ...] = ()
    write_tools: tuple[Any, ...] = ()
    validator: CompletionValidator | None = None
    task_guard: TaskGuard | None = None
    extensions: tuple[Any, ...] = ()
