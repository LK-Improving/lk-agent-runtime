"""业务插件注册契约：让业务侧无需修改核心装配代码即可注入工具、校验器与扩展。"""

from __future__ import annotations

import importlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from agent_runtime.contracts.runtime import AnswerCandidate, ClaimedRun
from agent_runtime.contracts.specs import ToolSpec
from agent_runtime.contracts.state import ValidationReport
from agent_runtime.runtime.extensions import RegisteredExtension
from agent_runtime.tools.reads import RegisteredRead
from agent_runtime.tools.writes import RegisteredWrite

TaskGuard = Callable[[ClaimedRun, ToolSpec, dict[str, Any]], None]
CompletionValidator = Callable[[ClaimedRun, AnswerCandidate], Awaitable[ValidationReport]]


@dataclass(frozen=True)
class AgentPlugin:
    """单个业务领域插件包：统一承载工具、守卫、完成校验器与扩展。"""

    name: str
    read_tools: tuple[RegisteredRead, ...] = ()
    write_tools: tuple[RegisteredWrite, ...] = ()
    validator: CompletionValidator | None = None
    task_guard: TaskGuard | None = None
    extensions: tuple[RegisteredExtension, ...] = ()


def load_plugins(specs: tuple[str, ...]) -> tuple[AgentPlugin, ...]:
    """按 'module.path:attribute' 形式加载显式配置的业务插件。"""
    loaded: list[AgentPlugin] = []
    seen: set[str] = set()
    for raw in specs:
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"插件入口格式无效（需要 module:attr）: {item}")
        module_name, attr_name = item.split(":", 1)
        module = importlib.import_module(module_name)
        target = getattr(module, attr_name, None)
        if callable(target) and not isinstance(target, AgentPlugin):
            target = target()
        if not isinstance(target, AgentPlugin):
            raise TypeError(f"插件入口必须返回 AgentPlugin 实例: {item}")
        if target.name in seen:
            raise ValueError(f"重复注册插件: {target.name}")
        seen.add(target.name)
        loaded.append(target)
    return tuple(loaded)
