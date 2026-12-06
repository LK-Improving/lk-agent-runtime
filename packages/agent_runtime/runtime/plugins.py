"""业务插件动态加载与按 agent_id 作用域过滤。"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from agent_runtime.contracts.plugins import AgentPlugin


def load_plugins(
    specs: tuple[str, ...], *, search_root: Path | None = None
) -> tuple[AgentPlugin, ...]:
    """按 'module.path:attribute' 形式加载显式配置的业务插件。"""
    root_str = str((search_root or Path.cwd()).resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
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


def plugins_for_agent(
    plugins: tuple[AgentPlugin, ...], agent_id: str
) -> tuple[AgentPlugin, ...]:
    """返回对指定 agent_id 生效的插件（全局插件 + 专属插件）。"""
    return tuple(
        plugin for plugin in plugins if plugin.agent_id is None or plugin.agent_id == agent_id
    )
