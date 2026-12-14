from __future__ import annotations

import logging

from extensions.loader import ExtensionContext
from extensions.skills.models import (
    InvalidSkillNameError,
    SkillCatalogEntry,
    SkillDocument,
    SkillsConfig,
    validate_skill_name,
)
from extensions.skills.repository import (
    BaseDynamicSkillRepository,
    MemoryDynamicSkillRepository,
    SkillService,
    SQLiteDynamicSkillRepository,
    StaticSkillLoader,
)
from extensions.skills.tools import make_skills_before_run_hook, register_skill_tools

EXTENSION_NAME = "skills"
EXTENSION_VERSION = "0.1.0"

logger = logging.getLogger("agent.extensions.skills")


def create_skill_service(config: SkillsConfig | None = None) -> SkillService:
    effective = config or SkillsConfig.from_env()
    static_loader = StaticSkillLoader(
        effective.static_path,
        desc_max_chars=effective.catalog_desc_max_chars,
    )
    dynamic_repo: BaseDynamicSkillRepository = (
        MemoryDynamicSkillRepository()
        if effective.dynamic_backend == "memory"
        else SQLiteDynamicSkillRepository(effective.db_path)
    )
    return SkillService(
        static_loader=static_loader,
        dynamic_repo=dynamic_repo,
        config=effective,
    )


def setup(ext_ctx: ExtensionContext) -> SkillService:
    """扩展装配入口：注册渐进式披露 before_run Hook 与 load_skill 等工具。"""
    config = SkillsConfig.from_env()
    service = create_skill_service(config)
    before_hook = make_skills_before_run_hook(service)
    tool_names = register_skill_tools(ext_ctx.registry, service)

    ext_ctx.add_before_run_hook(before_hook)
    ext_ctx.metadata["skills_service"] = service
    ext_ctx.metadata["skills_before_run_hook"] = before_hook
    ext_ctx.metadata["skills_tools"] = tool_names
    logger.info(
        "skills 扩展已加载（static_dir=%s, dynamic_backend=%s, tools=%s）",
        config.static_path,
        config.dynamic_backend,
        tool_names,
    )
    return service


async def shutdown(ext_ctx: ExtensionContext) -> None:
    """扩展卸载钩子：移除 before_run Hook 并注销工具。"""
    hook = ext_ctx.metadata.pop("skills_before_run_hook", None)
    if hook is not None:
        ext_ctx.remove_before_run_hook(hook)
    tool_names = ext_ctx.metadata.pop("skills_tools", [])
    for name in tool_names:
        ext_ctx.registry.unregister_tool(name)


__all__ = [
    "EXTENSION_NAME",
    "EXTENSION_VERSION",
    "BaseDynamicSkillRepository",
    "InvalidSkillNameError",
    "MemoryDynamicSkillRepository",
    "SQLiteDynamicSkillRepository",
    "SkillCatalogEntry",
    "SkillDocument",
    "SkillService",
    "SkillsConfig",
    "StaticSkillLoader",
    "create_skill_service",
    "make_skills_before_run_hook",
    "register_skill_tools",
    "setup",
    "shutdown",
    "validate_skill_name",
]
