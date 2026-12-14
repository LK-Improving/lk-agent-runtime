from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from pydantic import Field

from core.context import AgentState, RuntimeContext
from core.registry import ToolRegistry
from extensions.skills.repository import SkillService


def make_skills_before_run_hook(
    service: SkillService,
) -> Callable[[AgentState, RuntimeContext], None]:
    """构建 before_run Hook：每轮对话开始前仅注入极简技能目录（名称+一句话描述），不注入正文。"""

    def _inject_skills_catalog(state: AgentState, ctx: RuntimeContext) -> None:
        catalog = service.list_catalog(ctx)
        state.data["skills_catalog"] = [entry.model_dump() for entry in catalog]
        state.data["skills_catalog_prompt"] = service.render_catalog_prompt(ctx)

    return _inject_skills_catalog


def register_skill_tools(registry: ToolRegistry, service: SkillService) -> list[str]:
    """注册按需加载技能与个人动态技能管理工具（全部自动隐藏 ctx 并执行双重 RBAC）。"""
    registered: list[str] = []

    @registry.register_tool(
        name="load_skill",
        description="按需加载指定技能的完整 SKILL.md 操作指南（自动合并个人动态技能与静态技能，防路径穿越）。",
        roles=["guest", "user", "admin"],
        tags=["skills", "read"],
    )
    def load_skill(
        ctx: RuntimeContext,
        skill_name: Annotated[
            str,
            Field(description="技能名称（仅限字母、数字、下划线与连字符，例如 order_refund_sop）"),
        ],
    ) -> dict[str, Any]:
        doc = service.load_skill(skill_name, ctx)
        return {
            "ok": True,
            "name": doc.name,
            "source": doc.source,
            "version": doc.version,
            "description": doc.description,
            "tags": doc.tags,
            "instructions": doc.content,
        }

    registered.append("load_skill")

    @registry.register_tool(
        name="save_personal_skill",
        description="创建或更新仅属于当前登录用户的个人动态技能（按 ctx.user_id 严格隔离，不可修改静态技能）。",
        roles=["user", "admin"],
        tags=["skills", "write"],
    )
    def save_personal_skill(
        ctx: RuntimeContext,
        skill_name: Annotated[str, Field(description="个人技能唯一名称（字母/数字/下划线/连字符）")],
        description: Annotated[str, Field(description="一句话简介（用于渐进式目录展示）")],
        content: Annotated[str, Field(description="完整 Markdown 格式技能指令正文")],
        tags: Annotated[
            list[str] | None,
            Field(description="可选标签列表"),
        ] = None,
    ) -> dict[str, Any]:
        doc = service.save_personal_skill(
            ctx=ctx,
            skill_name=skill_name,
            description=description,
            content=content,
            tags=tags,
        )
        return {
            "ok": True,
            "name": doc.name,
            "source": doc.source,
            "owner_user_id": doc.owner_user_id,
            "description": doc.description,
        }

    registered.append("save_personal_skill")

    @registry.register_tool(
        name="delete_personal_skill",
        description="删除当前登录用户自己的个人动态技能（无法删除静态技能或他人技能）。",
        roles=["user", "admin"],
        tags=["skills", "write"],
    )
    def delete_personal_skill(
        ctx: RuntimeContext,
        skill_name: Annotated[str, Field(description="待删除的个人技能名称")],
    ) -> dict[str, Any]:
        deleted = service.delete_personal_skill(ctx=ctx, skill_name=skill_name)
        return {
            "ok": deleted,
            "name": skill_name,
            "message": "个人技能已删除。" if deleted else f"未找到当前用户的个人技能 '{skill_name}'。",
        }

    registered.append("delete_personal_skill")
    return registered
