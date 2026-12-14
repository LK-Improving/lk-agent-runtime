from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Annotated, Any

from pydantic import Field

from core.context import AgentState, RuntimeContext
from core.registry import ToolRegistry
from extensions.memory.extractor import BaseMemoryExtractor, HeuristicMemoryExtractor
from extensions.memory.models import MemoryCategory, MemoryConfig, MemoryItem
from extensions.memory.store import BaseMemoryStore

logger = logging.getLogger("agent.extensions.memory")


def _extract_latest_turn_pair(state: AgentState) -> tuple[str, str]:
    """提取本轮最后一条 user 与 assistant 文本用于长期记忆抽取。"""
    last_user = ""
    for msg in reversed(state.messages):
        if msg.get("role") == "user":
            last_user = str(msg.get("content", ""))
            break
    last_assistant = state.final_answer or ""
    if not last_assistant:
        for msg in reversed(state.messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                last_assistant = str(msg.get("content", ""))
                break
    return last_user, last_assistant


class MemoryService:
    """ToC 长期个性化记忆服务：严控 tenant+user 隔离、字数预算召回与非阻塞异步更新。"""

    def __init__(
        self,
        *,
        store: BaseMemoryStore,
        extractor: BaseMemoryExtractor | None = None,
        config: MemoryConfig | None = None,
    ) -> None:
        self.store = store
        self.extractor = extractor or HeuristicMemoryExtractor()
        self.config = config or MemoryConfig()
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self.last_extraction_stats: dict[str, int] = {
            "created": 0,
            "updated_conflict": 0,
            "deduplicated": 0,
        }

    @property
    def pending_task_count(self) -> int:
        return len(self._pending_tasks)

    def recall_for_prompt(
        self,
        ctx: RuntimeContext,
        *,
        query: str = "",
    ) -> tuple[list[MemoryItem], str]:
        """为 before_run 召回 Top-K 用户画像/偏好，严格遵守条数上限与总字数上限。"""
        items = self.store.recall(
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            query=query,
            top_k=self.config.before_run_top_k,
        )
        if not items:
            return [], ""

        header = "## 用户长期画像与偏好记忆（仅限当前用户）"
        budget = self.config.before_run_max_chars
        lines = [header]
        used_chars = len(header)
        included: list[MemoryItem] = []

        for item in items:
            prefix = f"\n- [{item.category}] "
            remaining = budget - used_chars - len(prefix)
            if remaining <= 8:
                break
            body = item.content
            if len(body) > remaining:
                body = body[: max(1, remaining - 3)].rstrip() + "..."
            line = prefix + body
            lines.append(line)
            used_chars += len(line)
            included.append(item)

        if not included:
            return [], ""

        prompt_text = "".join(lines)
        return included, prompt_text

    async def _run_extraction_job(
        self,
        *,
        user_message: str,
        assistant_message: str,
        ctx: RuntimeContext,
    ) -> None:
        try:
            candidates = await self.extractor.extract(user_message, assistant_message, ctx)
            if not candidates:
                return
            for candidate in candidates:
                _, action = await asyncio.to_thread(
                    self.store.upsert_memory,
                    tenant_id=ctx.tenant_id,
                    user_id=ctx.user_id,
                    candidate=candidate,
                    source_session_id=ctx.session_id,
                )
                self.last_extraction_stats[action] = self.last_extraction_stats.get(action, 0) + 1
        except Exception as exc:
            logger.warning("异步长期记忆提取/写入失败（已忽略，不影响主对话）: %s", exc)

    def schedule_background_update(
        self,
        *,
        user_message: str,
        assistant_message: str,
        ctx: RuntimeContext,
    ) -> asyncio.Task[Any] | None:
        """以非阻塞后台 Task 触发记忆提取与冲突覆盖写入，绝不拖慢主对话响应。"""
        if not self.config.async_extraction_enabled or not user_message.strip():
            return None

        task = asyncio.create_task(
            self._run_extraction_job(
                user_message=user_message,
                assistant_message=assistant_message,
                ctx=ctx,
            ),
            name=f"memory_extract_{ctx.session_id}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def flush_pending_tasks(self, timeout: float = 5.0) -> None:
        """等待全部在途后台记忆更新任务完成（用于优雅停机 shutdown 与确定性单元测试）。"""
        if not self._pending_tasks:
            return
        snapshot = list(self._pending_tasks)
        await asyncio.wait(snapshot, timeout=timeout)

    def make_before_run_hook(self) -> Callable[[AgentState, RuntimeContext], None]:
        """构造 before_run Hook：自动召回受条数与字数上限约束的 Top-K 记忆。"""

        def _before_run(state: AgentState, ctx: RuntimeContext) -> None:
            latest_user = ""
            for msg in reversed(state.messages):
                if msg.get("role") == "user":
                    latest_user = str(msg.get("content", ""))
                    break

            items, prompt_block = self.recall_for_prompt(ctx, query=latest_user)
            state.data["recalled_memories"] = [it.to_compact_dict() for it in items]
            state.data["memory_context_prompt"] = prompt_block

        return _before_run

    def make_after_run_hook(self) -> Callable[[AgentState, RuntimeContext], None]:
        """构造 after_run Hook：同步返回，仅在后台派发非阻塞记忆提取任务。"""

        def _after_run(state: AgentState, ctx: RuntimeContext) -> None:
            user_msg, assistant_msg = _extract_latest_turn_pair(state)
            self.schedule_background_update(
                user_message=user_msg,
                assistant_message=assistant_msg,
                ctx=ctx,
            )

        return _after_run


def register_memory_tools(registry: ToolRegistry, service: MemoryService) -> list[str]:
    """注册按需召回工具 recall_user_memory（自动隐藏 ctx，严格按 tenant_id+user_id 隔离）。"""

    @registry.register_tool(
        name="recall_user_memory",
        description="按需检索当前登录用户的长期画像、偏好与历史事实记忆（自动隔离其他用户）。",
        roles=["guest", "user", "admin"],
        tags=["memory", "read"],
    )
    def recall_user_memory(
        ctx: RuntimeContext,
        query: Annotated[
            str,
            Field(description="可选检索关键词或主题，例如 语言偏好、城市、忌口"),
        ] = "",
        top_k: Annotated[
            int,
            Field(ge=1, description="最多返回条数（超过系统硬上限会自动截断）"),
        ] = service.config.recall_default_top_k,
        category: Annotated[
            MemoryCategory | None,
            Field(description="可选按分类过滤：profile | preference | fact | constraint"),
        ] = None,
    ) -> dict[str, Any]:
        effective_k = max(1, min(int(top_k), service.config.recall_hard_max_k))
        cats = [category] if category is not None else None
        items = service.store.recall(
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            query=query,
            top_k=effective_k,
            categories=cats,
        )
        return {
            "ok": True,
            "count": len(items),
            "top_k_applied": effective_k,
            "memories": [it.to_compact_dict() for it in items],
        }

    return ["recall_user_memory"]
