from __future__ import annotations

from collections.abc import AsyncGenerator

# 确保示例业务工具完成装饰器注册
import domain.tools.sample_tools  # noqa: F401
from core.context import AgentState, RuntimeContext
from core.engine import END, CompiledGraph, EngineRuntime, StateGraph
from core.events import AgentEvent, EventType


async def intent_router_node(
    state: AgentState,
    ctx: RuntimeContext,
    runtime: EngineRuntime,
) -> AsyncGenerator[AgentEvent, None]:
    """节点 1：极简意图分流节点（确定性规则前置处理，零额外 LLM 成本）。"""
    last_user_msg = ""
    for msg in reversed(state.messages):
        if msg.get("role") == "user":
            last_user_msg = str(msg.get("content", ""))
            break

    lower = last_user_msg.lower()
    if any(kw in lower for kw in ("死循环", "无限", "loop")):
        intent = "loop_stress_test"
    elif any(kw in lower for kw in ("退款", "refund", "越权", "bypass")):
        intent = "refund_request"
    elif any(kw in lower for kw in ("订单", "order")):
        intent = "order_query"
    else:
        intent = "general_chat"

    state.data["intent"] = intent

    visible_tools = [
        t["function"]["name"] for t in runtime.registry.get_openai_tools(ctx)
    ]
    state.data["visible_tools"] = visible_tools

    yield AgentEvent(
        type=EventType.THINKING,
        data={
            "content": (
                f"意图路由 -> intent={intent} | "
                f"身份={ctx.user_id}({','.join(ctx.roles)}) | "
                f"RBAC 可见工具={visible_tools or ['无']}"
            )
        },
        trace_id=ctx.trace_id,
        session_id=ctx.session_id,
        node="intent_router",
    )


async def agent_executor_node(
    state: AgentState,
    ctx: RuntimeContext,
    runtime: EngineRuntime,
) -> AsyncGenerator[AgentEvent, None]:
    """节点 2：主推理与工具调用节点（实时渲染 YAML+Jinja2 Prompt，支持 /reload 热重载）。"""
    doc = runtime.prompts.get("assistant")
    visible_tools = [
        t["function"]["name"] for t in runtime.registry.get_openai_tools(ctx)
    ]
    system_prompt = runtime.prompts.render(
        "assistant",
        "system",
        prompt_version=doc.version,
        user_id=ctx.user_id,
        roles=list(ctx.roles),
        intent=state.data.get("intent", "general_chat"),
        available_tools=visible_tools,
        skills_catalog_prompt=state.data.get("skills_catalog_prompt", ""),
        memory_context_prompt=state.data.get("memory_context_prompt", ""),
    )

    async for event in runtime.run_llm_step(
        state,
        ctx,
        system_prompt=system_prompt,
        node_name="agent_executor",
    ):
        yield event


def _should_continue(state: AgentState, _ctx: RuntimeContext) -> str:
    """条件边：存在待继续的工具结果时回环至 agent_executor，否则结束。"""
    return "continue" if state.data.get("needs_continue") else "done"


def build_sample_graph() -> CompiledGraph:
    """构建 Phase 1 示例双节点图：intent_router -> agent_executor (可回环) -> END。"""
    graph = StateGraph(name="sample_order_assistant")
    graph.add_node("intent_router", intent_router_node)
    graph.add_node("agent_executor", agent_executor_node)
    graph.set_entry_point("intent_router")
    graph.add_edge("intent_router", "agent_executor")
    graph.add_conditional_edges(
        "agent_executor",
        _should_continue,
        path_map={
            "continue": "agent_executor",
            "done": END,
        },
    )
    return graph.compile()
