from __future__ import annotations

import inspect
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.checkpoint import BaseCheckpointStore
from core.context import AgentState, PendingApproval, RuntimeContext
from core.events import AgentEvent, EventType
from core.llm import LLMClient, LLMResponse, ToolCallRequest
from core.observability import Tracer
from core.prompts import PromptManager
from core.registry import ToolRegistry

END = "__end__"

NodeFunc = Callable[
    [AgentState, RuntimeContext, "EngineRuntime"],
    AsyncIterator[AgentEvent] | Awaitable[None],
]
RouterFunc = Callable[[AgentState, RuntimeContext], str]
BeforeRunHook = Callable[[AgentState, RuntimeContext], Awaitable[None] | None]
AfterRunHook = Callable[[AgentState, RuntimeContext], Awaitable[None] | None]

DEFAULT_FALLBACK_SYSTEM_PROMPT = (
    "【系统熔断指令】本次执行已达到最大步数限制（max_steps={max_steps}）。"
    "当前已禁用所有工具（tools=None），请严禁再请求任何工具调用，"
    "仅基于上下文中已收集的信息，直接为用户生成清晰、诚实、结构化的最终总结与建议。"
)


@dataclass
class EngineRuntime:
    """注入到图节点的受控运行时依赖包。"""

    llm: LLMClient
    registry: ToolRegistry
    prompts: PromptManager
    max_steps: int
    tracer: Tracer = field(default_factory=lambda: Tracer(enabled=False))

    async def execute_tool_calls(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        tool_calls: Sequence[ToolCallRequest],
        *,
        node_name: str,
    ) -> AsyncGenerator[AgentEvent, None]:
        """依次执行工具调用列表：先做第二重 RBAC 校验，若命中人工审批则立即挂起暂停。"""
        for idx, tc in enumerate(tool_calls):
            yield AgentEvent(
                type=EventType.TOOL_CALL,
                data={
                    "tool_call_id": tc.id,
                    "tool_name": tc.name,
                    "arguments": tc.arguments,
                },
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
                node=node_name,
            )

            spec = self.registry.get_tool(tc.name)
            # 若工具已授权且要求人工审批，挂起执行并等待 /api/v1/resume（或 CLI /approve）恢复
            if spec is not None and spec.is_allowed(ctx) and spec.requires_approval:
                remaining = [rem.model_dump() for rem in tool_calls[idx + 1 :]]
                state.pending_approval = PendingApproval(
                    session_id=ctx.session_id,
                    trace_id=ctx.trace_id,
                    node=node_name,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    arguments=dict(tc.arguments),
                    requested_by=ctx.user_id,
                    requested_roles=list(ctx.roles),
                    required_roles=list(spec.roles),
                    remaining_tool_calls=remaining,
                )
                state.data["needs_continue"] = False
                return

            # 第二重 RBAC 强校验 + 可信 ctx 注入 + Span 追踪
            async with self.tracer.span(
                f"tool:{tc.name}",
                kind="tool",
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
                attributes={"tool_name": tc.name, "user_id": ctx.user_id},
            ) as tool_span:
                exec_result = await self.registry.execute_tool(tc.name, tc.arguments, ctx)
                tool_span.attributes["ok"] = exec_result.ok
                if exec_result.permission_denied:
                    tool_span.status = "interrupted"
                    tool_span.attributes["permission_denied"] = True
                elif not exec_result.ok:
                    tool_span.status = "error"
                    tool_span.error = exec_result.error_code

            if exec_result.permission_denied:
                yield AgentEvent(
                    type=EventType.PERMISSION_DENIED,
                    data={
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                        "stage": "execute",
                        "required_roles": exec_result.required_roles,
                        "user_roles": exec_result.user_roles,
                        "reason": exec_result.content,
                    },
                    trace_id=ctx.trace_id,
                    session_id=ctx.session_id,
                    node=node_name,
                )

            yield AgentEvent(
                type=EventType.TOOL_RESULT,
                data={
                    "tool_call_id": tc.id,
                    "tool_name": tc.name,
                    "ok": exec_result.ok,
                    "error_code": exec_result.error_code,
                    "result": exec_result.content,
                    "duration_ms": round(exec_result.duration_ms, 2),
                },
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
                node=node_name,
            )

            state.add_tool_message(
                tool_call_id=tc.id,
                name=tc.name,
                content=exec_result.content,
            )

        state.data["needs_continue"] = True

    async def run_llm_step(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        *,
        system_prompt: str,
        node_name: str,
        allowed_tools: Sequence[str] | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """执行单步 LLM 推理与工具调用，自动落位双重 RBAC 拦截与人工审批挂起。"""
        # 第一重 RBAC 拦截：发给 LLM 前过滤掉无权工具（且 Schema 已自动隐藏 ctx）
        openai_tools = self.registry.get_openai_tools(ctx, tool_names=allowed_tools)
        request_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *state.messages,
        ]

        final_response: LLMResponse | None = None
        async with self.tracer.span(
            f"llm:{model or self.llm.model}",
            kind="llm",
            trace_id=ctx.trace_id,
            session_id=ctx.session_id,
            attributes={
                "node": node_name,
                "tools_count": len(openai_tools),
                "mock_mode": self.llm.mock_mode,
            },
        ) as llm_span:
            async for chunk in self.llm.astream_chat(
                messages=request_messages,
                tools=openai_tools if openai_tools else None,
                model=model,
                temperature=temperature,
            ):
                if chunk.type == "text_delta" and chunk.delta:
                    yield AgentEvent(
                        type=EventType.TEXT_DELTA,
                        data={"delta": chunk.delta},
                        trace_id=ctx.trace_id,
                        session_id=ctx.session_id,
                        node=node_name,
                    )
                elif chunk.type == "done":
                    final_response = chunk.response

            if final_response is not None:
                llm_span.attributes["finish_reason"] = final_response.finish_reason
                llm_span.attributes["tool_calls_count"] = len(final_response.tool_calls)
                if final_response.usage:
                    llm_span.attributes["usage"] = final_response.usage

        if final_response is None:
            state.data["needs_continue"] = False
            return

        # 若模型请求调用工具：写入 assistant(tool_calls) 并逐个经过 RBAC/审批校验执行
        if final_response.tool_calls:
            state.add_assistant_message(
                content=final_response.content,
                tool_calls=[tc.to_openai_dict() for tc in final_response.tool_calls],
            )
            async for ev in self.execute_tool_calls(
                state,
                ctx,
                final_response.tool_calls,
                node_name=node_name,
            ):
                yield ev
            return

        # 模型直接输出最终回答
        state.add_assistant_message(content=final_response.content)
        state.final_answer = final_response.content
        state.data["needs_continue"] = False
        yield AgentEvent(
            type=EventType.TEXT_DONE,
            data={"content": final_response.content, "usage": final_response.usage},
            trace_id=ctx.trace_id,
            session_id=ctx.session_id,
            node=node_name,
        )


@dataclass(frozen=True)
class CompiledGraph:
    """经过完整性校验的只读编译图。"""

    name: str
    entry_point: str
    nodes: dict[str, NodeFunc]
    edges: dict[str, str]
    conditional_edges: dict[str, tuple[RouterFunc, dict[str, str] | None]]


class StateGraph:
    """纯自研极简有向状态图构建器。"""

    def __init__(self, name: str = "agent_graph") -> None:
        self.name = name
        self._entry_point: str | None = None
        self._nodes: dict[str, NodeFunc] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, tuple[RouterFunc, dict[str, str] | None]] = {}

    def add_node(self, name: str, func: NodeFunc) -> StateGraph:
        if not name or name == END:
            raise ValueError(f"非法节点名称: {name!r}")
        if name in self._nodes:
            raise ValueError(f"节点 '{name}' 已存在")
        self._nodes[name] = func
        return self

    def set_entry_point(self, name: str) -> StateGraph:
        self._entry_point = name
        return self

    def add_edge(self, source: str, target: str) -> StateGraph:
        self._edges[source] = target
        return self

    def add_conditional_edges(
        self,
        source: str,
        router: RouterFunc,
        path_map: dict[str, str] | None = None,
    ) -> StateGraph:
        self._conditional_edges[source] = (router, dict(path_map) if path_map else None)
        return self

    def compile(self) -> CompiledGraph:
        if not self._entry_point:
            raise ValueError(f"图 '{self.name}' 未设置 entry_point")
        if self._entry_point not in self._nodes:
            raise ValueError(f"入口节点 '{self._entry_point}' 未注册")

        for source, target in self._edges.items():
            if source not in self._nodes:
                raise ValueError(f"边起点 '{source}' 未注册")
            if target != END and target not in self._nodes:
                raise ValueError(f"边终点 '{target}' 未注册")

        for source, (_, path_map) in self._conditional_edges.items():
            if source not in self._nodes:
                raise ValueError(f"条件边起点 '{source}' 未注册")
            if path_map:
                for target in path_map.values():
                    if target != END and target not in self._nodes:
                        raise ValueError(f"条件边目标 '{target}' 未注册")

        return CompiledGraph(
            name=self.name,
            entry_point=self._entry_point,
            nodes=dict(self._nodes),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
        )


class GraphEngine:
    """极简图编排执行引擎：流式消费、Checkpoint 持久化、可降级追踪、max_steps 熔断与 HITL 审批恢复。"""

    def __init__(
        self,
        graph: CompiledGraph,
        *,
        llm: LLMClient,
        registry: ToolRegistry,
        prompts: PromptManager,
        max_steps: int = 8,
        fallback_prompt_name: str | None = None,
        checkpoint_store: BaseCheckpointStore | None = None,
        tracer: Tracer | None = None,
        before_run_hooks: Sequence[BeforeRunHook] | None = None,
        after_run_hooks: Sequence[AfterRunHook] | None = None,
    ) -> None:
        self.graph = graph
        self.llm = llm
        self.registry = registry
        self.prompts = prompts
        self.max_steps = max_steps
        self.fallback_prompt_name = fallback_prompt_name
        self.checkpoint_store = checkpoint_store
        self.tracer = tracer or Tracer(enabled=False)
        self._before_run_hooks: list[BeforeRunHook] = list(before_run_hooks or ())
        self._after_run_hooks: list[AfterRunHook] = list(after_run_hooks or ())

    def add_before_run_hook(self, hook: BeforeRunHook) -> None:
        if hook not in self._before_run_hooks:
            self._before_run_hooks.append(hook)

    def remove_before_run_hook(self, hook: BeforeRunHook) -> None:
        if hook in self._before_run_hooks:
            self._before_run_hooks.remove(hook)

    def add_after_run_hook(self, hook: AfterRunHook) -> None:
        if hook not in self._after_run_hooks:
            self._after_run_hooks.append(hook)

    def remove_after_run_hook(self, hook: AfterRunHook) -> None:
        if hook in self._after_run_hooks:
            self._after_run_hooks.remove(hook)

    async def _run_before_run_hooks(self, state: AgentState, ctx: RuntimeContext) -> None:
        for hook in list(self._before_run_hooks):
            maybe = hook(state, ctx)
            if inspect.isawaitable(maybe):
                await maybe

    async def _run_after_run_hooks(self, state: AgentState, ctx: RuntimeContext) -> None:
        for hook in list(self._after_run_hooks):
            try:
                maybe = hook(state, ctx)
                if inspect.isawaitable(maybe):
                    await maybe
            except Exception:
                # after_run 为旁路异步扩展钩子，绝不阻断或污染主对话响应
                continue

    def _emit(self, event: AgentEvent) -> AgentEvent:
        self.tracer.record_event(event)
        return event

    async def _persist_checkpoint(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        *,
        status: str,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        if self.checkpoint_store is None:
            return None
        record = await self.checkpoint_store.save_checkpoint(
            session_id=ctx.session_id,
            state=state,
            ctx=ctx,
            graph_name=self.graph.name,
            status=status,
            metadata=metadata,
        )
        return record.checkpoint_id

    def _resolve_next_node(
        self,
        current_node: str,
        state: AgentState,
        ctx: RuntimeContext,
    ) -> str:
        if current_node in self.graph.conditional_edges:
            router, path_map = self.graph.conditional_edges[current_node]
            route_key = router(state, ctx)
            target = path_map[route_key] if path_map is not None else route_key
            if target != END and target not in self.graph.nodes:
                raise ValueError(
                    f"节点 '{current_node}' 条件路由返回了未注册目标: {target!r}"
                )
            return target
        return self.graph.edges.get(current_node, END)

    def _build_fallback_system_prompt(self, ctx: RuntimeContext, max_steps: int) -> str:
        if self.fallback_prompt_name and self.prompts.has_template(
            self.fallback_prompt_name, "fallback_summary"
        ):
            return self.prompts.render(
                self.fallback_prompt_name,
                "fallback_summary",
                user_id=ctx.user_id,
                roles=list(ctx.roles),
                max_steps=max_steps,
            )
        return DEFAULT_FALLBACK_SYSTEM_PROMPT.format(max_steps=max_steps)

    async def _stream_fallback_summary(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        effective_max_steps: int,
    ) -> AsyncGenerator[AgentEvent, None]:
        """max_steps 熔断兜底：发起一次显式 tools=None 的纯文本总结请求。"""
        fallback_system = self._build_fallback_system_prompt(ctx, effective_max_steps)
        fallback_messages: list[dict[str, Any]] = [
            {"role": "system", "content": fallback_system},
            *state.messages,
        ]

        final_response: LLMResponse | None = None
        async with self.tracer.span(
            "llm:fallback_summary",
            kind="llm",
            trace_id=ctx.trace_id,
            session_id=ctx.session_id,
            attributes={"fallback": True, "tools": None, "max_steps": effective_max_steps},
        ):
            async for chunk in self.llm.astream_chat(
                messages=fallback_messages,
                tools=None,  # 关键约束：熔断兜底绝不携带 tools
            ):
                if chunk.type == "text_delta" and chunk.delta:
                    yield self._emit(
                        AgentEvent(
                            type=EventType.TEXT_DELTA,
                            data={"delta": chunk.delta, "fallback": True},
                            trace_id=ctx.trace_id,
                            session_id=ctx.session_id,
                            node="__fallback__",
                        )
                    )
                elif chunk.type == "done":
                    final_response = chunk.response

        answer = final_response.content if final_response else "已达到最大步数限制，执行已中止。"
        state.add_assistant_message(content=answer)
        state.final_answer = answer
        state.terminated_reason = "max_steps_fallback"
        state.data["needs_continue"] = False

        yield self._emit(
            AgentEvent(
                type=EventType.TEXT_DONE,
                data={"content": answer, "fallback": True},
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
                node="__fallback__",
            )
        )

    async def _handle_pending_approval_pause(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        run_start_ts: float,
    ) -> AsyncGenerator[AgentEvent, None]:
        """将挂起的人工审批状态持久化到 Checkpoint 与审批表，并优雅终止当前流。"""
        pending = state.pending_approval
        assert pending is not None
        state.terminated_reason = "awaiting_approval"
        ckpt_id = await self._persist_checkpoint(
            state,
            ctx,
            status="awaiting_approval",
            metadata={"approval_id": pending.approval_id, "tool_name": pending.tool_name},
        )
        if self.checkpoint_store is not None and ckpt_id is not None:
            await self.checkpoint_store.save_approval(pending, ckpt_id)

        yield self._emit(
            AgentEvent(
                type=EventType.APPROVAL_REQUIRED,
                data={
                    "approval_id": pending.approval_id,
                    "checkpoint_id": ckpt_id,
                    "tool_call_id": pending.tool_call_id,
                    "tool_name": pending.tool_name,
                    "arguments": pending.arguments,
                    "requested_by": pending.requested_by,
                    "required_roles": pending.required_roles,
                },
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
                node=pending.node,
            )
        )
        yield self._emit(
            AgentEvent(
                type=EventType.RUN_END,
                data={
                    "status": "awaiting_approval",
                    "approval_id": pending.approval_id,
                    "checkpoint_id": ckpt_id,
                    "total_steps": state.step_count,
                    "final_answer": "",
                    "duration_ms": round((time.perf_counter() - run_start_ts) * 1000, 2),
                },
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
            )
        )

    async def _run_graph_loop(
        self,
        *,
        state: AgentState,
        turn_ctx: RuntimeContext,
        start_node: str,
        effective_max_steps: int,
        run_start_ts: float,
    ) -> AsyncGenerator[AgentEvent, None]:
        runtime = EngineRuntime(
            llm=self.llm,
            registry=self.registry,
            prompts=self.prompts,
            max_steps=effective_max_steps,
            tracer=self.tracer,
        )

        current_node = start_node
        while current_node != END:
            # 熔断检查：达到 max_steps 时中止循环并触发无工具兜底总结
            if state.step_count >= effective_max_steps:
                yield self._emit(
                    AgentEvent(
                        type=EventType.MAX_STEPS_FALLBACK,
                        data={
                            "step": state.step_count,
                            "max_steps": effective_max_steps,
                            "pending_node": current_node,
                            "reason": (
                                f"已达到最大执行步数限制 ({effective_max_steps})，"
                                "自动熔断并发起无工具（tools=None）兜底总结。"
                            ),
                        },
                        trace_id=turn_ctx.trace_id,
                        session_id=turn_ctx.session_id,
                        node=current_node,
                    )
                )
                async for fb_event in self._stream_fallback_summary(
                    state, turn_ctx, effective_max_steps
                ):
                    yield fb_event

                ckpt_id = await self._persist_checkpoint(
                    state,
                    turn_ctx,
                    status="max_steps_fallback",
                    metadata={"max_steps": effective_max_steps},
                )
                await self._run_after_run_hooks(state, turn_ctx)
                yield self._emit(
                    AgentEvent(
                        type=EventType.RUN_END,
                        data={
                            "status": "max_steps_fallback",
                            "checkpoint_id": ckpt_id,
                            "total_steps": state.step_count,
                            "final_answer": state.final_answer,
                            "duration_ms": round((time.perf_counter() - run_start_ts) * 1000, 2),
                        },
                        trace_id=turn_ctx.trace_id,
                        session_id=turn_ctx.session_id,
                    )
                )
                return

            state.step_count += 1
            state.current_node = current_node
            node_start_ts = time.perf_counter()

            yield self._emit(
                AgentEvent(
                    type=EventType.NODE_START,
                    data={
                        "node": current_node,
                        "step": state.step_count,
                        "max_steps": effective_max_steps,
                    },
                    trace_id=turn_ctx.trace_id,
                    session_id=turn_ctx.session_id,
                    node=current_node,
                )
            )

            async with self.tracer.span(
                f"node:{current_node}",
                kind="node",
                trace_id=turn_ctx.trace_id,
                session_id=turn_ctx.session_id,
                attributes={"step": state.step_count, "max_steps": effective_max_steps},
            ) as node_span:
                node_fn = self.graph.nodes[current_node]
                if inspect.isasyncgenfunction(node_fn):
                    async for event in node_fn(state, turn_ctx, runtime):
                        if not event.trace_id:
                            event.trace_id = turn_ctx.trace_id
                        if not event.session_id:
                            event.session_id = turn_ctx.session_id
                        if event.node is None:
                            event.node = current_node
                        yield self._emit(event)
                else:
                    maybe_result = node_fn(state, turn_ctx, runtime)
                    if inspect.isawaitable(maybe_result):
                        await maybe_result

                if state.pending_approval is not None:
                    node_span.status = "interrupted"
                    node_span.attributes["approval_id"] = state.pending_approval.approval_id

            # 若本节点触发了高危工具人工审批，立即落盘 Checkpoint 并暂停流
            if state.pending_approval is not None:
                async for pause_ev in self._handle_pending_approval_pause(
                    state, turn_ctx, run_start_ts
                ):
                    yield pause_ev
                return

            next_node = self._resolve_next_node(current_node, state, turn_ctx)
            yield self._emit(
                AgentEvent(
                    type=EventType.NODE_END,
                    data={
                        "node": current_node,
                        "step": state.step_count,
                        "next_node": next_node,
                        "duration_ms": round((time.perf_counter() - node_start_ts) * 1000, 2),
                    },
                    trace_id=turn_ctx.trace_id,
                    session_id=turn_ctx.session_id,
                    node=current_node,
                )
            )

            current_node = next_node

        state.terminated_reason = "completed"
        ckpt_id = await self._persist_checkpoint(state, turn_ctx, status="completed")
        await self._run_after_run_hooks(state, turn_ctx)
        yield self._emit(
            AgentEvent(
                type=EventType.RUN_END,
                data={
                    "status": "completed",
                    "checkpoint_id": ckpt_id,
                    "total_steps": state.step_count,
                    "final_answer": state.final_answer,
                    "duration_ms": round((time.perf_counter() - run_start_ts) * 1000, 2),
                },
                trace_id=turn_ctx.trace_id,
                session_id=turn_ctx.session_id,
            )
        )

    async def astream(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        user_input: str | None = None,
        *,
        max_steps: int | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """流式执行编排图，产出统一 AgentEvent 序列并按生命周期落盘 Checkpoint。"""
        if state.pending_approval is not None:
            raise RuntimeError(
                f"会话 '{ctx.session_id}' 存在待审批任务 '{state.pending_approval.approval_id}'，"
                "请先调用 aresume / /api/v1/resume 完成审批后再发起新对话。"
            )

        run_start_ts = time.perf_counter()
        effective_max_steps = max_steps if max_steps is not None else self.max_steps
        turn_ctx = ctx.with_new_trace()

        state.start_turn()
        if user_input is not None:
            state.add_user_message(user_input)

        # 执行所有已注册的 before_run 钩子（例如渐进式披露技能目录注入，core/ 自身不感知具体扩展）
        await self._run_before_run_hooks(state, turn_ctx)

        async with self.tracer.span(
            f"run:{self.graph.name}",
            kind="run",
            trace_id=turn_ctx.trace_id,
            session_id=turn_ctx.session_id,
            attributes={
                "user_id": turn_ctx.user_id,
                "roles": list(turn_ctx.roles),
                "max_steps": effective_max_steps,
            },
        ) as run_span:
            yield self._emit(
                AgentEvent(
                    type=EventType.RUN_START,
                    data={
                        "graph": self.graph.name,
                        "user_id": turn_ctx.user_id,
                        "roles": list(turn_ctx.roles),
                        "max_steps": effective_max_steps,
                    },
                    trace_id=turn_ctx.trace_id,
                    session_id=turn_ctx.session_id,
                )
            )
            try:
                async for ev in self._run_graph_loop(
                    state=state,
                    turn_ctx=turn_ctx,
                    start_node=self.graph.entry_point,
                    effective_max_steps=effective_max_steps,
                    run_start_ts=run_start_ts,
                ):
                    yield ev
                if state.terminated_reason == "awaiting_approval":
                    run_span.status = "interrupted"
                run_span.attributes["terminated_reason"] = state.terminated_reason
                run_span.attributes["total_steps"] = state.step_count
            except Exception as exc:
                state.terminated_reason = "error"
                run_span.status = "error"
                run_span.error = f"{type(exc).__name__}: {exc}"
                ckpt_id = await self._persist_checkpoint(
                    state,
                    turn_ctx,
                    status="error",
                    metadata={"error": str(exc)},
                )
                yield self._emit(
                    AgentEvent(
                        type=EventType.ERROR,
                        data={
                            "code": type(exc).__name__,
                            "message": str(exc),
                            "recoverable": False,
                        },
                        trace_id=turn_ctx.trace_id,
                        session_id=turn_ctx.session_id,
                        node=state.current_node,
                    )
                )
                yield self._emit(
                    AgentEvent(
                        type=EventType.RUN_END,
                        data={
                            "status": "error",
                            "checkpoint_id": ckpt_id,
                            "total_steps": state.step_count,
                            "final_answer": state.final_answer,
                            "duration_ms": round((time.perf_counter() - run_start_ts) * 1000, 2),
                        },
                        trace_id=turn_ctx.trace_id,
                        session_id=turn_ctx.session_id,
                    )
                )

    async def aresume(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        *,
        approved: bool,
        approval_id: str | None = None,
        comment: str | None = None,
        edited_arguments: dict[str, Any] | None = None,
        max_steps: int | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """人工审批恢复入口：校验审批人 RBAC 权限 -> 执行或拒绝挂起工具 -> 继续流式跑完后续图节点。"""
        pending = state.pending_approval
        if pending is None:
            raise ValueError(f"会话 '{ctx.session_id}' 当前没有待人工审批的任务。")
        if approval_id is not None and approval_id != pending.approval_id:
            raise ValueError(
                f"approval_id 不匹配：传入 '{approval_id}'，当前待审批为 '{pending.approval_id}'。"
            )

        spec = self.registry.get_tool(pending.tool_name)
        if spec is not None and not spec.is_allowed(ctx):
            raise PermissionError(
                f"审批越权拦截：用户 '{ctx.user_id}'（角色 {list(ctx.roles)}）"
                f"无权审批工具 '{pending.tool_name}'（需要角色 {list(spec.roles)}）。"
            )

        run_start_ts = time.perf_counter()
        effective_max_steps = max_steps if max_steps is not None else self.max_steps
        turn_ctx = ctx.with_new_trace()
        decision = "approved" if approved else "rejected"
        final_args = dict(edited_arguments) if edited_arguments is not None else dict(pending.arguments)

        async with self.tracer.span(
            f"resume:{self.graph.name}",
            kind="approval",
            trace_id=turn_ctx.trace_id,
            session_id=turn_ctx.session_id,
            attributes={
                "approval_id": pending.approval_id,
                "tool_name": pending.tool_name,
                "decision": decision,
                "reviewer_id": turn_ctx.user_id,
            },
        ) as resume_span:
            yield self._emit(
                AgentEvent(
                    type=EventType.RUN_START,
                    data={
                        "graph": self.graph.name,
                        "resumed": True,
                        "approval_id": pending.approval_id,
                        "decision": decision,
                        "user_id": turn_ctx.user_id,
                        "roles": list(turn_ctx.roles),
                        "max_steps": effective_max_steps,
                    },
                    trace_id=turn_ctx.trace_id,
                    session_id=turn_ctx.session_id,
                )
            )

            try:
                if self.checkpoint_store is not None:
                    await self.checkpoint_store.resolve_approval(
                        pending.approval_id,
                        status=decision,
                        reviewer_id=turn_ctx.user_id,
                        comment=comment,
                    )

                yield self._emit(
                    AgentEvent(
                        type=EventType.APPROVAL_RESOLVED,
                        data={
                            "approval_id": pending.approval_id,
                            "decision": decision,
                            "tool_call_id": pending.tool_call_id,
                            "tool_name": pending.tool_name,
                            "arguments": final_args,
                            "reviewer_id": turn_ctx.user_id,
                            "reviewer_roles": list(turn_ctx.roles),
                            "comment": comment,
                        },
                        trace_id=turn_ctx.trace_id,
                        session_id=turn_ctx.session_id,
                        node=pending.node,
                    )
                )

                # 清空旧挂起状态并处理当前挂起的工具调用
                state.pending_approval = None
                state.step_count = 0
                state.terminated_reason = None
                state.final_answer = ""

                if approved:
                    async with self.tracer.span(
                        f"tool:{pending.tool_name}",
                        kind="tool",
                        trace_id=turn_ctx.trace_id,
                        session_id=turn_ctx.session_id,
                        attributes={"approved_by": turn_ctx.user_id},
                    ):
                        exec_result = await self.registry.execute_tool(
                            pending.tool_name,
                            final_args,
                            turn_ctx,
                        )
                    if exec_result.permission_denied:
                        yield self._emit(
                            AgentEvent(
                                type=EventType.PERMISSION_DENIED,
                                data={
                                    "tool_call_id": pending.tool_call_id,
                                    "tool_name": pending.tool_name,
                                    "stage": "execute",
                                    "required_roles": exec_result.required_roles,
                                    "user_roles": exec_result.user_roles,
                                    "reason": exec_result.content,
                                },
                                trace_id=turn_ctx.trace_id,
                                session_id=turn_ctx.session_id,
                                node=pending.node,
                            )
                        )
                    yield self._emit(
                        AgentEvent(
                            type=EventType.TOOL_RESULT,
                            data={
                                "tool_call_id": pending.tool_call_id,
                                "tool_name": pending.tool_name,
                                "ok": exec_result.ok,
                                "error_code": exec_result.error_code,
                                "result": exec_result.content,
                                "duration_ms": round(exec_result.duration_ms, 2),
                            },
                            trace_id=turn_ctx.trace_id,
                            session_id=turn_ctx.session_id,
                            node=pending.node,
                        )
                    )
                    state.add_tool_message(
                        tool_call_id=pending.tool_call_id,
                        name=pending.tool_name,
                        content=exec_result.content,
                    )
                else:
                    reason_suffix = f" 原因：{comment}" if comment else ""
                    reject_msg = (
                        f"人工审批已拒绝执行工具 '{pending.tool_name}'"
                        f"（审批人：{turn_ctx.user_id}）。{reason_suffix}"
                    )
                    yield self._emit(
                        AgentEvent(
                            type=EventType.TOOL_RESULT,
                            data={
                                "tool_call_id": pending.tool_call_id,
                                "tool_name": pending.tool_name,
                                "ok": False,
                                "error_code": "APPROVAL_REJECTED",
                                "result": reject_msg,
                                "duration_ms": 0.0,
                            },
                            trace_id=turn_ctx.trace_id,
                            session_id=turn_ctx.session_id,
                            node=pending.node,
                        )
                    )
                    state.add_tool_message(
                        tool_call_id=pending.tool_call_id,
                        name=pending.tool_name,
                        content=reject_msg,
                    )

                # 若同一 assistant 轮次还有后续待执行的工具调用，继续处理（可能再次命中审批）
                if pending.remaining_tool_calls:
                    runtime = EngineRuntime(
                        llm=self.llm,
                        registry=self.registry,
                        prompts=self.prompts,
                        max_steps=effective_max_steps,
                        tracer=self.tracer,
                    )
                    remaining_reqs = [
                        ToolCallRequest.model_validate(item)
                        for item in pending.remaining_tool_calls
                    ]
                    async for ev in runtime.execute_tool_calls(
                        state,
                        turn_ctx,
                        remaining_reqs,
                        node_name=pending.node,
                    ):
                        yield self._emit(ev)

                    if state.pending_approval is not None:
                        resume_span.status = "interrupted"
                        async for pause_ev in self._handle_pending_approval_pause(
                            state, turn_ctx, run_start_ts
                        ):
                            yield pause_ev
                        return

                # 从挂起节点继续运行图循环（例如重新进入 agent_executor 汇总结果）
                async for ev in self._run_graph_loop(
                    state=state,
                    turn_ctx=turn_ctx,
                    start_node=pending.node,
                    effective_max_steps=effective_max_steps,
                    run_start_ts=run_start_ts,
                ):
                    yield ev

                if state.terminated_reason == "awaiting_approval":
                    resume_span.status = "interrupted"
                resume_span.attributes["terminated_reason"] = state.terminated_reason
            except Exception as exc:
                state.terminated_reason = "error"
                resume_span.status = "error"
                resume_span.error = f"{type(exc).__name__}: {exc}"
                ckpt_id = await self._persist_checkpoint(
                    state,
                    turn_ctx,
                    status="error",
                    metadata={"error": str(exc), "resumed": True},
                )
                yield self._emit(
                    AgentEvent(
                        type=EventType.ERROR,
                        data={
                            "code": type(exc).__name__,
                            "message": str(exc),
                            "recoverable": False,
                        },
                        trace_id=turn_ctx.trace_id,
                        session_id=turn_ctx.session_id,
                        node=state.current_node,
                    )
                )
                yield self._emit(
                    AgentEvent(
                        type=EventType.RUN_END,
                        data={
                            "status": "error",
                            "checkpoint_id": ckpt_id,
                            "total_steps": state.step_count,
                            "final_answer": state.final_answer,
                            "duration_ms": round((time.perf_counter() - run_start_ts) * 1000, 2),
                        },
                        trace_id=turn_ctx.trace_id,
                        session_id=turn_ctx.session_id,
                    )
                )

    async def arun(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        user_input: str | None = None,
        *,
        max_steps: int | None = None,
    ) -> AgentState:
        """非流式便捷入口：消费完整事件流并返回更新后的 AgentState。"""
        async for _ in self.astream(state, ctx, user_input=user_input, max_steps=max_steps):
            pass
        return state
