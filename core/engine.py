from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from core.checkpoint import BaseCheckpointStore, StaleCheckpointError
from core.context import AgentState, PausedState, PendingApproval, RuntimeContext
from core.events import AgentEvent, EventType
from core.llm import LLMClient, LLMResponse, ToolCallRequest
from core.observability import Tracer
from core.prompts import PromptManager
from core.registry import ToolExecutionResult, ToolRegistry

END = "__end__"

_T = TypeVar("_T")

NodeFunc = Callable[
    [AgentState, RuntimeContext, "EngineRuntime"],
    AsyncIterator[AgentEvent] | Awaitable[None],
]
RouterFunc = Callable[[AgentState, RuntimeContext], str]
BeforeRunHook = Callable[[AgentState, RuntimeContext], Awaitable[None] | None]
AfterRunHook = Callable[[AgentState, RuntimeContext], Awaitable[None] | None]
StepCheckpointCallback = Callable[
    [AgentState, str, dict[str, Any] | None],
    Awaitable[str | None],
]

DEFAULT_FALLBACK_SYSTEM_PROMPT = (
    "【系统熔断指令】本次执行已达到最大步数限制（max_steps={max_steps}）。"
    "当前已禁用所有工具（tools=None），请严禁再请求任何工具调用，"
    "仅基于上下文中已收集的信息，直接为用户生成清晰、诚实、结构化的最终总结与建议。"
)

DIRECT_RESUME_CONTINUATION_PROMPT = (
    "请紧接上一条已暂停的未完成回复继续输出剩余内容，"
    "不要重复已生成的文字，也不要重复调用已经完成并返回结果的工具。"
)


def _build_direct_resume_prompt(partial_text: str) -> str:
    """构造面向真实 LLM 与 Mock 后端的通用无损续写指令，显式标明已输出前缀与截断位置。"""
    tail_excerpt = partial_text[-80:] if len(partial_text) > 80 else partial_text
    return (
        f"{DIRECT_RESUME_CONTINUATION_PROMPT}\n"
        f"以下是暂停前已向用户输出的前缀文本（共 {len(partial_text)} 个字符，截断结尾为：`{tail_excerpt}`）：\n"
        f"<<<PARTIAL_PREFIX_START>>>\n{partial_text}\n<<<PARTIAL_PREFIX_END>>>\n"
        "请严格遵守：\n"
        "1. 紧接上述前缀的最后一个字符无缝续写剩余部分，先补全被截断的词句，不要添加开场白或额外分隔符；\n"
        "2. 严格保持前文原有的 Markdown 标题层级（如 `###` / `####`）与列表结构；\n"
        "3. 严禁重复已生成的任何段落，严禁跳过中间尚未输出的章节，也严禁重复调用已完成并返回结果的工具。"
    )


async def _anext_with_cancel(
    iterator: AsyncIterator[_T],
    cancel_event: asyncio.Event | None,
) -> tuple[bool, _T | None, bool]:
    """从异步迭代器读取下一项，支持外部 cancel_event 立即唤醒中断。

    返回 (has_item, item, cancelled)。
    """
    if cancel_event is None:
        try:
            return True, await anext(iterator), False
        except StopAsyncIteration:
            return False, None, False

    if cancel_event.is_set():
        return False, None, True

    async def _pull_next() -> _T:
        return await anext(iterator)

    next_task: asyncio.Task[_T] = asyncio.create_task(_pull_next())
    cancel_task: asyncio.Task[bool] = asyncio.create_task(cancel_event.wait())
    try:
        done, pending = await asyncio.wait(
            {next_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
                await task

        if cancel_task in done and cancel_event.is_set():
            if next_task in done:
                with contextlib.suppress(Exception, StopAsyncIteration):
                    next_task.result()
            return False, None, True

        try:
            return True, next_task.result(), False
        except StopAsyncIteration:
            return False, None, False
    except BaseException:
        for task in (next_task, cancel_task):
            if not task.done():
                task.cancel()
        for task in (next_task, cancel_task):
            with contextlib.suppress(BaseException):
                await task
        raise


async def _await_with_cancel(
    awaitable: Awaitable[_T],
    cancel_event: asyncio.Event | None,
) -> tuple[_T | None, bool]:
    """等待异步操作完成，若 cancel_event 提前触发则立即取消并返回 (None, True)。"""
    if cancel_event is None:
        return await awaitable, False

    if cancel_event.is_set():
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        return None, True

    async def _run() -> _T:
        return await awaitable

    op_task: asyncio.Task[_T] = asyncio.create_task(_run())
    cancel_task: asyncio.Task[bool] = asyncio.create_task(cancel_event.wait())
    try:
        _, pending = await asyncio.wait(
            {op_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # 同轮完成或协程在取消清理时正常返回，均优先消费真实结果。
        if op_task.cancelled() and cancel_event.is_set():
            return None, True

        return op_task.result(), False
    except BaseException:
        for task in (op_task, cancel_task):
            if not task.done():
                task.cancel()
        for task in (op_task, cancel_task):
            with contextlib.suppress(BaseException):
                await task
        raise


@dataclass
class EngineRuntime:
    """注入到图节点的受控运行时依赖包。"""

    llm: LLMClient
    registry: ToolRegistry
    prompts: PromptManager
    max_steps: int
    tracer: Tracer = field(default_factory=lambda: Tracer(enabled=False))
    cancel_event: asyncio.Event | None = None
    step_checkpoint_callback: StepCheckpointCallback | None = None
    _active_node: str | None = field(default=None, init=False, repr=False)
    _streamed_parts: list[str] = field(default_factory=list, init=False, repr=False)
    _merging_partial_assistant: bool = field(default=False, init=False, repr=False)
    _pending_remaining_tool_calls: list[dict[str, Any]] = field(
        default_factory=list,
        init=False,
        repr=False,
    )

    _node_tools: tuple[str, ...] | None = field(default=None, init=False, repr=False)
    _batch_tools: tuple[str, ...] | None = field(default=None, init=False, repr=False)

    def _effective_tools(self, requested: Sequence[str] | None) -> tuple[str, ...] | None:
        if requested is None:
            return self._node_tools
        if self._node_tools is None:
            return tuple(requested)
        return tuple(name for name in requested if name in self._node_tools)

    def _allows_tool(self, name: str) -> bool:
        return self._batch_tools is None or name in self._batch_tools

    def is_cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def capture_paused_state(
        self,
        state: AgentState,
        *,
        node_name: str,
        reason: str = "user_cancelled",
    ) -> PausedState:
        """将当前已生成的半截文本与尚未执行的工具调用安全写入 AgentState 并构造 PausedState。"""
        new_partial = "".join(self._streamed_parts)
        self._streamed_parts.clear()

        if new_partial:
            if (
                self._merging_partial_assistant
                and state.messages
                and state.messages[-1].get("role") == "assistant"
                and not state.messages[-1].get("tool_calls")
            ):
                combined = f"{state.messages[-1].get('content', '')}{new_partial}"
                state.messages[-1]["content"] = combined
                state.final_answer = combined
            else:
                state.add_assistant_message(content=new_partial)
                state.final_answer = new_partial
        elif (
            self._merging_partial_assistant
            and not state.final_answer
            and state.messages
            and state.messages[-1].get("role") == "assistant"
            and not state.messages[-1].get("tool_calls")
        ):
            state.final_answer = str(state.messages[-1].get("content", ""))

        remaining = list(self._pending_remaining_tool_calls)
        self._pending_remaining_tool_calls.clear()
        self._merging_partial_assistant = False

        paused = PausedState(
            node=node_name,
            reason=reason,
            partial_text=state.final_answer,
            allowed_tools=self._batch_tools,
            remaining_tool_calls=remaining,
            step_count=state.step_count,
        )
        state.paused_state = paused
        state.current_node = node_name
        state.data["needs_continue"] = False
        return paused

    async def _execute_and_record(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        *,
        node_name: str,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        remaining: list[dict[str, Any]],
    ) -> ToolExecutionResult:
        # 从实际开始调用起，不再假设当前工具可重试。外层节点也可能同时被取消，
        # 必须在执行协程内写入结果，返回给等待方之前不再让出控制权。
        self._pending_remaining_tool_calls = remaining
        try:
            if self._allows_tool(tool_name):
                result = await self.registry.execute_tool(tool_name, arguments, ctx)
            else:
                result = ToolExecutionResult(
                    tool_name=tool_name,
                    ok=False,
                    error_code="TOOL_NOT_ALLOWED",
                    permission_denied=True,
                    user_roles=list(ctx.roles),
                    content=f"TOOL_NOT_ALLOWED: 节点 '{node_name}' 禁止调用工具 '{tool_name}'。",
                )
        except asyncio.CancelledError:
            # 取消等待不保证后台线程或远端写入已经停止。
            state.final_answer = f"工具 {tool_name} 执行结果未知，请人工核实后补充指令。"
            state.add_tool_message(tool_call_id, tool_name, state.final_answer)
            self.capture_paused_state(state, node_name=node_name, reason="tool_outcome_unknown")
            raise
        state.add_tool_message(tool_call_id, tool_name, result.content)
        return result

    async def execute_tool_calls(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        tool_calls: Sequence[ToolCallRequest],
        *,
        node_name: str,
        allowed_tools: Sequence[str] | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """None 不额外限制，空序列禁止全部，非空序列只允许列出的工具。始终校验 RBAC。"""
        self._active_node = node_name
        self._batch_tools = self._effective_tools(allowed_tools)

        self._pending_remaining_tool_calls = [tc.model_dump() for tc in tool_calls]
        for tc in tool_calls:
            if self.is_cancelled():
                self.capture_paused_state(state, node_name=node_name, reason="user_cancelled")
                return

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

            remaining = self._pending_remaining_tool_calls[1:]
            spec = self.registry.get_tool(tc.name) if self._allows_tool(tc.name) else None
            # 若工具已授权且要求人工审批，挂起执行并等待 /api/v1/resume（或 CLI /approve）恢复
            if spec is not None and spec.is_allowed(ctx) and spec.requires_approval:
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
                    allowed_tools=self._batch_tools,
                    remaining_tool_calls=remaining,
                )
                state.data["needs_continue"] = False
                return

            # 第二重 RBAC 强校验 + 可信 ctx 注入 + Span 追踪 + 外部取消感知
            async with self.tracer.span(
                f"tool:{tc.name}",
                kind="tool",
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
                attributes={"tool_name": tc.name, "user_id": ctx.user_id},
            ) as tool_span:
                try:
                    exec_result, cancelled = await _await_with_cancel(
                        self._execute_and_record(
                            state,
                            ctx,
                            node_name=node_name,
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            arguments=tc.arguments,
                            remaining=remaining,
                        ),
                        self.cancel_event,
                    )
                except asyncio.CancelledError:
                    tool_span.status = "interrupted"
                    if state.paused_state is None:
                        self.capture_paused_state(
                            state,
                            node_name=node_name,
                            reason="user_cancelled" if self.is_cancelled() else "client_disconnected",
                        )
                    raise

                if cancelled:
                    tool_span.status = "interrupted"
                    if state.paused_state is None:
                        self.capture_paused_state(state, node_name=node_name, reason="user_cancelled")
                    return

                assert exec_result is not None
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

            step_ckpt_id: str | None = None
            if self.step_checkpoint_callback is not None:
                step_ckpt_id = await self.step_checkpoint_callback(
                    state,
                    "running",
                    {
                        "checkpoint_trigger": "tool_result",
                        "node": node_name,
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                        "ok": exec_result.ok,
                    },
                )

            result_payload: dict[str, Any] = {
                "tool_call_id": tc.id,
                "tool_name": tc.name,
                "ok": exec_result.ok,
                "error_code": exec_result.error_code,
                "result": exec_result.content,
                "duration_ms": round(exec_result.duration_ms, 2),
            }
            if step_ckpt_id is not None:
                result_payload["checkpoint_id"] = step_ckpt_id

            yield AgentEvent(
                type=EventType.TOOL_RESULT,
                data=result_payload,
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
                node=node_name,
            )

            # 若在工具执行或事件消费瞬间触发取消信号，立即在当前已完成断点处优雅暂停
            if self.is_cancelled():
                self.capture_paused_state(state, node_name=node_name, reason="user_cancelled")
                return

        self._pending_remaining_tool_calls.clear()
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
        """执行单步 LLM 推理与工具调用，支持双重 RBAC、人工审批挂起与流式优雅取消。"""
        self._active_node = node_name
        self._streamed_parts.clear()
        self._merging_partial_assistant = False

        if self.is_cancelled():
            self.capture_paused_state(state, node_name=node_name, reason="user_cancelled")
            return

        # 第一重 RBAC 拦截：发给 LLM 前过滤掉无权工具（且 Schema 已自动隐藏 ctx）
        allowed_tools = self._effective_tools(allowed_tools)
        openai_tools = self.registry.get_openai_tools(ctx, tool_names=allowed_tools)
        request_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *state.messages,
        ]

        # 若是从 paused 状态直接续跑且历史末尾为半截 assistant 回复，附加含前缀截断位置的瞬态接续提示（不污染 state.messages）
        resume_mode = state.data.pop("resume_mode", None)
        resume_partial_text = str(state.data.pop("resume_partial_text", "") or "")
        if (
            resume_mode == "paused_direct"
            and state.messages
            and state.messages[-1].get("role") == "assistant"
            and not state.messages[-1].get("tool_calls")
        ):
            self._merging_partial_assistant = True
            effective_partial = resume_partial_text or str(state.messages[-1].get("content", ""))
            request_messages.append(
                {
                    "role": "user",
                    "content": _build_direct_resume_prompt(effective_partial),
                }
            )

        final_response: LLMResponse | None = None
        cancelled = False
        stream = self.llm.astream_chat(
            messages=request_messages,
            tools=openai_tools if openai_tools else None,
            model=model,
            temperature=temperature,
        )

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
            try:
                while True:
                    has_item, chunk, was_cancelled = await _anext_with_cancel(
                        stream,
                        self.cancel_event,
                    )
                    if was_cancelled:
                        cancelled = True
                        llm_span.status = "interrupted"
                        break
                    if not has_item or chunk is None:
                        break
                    if chunk.type == "text_delta" and chunk.delta:
                        self._streamed_parts.append(chunk.delta)
                        yield AgentEvent(
                            type=EventType.TEXT_DELTA,
                            data={"delta": chunk.delta},
                            trace_id=ctx.trace_id,
                            session_id=ctx.session_id,
                            node=node_name,
                        )
                        if self.is_cancelled():
                            cancelled = True
                            llm_span.status = "interrupted"
                            break
                    elif chunk.type == "done":
                        final_response = chunk.response
            except asyncio.CancelledError:
                llm_span.status = "interrupted"
                if state.paused_state is None:
                    self.capture_paused_state(
                        state,
                        node_name=node_name,
                        reason="user_cancelled" if self.is_cancelled() else "client_disconnected",
                    )
                raise
            finally:
                if hasattr(stream, "aclose"):
                    with contextlib.suppress(Exception):
                        await stream.aclose()

            if final_response is not None:
                llm_span.attributes["finish_reason"] = final_response.finish_reason
                llm_span.attributes["tool_calls_count"] = len(final_response.tool_calls)
                if final_response.usage:
                    llm_span.attributes["usage"] = final_response.usage

        if cancelled:
            self.capture_paused_state(state, node_name=node_name, reason="user_cancelled")
            return

        if final_response is None:
            self._streamed_parts.clear()
            self._merging_partial_assistant = False
            state.data["needs_continue"] = False
            return

        # 若模型请求调用工具：写入 assistant(tool_calls) 并逐个经过 RBAC/审批/取消校验执行
        if final_response.tool_calls:
            self._streamed_parts.clear()
            self._merging_partial_assistant = False
            state.add_assistant_message(
                content=final_response.content,
                tool_calls=[tc.to_openai_dict() for tc in final_response.tool_calls],
            )
            async for ev in self.execute_tool_calls(
                state,
                ctx,
                final_response.tool_calls,
                node_name=node_name,
                allowed_tools=allowed_tools,
            ):
                yield ev
            return

        # 模型直接输出最终回答（若为 paused 直接续跑，则将新增续写合并回原半截 assistant 消息与 final_answer）
        self._streamed_parts.clear()
        if (
            self._merging_partial_assistant
            and state.messages
            and state.messages[-1].get("role") == "assistant"
            and not state.messages[-1].get("tool_calls")
        ):
            merged_content = f"{state.messages[-1].get('content', '')}{final_response.content}"
            state.messages[-1]["content"] = merged_content
            state.final_answer = merged_content
            text_done_payload: dict[str, Any] = {
                "content": final_response.content,
                "full_content": merged_content,
                "resumed_from_pause": True,
                "usage": final_response.usage,
            }
        else:
            state.add_assistant_message(content=final_response.content)
            state.final_answer = final_response.content
            text_done_payload = {
                "content": final_response.content,
                "usage": final_response.usage,
            }

        self._merging_partial_assistant = False
        state.data["needs_continue"] = False
        yield AgentEvent(
            type=EventType.TEXT_DONE,
            data=text_done_payload,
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
    node_tools: dict[str, tuple[str, ...] | None] = field(default_factory=dict)


class StateGraph:
    """纯自研极简有向状态图构建器。"""

    def __init__(self, name: str = "agent_graph") -> None:
        self.name = name
        self._entry_point: str | None = None
        self._nodes: dict[str, NodeFunc] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, tuple[RouterFunc, dict[str, str] | None]] = {}
        self._node_tools: dict[str, tuple[str, ...] | None] = {}

    def add_node(
        self, name: str, func: NodeFunc, *, allowed_tools: Sequence[str] | None = None
    ) -> StateGraph:
        """声明运行与恢复共用的节点权限上限。None 仅受 RBAC 和步骤限制，空序列禁用工具。"""
        if not name or name == END:
            raise ValueError(f"非法节点名称: {name!r}")
        if name in self._nodes:
            raise ValueError(f"节点 '{name}' 已存在")
        self._nodes[name] = func
        self._node_tools[name] = None if allowed_tools is None else tuple(allowed_tools)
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
            node_tools=dict(self._node_tools),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
        )


class GraphEngine:
    """极简图编排执行引擎：流式消费、步级 Checkpoint、可降级追踪、优雅取消续跑、max_steps 熔断与 HITL 审批。"""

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
        # 未配置存储时，仅本引擎发出的未决审批可以恢复。
        self._local_pending_approvals: set[str] = set()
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
        if state.pending_approval and status in {"paused", "error"}:
            # 审批可能已提交，但调用方在收到返回值前断连。保留审批所绑定的断点，
            # 避免取消或错误收尾追加新快照，使合法审批被最新断点校验拒绝。
            approval = await self.checkpoint_store.get_approval(state.pending_approval.approval_id)
            if approval is not None:
                return approval.checkpoint_id
        record = await self.checkpoint_store.save_checkpoint(
            session_id=ctx.session_id,
            state=state,
            ctx=ctx,
            graph_name=self.graph.name,
            status=status,
            metadata=metadata,
        )
        return record.checkpoint_id

    def _make_runtime(
        self,
        turn_ctx: RuntimeContext,
        *,
        effective_max_steps: int,
        cancel_event: asyncio.Event | None = None,
    ) -> EngineRuntime:
        async def _step_checkpoint(
            st: AgentState,
            status: str,
            metadata: dict[str, Any] | None,
        ) -> str | None:
            return await self._persist_checkpoint(st, turn_ctx, status=status, metadata=metadata)

        return EngineRuntime(
            llm=self.llm,
            registry=self.registry,
            prompts=self.prompts,
            max_steps=effective_max_steps,
            tracer=self.tracer,
            cancel_event=cancel_event,
            step_checkpoint_callback=_step_checkpoint if self.checkpoint_store is not None else None,
        )

    def _bind_node(
        self,
        runtime: EngineRuntime,
        state: AgentState,
        node: str,
        batch_tools: tuple[str, ...] | None = None,
    ) -> bool:
        # 断点只能收窄当前图的授权。节点不匹配或已移除时，先补齐拒绝回执再终止。
        valid = node == state.current_node and node in self.graph.nodes
        runtime._active_node = node
        runtime._node_tools = self.graph.node_tools.get(node, ()) if valid else ()
        runtime._batch_tools = runtime._effective_tools(batch_tools)
        return valid

    @staticmethod
    def _seal_remaining_tool_calls(
        state: AgentState,
        paused: PausedState,
        *,
        reason_text: str,
    ) -> None:
        """为尚未执行的挂起 tool_calls 补充占位 tool 消息，确保消息历史满足 OpenAI 协议约束。"""
        for raw_tc in paused.remaining_tool_calls:
            tc_id = str(raw_tc.get("id") or "")
            tc_name = str(raw_tc.get("name") or "")
            if tc_id and tc_name:
                state.add_tool_message(
                    tool_call_id=tc_id,
                    name=tc_name,
                    content=reason_text,
                )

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
        *,
        cancel_event: asyncio.Event | None = None,
        resume_node: str = "__fallback__",
    ) -> AsyncGenerator[AgentEvent, None]:
        """max_steps 熔断兜底：发起一次显式 tools=None 的纯文本总结请求。"""
        fallback_system = self._build_fallback_system_prompt(ctx, effective_max_steps)
        fallback_messages: list[dict[str, Any]] = [
            {"role": "system", "content": fallback_system},
            *state.messages,
        ]

        final_response: LLMResponse | None = None
        streamed_parts: list[str] = []
        cancelled = False
        stream = self.llm.astream_chat(
            messages=fallback_messages,
            tools=None,  # 关键约束：熔断兜底绝不携带 tools
        )

        async with self.tracer.span(
            "llm:fallback_summary",
            kind="llm",
            trace_id=ctx.trace_id,
            session_id=ctx.session_id,
            attributes={"fallback": True, "tools": None, "max_steps": effective_max_steps},
        ) as fb_span:
            try:
                while True:
                    has_item, chunk, was_cancelled = await _anext_with_cancel(stream, cancel_event)
                    if was_cancelled:
                        cancelled = True
                        fb_span.status = "interrupted"
                        break
                    if not has_item or chunk is None:
                        break
                    if chunk.type == "text_delta" and chunk.delta:
                        streamed_parts.append(chunk.delta)
                        yield self._emit(
                            AgentEvent(
                                type=EventType.TEXT_DELTA,
                                data={"delta": chunk.delta, "fallback": True},
                                trace_id=ctx.trace_id,
                                session_id=ctx.session_id,
                                node="__fallback__",
                            )
                        )
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            fb_span.status = "interrupted"
                            break
                    elif chunk.type == "done":
                        final_response = chunk.response
            except asyncio.CancelledError:
                fb_span.status = "interrupted"
                partial = "".join(streamed_parts)
                if partial:
                    state.add_assistant_message(content=partial)
                    state.final_answer = partial
                state.paused_state = PausedState(
                    node=resume_node,
                    reason="client_disconnected",
                    partial_text=state.final_answer,
                    step_count=state.step_count,
                )
                raise
            finally:
                if hasattr(stream, "aclose"):
                    with contextlib.suppress(Exception):
                        await stream.aclose()

        if cancelled:
            partial = "".join(streamed_parts)
            if partial:
                state.add_assistant_message(content=partial)
                state.final_answer = partial
            state.paused_state = PausedState(
                node=resume_node,
                reason="user_cancelled",
                partial_text=state.final_answer,
                step_count=state.step_count,
            )
            return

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
        elif self.checkpoint_store is None:
            self._local_pending_approvals.add(pending.approval_id)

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

    async def _handle_user_pause(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        run_start_ts: float,
        *,
        reuse_checkpoint: bool = False,
    ) -> AsyncGenerator[AgentEvent, None]:
        """将用户主动暂停状态安全落盘为 status='paused' 的 Checkpoint 并发送暂停收尾事件。"""
        paused = state.paused_state
        if paused is None:
            paused = PausedState(
                node=state.current_node or self.graph.entry_point,
                reason="user_cancelled",
                partial_text=state.final_answer,
                step_count=state.step_count,
            )
            state.paused_state = paused

        state.current_node = paused.node
        state.terminated_reason = "paused"
        ckpt_id = state.last_checkpoint_id if reuse_checkpoint else await asyncio.shield(
            self._persist_checkpoint(
                state,
                ctx,
                status="paused",
                metadata={
                    "reason": paused.reason,
                    "resume_node": paused.node,
                    "has_partial_text": bool(paused.partial_text),
                    "remaining_tool_calls": len(paused.remaining_tool_calls),
                },
            )
        )

        yield self._emit(
            AgentEvent(
                type=EventType.RUN_PAUSED,
                data={
                    "checkpoint_id": ckpt_id,
                    "reason": paused.reason,
                    "resume_node": paused.node,
                    "partial_text": paused.partial_text,
                    "remaining_tool_calls_count": len(paused.remaining_tool_calls),
                    "step": state.step_count,
                },
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
                node=paused.node,
            )
        )
        yield self._emit(
            AgentEvent(
                type=EventType.RUN_END,
                data={
                    "status": "paused",
                    "checkpoint_id": ckpt_id,
                    "resume_node": paused.node,
                    "partial_text": paused.partial_text,
                    "total_steps": state.step_count,
                    "final_answer": state.final_answer,
                    "duration_ms": round((time.perf_counter() - run_start_ts) * 1000, 2),
                },
                trace_id=ctx.trace_id,
                session_id=ctx.session_id,
            )
        )

    async def _persist_cancelled_pause(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        runtime: EngineRuntime | None,
        *,
        fallback_node: str,
    ) -> str | None:
        """在客户端断流/Task CancelledError 时安全刷入半截状态并落盘 paused Checkpoint。"""
        if state.paused_state is None:
            node = (
                (runtime._active_node if runtime is not None else None)
                or state.current_node
                or fallback_node
            )
            reason = (
                "user_cancelled"
                if (runtime is not None and runtime.is_cancelled())
                else "client_disconnected"
            )
            if runtime is not None:
                runtime.capture_paused_state(
                    state,
                    node_name=node,
                    reason=reason,
                )
            else:
                state.paused_state = PausedState(
                    node=node,
                    reason=reason,
                    partial_text=state.final_answer,
                    step_count=state.step_count,
                )

        assert state.paused_state is not None
        state.current_node = state.paused_state.node
        state.terminated_reason = "paused"
        return await asyncio.shield(
            self._persist_checkpoint(
                state,
                ctx,
                status="paused",
                metadata={
                    "reason": state.paused_state.reason,
                    "resume_node": state.paused_state.node,
                    "has_partial_text": bool(state.paused_state.partial_text),
                    "remaining_tool_calls": len(state.paused_state.remaining_tool_calls),
                },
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
        cancel_event: asyncio.Event | None = None,
        runtime: EngineRuntime | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        active_runtime = runtime or self._make_runtime(
            turn_ctx,
            effective_max_steps=effective_max_steps,
            cancel_event=cancel_event,
        )

        current_node = start_node
        while current_node != END:
            if cancel_event is not None and cancel_event.is_set():
                if state.paused_state is None:
                    state.paused_state = PausedState(
                        node=current_node,
                        reason="user_cancelled",
                        partial_text=state.final_answer,
                        step_count=state.step_count,
                    )
                async for pause_ev in self._handle_user_pause(state, turn_ctx, run_start_ts):
                    yield pause_ev
                return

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
                    state,
                    turn_ctx,
                    effective_max_steps,
                    cancel_event=cancel_event,
                    resume_node=current_node,
                ):
                    yield fb_event

                if state.paused_state is not None:
                    async for pause_ev in self._handle_user_pause(state, turn_ctx, run_start_ts):
                        yield pause_ev
                    return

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
            self._bind_node(active_runtime, state, current_node)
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
                    node_gen = node_fn(state, turn_ctx, active_runtime)
                    try:
                        while True:
                            # 工具批次内部已监听取消。避免外层同时取消节点，截断已完成
                            # 工具的步级快照和 TOOL_RESULT。尚未开始的调用仍可立即暂停。
                            tool_wait = (
                                active_runtime._pending_remaining_tool_calls
                                and not active_runtime.is_cancelled()
                            )
                            has_ev, event, was_cancelled = await _anext_with_cancel(
                                node_gen,
                                None if tool_wait else cancel_event,
                            )
                            if was_cancelled:
                                node_span.status = "interrupted"
                                if state.paused_state is None:
                                    active_runtime.capture_paused_state(
                                        state,
                                        node_name=current_node,
                                        reason="user_cancelled",
                                    )
                                break
                            if not has_ev or event is None:
                                break
                            if not event.trace_id:
                                event.trace_id = turn_ctx.trace_id
                            if not event.session_id:
                                event.session_id = turn_ctx.session_id
                            if event.node is None:
                                event.node = current_node
                            yield self._emit(event)
                    finally:
                        if hasattr(node_gen, "aclose"):
                            with contextlib.suppress(Exception):
                                await node_gen.aclose()
                else:
                    maybe_result = node_fn(state, turn_ctx, active_runtime)
                    if inspect.isawaitable(maybe_result):
                        _, was_cancelled = await _await_with_cancel(maybe_result, cancel_event)
                        if was_cancelled:
                            node_span.status = "interrupted"
                            if state.paused_state is None:
                                active_runtime.capture_paused_state(
                                    state,
                                    node_name=current_node,
                                    reason="user_cancelled",
                                )

                if state.paused_state is not None:
                    node_span.status = "interrupted"
                    node_span.attributes["paused"] = True
                elif state.pending_approval is not None:
                    node_span.status = "interrupted"
                    node_span.attributes["approval_id"] = state.pending_approval.approval_id

            # 若本节点在执行中途收到取消信号，立即落盘 paused Checkpoint 并暂停流
            if state.paused_state is not None:
                async for pause_ev in self._handle_user_pause(state, turn_ctx, run_start_ts):
                    yield pause_ev
                return

            # 若本节点触发了高危工具人工审批，立即落盘 Checkpoint 并暂停流
            if state.pending_approval is not None:
                async for pause_ev in self._handle_pending_approval_pause(
                    state, turn_ctx, run_start_ts
                ):
                    yield pause_ev
                return

            next_node = self._resolve_next_node(current_node, state, turn_ctx)
            node_end_ckpt_id: str | None = None
            if next_node != END:
                state.current_node = next_node
                node_end_ckpt_id = await self._persist_checkpoint(
                    state,
                    turn_ctx,
                    status="running",
                    metadata={
                        "checkpoint_trigger": "node_transition",
                        "from_node": current_node,
                        "next_node": next_node,
                    },
                )

            node_end_payload: dict[str, Any] = {
                "node": current_node,
                "step": state.step_count,
                "next_node": next_node,
                "duration_ms": round((time.perf_counter() - node_start_ts) * 1000, 2),
            }
            if node_end_ckpt_id is not None:
                node_end_payload["checkpoint_id"] = node_end_ckpt_id

            yield self._emit(
                AgentEvent(
                    type=EventType.NODE_END,
                    data=node_end_payload,
                    trace_id=turn_ctx.trace_id,
                    session_id=turn_ctx.session_id,
                    node=current_node,
                )
            )

            # 节点流转完成后再次检查取消信号，支持在安全节点边界优雅暂停
            if next_node != END and cancel_event is not None and cancel_event.is_set():
                state.paused_state = PausedState(
                    node=next_node,
                    reason="user_cancelled",
                    partial_text=state.final_answer,
                    step_count=state.step_count,
                )
                async for pause_ev in self._handle_user_pause(state, turn_ctx, run_start_ts):
                    yield pause_ev
                return

            current_node = next_node

        state.paused_state = None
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
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """流式执行编排图，产出统一 AgentEvent 序列并按生命周期落盘 Checkpoint。"""
        if state.pending_approval is not None:
            raise RuntimeError(
                f"会话 '{ctx.session_id}' 存在待审批任务 '{state.pending_approval.approval_id}'，"
                "请先调用 aresume / /api/v1/resume 完成审批后再发起新对话。"
            )

        # 若上一轮处于 paused 且残留未执行 tool_calls，开启新对话前先封闭消息协议
        if state.paused_state is not None and state.paused_state.remaining_tool_calls:
            self._seal_remaining_tool_calls(
                state,
                state.paused_state,
                reason_text="上一轮任务已暂停并开启新对话，该工具调用未执行。",
            )

        run_start_ts = time.perf_counter()
        effective_max_steps = max_steps if max_steps is not None else self.max_steps
        turn_ctx = ctx.with_new_trace()

        state.start_turn()
        if user_input is not None:
            state.add_user_message(user_input)

        # 执行所有已注册的 before_run 钩子（例如渐进式披露技能目录/长期记忆注入，core/ 自身不感知具体扩展）
        await self._run_before_run_hooks(state, turn_ctx)
        runtime = self._make_runtime(
            turn_ctx,
            effective_max_steps=effective_max_steps,
            cancel_event=cancel_event,
        )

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
                    cancel_event=cancel_event,
                    runtime=runtime,
                ):
                    yield ev
                if state.terminated_reason in {"awaiting_approval", "paused"}:
                    run_span.status = "interrupted"
                run_span.attributes["terminated_reason"] = state.terminated_reason
                run_span.attributes["total_steps"] = state.step_count
            except asyncio.CancelledError:
                run_span.status = "interrupted"
                run_span.attributes["terminated_reason"] = "paused"
                await self._persist_cancelled_pause(
                    state,
                    turn_ctx,
                    runtime,
                    fallback_node=self.graph.entry_point,
                )
                raise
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

    async def aresume_paused(
        self,
        state: AgentState,
        ctx: RuntimeContext,
        user_input: str | None = None,
        *,
        max_steps: int | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """从 paused 状态无损续跑：支持不传新文案直接继续，或追加补充要求后接着推理与生成。"""
        if state.pending_approval is not None:
            raise RuntimeError(
                f"会话 '{ctx.session_id}' 存在待审批任务 '{state.pending_approval.approval_id}'，"
                "请先调用 aresume / /api/v1/resume 完成审批。"
            )
        if state.paused_state is None:
            raise ValueError(f"会话 '{ctx.session_id}' 当前不处于 paused 暂停状态。")

        paused = state.paused_state
        resume_node = (
            paused.node if paused.node in self.graph.nodes else self.graph.entry_point
        )
        cleaned_input = (user_input or "").strip()
        has_supplement = bool(cleaned_input)

        run_start_ts = time.perf_counter()
        effective_max_steps = max_steps if max_steps is not None else self.max_steps
        turn_ctx = ctx.with_new_trace()
        if paused.reason == "tool_outcome_unknown" and not has_supplement:
            # 不将结果未知的写入交回模型自动重试，也不执行依赖它的后续工具。
            async for event in self._handle_user_pause(
                state, turn_ctx, run_start_ts, reuse_checkpoint=True
            ):
                yield event
            return

        if self.checkpoint_store is not None and state.last_checkpoint_id:
            # 在工具启动前原子占用旧断点。若进程在下一次落盘前退出，不重放该批写入。
            recovery = state.model_copy(deep=True)
            if paused.remaining_tool_calls:
                recovery.paused_state.reason = "tool_outcome_unknown"
                recovery.final_answer = "待办工具执行结果未知，请人工核实后补充指令。"
            try:
                claim = await self.checkpoint_store.save_checkpoint(
                    ctx.session_id,
                    recovery,
                    turn_ctx,
                    graph_name=self.graph.name,
                    status="paused",
                    require_latest=True,
                    metadata={"checkpoint_trigger": "resume_paused"},
                )
            except StaleCheckpointError as exc:
                error = {"code": type(exc).__name__, "message": str(exc), "recoverable": False}
                for kind, data in (
                    (EventType.ERROR, error),
                    (EventType.RUN_END, {"status": "error", "checkpoint_id": None}),
                ):
                    yield self._emit(
                        AgentEvent(
                            type=kind,
                            data=data,
                            trace_id=turn_ctx.trace_id,
                            session_id=ctx.session_id,
                        )
                    )
                return
            state.last_checkpoint_id = claim.checkpoint_id

        # 清理暂停标记并保留所有已完成的消息与工具结果，重置本轮步数预算
        state.paused_state = None
        state.terminated_reason = None
        state.step_count = 0
        state.final_answer = ""
        state.data.pop("needs_continue", None)

        if has_supplement:
            if paused.remaining_tool_calls:
                self._seal_remaining_tool_calls(
                    state,
                    paused,
                    reason_text="用户已暂停并补充新的要求，本次未继续执行该待办工具调用。",
                )
            state.add_user_message(cleaned_input)
            state.data["resume_mode"] = "paused_with_supplement"
            state.data["resume_partial_text"] = paused.partial_text
        else:
            state.data["resume_mode"] = "paused_direct"
            state.data["resume_partial_text"] = paused.partial_text

        await self._run_before_run_hooks(state, turn_ctx)
        runtime = self._make_runtime(
            turn_ctx,
            effective_max_steps=effective_max_steps,
            cancel_event=cancel_event,
        )

        async with self.tracer.span(
            f"resume_paused:{self.graph.name}",
            kind="run",
            trace_id=turn_ctx.trace_id,
            session_id=turn_ctx.session_id,
            attributes={
                "user_id": turn_ctx.user_id,
                "roles": list(turn_ctx.roles),
                "resume_node": resume_node,
                "has_supplement": has_supplement,
                "max_steps": effective_max_steps,
            },
        ) as run_span:
            yield self._emit(
                AgentEvent(
                    type=EventType.RUN_START,
                    data={
                        "graph": self.graph.name,
                        "resumed_from_pause": True,
                        "resume_node": resume_node,
                        "has_supplement": has_supplement,
                        "user_id": turn_ctx.user_id,
                        "roles": list(turn_ctx.roles),
                        "max_steps": effective_max_steps,
                    },
                    trace_id=turn_ctx.trace_id,
                    session_id=turn_ctx.session_id,
                )
            )
            try:
                # 直接续跑且存在尚未执行的同批次剩余工具调用时，先仅补跑剩余工具（绝不重复已完成工具）
                if not has_supplement and paused.remaining_tool_calls:
                    valid_node = self._bind_node(runtime, state, paused.node, paused.allowed_tools)
                    remaining_reqs = [
                        ToolCallRequest.model_validate(item)
                        for item in paused.remaining_tool_calls
                    ]
                    async for ev in runtime.execute_tool_calls(
                        state,
                        turn_ctx,
                        remaining_reqs,
                        node_name=paused.node,
                        allowed_tools=runtime._batch_tools,
                    ):
                        yield self._emit(ev)

                    if state.paused_state is not None:
                        run_span.status = "interrupted"
                        async for pause_ev in self._handle_user_pause(
                            state, turn_ctx, run_start_ts
                        ):
                            yield pause_ev
                        return

                    if state.pending_approval is not None:
                        run_span.status = "interrupted"
                        async for appr_ev in self._handle_pending_approval_pause(
                            state, turn_ctx, run_start_ts
                        ):
                            yield appr_ev
                        return

                    if not valid_node:
                        raise ValueError(f"无法确认暂停工具的来源节点 '{paused.node}'。")

                async for ev in self._run_graph_loop(
                    state=state,
                    turn_ctx=turn_ctx,
                    start_node=resume_node,
                    effective_max_steps=effective_max_steps,
                    run_start_ts=run_start_ts,
                    cancel_event=cancel_event,
                    runtime=runtime,
                ):
                    yield ev

                if state.terminated_reason in {"awaiting_approval", "paused"}:
                    run_span.status = "interrupted"
                run_span.attributes["terminated_reason"] = state.terminated_reason
                run_span.attributes["total_steps"] = state.step_count
            except asyncio.CancelledError:
                run_span.status = "interrupted"
                run_span.attributes["terminated_reason"] = "paused"
                await self._persist_cancelled_pause(
                    state,
                    turn_ctx,
                    runtime,
                    fallback_node=resume_node,
                )
                raise
            except Exception as exc:
                state.terminated_reason = "error"
                run_span.status = "error"
                run_span.error = f"{type(exc).__name__}: {exc}"
                ckpt_id = await self._persist_checkpoint(
                    state,
                    turn_ctx,
                    status="error",
                    metadata={"error": str(exc), "resumed_from_pause": True},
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
        cancel_event: asyncio.Event | None = None,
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
        runtime = self._make_runtime(
            turn_ctx,
            effective_max_steps=effective_max_steps,
            cancel_event=cancel_event,
        )

        valid_node = self._bind_node(runtime, state, pending.node, pending.allowed_tools)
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

            # 只有本次成功转换 pending 才能继续。审批决定与工具结果分别记录。
            decision_recorded = False
            try:
                if self.checkpoint_store is not None:
                    record = await self.checkpoint_store.resolve_approval(
                        pending.approval_id,
                        status=decision,
                        reviewer_id=turn_ctx.user_id,
                        comment=comment,
                    )
                    decision_recorded = record is not None and record.status == decision
                elif pending.approval_id in self._local_pending_approvals:
                    self._local_pending_approvals.remove(pending.approval_id)
                    decision_recorded = True
                if not decision_recorded:
                    raise ValueError(f"审批 '{pending.approval_id}' 不存在或已处理，无法再次恢复。")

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
                state.paused_state = None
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
                    ) as tool_span:
                        exec_result, cancelled = await _await_with_cancel(
                            runtime._execute_and_record(
                                state,
                                turn_ctx,
                                node_name=pending.node,
                                tool_call_id=pending.tool_call_id,
                                tool_name=pending.tool_name,
                                arguments=final_args,
                                remaining=list(pending.remaining_tool_calls),
                            ),
                            cancel_event,
                        )
                        if cancelled:
                            tool_span.status = "interrupted"
                        elif exec_result is not None and exec_result.permission_denied:
                            tool_span.status = "interrupted"
                            tool_span.attributes.update(ok=False, permission_denied=True)
                    if cancelled:
                        resume_span.status = "interrupted"
                        if state.paused_state is None:
                            # 审批已处理，但调用尚未开始，不能把它重新排入审批队列。
                            state.add_tool_message(
                                pending.tool_call_id, pending.tool_name, "审批后已取消，未执行工具。"
                            )
                            runtime._pending_remaining_tool_calls = list(pending.remaining_tool_calls)
                            runtime.capture_paused_state(state, node_name=pending.node)
                        async for event in self._handle_user_pause(state, turn_ctx, run_start_ts):
                            yield event
                        return
                    assert exec_result is not None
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
                    step_ckpt_id = await self._persist_checkpoint(
                        state,
                        turn_ctx,
                        status="running",
                        metadata={
                            "checkpoint_trigger": "tool_result",
                            "node": pending.node,
                            "tool_call_id": pending.tool_call_id,
                            "tool_name": pending.tool_name,
                            "approval_id": pending.approval_id,
                        },
                    )
                    tool_res_data: dict[str, Any] = {
                        "tool_call_id": pending.tool_call_id,
                        "tool_name": pending.tool_name,
                        "ok": exec_result.ok,
                        "error_code": exec_result.error_code,
                        "result": exec_result.content,
                        "duration_ms": round(exec_result.duration_ms, 2),
                    }
                    if step_ckpt_id is not None:
                        tool_res_data["checkpoint_id"] = step_ckpt_id
                    yield self._emit(
                        AgentEvent(
                            type=EventType.TOOL_RESULT,
                            data=tool_res_data,
                            trace_id=turn_ctx.trace_id,
                            session_id=turn_ctx.session_id,
                            node=pending.node,
                        )
                    )
                else:
                    runtime._pending_remaining_tool_calls = list(pending.remaining_tool_calls)
                    reason_suffix = f" 原因：{comment}" if comment else ""
                    reject_msg = (
                        f"人工审批已拒绝执行工具 '{pending.tool_name}'"
                        f"（审批人：{turn_ctx.user_id}）。{reason_suffix}"
                    )
                    state.add_tool_message(
                        tool_call_id=pending.tool_call_id,
                        name=pending.tool_name,
                        content=reject_msg,
                    )
                    step_ckpt_id = await self._persist_checkpoint(
                        state,
                        turn_ctx,
                        status="running",
                        metadata={
                            "checkpoint_trigger": "tool_result",
                            "node": pending.node,
                            "tool_call_id": pending.tool_call_id,
                            "tool_name": pending.tool_name,
                            "approval_id": pending.approval_id,
                            "rejected": True,
                        },
                    )
                    reject_res_data: dict[str, Any] = {
                        "tool_call_id": pending.tool_call_id,
                        "tool_name": pending.tool_name,
                        "ok": False,
                        "error_code": "APPROVAL_REJECTED",
                        "result": reject_msg,
                        "duration_ms": 0.0,
                    }
                    if step_ckpt_id is not None:
                        reject_res_data["checkpoint_id"] = step_ckpt_id
                    yield self._emit(
                        AgentEvent(
                            type=EventType.TOOL_RESULT,
                            data=reject_res_data,
                            trace_id=turn_ctx.trace_id,
                            session_id=turn_ctx.session_id,
                            node=pending.node,
                        )
                    )

                # 若同一 assistant 轮次还有后续待执行的工具调用，继续处理（可能再次命中审批或取消）
                if pending.remaining_tool_calls:
                    remaining_reqs = [
                        ToolCallRequest.model_validate(item)
                        for item in pending.remaining_tool_calls
                    ]
                    async for ev in runtime.execute_tool_calls(
                        state,
                        turn_ctx,
                        remaining_reqs,
                        node_name=pending.node,
                        allowed_tools=runtime._batch_tools,
                    ):
                        yield self._emit(ev)

                    if state.paused_state is not None:
                        resume_span.status = "interrupted"
                        async for pause_ev in self._handle_user_pause(
                            state, turn_ctx, run_start_ts
                        ):
                            yield pause_ev
                        return

                    if state.pending_approval is not None:
                        resume_span.status = "interrupted"
                        async for appr_ev in self._handle_pending_approval_pause(
                            state, turn_ctx, run_start_ts
                        ):
                            yield appr_ev
                        return

                if not valid_node:
                    raise ValueError(f"无法确认审批工具的来源节点 '{pending.node}'。")

                # 从挂起节点继续运行图循环（例如重新进入 agent_executor 汇总结果）
                async for ev in self._run_graph_loop(
                    state=state,
                    turn_ctx=turn_ctx,
                    start_node=pending.node,
                    effective_max_steps=effective_max_steps,
                    run_start_ts=run_start_ts,
                    cancel_event=cancel_event,
                    runtime=runtime,
                ):
                    yield ev

                if state.terminated_reason in {"awaiting_approval", "paused"}:
                    resume_span.status = "interrupted"
                resume_span.attributes["terminated_reason"] = state.terminated_reason
            except asyncio.CancelledError:
                resume_span.status = "interrupted"
                if not decision_recorded:
                    raise
                resume_span.attributes["terminated_reason"] = "paused"
                await self._persist_cancelled_pause(
                    state,
                    turn_ctx,
                    runtime,
                    fallback_node=pending.node,
                )
                raise
            except Exception as exc:
                resume_span.status = "error"
                resume_span.error = f"{type(exc).__name__}: {exc}"
                # 竞争失败的请求可能持有旧快照，禁止用它覆盖最新断点。
                ckpt_id = None
                if decision_recorded:
                    if runtime._pending_remaining_tool_calls and not state.pending_approval:
                        # 当前结果已入消息历史，步级写入失败时保留尚未执行的同批工具。
                        runtime.capture_paused_state(
                            state, node_name=pending.node, reason="checkpoint_failed"
                        )
                        async for event in self._handle_user_pause(state, turn_ctx, run_start_ts):
                            yield event
                        return
                    state.terminated_reason = "error"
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
        cancel_event: asyncio.Event | None = None,
    ) -> AgentState:
        """非流式便捷入口：消费完整事件流并返回更新后的 AgentState。"""
        async for _ in self.astream(
            state,
            ctx,
            user_input=user_input,
            max_steps=max_steps,
            cancel_event=cancel_event,
        ):
            pass
        return state
