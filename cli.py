from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from config.settings import Settings, get_settings
from core.checkpoint import MemoryCheckpointStore
from core.context import AgentState, RuntimeContext
from core.engine import GraphEngine
from core.events import AgentEvent, EventType
from core.llm import LLMClient
from core.observability import Tracer
from core.prompts import PromptManager
from core.registry import registry
from domain.bootstrap import build_business_assembly

# 快捷身份预设（方便使用 `/as guest`、`/as user`、`/as admin` 快速测越权）
ROLE_PRESETS: dict[str, tuple[str, list[str]]] = {
    "guest": ("local_guest", ["guest"]),
    "viewer": ("local_viewer", ["viewer"]),
    "user": ("demo_user", ["user"]),
    "ops": ("demo_ops", ["ops"]),
    "admin": ("demo_admin", ["admin"]),
}


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            with contextlib.suppress(Exception):
                stream.reconfigure(encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="lk-agent-runtime 本地优先交互调试终端（直接消费图引擎事件流）",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="强制启用内置流式 Mock LLM（无需配置 LLM_API_KEY 即可验证全链路）",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="临时覆盖单轮最大执行步数（例如 --max-steps 3 快速测试熔断兜底）",
    )
    parser.add_argument(
        "--raw-events",
        action="store_true",
        help="额外打印每条原始 SSE 事件帧（用于联调前后端 SSE 契约）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="输出可观测性本地 INFO 日志（默认仅打印 WARNING 及以上）",
    )
    return parser.parse_args()


def _print_banner(
    console: Console,
    settings: Settings,
    ctx: RuntimeContext,
    *,
    mock_mode: bool,
    max_steps: int,
) -> None:
    mode_label = (
        "[bold yellow]MOCK LLM（本地确定性流式演练）[/]"
        if mock_mode
        else f"[bold green]LIVE LLM[/] ({settings.llm_model} @ {settings.llm_base_url})"
    )
    body = (
        f"模式：{mode_label}\n"
        f"默认低权限身份：[bold cyan]{ctx.user_id}[/]  roles=[bold cyan]{list(ctx.roles)}[/]  "
        f"session=[dim]{ctx.session_id}[/]\n"
        f"防死循环熔断：max_steps=[bold]{max_steps}[/]（超限自动发起 tools=None 兜底总结）\n\n"
        "[bold]内置调试命令：[/]\n"
        "  [cyan]/as <role|user roles>[/]  切换身份测 RBAC 越权（如 /as admin、/as guest、/as alice user,admin）\n"
        "  [cyan]/tools \\[schema][/]       查看工具 RBAC 权限矩阵（加 schema 查看隐藏 ctx 后的 OpenAI Schema）\n"
        "  [cyan]/approve \\[意见][/]        批准当前挂起的高危工具人工审批并恢复执行\n"
        "  [cyan]/reject \\[原因][/]         拒绝当前挂起的高危工具人工审批并恢复执行\n"
        "  [cyan]/continue \\[补充][/]       从 paused 暂停态无缝续跑（可不传文案直接继续或附带微调要求）\n"
        "  [cyan]/state[/]                查看当前 RuntimeContext 与 AgentState 状态快照\n"
        "  [cyan]/reload[/]               热重载 domain/prompts/*.yaml 提示词（无需重启）\n"
        "  [cyan]/reset[/]                重置对话历史与会话 ID（保留当前身份）\n"
        "  [cyan]/help[/] | [cyan]/exit[/]         帮助 / 退出"
    )
    console.print(Panel(body, title="lk-agent-runtime · Debug CLI", border_style="blue"))


def _print_tools(console: Console, ctx: RuntimeContext, show_schema: bool = False) -> None:
    tools = registry.list_tools(ctx)
    table = Table(title=f"已注册工具与 RBAC 权限（当前身份：{ctx.user_id} | roles={list(ctx.roles)}）")
    table.add_column("工具名", style="bold cyan")
    table.add_column("允许角色")
    table.add_column("ctx 自动隐藏")
    table.add_column("人工审批")
    table.add_column("当前状态")
    table.add_column("说明")

    for item in tools:
        allowed = bool(item["allowed"])
        status = "[bold green]ALLOW[/]" if allowed else "[bold red]DENY[/]"
        ctx_flag = "[green]已隐藏注入[/]" if item["ctx_injected"] else "[dim]未使用[/]"
        appr_flag = "[yellow]需审批[/]" if item.get("requires_approval") else "[dim]免审批[/]"
        table.add_row(
            item["name"],
            ", ".join(item["roles"]),
            ctx_flag,
            appr_flag,
            status,
            item["description"],
        )
    console.print(table)

    if show_schema:
        visible_schemas = registry.get_openai_tools(ctx)
        console.print(
            Panel(
                json.dumps(visible_schemas, ensure_ascii=False, indent=2),
                title="当前发给 LLM 的 OpenAI Tools Schema（注意已过滤无权工具且无 ctx 参数）",
                border_style="cyan",
            )
        )


def _print_state(
    console: Console,
    state: AgentState,
    ctx: RuntimeContext,
    *,
    mock_mode: bool,
    max_steps: int,
    model_name: str,
) -> None:
    table = Table(title="当前运行时状态快照 (/state)")
    table.add_column("字段", style="bold")
    table.add_column("值")

    table.add_row("user_id", ctx.user_id)
    table.add_row("roles", str(list(ctx.roles)))
    table.add_row("tenant_id", ctx.tenant_id)
    table.add_row("session_id", ctx.session_id)
    table.add_row("trace_id", ctx.trace_id)
    table.add_row("llm_mode", "mock" if mock_mode else f"live ({model_name})")
    table.add_row("max_steps", str(max_steps))
    table.add_row("total_turns", str(state.total_turns))
    table.add_row("last_turn_steps", str(state.step_count))
    table.add_row("current_node", str(state.current_node))
    table.add_row("terminated_reason", str(state.terminated_reason))
    table.add_row("last_checkpoint_id", str(state.last_checkpoint_id))
    table.add_row(
        "pending_approval",
        (
            f"{state.pending_approval.approval_id} ({state.pending_approval.tool_name})"
            if state.pending_approval
            else "None"
        ),
    )
    table.add_row(
        "paused_state",
        (
            f"node={state.paused_state.node} (partial={len(state.paused_state.partial_text)} chars)"
            if state.paused_state
            else "None"
        ),
    )
    table.add_row("message_count", str(len(state.messages)))
    table.add_row("state.data", escape(json.dumps(state.data, ensure_ascii=False)))
    console.print(table)

    if state.messages:
        msg_table = Table(title=f"最近消息历史（展示最后 {min(6, len(state.messages))} 条）")
        msg_table.add_column("#", style="dim", width=4)
        msg_table.add_column("role", style="cyan", width=10)
        msg_table.add_column("摘要")
        start_idx = max(0, len(state.messages) - 6)
        for idx, msg in enumerate(state.messages[start_idx:], start=start_idx + 1):
            role = str(msg.get("role", ""))
            content = str(msg.get("content", "")).replace("\n", " ")
            if msg.get("tool_calls"):
                tc_names = [tc.get("function", {}).get("name", "?") for tc in msg["tool_calls"]]
                snippet = f"[tool_calls: {', '.join(tc_names)}] {content}"
            elif role == "tool":
                snippet = f"({msg.get('name', '?')}) {content}"
            else:
                snippet = content
            if len(snippet) > 90:
                snippet = snippet[:87] + "..."
            msg_table.add_row(str(idx), role, escape(snippet))
        console.print(msg_table)


def _handle_as_command(
    console: Console,
    ctx: RuntimeContext,
    args: list[str],
) -> RuntimeContext:
    if not args:
        console.print(
            f"[cyan]当前身份：[/] user_id={ctx.user_id}, roles={list(ctx.roles)}\n"
            "[dim]用法：/as admin | /as user | /as guest | /as <user_id> <role1,role2>[/]"
        )
        return ctx

    if len(args) == 1:
        token = args[0].strip().lower()
        if token in ROLE_PRESETS:
            new_uid, new_roles = ROLE_PRESETS[token]
        else:
            new_roles = [r.strip().lower() for r in token.split(",") if r.strip()]
            new_uid = f"local_{new_roles[0]}" if new_roles else ctx.user_id
    else:
        new_uid = args[0].strip()
        raw_roles = ",".join(args[1:])
        new_roles = [r.strip().lower() for r in raw_roles.split(",") if r.strip()]

    new_ctx = ctx.with_identity(user_id=new_uid, roles=new_roles or ["guest"])
    console.print(
        f"[bold green]已切换身份：[/] user_id=[cyan]{new_ctx.user_id}[/], "
        f"roles=[cyan]{list(new_ctx.roles)}[/]"
    )
    _print_tools(console, new_ctx)
    return new_ctx


def _handle_reload_command(console: Console, prompts: PromptManager) -> None:
    try:
        reloaded = prompts.reload()
    except Exception as exc:
        console.print(f"[bold red]Prompt 热重载失败：[/]{exc}")
        return

    if not reloaded:
        console.print(f"[yellow]未在 {prompts.prompts_dir} 中找到任何 YAML 提示词文件。[/]")
        return

    summary = ", ".join(f"{name}@v{ver}" for name, ver in reloaded.items())
    console.print(f"[bold green]Prompt 热重载成功：[/]{summary}")
    if "assistant" in reloaded:
        first_line = prompts.get("assistant").templates.get("system", "").splitlines()[0]
        console.print(f"[dim]assistant.yaml 首行预览：{escape(first_line)}[/]")


def _render_event(
    console: Console,
    event: AgentEvent,
    stream_state: dict[str, Any],
    *,
    raw_events: bool,
) -> None:
    if raw_events:
        console.print(f"[dim]SSE> {event.to_sse().strip()}[/]")

    et = event.type
    data = event.data

    if et == EventType.RUN_START:
        console.print(
            f"[dim]▶ run_start | graph={data.get('graph')} | "
            f"user={data.get('user_id')} roles={data.get('roles')} | "
            f"trace={event.trace_id}[/]"
        )
    elif et == EventType.NODE_START:
        console.print(
            f"[dim]  ↳ node_start [{data.get('step')}/{data.get('max_steps')}]: "
            f"{data.get('node')}[/]"
        )
    elif et == EventType.THINKING:
        console.print(f"[cyan]  💭 {escape(str(data.get('content', '')))}[/]")
    elif et == EventType.TOOL_CALL:
        args_str = json.dumps(data.get("arguments", {}), ensure_ascii=False)
        console.print(
            f"[yellow]  🔧 tool_call: {escape(str(data.get('tool_name')))}({escape(args_str)})[/]"
        )
    elif et == EventType.PERMISSION_DENIED:
        console.print(
            f"[bold red]  🛡 RBAC 越权拦截 \\[{escape(str(data.get('stage')))}]: "
            f"tool={escape(str(data.get('tool_name')))} | "
            f"需要={escape(str(data.get('required_roles')))} | "
            f"当前={escape(str(data.get('user_roles')))}[/]"
        )
    elif et == EventType.APPROVAL_REQUIRED:
        args_str = json.dumps(data.get("arguments", {}), ensure_ascii=False)
        console.print(
            Panel(
                f"审批单号：{escape(str(data.get('approval_id')))}\n"
                f"Checkpoint：{escape(str(data.get('checkpoint_id')))}\n"
                f"待审批工具：{escape(str(data.get('tool_name')))}({escape(args_str)})\n"
                f"需要审批角色：{escape(str(data.get('required_roles')))}\n"
                "提示：输入 [bold green]/approve[/] 批准执行，或 [bold red]/reject 原因[/] 拒绝执行。",
                title="⏸ 高危工具触发人工审批暂停",
                border_style="yellow",
            )
        )
    elif et == EventType.APPROVAL_RESOLVED:
        decision = str(data.get("decision", ""))
        style = "bold green" if decision == "approved" else "bold red"
        console.print(
            f"[{style}]  ✔ 人工审批已处理 \\[{escape(decision)}]: "
            f"id={escape(str(data.get('approval_id')))} | "
            f"审批人={escape(str(data.get('reviewer_id')))}[/]"
        )
    elif et == EventType.RUN_PAUSED:
        if stream_state["streaming_text"]:
            sys.stdout.write("\n")
            sys.stdout.flush()
            stream_state["streaming_text"] = False
        console.print(
            Panel(
                f"断点 Checkpoint：{escape(str(data.get('checkpoint_id')))}\n"
                f"恢复节点：{escape(str(data.get('resume_node')))}\n"
                f"暂停原因：{escape(str(data.get('reason')))}\n"
                "提示：输入 [bold green]/continue[/] 直接继续生成，或 [bold cyan]/continue 补充要求[/] 微调后续跑。",
                title="⏸ 已暂停 · 进度已保存",
                border_style="yellow",
            )
        )
    elif et == EventType.TOOL_RESULT:
        ok = bool(data.get("ok"))
        color = "green" if ok else "red"
        status_txt = "OK" if ok else f"FAIL({data.get('error_code')})"
        console.print(
            f"[{color}]  📦 tool_result [{escape(status_txt)} | {data.get('duration_ms')}ms]: "
            f"{escape(str(data.get('result')))}[/]"
        )
    elif et == EventType.MAX_STEPS_FALLBACK:
        console.print(
            Panel(
                str(data.get("reason", "已触发 max_steps 熔断")),
                title=f"⚠ 熔断触发 ({data.get('step')}/{data.get('max_steps')})",
                border_style="magenta",
            )
        )
    elif et == EventType.TEXT_DELTA:
        if not stream_state["streaming_text"]:
            label = "Assistant (Fallback)> " if data.get("fallback") else "Assistant> "
            console.print(f"\n[bold green]{label}[/]", end="")
            stream_state["streaming_text"] = True
        sys.stdout.write(str(data.get("delta", "")))
        sys.stdout.flush()
    elif et == EventType.TEXT_DONE:
        if stream_state["streaming_text"]:
            sys.stdout.write("\n")
            sys.stdout.flush()
            stream_state["streaming_text"] = False
    elif et == EventType.ERROR:
        if stream_state["streaming_text"]:
            sys.stdout.write("\n")
            sys.stdout.flush()
            stream_state["streaming_text"] = False
        console.print(
            f"[bold red]✖ ERROR \\[{escape(str(data.get('code')))}]: "
            f"{escape(str(data.get('message')))}[/]"
        )
    elif et == EventType.RUN_END:
        if stream_state["streaming_text"]:
            sys.stdout.write("\n")
            sys.stdout.flush()
            stream_state["streaming_text"] = False
        console.print(
            f"[dim]■ run_end | status={data.get('status')} | "
            f"steps={data.get('total_steps')} | {data.get('duration_ms')}ms[/]\n"
        )


async def main() -> None:
    _configure_stdio()
    args = _parse_args()
    console = Console()
    settings = get_settings()

    mock_mode = True if args.mock else settings.llm_mock_mode
    max_steps = args.max_steps if args.max_steps is not None else settings.engine_max_steps

    prompts = PromptManager(settings.prompts_path)
    prompts.reload()

    checkpoint_store = MemoryCheckpointStore()
    tracer = Tracer(
        enabled=settings.tracing_enabled,
        backend=settings.tracing_backend,
        log_file=settings.tracing_log_path,
        log_level="INFO" if args.verbose else "WARNING",
    )

    extension_manager: Any = None
    if settings.enabled_extensions_list:
        with contextlib.suppress(ImportError):
            from extensions.loader import load_enabled_extensions

            extension_manager = load_enabled_extensions(
                settings,
                registry,
                prompts=prompts,
                tracer=tracer,
            )
            await extension_manager.startup()

    try:
        assembly = build_business_assembly(mock_mode=mock_mode)
        llm = LLMClient.from_settings(
            settings,
            mock_mode=mock_mode,
            mock_handler=assembly.mock_handler,
        )
        engine = GraphEngine(
            assembly.graph,
            llm=llm,
            registry=registry,
            prompts=prompts,
            max_steps=max_steps,
            fallback_prompt_name=assembly.fallback_prompt_name,
            checkpoint_store=checkpoint_store,
            tracer=tracer,
            before_run_hooks=(
                extension_manager.context.before_run_hooks if extension_manager is not None else None
            ),
            after_run_hooks=(
                extension_manager.context.after_run_hooks if extension_manager is not None else None
            ),
        )

        # 默认以低权限身份启动（来自 .env 或默认 local_guest / guest）
        ctx = RuntimeContext(
            user_id=settings.engine_default_user_id,
            roles=tuple(settings.default_roles_list),
        )
        state = AgentState()

        _print_banner(console, settings, ctx, mock_mode=mock_mode, max_steps=max_steps)

        while True:
            prompt_prefix = f"[{ctx.user_id}({','.join(ctx.roles)})] > "
            try:
                raw_line = input(prompt_prefix)
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]再见！[/]")
                break

            line = raw_line.strip()
            if not line:
                continue

            # 处理内置调试斜杠命令
            if line.startswith("/"):
                parts = line.split()
                cmd = parts[0].lower()
                cmd_args = parts[1:]

                if cmd in {"/exit", "/quit"}:
                    console.print("[dim]已退出调试终端。[/]")
                    break
                if cmd == "/help":
                    _print_banner(console, settings, ctx, mock_mode=mock_mode, max_steps=max_steps)
                    continue
                if cmd == "/as":
                    ctx = _handle_as_command(console, ctx, cmd_args)
                    continue
                if cmd == "/state":
                    _print_state(
                        console,
                        state,
                        ctx,
                        mock_mode=mock_mode,
                        max_steps=max_steps,
                        model_name=settings.llm_model,
                    )
                    continue
                if cmd == "/reload":
                    _handle_reload_command(console, prompts)
                    continue
                if cmd == "/reset":
                    state.reset()
                    ctx = ctx.with_new_session()
                    console.print(
                        f"[bold green]会话已重置。[/] 新 session_id=[cyan]{ctx.session_id}[/] "
                        f"（保留当前身份：{ctx.user_id} / {list(ctx.roles)}）"
                    )
                    continue
                if cmd == "/tools":
                    show_schema = bool(cmd_args and cmd_args[0].lower() == "schema")
                    _print_tools(console, ctx, show_schema=show_schema)
                    continue
                if cmd in {"/approve", "/reject"}:
                    if state.pending_approval is None:
                        console.print("[yellow]当前没有挂起的待人工审批任务。[/]")
                        continue
                    approved = cmd == "/approve"
                    comment = " ".join(cmd_args).strip() or None
                    stream_state = {"streaming_text": False}
                    try:
                        async for event in engine.aresume(
                            state,
                            ctx,
                            approved=approved,
                            comment=comment,
                        ):
                            _render_event(console, event, stream_state, raw_events=args.raw_events)
                    except PermissionError as exc:
                        console.print(f"[bold red]🛡 {escape(str(exc))}[/]")
                    continue
                if cmd == "/continue":
                    if state.paused_state is None:
                        console.print("[yellow]当前会话不处于 paused 暂停状态。[/]")
                        continue
                    supplement = " ".join(cmd_args).strip() or None
                    stream_state = {"streaming_text": False}
                    async for event in engine.aresume_paused(state, ctx, user_input=supplement):
                        _render_event(console, event, stream_state, raw_events=args.raw_events)
                    continue

                console.print(f"[yellow]未知命令：{cmd}，输入 /help 查看所有内置命令。[/]")
                continue

            if state.pending_approval is not None:
                console.print(
                    f"[yellow]当前会话存在挂起审批 {escape(state.pending_approval.approval_id)}"
                    f"（{escape(state.pending_approval.tool_name)}），请先执行 /approve 或 /reject。[/]"
                )
                continue

            # 消费引擎事件流
            stream_state = {"streaming_text": False}
            async for event in engine.astream(state, ctx, user_input=line):
                _render_event(console, event, stream_state, raw_events=args.raw_events)

    finally:
        if extension_manager is not None:
            await extension_manager.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
