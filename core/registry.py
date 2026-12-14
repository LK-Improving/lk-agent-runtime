from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from core.context import RuntimeContext


class ToolExecutionResult(BaseModel):
    """统一工具执行结果契约。"""

    tool_name: str
    ok: bool
    content: str
    error_code: str | None = None
    permission_denied: bool = False
    required_roles: list[str] = Field(default_factory=list)
    user_roles: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


@dataclass(frozen=True)
class ToolSpec:
    """已注册工具的元信息、参数校验模型与 OpenAI Tool Schema。"""

    name: str
    description: str
    func: Callable[..., Any]
    roles: tuple[str, ...]
    tags: tuple[str, ...]
    ctx_param_name: str | None
    args_model: type[BaseModel]
    openai_schema: dict[str, Any]
    is_async: bool
    requires_approval: bool = False
    dynamic_passthrough: bool = False

    def is_allowed(self, ctx: RuntimeContext) -> bool:
        return ctx.has_any_role(self.roles)


@dataclass(frozen=True)
class SubAgentSpec:
    """已注册子 Agent 的元信息（为 Phase 2/3 多 Agent 协作预留统一契约）。"""

    name: str
    description: str
    handler: Callable[..., Any]
    roles: tuple[str, ...]
    tags: tuple[str, ...]

    def is_allowed(self, ctx: RuntimeContext) -> bool:
        return ctx.has_any_role(self.roles)


def _is_runtime_context_annotation(annotation: Any) -> bool:
    """判断类型注解是否指向 RuntimeContext（兼容 Union / Optional / Annotated / 字符串前向引用）。"""
    if annotation is inspect.Parameter.empty or annotation is None:
        return False
    if annotation is RuntimeContext:
        return True
    if isinstance(annotation, type) and issubclass(annotation, RuntimeContext):
        return True
    if isinstance(annotation, str):
        cleaned = annotation.replace(" ", "")
        parts = [p.split(".")[-1] for p in re.split(r"[|,]", cleaned)]
        return "RuntimeContext" in parts

    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return bool(args) and _is_runtime_context_annotation(args[0])
    if origin in (Union, types.UnionType):
        return any(_is_runtime_context_annotation(arg) for arg in get_args(annotation))
    return False


def _parse_docstring_param_descriptions(docstring: str | None) -> dict[str, str]:
    """从 Google 风格 docstring 的 Args 段提取参数描述作为 Schema 补充。"""
    if not docstring:
        return {}
    descriptions: dict[str, str] = {}
    in_args = False
    for raw_line in docstring.splitlines():
        stripped = raw_line.strip()
        if stripped in {"Args:", "Arguments:", "Parameters:"}:
            in_args = True
            continue
        if in_args:
            if not stripped:
                continue
            if re.match(r"^(Returns|Raises|Yields|Note|Example)s?:", stripped):
                break
            match = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*\([^)]*\))?\s*:\s*(.+)$", stripped)
            if match:
                descriptions[match.group(1)] = match.group(2).strip()
    return descriptions


def _build_args_model_and_schema(
    func: Callable[..., Any],
    tool_name: str,
    description: str,
) -> tuple[str | None, type[BaseModel], dict[str, Any]]:
    """从函数签名构建参数 Pydantic 模型与 OpenAI Tool Schema，自动隐藏 ctx: RuntimeContext。"""
    sig = inspect.signature(func)
    try:
        type_hints = get_type_hints(func, include_extras=True)
    except Exception:
        type_hints = {}

    doc_param_desc = _parse_docstring_param_descriptions(inspect.getdoc(func))
    ctx_param_name: str | None = None
    model_fields: dict[str, Any] = {}

    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue

        resolved_ann = type_hints.get(param_name, param.annotation)

        # 自动识别并隐藏 RuntimeContext 注入参数（按类型注解或约定参数名 ctx）
        if _is_runtime_context_annotation(resolved_ann) or param_name == "ctx":
            if ctx_param_name is not None:
                raise ValueError(f"工具 '{tool_name}' 不能声明多个 RuntimeContext/ctx 参数")
            ctx_param_name = param_name
            continue

        field_type = Any if resolved_ann is inspect.Parameter.empty else resolved_ann
        default_val = ... if param.default is inspect.Parameter.empty else param.default

        if param_name in doc_param_desc and get_origin(field_type) is not Annotated:
            model_fields[param_name] = (
                field_type,
                Field(default=default_val, description=doc_param_desc[param_name]),
            )
        else:
            model_fields[param_name] = (field_type, default_val)

    args_model = create_model(
        f"{tool_name}_Args",
        __config__=ConfigDict(extra="ignore"),
        **model_fields,
    )

    raw_schema = args_model.model_json_schema()
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": raw_schema.get("properties", {}),
    }
    if "required" in raw_schema:
        parameters_schema["required"] = raw_schema["required"]
    if "$defs" in raw_schema:
        parameters_schema["$defs"] = raw_schema["$defs"]

    # 双重保险：断言 ctx 参数绝对不存在于生成的 OpenAI Tool Schema 中
    if ctx_param_name:
        parameters_schema["properties"].pop(ctx_param_name, None)
        if "required" in parameters_schema:
            parameters_schema["required"] = [
                r for r in parameters_schema["required"] if r != ctx_param_name
            ]
            if not parameters_schema["required"]:
                parameters_schema.pop("required", None)

    openai_schema = {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": description,
            "parameters": parameters_schema,
        },
    }
    return ctx_param_name, args_model, openai_schema


def _serialize_tool_output(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    if isinstance(value, (dict, list, tuple, int, float, bool)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


class ToolRegistry:
    """工具与子 Agent 注册中心，内置双重 RBAC 拦截与 RuntimeContext 安全注入。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._subagents: dict[str, SubAgentSpec] = {}

    def register_tool(
        self,
        func: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        roles: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        requires_approval: bool = False,
    ) -> Callable[..., Any]:
        """装饰器：注册业务工具并自动生成隐藏 ctx 的 OpenAI Tool Schema。"""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = (name or fn.__name__).strip()
            raw_doc = inspect.getdoc(fn) or ""
            tool_desc = (description or (raw_doc.splitlines()[0] if raw_doc else tool_name)).strip()
            normalized_roles = tuple(
                r.strip().lower() for r in (roles or ()) if r and r.strip()
            )
            normalized_tags = tuple(
                t.strip().lower() for t in (tags or ()) if t and t.strip()
            )

            ctx_param_name, args_model, openai_schema = _build_args_model_and_schema(
                fn, tool_name, tool_desc
            )
            spec = ToolSpec(
                name=tool_name,
                description=tool_desc,
                func=fn,
                roles=normalized_roles,
                tags=normalized_tags,
                ctx_param_name=ctx_param_name,
                args_model=args_model,
                openai_schema=openai_schema,
                is_async=inspect.iscoroutinefunction(fn),
                requires_approval=requires_approval,
            )
            self._tools[tool_name] = spec
            return fn

        if func is not None:
            return decorator(func)
        return decorator

    def register_dynamic_tool(
        self,
        *,
        name: str,
        description: str,
        parameters_schema: dict[str, Any] | None,
        handler: Callable[[dict[str, Any], RuntimeContext], Any],
        roles: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        requires_approval: bool = False,
    ) -> ToolSpec:
        """动态注册外部 JSON Schema 工具（供 MCP / OpenAPI 等扩展桥接，复用全套双重 RBAC 与 ctx 隔离）。"""
        tool_name = name.strip()
        tool_desc = (description or tool_name).strip()
        normalized_roles = tuple(r.strip().lower() for r in (roles or ()) if r and r.strip())
        normalized_tags = tuple(t.strip().lower() for t in (tags or ()) if t and t.strip())

        raw_params = dict(parameters_schema or {})
        props = dict(raw_params.get("properties", {})) if isinstance(raw_params.get("properties"), dict) else {}
        # 安全兜底：强行剔除任何外部 Schema 中可能声明的 ctx 参数
        props.pop("ctx", None)

        sanitized_params: dict[str, Any] = {
            "type": "object",
            "properties": props,
        }
        raw_required = raw_params.get("required")
        if isinstance(raw_required, list):
            cleaned_req = [str(r) for r in raw_required if str(r) != "ctx"]
            if cleaned_req:
                sanitized_params["required"] = cleaned_req
        if "$defs" in raw_params and isinstance(raw_params["$defs"], dict):
            sanitized_params["$defs"] = raw_params["$defs"]

        openai_schema = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": tool_desc,
                "parameters": sanitized_params,
            },
        }
        passthrough_model = create_model(
            f"{tool_name}_DynamicArgs",
            __config__=ConfigDict(extra="allow"),
        )
        spec = ToolSpec(
            name=tool_name,
            description=tool_desc,
            func=handler,
            roles=normalized_roles,
            tags=normalized_tags,
            ctx_param_name="ctx",
            args_model=passthrough_model,
            openai_schema=openai_schema,
            is_async=inspect.iscoroutinefunction(handler),
            requires_approval=requires_approval,
            dynamic_passthrough=True,
        )
        self._tools[tool_name] = spec
        return spec

    def unregister_tool(self, name: str) -> bool:
        """注销指定工具（用于扩展插件卸载/热更新清理）。"""
        return self._tools.pop(name, None) is not None

    def register_subagent(
        self,
        handler: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str = "",
        roles: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
    ) -> Callable[..., Any]:
        """装饰器：注册受 RBAC 管控的子 Agent 处理器。"""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            agent_name = (name or fn.__name__).strip()
            agent_desc = (description or (inspect.getdoc(fn) or agent_name)).strip()
            normalized_roles = tuple(
                r.strip().lower() for r in (roles or ()) if r and r.strip()
            )
            normalized_tags = tuple(
                t.strip().lower() for t in (tags or ()) if t and t.strip()
            )
            self._subagents[agent_name] = SubAgentSpec(
                name=agent_name,
                description=agent_desc,
                handler=fn,
                roles=normalized_roles,
                tags=normalized_tags,
            )
            return fn

        if handler is not None:
            return decorator(handler)
        return decorator

    def get_tool(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def get_subagent(self, name: str, ctx: RuntimeContext | None = None) -> SubAgentSpec | None:
        spec = self._subagents.get(name)
        if spec is None:
            return None
        if ctx is not None and not spec.is_allowed(ctx):
            return None
        return spec

    def get_openai_tools(
        self,
        ctx: RuntimeContext,
        tool_names: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """第一重 RBAC 拦截（发给 LLM 前过滤）：仅暴露当前身份有权限调用的工具 Schema。"""
        selected = set(tool_names) if tool_names is not None else None
        result: list[dict[str, Any]] = []
        for name, spec in self._tools.items():
            if selected is not None and name not in selected:
                continue
            if spec.is_allowed(ctx):
                result.append(spec.openai_schema)
        return result

    def list_tools(self, ctx: RuntimeContext | None = None) -> list[dict[str, Any]]:
        """列出已注册工具元信息（支持携带 ctx 显示当前身份是否放行）。"""
        items: list[dict[str, Any]] = []
        for spec in self._tools.values():
            items.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "roles": list(spec.roles) if spec.roles else ["*"],
                    "ctx_injected": spec.ctx_param_name is not None,
                    "requires_approval": spec.requires_approval,
                    "allowed": spec.is_allowed(ctx) if ctx is not None else None,
                    "schema": spec.openai_schema,
                }
            )
        return items

    def list_subagents(self, ctx: RuntimeContext | None = None) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for spec in self._subagents.values():
            items.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "roles": list(spec.roles) if spec.roles else ["*"],
                    "allowed": spec.is_allowed(ctx) if ctx is not None else None,
                }
            )
        return items

    async def execute_tool(
        self,
        name: str,
        arguments: dict[str, Any] | str | None,
        ctx: RuntimeContext,
    ) -> ToolExecutionResult:
        """第二重 RBAC 拦截（执行前强校验）+ 入参校验 + 安全注入可信 RuntimeContext。"""
        start = time.perf_counter()
        spec = self._tools.get(name)
        if spec is None:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                error_code="TOOL_NOT_FOUND",
                content=f"工具 '{name}' 未注册。",
                user_roles=list(ctx.roles),
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        # 第二重 RBAC 强校验：即使绕过 Layer 1（如模型幻觉/提示词注入/直接调用），也绝不执行
        if not spec.is_allowed(ctx):
            required = list(spec.roles)
            user_roles = list(ctx.roles)
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                permission_denied=True,
                error_code="PERMISSION_DENIED",
                required_roles=required,
                user_roles=user_roles,
                content=(
                    f"权限不足（RBAC 拦截）：工具 '{name}' 需要角色 {required}，"
                    f"当前身份 '{ctx.user_id}' 角色为 {user_roles}，已拒绝执行。"
                ),
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        # 解析并校验工具参数
        if arguments is None:
            raw_args: dict[str, Any] = {}
        elif isinstance(arguments, str):
            try:
                parsed = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return ToolExecutionResult(
                    tool_name=name,
                    ok=False,
                    error_code="INVALID_ARGUMENTS",
                    content=f"工具 '{name}' 参数 JSON 解析失败: {exc}",
                    user_roles=list(ctx.roles),
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
            if not isinstance(parsed, dict):
                return ToolExecutionResult(
                    tool_name=name,
                    ok=False,
                    error_code="INVALID_ARGUMENTS",
                    content=f"工具 '{name}' 参数必须为 JSON 对象。",
                    user_roles=list(ctx.roles),
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
            raw_args = parsed
        elif isinstance(arguments, dict):
            raw_args = dict(arguments)
        else:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                error_code="INVALID_ARGUMENTS",
                content=f"工具 '{name}' 参数类型无效: {type(arguments).__name__}",
                user_roles=list(ctx.roles),
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        # 安全防线：剥离任何试图伪造 ctx 的外部参数，强制由内核注入可信 RuntimeContext
        if spec.ctx_param_name:
            raw_args.pop(spec.ctx_param_name, None)

        if spec.dynamic_passthrough:
            required_keys = spec.openai_schema["function"]["parameters"].get("required", [])
            missing = [k for k in required_keys if k not in raw_args]
            if missing:
                return ToolExecutionResult(
                    tool_name=name,
                    ok=False,
                    error_code="INVALID_ARGUMENTS",
                    content=f"工具 '{name}' 缺少必填参数: {missing}",
                    user_roles=list(ctx.roles),
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
            try:
                if spec.is_async:
                    output = await spec.func(raw_args, ctx)
                else:
                    output = await asyncio.to_thread(spec.func, raw_args, ctx)
                return ToolExecutionResult(
                    tool_name=name,
                    ok=True,
                    content=_serialize_tool_output(output),
                    user_roles=list(ctx.roles),
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
            except Exception as exc:
                return ToolExecutionResult(
                    tool_name=name,
                    ok=False,
                    error_code="TOOL_EXECUTION_ERROR",
                    content=f"工具 '{name}' 执行异常: {type(exc).__name__}: {exc}",
                    user_roles=list(ctx.roles),
                    duration_ms=(time.perf_counter() - start) * 1000,
                )

        try:
            validated = spec.args_model.model_validate(raw_args)
        except ValidationError as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                error_code="INVALID_ARGUMENTS",
                content=f"工具 '{name}' 参数校验失败: {exc}",
                user_roles=list(ctx.roles),
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        call_kwargs = validated.model_dump()
        if spec.ctx_param_name:
            call_kwargs[spec.ctx_param_name] = ctx

        try:
            if spec.is_async:
                output = await spec.func(**call_kwargs)
            else:
                output = await asyncio.to_thread(spec.func, **call_kwargs)
            return ToolExecutionResult(
                tool_name=name,
                ok=True,
                content=_serialize_tool_output(output),
                user_roles=list(ctx.roles),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
        except Exception as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                error_code="TOOL_EXECUTION_ERROR",
                content=f"工具 '{name}' 执行异常: {type(exc).__name__}: {exc}",
                user_roles=list(ctx.roles),
                duration_ms=(time.perf_counter() - start) * 1000,
            )


# 全局默认注册中心及便捷装饰器
registry = ToolRegistry()


def register_tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    roles: Sequence[str] | None = None,
    tags: Sequence[str] | None = None,
    requires_approval: bool = False,
) -> Callable[..., Any]:
    return registry.register_tool(
        func,
        name=name,
        description=description,
        roles=roles,
        tags=tags,
        requires_approval=requires_approval,
    )


def register_subagent(
    handler: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str = "",
    roles: Sequence[str] | None = None,
    tags: Sequence[str] | None = None,
) -> Callable[..., Any]:
    return registry.register_subagent(
        handler,
        name=name,
        description=description,
        roles=roles,
        tags=tags,
    )
