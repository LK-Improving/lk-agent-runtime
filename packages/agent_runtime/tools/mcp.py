"""MCP (Model Context Protocol) 工具治理适配器：将 MCP 工具接入底座的权限、审批、幂等与预算链路。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field

from agent_runtime.contracts.runtime import Principal, RuntimeFault
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import CostSpec, Effect, ToolSpec
from agent_runtime.contracts.state import ReconciliationConclusion
from agent_runtime.contracts.writes import (
    DispatchPermit,
    ExternalWriteResult,
    ReconciliationPermit,
    ReconciliationResult,
)
from agent_runtime.tools.reads import RegisteredRead
from agent_runtime.tools.writes import RegisteredWrite


class McpToolOutput(BaseModel):
    """标准 MCP tools/call 返回结构。"""

    content: list[dict[str, Any]] = Field(default_factory=list)
    structured_content: dict[str, Any] | None = None
    is_error: bool = False


@dataclass(frozen=True)
class McpToolDescriptor:
    name: str
    description: str
    input_schema: dict[str, Any]


class McpHttpClient:
    """轻量 MCP Streamable HTTP / JSON-RPC 2.0 客户端（关闭隐式重试，由底座统一治理）。"""

    def __init__(
        self,
        endpoint: str,
        *,
        bearer_token: str | None = None,
        headers: dict[str, str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.endpoint = endpoint
        self._headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **(headers or {}),
        }
        if bearer_token:
            self._headers["Authorization"] = f"Bearer {bearer_token}"
        self._timeout = timeout_seconds

    async def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": uuid4().hex,
            "method": method,
            "params": params or {},
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    self.endpoint,
                    json=payload,
                    headers=self._headers,
                )
        except httpx.TimeoutException:
            raise RuntimeFault("MCP_TOOL_TIMEOUT", 504) from None
        except httpx.HTTPError:
            raise RuntimeFault("MCP_TRANSPORT_ERROR", 502) from None
        if response.status_code >= 400:
            raise RuntimeFault("MCP_HTTP_ERROR", 502)
        body = response.json()
        if not isinstance(body, dict):
            raise RuntimeFault("MCP_PROTOCOL_ERROR", 502)
        if "error" in body and body["error"] is not None:
            raise RuntimeFault("MCP_RPC_ERROR", 502)
        result = body.get("result")
        if not isinstance(result, dict):
            raise RuntimeFault("MCP_PROTOCOL_ERROR", 502)
        return result

    async def list_tools(self) -> tuple[McpToolDescriptor, ...]:
        result = await self._rpc("tools/list")
        raw_tools = result.get("tools", [])
        if not isinstance(raw_tools, list):
            raise RuntimeFault("MCP_PROTOCOL_ERROR", 502)
        items: list[McpToolDescriptor] = []
        for item in raw_tools:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            schema = item.get("inputSchema")
            items.append(
                McpToolDescriptor(
                    name=item["name"],
                    description=str(item.get("description", "")),
                    input_schema=schema if isinstance(schema, dict) else {"type": "object"},
                )
            )
        return tuple(items)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        meta: dict[str, Any] | None = None,
    ) -> McpToolOutput:
        params: dict[str, Any] = {"name": name, "arguments": arguments}
        if meta:
            params["_meta"] = meta
        result = await self._rpc("tools/call", params)
        raw_content = result.get("content", [])
        content = (
            [item for item in raw_content if isinstance(item, dict)]
            if isinstance(raw_content, list)
            else []
        )
        structured = result.get("structuredContent")
        return McpToolOutput(
            content=content,
            structured_content=structured if isinstance(structured, dict) else None,
            is_error=bool(result.get("isError", False)),
        )


def mcp_read_tool(
    client: McpHttpClient,
    *,
    name: str,
    input_type: type[BaseModel],
    authorize: Callable[[Principal, dict[str, Any]], bool],
    version: str = "1",
    timeout_ms: int = 30000,
    authorization_policy_ref: str = "mcp-read@1",
    remote_name: str | None = None,
) -> RegisteredRead:
    """将 MCP 只读工具封装为底座受控 RegisteredRead，自动继承预算与 Artifact 分页治理。"""
    target_tool = remote_name or name
    spec = ToolSpec(
        name=name,
        version=version,
        handler_ref=f"mcp.read.{target_tool}@{version}",
        effect=Effect.READ,
        input_schema=input_type.model_json_schema(),
        output_schema=McpToolOutput.model_json_schema(),
        authorization_policy_ref=authorization_policy_ref,
        timeout_ms=timeout_ms,
        cost=CostSpec(billable=False, upper_bound=Decimal("0")),
    )

    async def _invoke(actor: Principal, args: dict[str, Any]) -> McpToolOutput:
        output = await client.call_tool(
            target_tool,
            args,
            meta={
                "tenant_id": actor.tenant_id,
                "subject_id": actor.subject_id,
                "application_id": actor.application_id,
            },
        )
        if output.is_error:
            raise RuntimeFault("MCP_TOOL_EXECUTION_ERROR", 502)
        return output

    return RegisteredRead(
        spec=JsonSnapshot.capture(spec.model_dump(mode="json")),
        input_type=input_type,
        output_type=McpToolOutput,
        handler=_invoke,
        authorize=authorize,
    )


class McpWriteHandler:
    """将 MCP 写工具适配为底座 WriteHandler（传递操作幂等身份，支持可选核对工具）。"""

    def __init__(
        self,
        client: McpHttpClient,
        *,
        remote_name: str,
        reconcile_tool: str | None = None,
    ) -> None:
        self._client = client
        self._remote_name = remote_name
        self._reconcile_tool = reconcile_tool

    async def invoke(self, permit: DispatchPermit) -> ExternalWriteResult:
        operation = permit.operation
        output = await self._client.call_tool(
            self._remote_name,
            operation.arguments.as_object(),
            meta={
                "operation_id": operation.operation_id,
                "attempt_id": permit.attempt_id,
                "action_key": operation.action_key,
                "tenant_id": operation.principal.tenant_id,
                "subject_id": operation.principal.subject_id,
            },
        )
        if output.is_error:
            raise RuntimeFault("MCP_WRITE_REJECTED", 502)
        structured = output.structured_content or {}
        external_ref = str(structured.get("external_reference") or operation.operation_id)
        return ExternalWriteResult(
            external_reference=external_ref,
            data=output.model_dump(mode="json"),
        )

    async def reconcile(self, permit: ReconciliationPermit) -> ReconciliationResult:
        operation = permit.operation
        args_hash = operation.arguments.content_hash
        if not self._reconcile_tool:
            return ReconciliationResult(
                operation_id=operation.operation_id,
                args_hash=args_hash,
                conclusion=ReconciliationConclusion.UNKNOWN,
                evidence_ref=f"mcp:{self._remote_name}:no-reconcile-tool",
            )
        try:
            output = await self._client.call_tool(
                self._reconcile_tool,
                {
                    "operation_id": operation.operation_id,
                    "action_key": operation.action_key,
                },
                meta={"tenant_id": operation.principal.tenant_id},
            )
        except RuntimeFault:
            return ReconciliationResult(
                operation_id=operation.operation_id,
                args_hash=args_hash,
                conclusion=ReconciliationConclusion.UNKNOWN,
                evidence_ref=f"mcp:{self._reconcile_tool}:call-failed",
            )
        structured = output.structured_content or {}
        raw_state = str(structured.get("state", "still_unknown"))
        evidence_ref = str(structured.get("evidence_ref") or f"mcp:{self._reconcile_tool}:{permit.token}")
        if raw_state == ReconciliationConclusion.SUCCEEDED.value:
            external_ref = str(structured.get("external_reference") or operation.operation_id)
            return ReconciliationResult(
                operation_id=operation.operation_id,
                args_hash=args_hash,
                conclusion=ReconciliationConclusion.SUCCEEDED,
                evidence_ref=evidence_ref,
                result=ExternalWriteResult(
                    external_reference=external_ref,
                    data=output.model_dump(mode="json"),
                ),
            )
        if raw_state == ReconciliationConclusion.NOT_EXECUTED.value and bool(
            structured.get("authoritative_not_executed", False)
        ):
            return ReconciliationResult(
                operation_id=operation.operation_id,
                args_hash=args_hash,
                conclusion=ReconciliationConclusion.NOT_EXECUTED,
                evidence_ref=evidence_ref,
                authoritative_not_executed=True,
            )
        return ReconciliationResult(
            operation_id=operation.operation_id,
            args_hash=args_hash,
            conclusion=ReconciliationConclusion.UNKNOWN,
            evidence_ref=evidence_ref,
        )


def mcp_write_tool(
    client: McpHttpClient,
    *,
    name: str,
    input_type: type[BaseModel],
    authorize: Callable[[Principal, dict[str, Any]], bool],
    action_identity: Callable[[dict[str, Any]], str],
    version: str = "1",
    timeout_ms: int = 30000,
    authorization_policy_ref: str = "mcp-approved-write@1",
    remote_name: str | None = None,
    reconcile_tool: str | None = None,
) -> RegisteredWrite:
    """将 MCP 写工具封装为受控 RegisteredWrite，自动继承精确审批与幂等核对链路。"""
    target_tool = remote_name or name
    spec = ToolSpec(
        name=name,
        version=version,
        handler_ref=f"mcp.write.{target_tool}@{version}",
        effect=Effect.WRITE,
        input_schema=input_type.model_json_schema(),
        output_schema=McpToolOutput.model_json_schema(),
        authorization_policy_ref=authorization_policy_ref,
        approval_policy_ref="exact-write-approval@1",
        business_action_key_resolver_ref=f"mcp.action_key.{target_tool}@{version}",
        reconcile_handler_ref=f"mcp.reconcile.{reconcile_tool or target_tool}@{version}",
        timeout_ms=timeout_ms,
        cost=CostSpec(billable=False, upper_bound=Decimal("0")),
    )
    handler = McpWriteHandler(
        client,
        remote_name=target_tool,
        reconcile_tool=reconcile_tool,
    )
    return RegisteredWrite(
        spec=JsonSnapshot.capture(spec.model_dump(mode="json")),
        input_type=input_type,
        output_type=McpToolOutput,
        handler=handler,
        authorize=authorize,
        action_identity=action_identity,
    )
