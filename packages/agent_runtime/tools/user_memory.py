"""用户长期记忆提议平台工具与受控执行协调器。

模型侧只能提交待用户确认的档案提议，不能直接写入活跃档案，也不进入写审批或 WriteRegistry。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Self

from pydantic import BaseModel, Field, model_validator

from agent_runtime.contracts.guards import GuardedToolCall, ToolGuard, compose_guard_decisions
from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.runtime import ClaimedRun, Principal, RuntimeFault
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import (
    Contract,
    CostSpec,
    Effect,
    ExecutionContext,
    Identifier,
    RetryPolicy,
    ToolBinding,
    ToolSpec,
)
from agent_runtime.contracts.state import ReceiptState, ToolReceipt
from agent_runtime.contracts.user_memory import (
    MemoryKind,
    MemoryProposalState,
    UserMemoryStore,
)
from agent_runtime.runtime.extensions import ExtensionChain
from agent_runtime.tools.preparation import TaskGuard, prepare_arguments

USER_MEMORY_PROPOSE_TOOL_NAME = "user_memory_propose"
USER_MEMORY_PROPOSE_TOOL_VERSION = "1"
USER_MEMORY_PROPOSE_DEFAULT_MAX_OPERATIONS = 4


class UserMemoryProposeInput(Contract):
    """模型提交用户档案提议的最小入参契约；范围身份仅由服务端 Principal 决定。"""

    kind: MemoryKind
    text: str = Field(min_length=1, max_length=200)
    item_key: Identifier | None = None

    @model_validator(mode="after")
    def validate_text(self) -> Self:
        if not self.text.strip():
            raise ValueError("提议正文不能为空白字符")
        return self


class UserMemoryProposeOutput(Contract):
    """提议落库后的受控工具返回载荷。"""

    proposal_id: Identifier
    state: MemoryProposalState
    expires_at: str = Field(min_length=1, max_length=64)


@dataclass(frozen=True)
class RegisteredMemoryProposal:
    spec: JsonSnapshot
    input_type: type[BaseModel]
    output_type: type[BaseModel]
    authorize: Callable[[Principal, dict[str, Any]], bool]
    task_guard: TaskGuard | None = None


def user_memory_propose_binding(
    *, max_operations_per_run: int = USER_MEMORY_PROPOSE_DEFAULT_MAX_OPERATIONS
) -> ToolBinding:
    """返回平台内置 user_memory_propose 工具的默认发布绑定。"""
    return ToolBinding(
        name=USER_MEMORY_PROPOSE_TOOL_NAME,
        version=USER_MEMORY_PROPOSE_TOOL_VERSION,
        max_operations_per_run=max_operations_per_run,
    )


def registered_user_memory_propose() -> RegisteredMemoryProposal:
    """构造平台内置 user_memory_propose 提议工具注册项。"""
    spec = ToolSpec(
        name=USER_MEMORY_PROPOSE_TOOL_NAME,
        version=USER_MEMORY_PROPOSE_TOOL_VERSION,
        handler_ref="runtime.user_memory.propose@1",
        effect=Effect.PROPOSE,
        input_schema=UserMemoryProposeInput.model_json_schema(),
        output_schema=UserMemoryProposeOutput.model_json_schema(),
        authorization_policy_ref="user-memory-self-propose@1",
        timeout_ms=5000,
        max_concurrency=1,
        retry=RetryPolicy(max_attempts_per_operation=1, strategy="never"),
        cost=CostSpec(billable=False, upper_bound=Decimal("0")),
        sensitive_fields=("text",),
    )
    return RegisteredMemoryProposal(
        spec=JsonSnapshot.capture(spec.model_dump(mode="json")),
        input_type=UserMemoryProposeInput,
        output_type=UserMemoryProposeOutput,
        authorize=lambda actor, args: "user" in actor.roles,
    )


def validate_user_memory_entries(
    entries: tuple[RegisteredMemoryProposal, ...],
) -> MappingProxyType[str, RegisteredMemoryProposal]:
    """校验提议工具注册表并返回按名称索引的只读映射。"""
    indexed: dict[str, RegisteredMemoryProposal] = {}
    for item in entries:
        spec = ToolSpec.model_validate(item.spec.as_object())
        if spec.effect != Effect.PROPOSE or spec.name in indexed:
            raise ValueError("只接受无重名的提议工具")
        if spec.cost.billable or spec.retry.max_attempts_per_operation != 1:
            raise ValueError("提议工具必须免费且仅允许单次尝试")
        if canonical_hash(spec.input_schema) != canonical_hash(
            item.input_type.model_json_schema()
        ) or canonical_hash(spec.output_schema) != canonical_hash(
            item.output_type.model_json_schema()
        ):
            raise ValueError("提议工具Schema必须与实际校验器一致")
        indexed[spec.name] = item
    return MappingProxyType(indexed)


class UserMemoryCoordinator:
    """用户长期记忆提议工具的唯一受控派发协调器。"""

    def __init__(
        self,
        store: UserMemoryStore,
        entries: tuple[RegisteredMemoryProposal, ...],
        guards: tuple[ToolGuard, ...] = (),
        extensions: ExtensionChain | None = None,
        task_guard: TaskGuard | None = None,
    ) -> None:
        self.store = store
        self.guards = guards
        self.extensions = extensions or ExtensionChain()
        self.task_guard = task_guard
        self.entries = validate_user_memory_entries(entries)

    async def execute(
        self,
        run: ClaimedRun,
        owner: str,
        name: str,
        logical_id: str,
        arguments: dict[str, Any],
        *,
        task_guard: TaskGuard | None = None,
    ) -> ToolReceipt:
        if name not in self.entries:
            raise RuntimeFault("TOOL_NOT_REGISTERED", 422)
        entry = self.entries[name]
        spec = ToolSpec.model_validate(entry.spec.as_object())
        args = (
            await prepare_arguments(
                run,
                spec,
                entry.input_type,
                entry.authorize,
                arguments,
                logical_id,
                self.extensions,
                entry.task_guard or self.task_guard or task_guard,
            )
        ).as_object()
        operation_id = "mem-" + canonical_hash({"run": run.run_id, "logical": logical_id})
        guarded_args = JsonSnapshot.capture(args)
        context = ExecutionContext(
            **run.principal.model_dump(mode="python"),
            run_id=run.run_id,
            release_id=run.manifest.spec.release_id,
            trace_id=run.run_id,
        )
        guarded = GuardedToolCall(
            context=context,
            operation_id=operation_id,
            logical_call_id=logical_id,
            tool_name=name,
            tool_version=spec.version,
            arguments=guarded_args,
        )
        if compose_guard_decisions(
            guarded, tuple(item.evaluate(guarded) for item in self.guards)
        ).denied:
            raise RuntimeFault("TOOL_GUARD_DENIED", 403)
        await self.extensions.run(
            "wrap_tool_call",
            run,
            JsonSnapshot.capture(
                {
                    "operation_id": operation_id,
                    "tool_name": name,
                    "logical_call_id": logical_id,
                    "arguments": args,
                }
            ),
        )
        validated_input = UserMemoryProposeInput.model_validate(args, strict=True)
        proposal = await self.store.stage_proposal(
            run,
            owner,
            operation_id,
            logical_id,
            validated_input.kind,
            validated_input.text,
            validated_input.item_key,
        )
        output = entry.output_type.model_validate(
            {
                "proposal_id": proposal.proposal_id,
                "state": proposal.state,
                "expires_at": proposal.expires_at.isoformat(),
            },
            strict=True,
        ).model_dump(mode="json")
        receipt = ToolReceipt(
            operation_id=operation_id,
            attempt_id=f"{operation_id}-1",
            status=ReceiptState.SUCCEEDED,
            args_hash=guarded_args.content_hash,
            external_reference=proposal.proposal_id,
            data=output,
            cost_status="not_billable",
        )
        await self.extensions.run(
            "after_tool",
            run,
            JsonSnapshot.capture({"receipt": receipt.model_dump(mode="json")}),
        )
        return receipt
