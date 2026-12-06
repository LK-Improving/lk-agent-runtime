"""工单示例业务工具与内存沙箱（按租户/应用隔离、按 operation_id 幂等）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.runtime import Principal, RuntimeFault
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import (
    Contract,
    CostSpec,
    Effect,
    IdempotencySpec,
    RetryPolicy,
    ToolSpec,
)
from agent_runtime.contracts.state import ReconciliationConclusion
from agent_runtime.contracts.writes import (
    DispatchPermit,
    ExternalWriteResult,
    ReconciliationPermit,
    ReconciliationResult,
)
from agent_runtime.tools.reads import RegisteredRead
from agent_runtime.tools.writes import RegisteredWrite
from pydantic import Field


class GetTicketInput(Contract):
    ticket_id: str = Field(min_length=1, max_length=64)


class GetTicketOutput(Contract):
    ticket_id: str
    title: str
    priority: str
    status: str


class CreateTicketInput(Contract):
    title: str = Field(min_length=1, max_length=120)
    priority: str = Field(default="normal", pattern=r"^(low|normal|high)$")


class CreateTicketOutput(Contract):
    ticket_id: str
    title: str
    priority: str
    status: str


@dataclass
class TicketStore:
    """工单沙箱存储：支持幂等写、按租户隔离读与核对。

    注意：内存存储仅在单进程演示/测试场景下具备权威性；跨进程（API 与 Worker 分离）
    默认 authoritative_in_process=False，查不到记录时保守返回 still_unknown 而非权威未执行。
    """

    _tickets: dict[tuple[str, str, str], dict[str, str]] = field(default_factory=dict)
    _by_operation: dict[str, dict[str, str]] = field(default_factory=dict)
    write_count: int = 0
    authoritative_in_process: bool = False

    def get(self, actor: Principal, ticket_id: str) -> dict[str, str]:
        record = self._tickets.get((actor.tenant_id, actor.application_id, ticket_id))
        if record is None:
            raise RuntimeFault("TICKET_NOT_FOUND", 404)
        return dict(record)

    def create(
        self, actor: Principal, operation_id: str, title: str, priority: str
    ) -> dict[str, str]:
        existing = self._by_operation.get(operation_id)
        if existing is not None:
            return dict(existing)
        self.write_count += 1
        ticket_id = f"TKT-{self.write_count:04d}"
        record = {
            "ticket_id": ticket_id,
            "title": title,
            "priority": priority,
            "status": "open",
        }
        self._tickets[(actor.tenant_id, actor.application_id, ticket_id)] = record
        self._by_operation[operation_id] = record
        return dict(record)

    def lookup_operation(self, operation_id: str) -> dict[str, str] | None:
        record = self._by_operation.get(operation_id)
        return dict(record) if record is not None else None


class CreateTicketWriteHandler:
    """实现 WriteHandler 协议的工单创建适配器。"""

    def __init__(self, store: TicketStore) -> None:
        self.store = store

    async def invoke(self, permit: DispatchPermit) -> ExternalWriteResult:
        args = permit.operation.arguments.as_object()
        title = str(args["title"])
        priority = str(args.get("priority", "normal"))
        record = self.store.create(
            permit.operation.principal, permit.operation.operation_id, title, priority
        )
        return ExternalWriteResult(
            external_reference=record["ticket_id"],
            data=dict(record),
        )

    async def reconcile(self, permit: ReconciliationPermit) -> ReconciliationResult:
        record = self.store.lookup_operation(permit.operation.operation_id)
        if record is not None:
            return ReconciliationResult(
                operation_id=permit.operation.operation_id,
                args_hash=permit.operation.arguments.content_hash,
                conclusion=ReconciliationConclusion.SUCCEEDED,
                evidence_ref=f"ticket-store:{record['ticket_id']}",
                result=ExternalWriteResult(
                    external_reference=record["ticket_id"],
                    data=dict(record),
                ),
            )
        if self.store.authoritative_in_process:
            return ReconciliationResult(
                operation_id=permit.operation.operation_id,
                args_hash=permit.operation.arguments.content_hash,
                conclusion=ReconciliationConclusion.NOT_EXECUTED,
                evidence_ref=f"ticket-store:absent:{permit.operation.operation_id}",
                authoritative_not_executed=True,
            )
        return ReconciliationResult(
            operation_id=permit.operation.operation_id,
            args_hash=permit.operation.arguments.content_hash,
            conclusion=ReconciliationConclusion.UNKNOWN,
            evidence_ref=f"ticket-store:unverified-in-memory:{permit.operation.operation_id}",
            authoritative_not_executed=False,
        )


def registered_get_ticket(store: TicketStore) -> RegisteredRead:
    async def handle(actor: Principal, args: dict[str, Any]) -> dict[str, Any]:
        return store.get(actor, str(args["ticket_id"]))

    spec = ToolSpec(
        name="get_ticket",
        version="1",
        handler_ref="ticket_demo.get_ticket@1",
        effect=Effect.READ,
        input_schema=GetTicketInput.model_json_schema(),
        output_schema=GetTicketOutput.model_json_schema(),
        authorization_policy_ref="ticket-tenant-read@1",
        timeout_ms=5000,
        cost=CostSpec(billable=False, upper_bound=Decimal("0")),
    )
    return RegisteredRead(
        spec=JsonSnapshot.capture(spec.model_dump(mode="json")),
        input_type=GetTicketInput,
        output_type=GetTicketOutput,
        handler=handle,
        authorize=lambda actor, args: True,
    )


def registered_create_ticket(store: TicketStore) -> RegisteredWrite:
    spec = ToolSpec(
        name="create_ticket",
        version="1",
        handler_ref="ticket_demo.create_ticket@1",
        effect=Effect.WRITE,
        input_schema=CreateTicketInput.model_json_schema(),
        output_schema=CreateTicketOutput.model_json_schema(),
        authorization_policy_ref="ticket-tenant-write@1",
        approval_policy_ref="ticket-exact-approval@1",
        timeout_ms=5000,
        max_concurrency=1,
        retry=RetryPolicy(max_attempts_per_operation=1, strategy="never"),
        idempotency=IdempotencySpec(provider_supported=True, retention_seconds=3600),
        business_action_key_resolver_ref="ticket-title-priority-key@1",
        reconcile_handler_ref="ticket_demo.reconcile@1",
        cost=CostSpec(billable=False, upper_bound=Decimal("0")),
    )
    return RegisteredWrite(
        spec=JsonSnapshot.capture(spec.model_dump(mode="json")),
        input_type=CreateTicketInput,
        output_type=CreateTicketOutput,
        handler=CreateTicketWriteHandler(store),
        authorize=lambda actor, args: True,
        action_identity=lambda args: canonical_hash(
            {"title": args.get("title"), "priority": args.get("priority", "normal")}
        ),
    )
