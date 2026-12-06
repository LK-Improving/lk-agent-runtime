"""基础助手业务域专属只读工具。"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from agent_runtime.contracts.runtime import Principal
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import Contract, CostSpec, Effect, ToolSpec
from agent_runtime.tools.reads import RegisteredRead
from pydantic import Field

_FAQ: dict[str, str] = {
    "hours": "工作日 09:00-18:00 提供人工支持。",
    "sla": "高优先级工单 2 小时内响应，普通工单 1 个工作日内响应。",
}


class LookupFaqInput(Contract):
    topic: str = Field(min_length=1, max_length=64)


class LookupFaqOutput(Contract):
    topic: str
    answer: str


def registered_lookup_faq() -> RegisteredRead:
    async def handle(actor: Principal, args: dict[str, Any]) -> dict[str, Any]:
        topic = str(args["topic"]).strip().lower()
        return {
            "topic": topic,
            "answer": _FAQ.get(topic, "未找到对应 FAQ 条目。"),
        }

    spec = ToolSpec(
        name="lookup_faq",
        version="1",
        handler_ref="assistant.lookup_faq@1",
        effect=Effect.READ,
        input_schema=LookupFaqInput.model_json_schema(),
        output_schema=LookupFaqOutput.model_json_schema(),
        authorization_policy_ref="assistant-public-faq@1",
        timeout_ms=3000,
        cost=CostSpec(billable=False, upper_bound=Decimal("0")),
    )
    return RegisteredRead(
        spec=JsonSnapshot.capture(spec.model_dump(mode="json")),
        input_type=LookupFaqInput,
        output_type=LookupFaqOutput,
        handler=handle,
        authorize=lambda actor, args: True,
    )
