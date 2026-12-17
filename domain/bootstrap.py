from __future__ import annotations

from dataclasses import dataclass

from core.engine import CompiledGraph
from core.llm import MockLLMHandler
from domain.mock_llm import sample_order_mock_handler


@dataclass(frozen=True)
class BusinessAssembly:
    """CLI 与 Server 共用的业务装配结果。"""

    graph: CompiledGraph
    fallback_prompt_name: str
    mock_handler: MockLLMHandler | None = None


def build_business_assembly(*, mock_mode: bool = False) -> BusinessAssembly:
    """装配示例业务图。仅当 mock_mode 为真时附带订单领域 Mock。"""
    from domain.graphs.sample_graph import build_sample_graph

    return BusinessAssembly(
        graph=build_sample_graph(),
        fallback_prompt_name="assistant",
        mock_handler=sample_order_mock_handler if mock_mode else None,
    )
