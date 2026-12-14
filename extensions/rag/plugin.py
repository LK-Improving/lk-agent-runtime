from __future__ import annotations

import logging
from typing import Annotated, Any

from pydantic import Field

from core.context import RuntimeContext
from core.registry import ToolRegistry
from extensions.loader import ExtensionContext
from extensions.rag.engines import (
    BaseDenseRetriever,
    BaseReranker,
    HashingEmbeddingProvider,
    InMemoryVectorRetriever,
    LexicalOverlapReranker,
    PurePythonBM25Retriever,
    QdrantRetriever,
)
from extensions.rag.models import RAGConfig, RAGDependencyError
from extensions.rag.pipeline import HybridRAGPipeline

EXTENSION_NAME = "rag"
EXTENSION_VERSION = "0.1.0"

logger = logging.getLogger("agent.extensions.rag")


def create_rag_pipeline(
    config: RAGConfig | None = None,
    *,
    reranker: BaseReranker | None = None,
) -> HybridRAGPipeline:
    """根据配置构建混合检索管线（默认纯 Python 零重依赖；backend=qdrant 时启用真实向量库）。"""
    effective = config or RAGConfig.from_env()
    embedder = HashingEmbeddingProvider(dims=effective.embedding_dims)

    dense_retriever: BaseDenseRetriever
    if effective.backend == "qdrant":
        try:
            dense_retriever = QdrantRetriever.from_config(effective, embedder=embedder)
        except RAGDependencyError:
            if not effective.fallback_to_memory:
                raise
            logger.warning(
                "RAG_BACKEND=qdrant 但未安装可选依赖 `qdrant-client`（请执行 `uv sync --extra rag`），"
                "由于 RAG_FALLBACK_TO_MEMORY=true，已优雅降级为纯 Python 内存检索。"
            )
            dense_retriever = InMemoryVectorRetriever(embedder=embedder)
    else:
        dense_retriever = InMemoryVectorRetriever(embedder=embedder)

    effective_reranker = reranker
    if effective_reranker is None and effective.rerank_enabled:
        effective_reranker = LexicalOverlapReranker()

    return HybridRAGPipeline(
        sparse_retriever=PurePythonBM25Retriever(),
        dense_retriever=dense_retriever,
        reranker=effective_reranker,
        config=effective,
    )


def register_rag_tools(registry: ToolRegistry, pipeline: HybridRAGPipeline) -> list[str]:
    """注册标准知识库检索工具 search_knowledge_base（自动隐藏 ctx，强制多租户与角色过滤）。"""

    @registry.register_tool(
        name="search_knowledge_base",
        description=(
            "执行混合知识库检索（BM25 + 向量检索 + RRF 融合 + 可选精排），"
            "自动按当前用户的租户与角色权限隔离，返回带来源引用（doc_id / score / snippet）的受限结果。"
        ),
        roles=["guest", "user", "admin"],
        tags=["rag", "knowledge", "read"],
    )
    def search_knowledge_base(
        ctx: RuntimeContext,
        query: Annotated[str, Field(min_length=1, description="自然语言检索问题或关键词")],
        top_k: Annotated[
            int,
            Field(ge=1, description="最多返回引用条数（超过系统硬上限会自动截断）"),
        ] = pipeline.config.default_top_k,
        use_rerank: Annotated[
            bool | None,
            Field(description="是否启用精排器（不传则跟随系统默认配置）"),
        ] = None,
    ) -> dict[str, Any]:
        result = pipeline.search(
            query=query,
            ctx=ctx,
            top_k=top_k,
            use_rerank=use_rerank,
        )
        return result.to_tool_payload()

    return ["search_knowledge_base"]


def setup(ext_ctx: ExtensionContext) -> HybridRAGPipeline:
    """扩展装配入口：构建混合检索管线并注册 search_knowledge_base 工具。"""
    config = RAGConfig.from_env()
    pipeline = create_rag_pipeline(config)
    tool_names = register_rag_tools(ext_ctx.registry, pipeline)
    ext_ctx.metadata["rag_pipeline"] = pipeline
    ext_ctx.metadata["rag_tools"] = tool_names
    logger.info(
        "rag 扩展已加载（backend=%s, rerank=%s, max_top_k=%d, max_total_chars=%d, tools=%s）",
        config.backend,
        config.rerank_enabled,
        config.hard_max_top_k,
        config.max_total_chars,
        tool_names,
    )
    return pipeline


async def shutdown(ext_ctx: ExtensionContext) -> None:
    """扩展卸载钩子：关闭向量库连接并注销 RAG 工具。"""
    pipeline = ext_ctx.metadata.get("rag_pipeline")
    if isinstance(pipeline, HybridRAGPipeline):
        pipeline.dense_retriever.close()
    tool_names = ext_ctx.metadata.pop("rag_tools", [])
    for name in tool_names:
        ext_ctx.registry.unregister_tool(name)
