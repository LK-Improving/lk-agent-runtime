from __future__ import annotations

from collections.abc import Sequence

from core.context import RuntimeContext
from extensions.rag.engines import (
    BaseDenseRetriever,
    BaseReranker,
    BaseSparseRetriever,
    InMemoryVectorRetriever,
    PurePythonBM25Retriever,
)
from extensions.rag.models import KnowledgeChunk, RAGConfig, RetrievalHit, SearchResult


def reciprocal_rank_fusion(
    sparse_hits: Sequence[RetrievalHit],
    dense_hits: Sequence[RetrievalHit],
    *,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
) -> list[RetrievalHit]:
    """Reciprocal Rank Fusion (RRF)：融合 BM25 与向量两路召回排序。"""
    fused_scores: dict[str, float] = {}
    merged_hits: dict[str, RetrievalHit] = {}

    for rank, hit in enumerate(sparse_hits, start=1):
        cid = hit.chunk_id
        fused_scores[cid] = fused_scores.get(cid, 0.0) + bm25_weight / (rrf_k + rank)
        merged_hits[cid] = hit.model_copy(update={"bm25_rank": rank})

    for rank, hit in enumerate(dense_hits, start=1):
        cid = hit.chunk_id
        fused_scores[cid] = fused_scores.get(cid, 0.0) + vector_weight / (rrf_k + rank)
        if cid in merged_hits:
            merged_hits[cid] = merged_hits[cid].model_copy(update={"vector_rank": rank})
        else:
            merged_hits[cid] = hit.model_copy(update={"vector_rank": rank})

    ordered: list[RetrievalHit] = []
    for cid, score in sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True):
        ordered.append(merged_hits[cid].model_copy(update={"score": score}))
    return ordered


class HybridRAGPipeline:
    """混合检索管线：多租户与 RBAC 预过滤 -> BM25 + 向量召回 -> RRF 融合 -> 可选 Rerank -> 上下文截断。"""

    def __init__(
        self,
        *,
        sparse_retriever: BaseSparseRetriever | None = None,
        dense_retriever: BaseDenseRetriever | None = None,
        reranker: BaseReranker | None = None,
        config: RAGConfig | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.sparse_retriever = sparse_retriever or PurePythonBM25Retriever()
        self.dense_retriever = dense_retriever or InMemoryVectorRetriever()
        self.reranker = reranker

    def ingest(self, chunks: Sequence[KnowledgeChunk]) -> int:
        """将文档块同时写入稀疏（BM25）与稠密（向量）索引。"""
        if not chunks:
            return 0
        self.sparse_retriever.upsert(chunks)
        self.dense_retriever.upsert(chunks)
        return len(chunks)

    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        s_del = self.sparse_retriever.delete_by_doc_id(tenant_id, doc_id)
        d_del = self.dense_retriever.delete_by_doc_id(tenant_id, doc_id)
        return max(s_del, d_del)

    def _apply_context_budget(
        self,
        hits: Sequence[RetrievalHit],
        *,
        effective_top_k: int,
        max_snippet_chars: int,
        max_total_chars: int,
    ) -> tuple[list[RetrievalHit], int, bool]:
        """双重上限保护：限制返回条数 top_k、单条 snippet 长度与总返回字数上限。"""
        truncated = len(hits) > effective_top_k
        candidates = list(hits[:effective_top_k])

        bounded: list[RetrievalHit] = []
        used_chars = 0

        for hit in candidates:
            snippet = " ".join(hit.snippet.split())
            if len(snippet) > max_snippet_chars:
                snippet = snippet[: max(1, max_snippet_chars - 3)].rstrip() + "..."
                truncated = True

            remaining_budget = max_total_chars - used_chars
            if remaining_budget <= 12:
                truncated = True
                break

            if len(snippet) > remaining_budget:
                snippet = snippet[: max(1, remaining_budget - 3)].rstrip() + "..."
                truncated = True

            bounded.append(hit.model_copy(update={"snippet": snippet}))
            used_chars += len(snippet)

        return bounded, used_chars, truncated

    def search(
        self,
        query: str,
        ctx: RuntimeContext,
        *,
        top_k: int | None = None,
        use_rerank: bool | None = None,
        max_total_chars: int | None = None,
    ) -> SearchResult:
        """执行完整混合检索管线，严格受 ctx.tenant_id 与 ctx.roles 约束。"""
        requested_k = self.config.default_top_k if top_k is None else int(top_k)
        effective_k = max(1, min(requested_k, self.config.hard_max_top_k))
        effective_char_budget = (
            self.config.max_total_chars
            if max_total_chars is None
            else max(100, min(int(max_total_chars), self.config.max_total_chars))
        )

        # 单路召回池适当放大供 RRF 与 Rerank 融合重排
        candidate_pool_k = max(effective_k * 3, 12)
        sparse_hits = self.sparse_retriever.search(query, ctx, top_k=candidate_pool_k)
        dense_hits = self.dense_retriever.search(query, ctx, top_k=candidate_pool_k)

        fused = reciprocal_rank_fusion(
            sparse_hits,
            dense_hits,
            rrf_k=self.config.rrf_k,
            bm25_weight=self.config.bm25_weight,
            vector_weight=self.config.vector_weight,
        )

        # 防御性二次核验：即使外部自定义 Retriever 出现过滤疏漏，管线层也绝不放行跨租户/越权文档
        safe_fused = [
            h
            for h in fused
            if h.tenant_id == ctx.tenant_id and ctx.has_any_role(h.allowed_roles)
        ]

        should_rerank = (
            self.reranker is not None
            and (self.config.rerank_enabled if use_rerank is None else bool(use_rerank))
        )
        if should_rerank and self.reranker is not None:
            ranked = self.reranker.rerank(query, safe_fused, top_k=effective_k + 1)
            reranked_flag = True
        else:
            ranked = safe_fused
            reranked_flag = False

        bounded_hits, used_chars, truncated = self._apply_context_budget(
            ranked,
            effective_top_k=effective_k,
            max_snippet_chars=self.config.max_snippet_chars,
            max_total_chars=effective_char_budget,
        )
        return SearchResult(
            query=query,
            count=len(bounded_hits),
            top_k_applied=effective_k,
            reranked=reranked_flag,
            truncated=truncated,
            total_chars=used_chars,
            max_total_chars=effective_char_budget,
            hits=bounded_hits,
        )
