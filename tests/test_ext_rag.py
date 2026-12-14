from __future__ import annotations

import json
from collections.abc import Sequence

import pytest

from config.settings import Settings
from core.context import RuntimeContext
from core.registry import ToolRegistry
from extensions.loader import load_enabled_extensions
from extensions.rag import (
    BaseDenseRetriever,
    BaseReranker,
    HybridRAGPipeline,
    KnowledgeChunk,
    LexicalOverlapReranker,
    PurePythonBM25Retriever,
    QdrantDenseRetriever,
    RAGConfig,
    RAGDependencyError,
    RetrievalHit,
    reciprocal_rank_fusion,
)
from extensions.rag.plugin import register_rag_tools


def _seed_sample_chunks(pipeline: HybridRAGPipeline) -> None:
    pipeline.ingest(
        [
            KnowledgeChunk(
                doc_id="doc_public_refund",
                chunk_id="doc_public_refund#0",
                tenant_id="tenant_a",
                allowed_roles=[],  # 同租户公开
                title="订单退款政策说明",
                source="kb/public/refund_policy.md",
                content="订单支付后 7 天内支持无理由原路退款，退款时效为 1 到 3 个工作日。",
            ),
            KnowledgeChunk(
                doc_id="doc_user_sla",
                chunk_id="doc_user_sla#0",
                tenant_id="tenant_a",
                allowed_roles=["user", "admin"],
                title="企业客户售后 SLA 规范",
                source="kb/internal/sla.md",
                content="企业客户退款工单需在 2 小时内响应，高价值订单需核验支付凭证。",
            ),
            KnowledgeChunk(
                doc_id="doc_admin_secret",
                chunk_id="doc_admin_secret#0",
                tenant_id="tenant_a",
                allowed_roles=["admin"],
                title="财务退款风控密钥与人工复核阈值",
                source="kb/confidential/risk_rules.md",
                content="单笔退款超过 1000 元必须触发人工审批，风控审计密钥定期轮换。",
            ),
            KnowledgeChunk(
                doc_id="doc_tenant_b_secret",
                chunk_id="doc_tenant_b_secret#0",
                tenant_id="tenant_b",
                allowed_roles=[],  # tenant_b 公开，但严禁泄露给 tenant_a（哪怕是 admin）
                title="租户 B 专属退款政策",
                source="kb/tenant_b/refund.md",
                content="租户 B 的专属退款规则：支持 30 天退款与 VIP 极速到账。",
            ),
        ]
    )


def test_rrf_fusion_combines_bm25_and_vector_rankings() -> None:
    h_a = RetrievalHit(
        doc_id="doc_a", chunk_id="doc_a#0", score=5.0, snippet="a", tenant_id="t1"
    )
    h_b = RetrievalHit(
        doc_id="doc_b", chunk_id="doc_b#0", score=3.0, snippet="b", tenant_id="t1"
    )
    h_c = RetrievalHit(
        doc_id="doc_c", chunk_id="doc_c#0", score=0.9, snippet="c", tenant_id="t1"
    )

    # doc_b 同时在 BM25 第 2 与 Vector 第 1，RRF 综合分应高于单路出现的 doc_a / doc_c
    fused = reciprocal_rank_fusion(
        sparse_hits=[h_a, h_b],
        dense_hits=[h_b, h_c],
        rrf_k=60,
    )
    assert [h.doc_id for h in fused][0] == "doc_b"
    assert fused[0].bm25_rank == 2
    assert fused[0].vector_rank == 1


def test_strict_multi_tenant_and_rbac_isolation() -> None:
    pipeline = HybridRAGPipeline(
        reranker=LexicalOverlapReranker(),
        config=RAGConfig(rerank_enabled=True),
    )
    _seed_sample_chunks(pipeline)

    t_a_guest = RuntimeContext(user_id="g1", roles=("guest",), tenant_id="tenant_a")
    t_a_user = RuntimeContext(user_id="u1", roles=("user",), tenant_id="tenant_a")
    t_a_admin = RuntimeContext(user_id="a1", roles=("admin",), tenant_id="tenant_a")
    t_b_admin = RuntimeContext(user_id="b1", roles=("admin",), tenant_id="tenant_b")

    # 1. tenant_a guest：只能召回租户 A 公开文档
    res_guest = pipeline.search("退款", t_a_guest, top_k=10)
    guest_docs = {h.doc_id for h in res_guest.hits}
    assert guest_docs == {"doc_public_refund"}

    # 2. tenant_a user：可召回公开 + user 文档，绝无 admin 机密和租户 B 文档
    res_user = pipeline.search("退款", t_a_user, top_k=10)
    user_docs = {h.doc_id for h in res_user.hits}
    assert user_docs == {"doc_public_refund", "doc_user_sla"}
    assert "doc_admin_secret" not in user_docs
    assert "doc_tenant_b_secret" not in user_docs

    # 3. tenant_a admin：可召回租户 A 全部文档，但绝不能跨租户召回 tenant_b
    res_admin_a = pipeline.search("退款", t_a_admin, top_k=10)
    admin_a_docs = {h.doc_id for h in res_admin_a.hits}
    assert admin_a_docs == {"doc_public_refund", "doc_user_sla", "doc_admin_secret"}
    assert "doc_tenant_b_secret" not in admin_a_docs

    # 4. tenant_b admin：只能召回租户 B 文档，绝不能看到租户 A 任何文档
    res_admin_b = pipeline.search("退款", t_b_admin, top_k=10)
    admin_b_docs = {h.doc_id for h in res_admin_b.hits}
    assert admin_b_docs == {"doc_tenant_b_secret"}


class _LeakyDenseRetriever(BaseDenseRetriever):
    """故意忽略权限过滤的恶意/缺陷检索器，验证管线层二次防线仍能拦截跨租户泄露。"""

    def upsert(self, chunks: Sequence[KnowledgeChunk]) -> int:
        return len(chunks)

    def delete_by_doc_id(self, tenant_id: str, doc_id: str) -> int:
        return 0

    def search(self, query: str, ctx: RuntimeContext, *, top_k: int = 10) -> list[RetrievalHit]:
        return [
            RetrievalHit(
                doc_id="leaked_cross_tenant",
                chunk_id="leaked#0",
                score=0.99,
                snippet="绝密跨租户文档",
                tenant_id="other_tenant",
                allowed_roles=[],
            ),
            RetrievalHit(
                doc_id="leaked_admin_doc",
                chunk_id="leaked_admin#0",
                score=0.95,
                snippet="绝密管理员文档",
                tenant_id=ctx.tenant_id,
                allowed_roles=["admin"],
            ),
        ]


def test_pipeline_defense_in_depth_blocks_leaky_retriever() -> None:
    pipeline = HybridRAGPipeline(
        sparse_retriever=PurePythonBM25Retriever(),
        dense_retriever=_LeakyDenseRetriever(),
    )
    guest = RuntimeContext(user_id="g1", roles=("guest",), tenant_id="tenant_a")
    res = pipeline.search("绝密", guest)
    assert res.hits == []
    assert res.count == 0


class _ReverseOrderReranker(BaseReranker):
    """自定义精排器测试替身：显式调换排序以验证可选 Rerank 钩子生效。"""

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        *,
        top_k: int,
    ) -> list[RetrievalHit]:
        reversed_hits = list(reversed(hits))[:top_k]
        return [
            h.model_copy(update={"score": 10.0 - idx, "rerank_score": 10.0 - idx})
            for idx, h in enumerate(reversed_hits)
        ]


def test_optional_rerank_toggle() -> None:
    pipeline = HybridRAGPipeline(
        reranker=_ReverseOrderReranker(),
        config=RAGConfig(rerank_enabled=False),
    )
    _seed_sample_chunks(pipeline)
    admin = RuntimeContext(user_id="a1", roles=("admin",), tenant_id="tenant_a")

    no_rerank = pipeline.search("退款", admin, top_k=3, use_rerank=False)
    with_rerank = pipeline.search("退款", admin, top_k=3, use_rerank=True)

    assert no_rerank.reranked is False
    assert with_rerank.reranked is True
    assert len(no_rerank.hits) == 3
    assert [h.doc_id for h in with_rerank.hits] == list(reversed([h.doc_id for h in no_rerank.hits]))


@pytest.mark.asyncio
async def test_search_knowledge_base_tool_hides_ctx_and_enforces_budgets() -> None:
    cfg = RAGConfig(
        default_top_k=3,
        hard_max_top_k=3,
        max_snippet_chars=90,
        max_total_chars=210,
        rerank_enabled=True,
    )
    pipeline = HybridRAGPipeline(reranker=LexicalOverlapReranker(), config=cfg)

    for i in range(6):
        pipeline.ingest(
            [
                KnowledgeChunk(
                    doc_id=f"doc_long_{i}",
                    chunk_id=f"doc_long_{i}#0",
                    tenant_id="tenant_a",
                    allowed_roles=["user", "admin"],
                    title=f"长篇操作指南 #{i}",
                    source=f"kb/guide_{i}.md",
                    content=f"退款合规核验规范第 {i} 章：" + ("详细审核条款内容说明。" * 30),
                )
            ]
        )

    reg = ToolRegistry()
    register_rag_tools(reg, pipeline)

    user_ctx = RuntimeContext(user_id="u1", roles=("user",), tenant_id="tenant_a")
    other_tenant_ctx = RuntimeContext(user_id="u2", roles=("admin",), tenant_id="tenant_b")

    # 1. OpenAI Tool Schema 必须隐藏 ctx，且不暴露 tenant_id / allowed_roles
    schemas = reg.get_openai_tools(user_ctx)
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "search_knowledge_base"
    props = schemas[0]["function"]["parameters"]["properties"]
    assert "ctx" not in props
    assert "tenant_id" not in props
    assert "roles" not in props

    # 2. 请求 top_k=999 时自动截断为 hard_max_top_k=3，且总返回字数不超过 210，带 doc_id/score/snippet 引用
    res = await reg.execute_tool(
        "search_knowledge_base",
        {"query": "退款合规核验", "top_k": 999},
        user_ctx,
    )
    assert res.ok is True
    payload = json.loads(res.content)
    assert payload["top_k_applied"] == 3
    assert payload["count"] <= 3
    assert payload["total_chars"] <= 210
    assert payload["truncated"] is True
    assert payload["reranked"] is True
    for item in payload["results"]:
        assert {"doc_id", "chunk_id", "title", "source", "score", "snippet"} <= set(item.keys())
        assert len(item["snippet"]) <= 90

    # 3. 跨租户伪造 ctx 攻击必须彻底被隔离（返回 0 条）
    spoof = await reg.execute_tool(
        "search_knowledge_base",
        {"query": "退款合规核验", "ctx": {"tenant_id": "tenant_a", "roles": ["admin"]}},
        other_tenant_ctx,
    )
    assert spoof.ok is True
    assert json.loads(spoof.content)["count"] == 0


def test_qdrant_retriever_raises_clear_dependency_error_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_missing(name: str):
        raise ModuleNotFoundError("No module named 'qdrant_client'", name="qdrant_client")

    monkeypatch.setattr("extensions.rag.engines.importlib.import_module", raise_missing)
    with pytest.raises(RAGDependencyError) as exc_info:
        QdrantDenseRetriever()
    assert "uv sync --extra rag" in str(exc_info.value)


@pytest.mark.asyncio
async def test_loader_loads_rag_and_gracefully_skips_missing_qdrant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. 默认纯 Python memory 模式零重依赖直接加载并注册 search_knowledge_base
    monkeypatch.setenv("RAG_BACKEND", "memory")
    reg = ToolRegistry()
    manager = load_enabled_extensions(Settings(enabled_extensions="rag"), reg)
    assert manager.loaded_names == ["rag"]
    assert isinstance(manager.context.metadata.get("rag_pipeline"), HybridRAGPipeline)
    assert {t["name"] for t in reg.list_tools()} == {"search_knowledge_base"}

    await manager.startup()
    await manager.shutdown()
    assert reg.list_tools() == []

    # 2. 切到 qdrant 后端但未安装 qdrant_client 时，loader 安全降级不崩溃
    monkeypatch.setenv("RAG_BACKEND", "qdrant")
    monkeypatch.setattr(
        "extensions.rag.engines.importlib.import_module",
        lambda name: (_ for _ in ()).throw(
            ModuleNotFoundError("No module named 'qdrant_client'", name="qdrant_client")
        ),
    )
    reg2 = ToolRegistry()
    manager2 = load_enabled_extensions(Settings(enabled_extensions="rag"), reg2)
    results = manager2.get_results()
    assert len(results) == 1
    assert results[0].status == "skipped_missing_dependency"
    assert "uv sync --extra rag" in results[0].message
