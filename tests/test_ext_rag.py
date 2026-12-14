from __future__ import annotations

import json
import types
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from config.settings import Settings
from core.context import RuntimeContext
from core.registry import ToolRegistry
from extensions.loader import load_enabled_extensions
from extensions.rag import (
    BaseDenseRetriever,
    BaseReranker,
    HybridRAGPipeline,
    InMemoryVectorRetriever,
    KnowledgeChunk,
    LexicalOverlapReranker,
    PurePythonBM25Retriever,
    QdrantRetriever,
    RAGConfig,
    RAGDependencyError,
    RetrievalHit,
    create_rag_pipeline,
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


def test_rag_config_qdrant_validation_and_env_parsing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. 远程 URL + API Key 模式
    monkeypatch.setenv("RAG_BACKEND", "qdrant")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "secret-token")
    monkeypatch.delenv("QDRANT_PATH", raising=False)
    monkeypatch.setenv("QDRANT_COLLECTION", "kb_prod")

    cfg_remote = RAGConfig.from_env()
    assert cfg_remote.backend == "qdrant"
    assert cfg_remote.qdrant_mode == "remote_url"
    assert cfg_remote.qdrant_url == "http://qdrant:6333"
    assert cfg_remote.qdrant_api_key == "secret-token"
    assert cfg_remote.qdrant_collection == "kb_prod"

    # 2. 本地嵌入式文件模式（QDRANT_PATH）
    local_dir = tmp_path / "embedded_qdrant"
    monkeypatch.setenv("QDRANT_PATH", str(local_dir))
    cfg_local = RAGConfig.from_env()
    assert cfg_local.qdrant_mode == "local_path"
    assert cfg_local.resolved_qdrant_path == local_dir.resolve()

    # 3. URL 与 PATH 同时为空时校验失败
    with pytest.raises(ValidationError):
        RAGConfig(backend="qdrant", qdrant_url="", qdrant_path="")

    # 4. 非法 Collection 名称校验失败
    with pytest.raises(ValidationError):
        RAGConfig(backend="qdrant", qdrant_collection="bad/collection name")


def _build_fake_qdrant_modules() -> tuple[types.ModuleType, types.ModuleType, list[Any]]:
    """构造零依赖 Mock qdrant_client 与 models 模块，验证 Filter/索引/双模式客户端。"""

    @dataclass
    class VectorParams:
        size: int
        distance: str

    @dataclass
    class MatchValue:
        value: Any

    @dataclass
    class MatchAny:
        any: list[Any]

    @dataclass
    class FieldCondition:
        key: str
        match: Any

    @dataclass
    class Filter:
        must: list[FieldCondition]

    @dataclass
    class FilterSelector:
        filter: Filter

    @dataclass
    class PointStruct:
        id: str
        vector: list[float]
        payload: dict[str, Any]

    @dataclass
    class ScoredPoint:
        id: str
        score: float
        payload: dict[str, Any]

    class Distance:
        COSINE = "Cosine"

    class PayloadSchemaType:
        KEYWORD = "keyword"

    created_clients: list[Any] = []

    class FakeQdrantClient:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs
            self.collections: dict[str, list[PointStruct]] = {}
            self.create_collection_calls: list[dict[str, Any]] = []
            self.payload_index_calls: list[tuple[str, str, Any]] = []
            self.last_query_filter: Filter | None = None
            self.last_delete_filter: Filter | None = None
            self.closed = False
            created_clients.append(self)

        def collection_exists(self, collection_name: str) -> bool:
            return collection_name in self.collections

        def create_collection(self, *, collection_name: str, vectors_config: Any) -> None:
            self.create_collection_calls.append(
                {"collection_name": collection_name, "vectors_config": vectors_config}
            )
            self.collections[collection_name] = []

        def create_payload_index(
            self,
            *,
            collection_name: str,
            field_name: str,
            field_schema: Any,
        ) -> None:
            self.payload_index_calls.append((collection_name, field_name, field_schema))

        def upsert(self, *, collection_name: str, points: list[PointStruct]) -> None:
            self.collections.setdefault(collection_name, []).extend(points)

        def query_points(
            self,
            *,
            collection_name: str,
            query: list[float],
            query_filter: Filter,
            limit: int,
        ) -> Any:
            self.last_query_filter = query_filter
            # 在 Mock 客户端内真实执行 Filter 匹配，验证严格租户与角色隔离
            matched: list[ScoredPoint] = []
            for pt in self.collections.get(collection_name, []):
                ok = True
                for cond in query_filter.must:
                    val = pt.payload.get(cond.key)
                    if isinstance(cond.match, MatchValue):
                        if val != cond.match.value:
                            ok = False
                    elif isinstance(cond.match, MatchAny):
                        val_list = val if isinstance(val, list) else [val]
                        if not any(v in cond.match.any for v in val_list):
                            ok = False
                if ok:
                    score = sum(a * b for a, b in zip(query, pt.vector, strict=False))
                    matched.append(ScoredPoint(id=pt.id, score=score, payload=pt.payload))
            matched.sort(key=lambda p: p.score, reverse=True)
            return types.SimpleNamespace(points=matched[:limit])

        def delete(self, *, collection_name: str, points_selector: FilterSelector) -> None:
            self.last_delete_filter = points_selector.filter

        def close(self) -> None:
            self.closed = True

    qdrant_mod = types.ModuleType("qdrant_client")
    qdrant_mod.QdrantClient = FakeQdrantClient  # type: ignore[attr-defined]

    models_mod = types.ModuleType("qdrant_client.models")
    models_mod.VectorParams = VectorParams  # type: ignore[attr-defined]
    models_mod.Distance = Distance  # type: ignore[attr-defined]
    models_mod.PayloadSchemaType = PayloadSchemaType  # type: ignore[attr-defined]
    models_mod.MatchValue = MatchValue  # type: ignore[attr-defined]
    models_mod.MatchAny = MatchAny  # type: ignore[attr-defined]
    models_mod.FieldCondition = FieldCondition  # type: ignore[attr-defined]
    models_mod.Filter = Filter  # type: ignore[attr-defined]
    models_mod.FilterSelector = FilterSelector  # type: ignore[attr-defined]
    models_mod.PointStruct = PointStruct  # type: ignore[attr-defined]
    return qdrant_mod, models_mod, created_clients


def test_qdrant_retriever_idempotent_init_dual_modes_and_strict_filter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    qdrant_mod, models_mod, created_clients = _build_fake_qdrant_modules()
    fake_imports = {
        "qdrant_client": qdrant_mod,
        "qdrant_client.models": models_mod,
    }
    monkeypatch.setattr(
        "extensions.rag.engines.importlib.import_module",
        lambda name: fake_imports[name],
    )

    # 1. 远程 URL + API Key 模式初始化与幂等建表/建索引
    remote_cfg = RAGConfig(
        backend="qdrant",
        qdrant_url="http://qdrant:6333",
        qdrant_api_key="api-key-123",
        qdrant_collection="kb_main",
        embedding_dims=64,
    )
    retriever = QdrantRetriever.from_config(remote_cfg)
    client = created_clients[-1]

    assert retriever.mode == "remote_url"
    assert client.init_kwargs == {"url": "http://qdrant:6333", "api_key": "api-key-123"}
    assert len(client.create_collection_calls) == 1
    assert client.payload_index_calls == [
        ("kb_main", "tenant_id", "keyword"),
        ("kb_main", "allowed_roles", "keyword"),
    ]

    # 再次调用 ensure_collection_and_indexes 幂等：绝不重复建表
    retriever.ensure_collection_and_indexes()
    assert len(client.create_collection_calls) == 1

    # 2. 校验 Filter 构造必须同时强制约束 tenant_id 与 allowed_roles
    ctx_a = RuntimeContext(user_id="alice", roles=("user", "analyst"), tenant_id="tenant_a")
    flt = retriever.build_search_filter(ctx_a)
    assert len(flt.must) == 2
    assert flt.must[0].key == "tenant_id"
    assert flt.must[0].match.value == "tenant_a"
    assert flt.must[1].key == "allowed_roles"
    assert flt.must[1].match.any == ["*", "user", "analyst"]

    # 3. 与 HybridRAGPipeline 联合执行写入、RRF 检索与跨租户/越权隔离
    pipeline = HybridRAGPipeline(
        sparse_retriever=PurePythonBM25Retriever(),
        dense_retriever=retriever,
        reranker=LexicalOverlapReranker(),
        config=remote_cfg,
    )
    _seed_sample_chunks(pipeline)

    res_user = pipeline.search("退款", ctx_a, top_k=5)
    assert {h.doc_id for h in res_user.hits} == {"doc_public_refund", "doc_user_sla"}
    assert client.last_query_filter is not None
    assert client.last_query_filter.must[0].match.value == "tenant_a"

    # 删除文档同样带 tenant_id 过滤
    pipeline.delete_document("tenant_a", "doc_user_sla")
    assert client.last_delete_filter is not None
    assert client.last_delete_filter.must[0].match.value == "tenant_a"

    retriever.close()
    assert client.closed is True

    # 4. 本地嵌入式 QDRANT_PATH 模式：自动建目录并以 path 参数初始化客户端
    local_qdrant_dir = tmp_path / "local_qdrant_store"
    local_cfg = RAGConfig(
        backend="qdrant",
        qdrant_path=str(local_qdrant_dir),
        qdrant_collection="kb_local",
    )
    local_retriever = QdrantRetriever.from_config(local_cfg)
    local_client = created_clients[-1]
    assert local_retriever.mode == "local_path"
    assert local_qdrant_dir.is_dir()
    assert local_client.init_kwargs == {"path": str(local_qdrant_dir.resolve())}
    local_retriever.close()


def test_qdrant_retriever_raises_clear_dependency_error_and_supports_memory_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_missing(name: str):
        raise ModuleNotFoundError("No module named 'qdrant_client'", name="qdrant_client")

    monkeypatch.setattr("extensions.rag.engines.importlib.import_module", raise_missing)
    with pytest.raises(RAGDependencyError) as exc_info:
        QdrantRetriever()
    assert "uv sync --extra rag" in str(exc_info.value)

    # 开启 fallback_to_memory=True 时，优雅降级为纯 Python 内存检索且不崩溃
    degraded_pipeline = create_rag_pipeline(
        RAGConfig(backend="qdrant", fallback_to_memory=True)
    )
    assert isinstance(degraded_pipeline.dense_retriever, InMemoryVectorRetriever)
    _seed_sample_chunks(degraded_pipeline)
    ctx_guest = RuntimeContext(user_id="g1", roles=("guest",), tenant_id="tenant_a")
    assert [h.doc_id for h in degraded_pipeline.search("退款", ctx_guest).hits] == [
        "doc_public_refund"
    ]


@pytest.mark.asyncio
async def test_loader_loads_rag_and_gracefully_skips_missing_qdrant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. 默认纯 Python memory 模式零重依赖直接加载并注册 search_knowledge_base
    monkeypatch.setenv("RAG_BACKEND", "memory")
    monkeypatch.delenv("RAG_FALLBACK_TO_MEMORY", raising=False)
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
    monkeypatch.setenv("RAG_FALLBACK_TO_MEMORY", "false")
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
