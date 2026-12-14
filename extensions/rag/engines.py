from __future__ import annotations

import hashlib
import importlib
import logging
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.context import RuntimeContext
from extensions.rag.models import KnowledgeChunk, RAGConfig, RAGDependencyError, RetrievalHit

logger = logging.getLogger("agent.extensions.rag")


def tokenize_text(text: str) -> list[str]:
    """零依赖中英文混合分词：英文单词 + 中文单字/双字 bigram。"""
    lowered = text.lower()
    tokens: list[str] = re.findall(r"[a-z0-9_]+", lowered)
    for run in re.findall(r"[\u4e00-\u9fff]+", lowered):
        tokens.extend(list(run))
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])
    return tokens


# ============================================================================
# 底层抽象接口（支持平滑切换为 Qdrant / Milvus / BGE / OpenAI Embeddings / Cohere Rerank）
# ============================================================================
class BaseEmbeddingProvider(ABC):
    """文本向量化提供方抽象接口。"""

    @property
    @abstractmethod
    def dims(self) -> int:
        """向量维度。"""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """将单段文本编码为归一化稠密向量。"""


class BaseSparseRetriever(ABC):
    """稀疏关键词检索抽象（如 BM25 / Elasticsearch）。"""

    @abstractmethod
    def upsert(self, chunks: Sequence[KnowledgeChunk]) -> int:
        """写入或覆盖文档块索引。"""

    @abstractmethod
    def delete_by_doc_id(self, tenant_id: str, doc_id: str) -> int:
        """按租户与文档 ID 删除索引块。"""

    @abstractmethod
    def search(self, query: str, ctx: RuntimeContext, *, top_k: int = 10) -> list[RetrievalHit]:
        """强制按 ctx.tenant_id + ctx.roles 预过滤后执行稀疏检索。"""


class BaseDenseRetriever(ABC):
    """稠密向量检索抽象（默认纯 Python 内存实现；装了 --extra rag 后可切 Qdrant 等真实向量库）。"""

    @abstractmethod
    def upsert(self, chunks: Sequence[KnowledgeChunk]) -> int:
        """向量化并写入文档块。"""

    @abstractmethod
    def delete_by_doc_id(self, tenant_id: str, doc_id: str) -> int:
        """按租户与文档 ID 删除向量。"""

    @abstractmethod
    def search(self, query: str, ctx: RuntimeContext, *, top_k: int = 10) -> list[RetrievalHit]:
        """强制按 ctx.tenant_id + ctx.roles 预过滤后执行向量相似度检索。"""

    def close(self) -> None:  # noqa: B027
        """释放底层向量库连接或嵌入式文件锁（默认无操作）。"""


class BaseReranker(ABC):
    """可选精排器抽象（支持替换为 BGE-Reranker / Cohere / Jina API）。"""

    @abstractmethod
    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        *,
        top_k: int,
    ) -> list[RetrievalHit]:
        """对 RRF 融合后的候选集进行二次精排。"""


# ============================================================================
# 零重依赖纯 Python 轻量实现（默认引擎，不装 qdrant/pymilvus 即可直接跑通）
# ============================================================================
class HashingEmbeddingProvider(BaseEmbeddingProvider):
    """零依赖确定性特征哈希向量器（支持中英文词项 + 字符 3-gram，L2 归一化）。"""

    def __init__(self, dims: int = 128) -> None:
        self._dims = dims

    @property
    def dims(self) -> int:
        return self._dims

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dims
        features = tokenize_text(text)
        compact = re.sub(r"\s+", "", text.lower())
        if len(compact) >= 3:
            features.extend(compact[i : i + 3] for i in range(len(compact) - 2))

        if not features:
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


class PurePythonBM25Retriever(BaseSparseRetriever):
    """零依赖纯 Python Okapi BM25 检索器（强制在租户+角色授权子集上计算与召回）。"""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: dict[str, KnowledgeChunk] = {}
        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_tf: dict[str, Counter[str]] = {}

    def upsert(self, chunks: Sequence[KnowledgeChunk]) -> int:
        count = 0
        for chunk in chunks:
            tokens = tokenize_text(f"{chunk.title} {chunk.content}")
            self._chunks[chunk.chunk_id] = chunk
            self._doc_tokens[chunk.chunk_id] = tokens
            self._doc_tf[chunk.chunk_id] = Counter(tokens)
            count += 1
        return count

    def delete_by_doc_id(self, tenant_id: str, doc_id: str) -> int:
        targets = [
            cid
            for cid, ch in self._chunks.items()
            if ch.tenant_id == tenant_id and ch.doc_id == doc_id
        ]
        for cid in targets:
            self._chunks.pop(cid, None)
            self._doc_tokens.pop(cid, None)
            self._doc_tf.pop(cid, None)
        return len(targets)

    def search(self, query: str, ctx: RuntimeContext, *, top_k: int = 10) -> list[RetrievalHit]:
        query_terms = tokenize_text(query)
        if not query_terms:
            return []

        # 强制多租户与 RBAC 预过滤：仅在授权文档子集上统计 DF/AvgDL 并打分
        authorized_ids = [
            cid for cid, ch in self._chunks.items() if ch.is_accessible_by(ctx)
        ]
        n_docs = len(authorized_ids)
        if n_docs == 0:
            return []

        avgdl = sum(len(self._doc_tokens[cid]) for cid in authorized_ids) / max(1, n_docs)
        unique_q = set(query_terms)
        df: dict[str, int] = {
            term: sum(1 for cid in authorized_ids if self._doc_tf[cid].get(term, 0) > 0)
            for term in unique_q
        }

        scored: list[tuple[float, KnowledgeChunk]] = []
        for cid in authorized_ids:
            tf_map = self._doc_tf[cid]
            dl = len(self._doc_tokens[cid])
            score = 0.0
            for term in query_terms:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                term_df = df.get(term, 0)
                idf = math.log(((n_docs - term_df + 0.5) / (term_df + 0.5)) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, avgdl)))
                score += idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom))
            if score > 0.0:
                scored.append((score, self._chunks[cid]))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: list[RetrievalHit] = []
        for rank, (score, ch) in enumerate(scored[: max(0, top_k)], start=1):
            hits.append(
                RetrievalHit(
                    doc_id=ch.doc_id,
                    chunk_id=ch.chunk_id,
                    title=ch.title,
                    source=ch.source,
                    score=score,
                    snippet=ch.content,
                    tenant_id=ch.tenant_id,
                    allowed_roles=list(ch.allowed_roles),
                    bm25_rank=rank,
                    metadata=dict(ch.metadata),
                )
            )
        return hits


class InMemoryVectorRetriever(BaseDenseRetriever):
    """零依赖纯 Python 内存稠密向量检索器（预过滤 tenant_id + allowed_roles 后计算余弦相似度）。"""

    def __init__(self, embedder: BaseEmbeddingProvider | None = None) -> None:
        self.embedder = embedder or HashingEmbeddingProvider()
        self._chunks: dict[str, KnowledgeChunk] = {}
        self._vectors: dict[str, list[float]] = {}

    def upsert(self, chunks: Sequence[KnowledgeChunk]) -> int:
        count = 0
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = self.embedder.embed(f"{chunk.title}\n{chunk.content}")
            count += 1
        return count

    def delete_by_doc_id(self, tenant_id: str, doc_id: str) -> int:
        targets = [
            cid
            for cid, ch in self._chunks.items()
            if ch.tenant_id == tenant_id and ch.doc_id == doc_id
        ]
        for cid in targets:
            self._chunks.pop(cid, None)
            self._vectors.pop(cid, None)
        return len(targets)

    def search(self, query: str, ctx: RuntimeContext, *, top_k: int = 10) -> list[RetrievalHit]:
        q_vec = self.embedder.embed(query)
        if not any(q_vec):
            return []

        scored: list[tuple[float, KnowledgeChunk]] = []
        for cid, chunk in self._chunks.items():
            # 强制多租户与 RBAC 预过滤
            if not chunk.is_accessible_by(ctx):
                continue
            sim = _cosine_similarity(q_vec, self._vectors[cid])
            if sim > 0.0:
                scored.append((sim, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: list[RetrievalHit] = []
        for rank, (sim, ch) in enumerate(scored[: max(0, top_k)], start=1):
            hits.append(
                RetrievalHit(
                    doc_id=ch.doc_id,
                    chunk_id=ch.chunk_id,
                    title=ch.title,
                    source=ch.source,
                    score=sim,
                    snippet=ch.content,
                    tenant_id=ch.tenant_id,
                    allowed_roles=list(ch.allowed_roles),
                    vector_rank=rank,
                    metadata=dict(ch.metadata),
                )
            )
        return hits


class LexicalOverlapReranker(BaseReranker):
    """零依赖轻量精排器：结合精确短语命中、标题匹配、词项覆盖率与 RRF 基础分重排。"""

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        *,
        top_k: int,
    ) -> list[RetrievalHit]:
        q_clean = query.strip().lower()
        q_tokens = set(tokenize_text(q_clean))
        reranked: list[RetrievalHit] = []

        for hit in hits:
            title_l = hit.title.lower()
            snippet_l = hit.snippet.lower()
            doc_tokens = set(tokenize_text(f"{title_l} {snippet_l}"))

            coverage = len(q_tokens & doc_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            exact_phrase_bonus = 0.5 if q_clean and q_clean in snippet_l else 0.0
            title_bonus = 0.35 if q_clean and q_clean in title_l else 0.0
            combined = hit.score * 10.0 + coverage + exact_phrase_bonus + title_bonus

            reranked.append(
                hit.model_copy(
                    update={
                        "score": combined,
                        "rerank_score": combined,
                    }
                )
            )

        reranked.sort(key=lambda h: h.score, reverse=True)
        return reranked[: max(0, top_k)]


# ============================================================================
# 可选真实向量库适配器（仅在安装 `uv sync --extra rag` 且 RAG_BACKEND=qdrant 时延迟导入）
# ============================================================================
class QdrantRetriever(BaseDenseRetriever):
    """Qdrant 真实向量库检索器（支持远程 URL+API Key 与本地嵌入式 QDRANT_PATH 双模式）。

    设计要点：
    1. 延迟导入 `qdrant_client`，未安装 `--extra rag` 时抛出 `RAGDependencyError` 提示安装。
    2. 通过 `ensure_collection_and_indexes()` 幂等初始化 Collection 及 `tenant_id` /
       `allowed_roles` 的 KEYWORD Payload 索引，不侵入 Alembic 关系型迁移。
    3. 检索时在 Qdrant `Filter` 层强制按 `tenant_id` 与 `allowed_roles` 过滤，严禁跨租户或越权召回。
    """

    PAYLOAD_INDEX_FIELDS: tuple[str, ...] = ("tenant_id", "allowed_roles")

    def __init__(
        self,
        *,
        url: str | None = "http://localhost:6333",
        api_key: str | None = None,
        path: str | Path | None = None,
        collection_name: str = "agent_knowledge_base",
        embedder: BaseEmbeddingProvider | None = None,
    ) -> None:
        cleaned_path = str(path).strip() if path is not None else ""
        cleaned_url = (url or "").strip()
        if not cleaned_path and not cleaned_url:
            raise ValueError("QdrantRetriever 必须提供 url（远程模式）或 path（本地嵌入式模式）。")

        try:
            qdrant_mod = importlib.import_module("qdrant_client")
            models_mod = importlib.import_module("qdrant_client.models")
        except ModuleNotFoundError as exc:
            raise RAGDependencyError(exc.name or "qdrant_client") from exc

        self._models = models_mod
        self.collection_name = collection_name
        self.embedder = embedder or HashingEmbeddingProvider()
        self.mode: str = "local_path" if cleaned_path else "remote_url"

        if cleaned_path:
            local_dir = Path(cleaned_path)
            local_dir.mkdir(parents=True, exist_ok=True)
            self._client: Any = qdrant_mod.QdrantClient(path=str(local_dir))
        else:
            client_kwargs: dict[str, Any] = {"url": cleaned_url}
            if api_key and api_key.strip():
                client_kwargs["api_key"] = api_key.strip()
            self._client = qdrant_mod.QdrantClient(**client_kwargs)

        self.ensure_collection_and_indexes()

    @classmethod
    def from_config(
        cls,
        config: RAGConfig,
        *,
        embedder: BaseEmbeddingProvider | None = None,
    ) -> QdrantRetriever:
        resolved_path = config.resolved_qdrant_path
        return cls(
            url=None if resolved_path is not None else config.qdrant_url,
            api_key=config.qdrant_api_key or None,
            path=resolved_path,
            collection_name=config.qdrant_collection,
            embedder=embedder,
        )

    def ensure_collection_and_indexes(self) -> None:
        """幂等初始化 Qdrant Collection 与 tenant_id / allowed_roles KEYWORD Payload 索引。"""
        if not self._client.collection_exists(self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=self._models.VectorParams(
                    size=self.embedder.dims,
                    distance=self._models.Distance.COSINE,
                ),
            )

        if not hasattr(self._client, "create_payload_index"):
            return

        payload_schema = getattr(self._models, "PayloadSchemaType", None)
        keyword_schema = getattr(payload_schema, "KEYWORD", "keyword")
        for field_name in self.PAYLOAD_INDEX_FIELDS:
            try:
                self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=keyword_schema,
                )
            except NotImplementedError:
                logger.debug(
                    "当前 Qdrant 本地模式不支持显式 create_payload_index(%s)，已跳过。",
                    field_name,
                )
            except Exception as exc:
                # 若索引已存在则视为幂等成功，其他异常记录告警避免阻塞初始化
                if "already exists" not in str(exc).lower():
                    logger.warning(
                        "创建 Qdrant Payload 索引 '%s' 失败（已忽略，继续运行）: %s",
                        field_name,
                        exc,
                    )

    def build_search_filter(self, ctx: RuntimeContext) -> Any:
        """构造强制隔离 tenant_id 与 allowed_roles 的 Qdrant Filter 对象。"""
        tenant_id = ctx.tenant_id.strip()
        if not tenant_id:
            raise ValueError("RuntimeContext.tenant_id 不能为空，禁止无租户过滤检索 Qdrant。")

        allowed_role_values = ["*", *list(ctx.roles)]
        return self._models.Filter(
            must=[
                self._models.FieldCondition(
                    key="tenant_id",
                    match=self._models.MatchValue(value=tenant_id),
                ),
                self._models.FieldCondition(
                    key="allowed_roles",
                    match=self._models.MatchAny(any=allowed_role_values),
                ),
            ]
        )

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        digest = hashlib.md5(chunk_id.encode("utf-8"), usedforsecurity=False).hexdigest()
        return f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"

    def upsert(self, chunks: Sequence[KnowledgeChunk]) -> int:
        points = []
        for ch in chunks:
            roles_payload = list(ch.allowed_roles) if ch.allowed_roles else ["*"]
            points.append(
                self._models.PointStruct(
                    id=self._point_id(ch.chunk_id),
                    vector=self.embedder.embed(f"{ch.title}\n{ch.content}"),
                    payload={
                        "doc_id": ch.doc_id,
                        "chunk_id": ch.chunk_id,
                        "tenant_id": ch.tenant_id,
                        "allowed_roles": roles_payload,
                        "title": ch.title,
                        "content": ch.content,
                        "source": ch.source,
                        "metadata": ch.metadata,
                    },
                )
            )
        if points:
            self._client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def delete_by_doc_id(self, tenant_id: str, doc_id: str) -> int:
        flt = self._models.Filter(
            must=[
                self._models.FieldCondition(
                    key="tenant_id",
                    match=self._models.MatchValue(value=tenant_id),
                ),
                self._models.FieldCondition(
                    key="doc_id",
                    match=self._models.MatchValue(value=doc_id),
                ),
            ]
        )
        self._client.delete(
            collection_name=self.collection_name,
            points_selector=self._models.FilterSelector(filter=flt),
        )
        return 1

    def search(self, query: str, ctx: RuntimeContext, *, top_k: int = 10) -> list[RetrievalHit]:
        flt = self.build_search_filter(ctx)
        response = self._client.query_points(
            collection_name=self.collection_name,
            query=self.embedder.embed(query),
            query_filter=flt,
            limit=max(1, top_k),
        )
        hits: list[RetrievalHit] = []
        for rank, point in enumerate(getattr(response, "points", []), start=1):
            payload = dict(point.payload or {})
            hits.append(
                RetrievalHit(
                    doc_id=str(payload.get("doc_id", "")),
                    chunk_id=str(payload.get("chunk_id", "")),
                    title=str(payload.get("title", "")),
                    source=str(payload.get("source", "")),
                    score=float(point.score or 0.0),
                    snippet=str(payload.get("content", "")),
                    tenant_id=str(payload.get("tenant_id", "")),
                    allowed_roles=list(payload.get("allowed_roles", [])),
                    vector_rank=rank,
                    metadata=dict(payload.get("metadata", {})),
                )
            )
        return hits

    def close(self) -> None:
        if hasattr(self._client, "close"):
            self._client.close()


# 向后兼容别名
QdrantDenseRetriever = QdrantRetriever
