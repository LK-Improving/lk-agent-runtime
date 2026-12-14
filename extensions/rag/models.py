from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from core.context import RuntimeContext


class RAGDependencyError(ModuleNotFoundError):
    """启用真实向量库后端但缺少可选依赖时抛出，提示执行 `uv sync --extra rag`。"""

    def __init__(self, missing_module: str = "qdrant_client") -> None:
        super().__init__(
            f"缺少可选依赖 '{missing_module}'，请执行 `uv sync --extra rag` 安装 RAG 向量检索依赖。",
            name=missing_module,
        )


class RAGConfig(BaseModel):
    """extensions/rag 独立配置（按需从环境变量读取，裁剪目录不污染 config/settings.py）。"""

    backend: Literal["memory", "qdrant"] = Field(default="memory")
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_collection: str = Field(default="agent_knowledge_base")
    embedding_dims: int = Field(default=128, ge=16, le=4096)
    rrf_k: int = Field(default=60, ge=1, le=200)
    bm25_weight: float = Field(default=1.0, ge=0.0)
    vector_weight: float = Field(default=1.0, ge=0.0)
    rerank_enabled: bool = Field(default=False)
    default_top_k: int = Field(default=5, ge=1, le=20)
    hard_max_top_k: int = Field(default=10, ge=1, le=50)
    max_snippet_chars: int = Field(default=500, ge=50, le=4000)
    max_total_chars: int = Field(default=3000, ge=200, le=20000)

    @classmethod
    def from_env(cls) -> RAGConfig:
        raw_backend = os.getenv("RAG_BACKEND", "memory").strip().lower()
        backend: Literal["memory", "qdrant"] = "qdrant" if raw_backend == "qdrant" else "memory"
        rerank_raw = os.getenv("RAG_RERANK_ENABLED", "false").strip().lower()
        rerank_enabled = rerank_raw in {"1", "true", "yes", "on"}
        return cls(
            backend=backend,
            qdrant_url=os.getenv("RAG_QDRANT_URL", "http://localhost:6333"),
            qdrant_collection=os.getenv("RAG_QDRANT_COLLECTION", "agent_knowledge_base"),
            rerank_enabled=rerank_enabled,
            default_top_k=int(os.getenv("RAG_DEFAULT_TOP_K", "5")),
            hard_max_top_k=int(os.getenv("RAG_HARD_MAX_TOP_K", "10")),
            max_snippet_chars=int(os.getenv("RAG_MAX_SNIPPET_CHARS", "500")),
            max_total_chars=int(os.getenv("RAG_MAX_TOTAL_CHARS", "3000")),
        )


class KnowledgeChunk(BaseModel):
    """知识库切分文档块（强制携带 tenant_id 与 allowed_roles 元数据用于检索期权限隔离）。"""

    doc_id: str = Field(..., min_length=1)
    chunk_id: str = Field(default="")
    tenant_id: str = Field(..., min_length=1)
    allowed_roles: list[str] = Field(
        default_factory=list,
        description="允许检索的角色列表；留空或含 '*' 表示同租户内所有角色可见",
    )
    title: str = ""
    content: str = Field(..., min_length=1)
    source: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tenant_id", mode="before")
    @classmethod
    def _validate_tenant_id(cls, v: Any) -> str:
        cleaned = str(v or "").strip()
        if not cleaned:
            raise ValueError("KnowledgeChunk.tenant_id 不能为空，严禁写入无租户归属文档。")
        return cleaned

    @field_validator("allowed_roles", mode="before")
    @classmethod
    def _normalize_roles(cls, v: Any) -> list[str]:
        if v is None:
            return []
        items = v.split(",") if isinstance(v, str) else list(v)
        return [str(r).strip().lower() for r in items if str(r).strip()]

    def model_post_init(self, __context: Any) -> None:
        if not self.chunk_id:
            self.chunk_id = f"{self.doc_id}#0"

    def is_accessible_by(self, ctx: RuntimeContext) -> bool:
        """铁律：严格先校验 tenant_id（哪怕 admin 也禁止跨租户），再校验 allowed_roles。"""
        if self.tenant_id != ctx.tenant_id:
            return False
        return ctx.has_any_role(self.allowed_roles)


class RetrievalHit(BaseModel):
    """单条检索命中结果（含来源引用 doc_id / score / snippet）。"""

    doc_id: str
    chunk_id: str
    title: str = ""
    source: str = ""
    score: float
    snippet: str
    tenant_id: str
    allowed_roles: list[str] = Field(default_factory=list)
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_citation_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "title": self.title,
            "source": self.source,
            "score": round(self.score, 6),
            "snippet": self.snippet,
        }


class SearchResult(BaseModel):
    """结构化知识库检索响应（含截断标识与字数统计）。"""

    query: str
    count: int
    top_k_applied: int
    reranked: bool = False
    truncated: bool = False
    total_chars: int = 0
    max_total_chars: int = 3000
    hits: list[RetrievalHit] = Field(default_factory=list)

    def to_tool_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "query": self.query,
            "count": self.count,
            "top_k_applied": self.top_k_applied,
            "reranked": self.reranked,
            "truncated": self.truncated,
            "total_chars": self.total_chars,
            "max_total_chars": self.max_total_chars,
            "results": [h.to_citation_dict() for h in self.hits],
        }
