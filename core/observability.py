from __future__ import annotations

import asyncio
import importlib
import json
import logging
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from core.events import AgentEvent, EventType

if TYPE_CHECKING:
    from config.settings import Settings

SpanKind = Literal["run", "node", "llm", "tool", "approval", "http"]
SpanStatus = Literal["ok", "error", "interrupted"]

OBSERVABILITY_LOGGER_NAME = "agent.observability"
logger = logging.getLogger(OBSERVABILITY_LOGGER_NAME)


def setup_logging(level: str = "INFO") -> None:
    """初始化简洁的本地结构化日志（零第三方依赖，可重复调用）。"""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    obs_logger = logging.getLogger(OBSERVABILITY_LOGGER_NAME)
    obs_logger.setLevel(numeric_level)
    if not obs_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        obs_logger.addHandler(handler)
        obs_logger.propagate = False


class TraceSpan(BaseModel):
    """单次追踪跨度（Span）模型。"""

    span_id: str = Field(default_factory=lambda: f"sp_{uuid.uuid4().hex[:12]}")
    trace_id: str
    parent_span_id: str | None = None
    session_id: str = ""
    name: str
    kind: SpanKind = "node"
    status: SpanStatus = "ok"
    start_time: float = Field(default_factory=time.time)
    end_time: float | None = None
    duration_ms: float | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None

    def finish(self, *, status: SpanStatus | None = None, error: str | None = None) -> None:
        self.end_time = time.time()
        self.duration_ms = round((self.end_time - self.start_time) * 1000.0, 2)
        if status is not None:
            self.status = status
        if error is not None:
            self.error = error


class BaseSpanExporter(ABC):
    """可插拔 Span/事件导出器抽象。"""

    backend_name: str = "base"

    @abstractmethod
    def export_span(self, span: TraceSpan) -> None:
        """输出已结束的 Span。"""

    @abstractmethod
    def export_event(self, event: AgentEvent) -> None:
        """记录关键审计事件。"""

    def close(self) -> None:  # noqa: B027
        """释放导出器资源（默认无操作，子类按需覆写）。"""


class LocalLogExporter(BaseSpanExporter):
    """零依赖本地结构化日志导出器（TRACING_ENABLED=false 时的默认退化实现）。"""

    backend_name: str = "local_log"

    def __init__(self, target_logger: logging.Logger | None = None) -> None:
        self._logger = target_logger or logger

    def export_span(self, span: TraceSpan) -> None:
        payload = {
            "record": "span",
            "trace_id": span.trace_id,
            "span_id": span.span_id,
            "parent_span_id": span.parent_span_id,
            "session_id": span.session_id,
            "kind": span.kind,
            "name": span.name,
            "status": span.status,
            "duration_ms": span.duration_ms,
            "attributes": span.attributes,
        }
        if span.error:
            payload["error"] = span.error
        line = json.dumps(payload, ensure_ascii=False, default=str)
        if span.status == "error":
            self._logger.error(line)
        elif span.status == "interrupted":
            self._logger.warning(line)
        else:
            self._logger.info(line)

    def export_event(self, event: AgentEvent) -> None:
        # 避免高频 text_delta 刷屏，仅记录生命周期、工具、安全、审批与熔断关键事件
        if event.type == EventType.TEXT_DELTA:
            return
        payload = {
            "record": "event",
            "event": event.type.value,
            "trace_id": event.trace_id,
            "session_id": event.session_id,
            "node": event.node,
            "data": event.data,
        }
        line = json.dumps(payload, ensure_ascii=False, default=str)
        if event.type in {EventType.ERROR}:
            self._logger.error(line)
        elif event.type in {
            EventType.PERMISSION_DENIED,
            EventType.MAX_STEPS_FALLBACK,
            EventType.APPROVAL_REQUIRED,
            EventType.RUN_PAUSED,
        }:
            self._logger.warning(line)
        else:
            self._logger.info(line)


class JsonlFileExporter(BaseSpanExporter):
    """零依赖本地 JSONL 文件追踪导出器（TRACING_ENABLED=true 且 backend=jsonl 时使用）。"""

    backend_name: str = "jsonl"

    def __init__(self, log_file: Path | str) -> None:
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._local_mirror = LocalLogExporter()

    def _append_record(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, self.log_file.open("a", encoding="utf-8") as fp:
            fp.write(line + "\n")

    def export_span(self, span: TraceSpan) -> None:
        self._append_record({"record": "span", **span.model_dump()})
        self._local_mirror.export_span(span)

    def export_event(self, event: AgentEvent) -> None:
        if event.type == EventType.TEXT_DELTA:
            return
        self._append_record(
            {
                "record": "event",
                "event": event.type.value,
                "trace_id": event.trace_id,
                "session_id": event.session_id,
                "node": event.node,
                "timestamp": event.timestamp,
                "data": event.data,
            }
        )
        self._local_mirror.export_event(event)


def _try_build_optional_backend(
    backend: str,
    *,
    tracing_log_file: Path | str,
) -> tuple[BaseSpanExporter, bool]:
    """按需探测外部追踪 SDK；若未安装则安全降级为 LocalLogExporter，绝不引发 ImportError。"""
    normalized = backend.strip().lower()
    if normalized == "jsonl":
        return JsonlFileExporter(tracing_log_file), False

    if normalized == "otel":
        try:
            importlib.import_module("opentelemetry.sdk.trace")
        except ImportError:
            logger.warning(
                "TRACING_BACKEND=otel 但未安装可选依赖 `opentelemetry-sdk`（可执行 `uv sync --extra tracing`），"
                "已自动降级为本地日志 LocalLogExporter。"
            )
            return LocalLogExporter(), True
        # 已安装 SDK 时预留 OTel Bridge 扩展位，同时保留本地日志镜像确保可观测性不中断
        logger.info("检测到 opentelemetry-sdk，当前使用本地日志镜像模式（可在 Phase 3 接入 OTLP Exporter）。")
        return LocalLogExporter(), False

    if normalized == "langfuse":
        try:
            importlib.import_module("langfuse")
        except ImportError:
            logger.warning(
                "TRACING_BACKEND=langfuse 但未安装可选依赖 `langfuse`，已自动降级为本地日志 LocalLogExporter。"
            )
            return LocalLogExporter(), True
        logger.info("检测到 langfuse SDK，当前使用本地日志镜像模式。")
        return LocalLogExporter(), False

    logger.warning(
        "未知的 TRACING_BACKEND=%r，已自动降级为本地日志 LocalLogExporter。",
        backend,
    )
    return LocalLogExporter(), True


class Tracer:
    """零依赖可降级追踪门面：TRACING_ENABLED=false 时自动退化为本地结构化日志。"""

    def __init__(
        self,
        *,
        enabled: bool = False,
        backend: str = "jsonl",
        log_file: Path | str = "logs/traces.jsonl",
        exporter: BaseSpanExporter | None = None,
        log_level: str = "INFO",
    ) -> None:
        setup_logging(log_level)
        self.enabled = enabled
        self.configured_backend = backend

        if exporter is not None:
            self._exporter = exporter
            self.degraded = not enabled
        elif not enabled:
            # 核心约束：TRACING_ENABLED=false 退化为纯本地日志，零外部文件/网络依赖
            self._exporter = LocalLogExporter()
            self.degraded = True
        else:
            self._exporter, self.degraded = _try_build_optional_backend(
                backend,
                tracing_log_file=log_file,
            )

    @property
    def effective_backend(self) -> str:
        return self._exporter.backend_name

    @classmethod
    def from_settings(cls, settings: Settings) -> Tracer:
        return cls(
            enabled=settings.tracing_enabled,
            backend=settings.tracing_backend,
            log_file=settings.tracing_log_path,
            log_level=settings.log_level,
        )

    @asynccontextmanager
    async def span(
        self,
        name: str,
        *,
        kind: SpanKind = "node",
        trace_id: str,
        session_id: str = "",
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> AsyncIterator[TraceSpan]:
        span_obj = TraceSpan(
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            session_id=session_id,
            name=name,
            kind=kind,
            attributes=dict(attributes or {}),
        )
        try:
            yield span_obj
        except asyncio.CancelledError:
            span_obj.finish(status="interrupted", error="CancelledError")
            self._safe_export_span(span_obj)
            raise
        except Exception as exc:
            span_obj.finish(status="error", error=f"{type(exc).__name__}: {exc}")
            self._safe_export_span(span_obj)
            raise
        else:
            if span_obj.end_time is None:
                span_obj.finish()
            self._safe_export_span(span_obj)

    def record_event(self, event: AgentEvent) -> None:
        try:
            self._exporter.export_event(event)
        except Exception as exc:
            logger.debug("记录追踪事件失败（已忽略，不影响主链路）: %s", exc)

    def _safe_export_span(self, span: TraceSpan) -> None:
        try:
            self._exporter.export_span(span)
        except Exception as exc:
            logger.debug("导出追踪 Span 失败（已忽略，不影响主链路）: %s", exc)

    def close(self) -> None:
        self._exporter.close()


def create_tracer(settings: Settings) -> Tracer:
    return Tracer.from_settings(settings)
