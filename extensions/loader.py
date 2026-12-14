from __future__ import annotations

import importlib
import inspect
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from config.settings import Settings
    from core.observability import Tracer
    from core.prompts import PromptManager
    from core.registry import ToolRegistry

logger = logging.getLogger("agent.extensions")

VALID_EXTENSION_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

ExtensionStatus = Literal[
    "loaded",
    "skipped_missing",
    "skipped_missing_dependency",
    "skipped_invalid",
    "failed",
]


@dataclass
class ExtensionContext:
    """传递给每个扩展插件 setup/startup/shutdown 的统一受控上下文。"""

    settings: Settings
    registry: ToolRegistry
    prompts: PromptManager | None = None
    tracer: Tracer | None = None
    before_run_hooks: list[Any] = field(default_factory=list)
    after_run_hooks: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_before_run_hook(self, hook: Any) -> None:
        if hook not in self.before_run_hooks:
            self.before_run_hooks.append(hook)

    def remove_before_run_hook(self, hook: Any) -> None:
        if hook in self.before_run_hooks:
            self.before_run_hooks.remove(hook)

    def add_after_run_hook(self, hook: Any) -> None:
        if hook not in self.after_run_hooks:
            self.after_run_hooks.append(hook)

    def remove_after_run_hook(self, hook: Any) -> None:
        if hook in self.after_run_hooks:
            self.after_run_hooks.remove(hook)


class ExtensionLoadResult(BaseModel):
    """单个扩展插件的加载审计结果。"""

    name: str
    status: ExtensionStatus
    version: str | None = None
    registered_tools: list[str] = Field(default_factory=list)
    message: str = ""
    error: str | None = None


class ExtensionManager:
    """按 ENABLED_EXTENSIONS 动态加载/启动/关闭扩展插件。

    隔离保证：
    1. 仅按需通过 importlib.import_module("extensions.<name>") 延迟加载，core/ 不感知扩展存在。
    2. 子目录被裁剪删除时返回 skipped_missing，绝不抛出未捕获 ImportError。
    3. 缺少可选重依赖（如 mcp/qdrant_client/pypdf/redis）时返回 skipped_missing_dependency，
       并提示 `uv sync --extra <name>`，不阻断主服务启动。
    """

    def __init__(
        self,
        context: ExtensionContext,
        *,
        package_prefix: str = "extensions",
    ) -> None:
        self.context = context
        self.package_prefix = package_prefix
        self._modules: dict[str, ModuleType] = {}
        self._load_order: list[str] = []
        self._results: list[ExtensionLoadResult] = []
        self._started: bool = False

    @property
    def loaded_names(self) -> list[str]:
        return list(self._load_order)

    def get_results(self) -> list[ExtensionLoadResult]:
        return list(self._results)

    def summary(self) -> list[dict[str, Any]]:
        return [r.model_dump() for r in self._results]

    def _snapshot_tool_names(self) -> set[str]:
        return {item["name"] for item in self.context.registry.list_tools()}

    def load(
        self,
        names: Sequence[str] | None = None,
        *,
        strict: bool = False,
    ) -> list[ExtensionLoadResult]:
        target_names = (
            list(names) if names is not None else list(self.context.settings.enabled_extensions_list)
        )
        batch_results: list[ExtensionLoadResult] = []

        for raw_name in target_names:
            ext_name = raw_name.strip().lower()
            if not ext_name:
                continue

            if ext_name in self._modules:
                continue

            if not VALID_EXTENSION_NAME_RE.match(ext_name):
                res = ExtensionLoadResult(
                    name=ext_name,
                    status="skipped_invalid",
                    message=f"扩展名称 '{ext_name}' 非法（仅允许小写字母、数字和下划线），已拒绝加载。",
                    error="INVALID_EXTENSION_NAME",
                )
                logger.warning(res.message)
                self._results.append(res)
                batch_results.append(res)
                if strict:
                    raise ValueError(res.message)
                continue

            module_path = f"{self.package_prefix}.{ext_name}"
            tools_before = self._snapshot_tool_names()

            try:
                module = importlib.import_module(module_path)
            except ModuleNotFoundError as exc:
                missing_mod = exc.name or ""
                is_extension_absent = missing_mod in {
                    module_path,
                    self.package_prefix,
                } or missing_mod.startswith(f"{module_path}.")

                if is_extension_absent:
                    res = ExtensionLoadResult(
                        name=ext_name,
                        status="skipped_missing",
                        message=(
                            f"扩展 '{ext_name}' 目录不存在（可能已通过 Makefile 裁剪），已安全跳过。"
                        ),
                        error=str(exc),
                    )
                    logger.warning(res.message)
                else:
                    res = ExtensionLoadResult(
                        name=ext_name,
                        status="skipped_missing_dependency",
                        message=(
                            f"扩展 '{ext_name}' 缺少可选依赖 '{missing_mod}'，"
                            f"请执行 `uv sync --extra {ext_name}` 后重试；当前已安全降级跳过。"
                        ),
                        error=str(exc),
                    )
                    logger.warning(res.message)
                self._results.append(res)
                batch_results.append(res)
                if strict:
                    raise
                continue
            except Exception as exc:
                res = ExtensionLoadResult(
                    name=ext_name,
                    status="failed",
                    message=f"导入扩展 '{ext_name}' 失败: {type(exc).__name__}: {exc}",
                    error=f"{type(exc).__name__}: {exc}",
                )
                logger.error(res.message)
                self._results.append(res)
                batch_results.append(res)
                if strict:
                    raise
                continue

            setup_fn = getattr(module, "setup", None)
            if not callable(setup_fn):
                res = ExtensionLoadResult(
                    name=ext_name,
                    status="failed",
                    message=f"扩展 '{ext_name}' 缺少可调用入口函数 `setup(ext_ctx)`。",
                    error="MISSING_SETUP_HOOK",
                )
                logger.error(res.message)
                self._results.append(res)
                batch_results.append(res)
                if strict:
                    raise RuntimeError(res.message)
                continue

            try:
                setup_fn(self.context)
            except ModuleNotFoundError as exc:
                missing_mod = exc.name or "unknown"
                res = ExtensionLoadResult(
                    name=ext_name,
                    status="skipped_missing_dependency",
                    message=(
                        f"扩展 '{ext_name}' 初始化缺少可选依赖 '{missing_mod}'，"
                        f"请执行 `uv sync --extra {ext_name}`；当前已安全跳过。"
                    ),
                    error=str(exc),
                )
                logger.warning(res.message)
                self._results.append(res)
                batch_results.append(res)
                if strict:
                    raise
                continue
            except Exception as exc:
                res = ExtensionLoadResult(
                    name=ext_name,
                    status="failed",
                    message=f"扩展 '{ext_name}' 执行 setup() 失败: {type(exc).__name__}: {exc}",
                    error=f"{type(exc).__name__}: {exc}",
                )
                logger.error(res.message)
                self._results.append(res)
                batch_results.append(res)
                if strict:
                    raise
                continue

            tools_after = self._snapshot_tool_names()
            added_tools = sorted(tools_after - tools_before)
            version = str(getattr(module, "EXTENSION_VERSION", "0.1.0"))

            self._modules[ext_name] = module
            self._load_order.append(ext_name)
            res = ExtensionLoadResult(
                name=ext_name,
                status="loaded",
                version=version,
                registered_tools=added_tools,
                message=f"扩展 '{ext_name}@v{version}' 加载成功（新增工具 {len(added_tools)} 个）。",
            )
            logger.info(res.message)
            self._results.append(res)
            batch_results.append(res)

        return batch_results

    async def startup(self, *, strict: bool = False) -> None:
        """依次触发已加载扩展的可选异步 startup(ext_ctx) 生命周期钩子。"""
        if self._started:
            return
        for ext_name in self._load_order:
            module = self._modules[ext_name]
            startup_fn = getattr(module, "startup", None)
            if not callable(startup_fn):
                continue
            try:
                maybe = startup_fn(self.context)
                if inspect.isawaitable(maybe):
                    await maybe
            except Exception as exc:
                logger.error("扩展 '%s' startup() 执行失败: %s", ext_name, exc)
                if strict:
                    raise
        self._started = True

    async def shutdown(self) -> None:
        """按加载逆序触发已加载扩展的可选异步 shutdown(ext_ctx) 生命周期钩子。"""
        for ext_name in reversed(self._load_order):
            module = self._modules[ext_name]
            shutdown_fn = getattr(module, "shutdown", None)
            if not callable(shutdown_fn):
                continue
            try:
                maybe = shutdown_fn(self.context)
                if inspect.isawaitable(maybe):
                    await maybe
            except Exception as exc:
                logger.warning("扩展 '%s' shutdown() 清理异常（已忽略）: %s", ext_name, exc)
        self._started = False


def load_enabled_extensions(
    settings: Settings,
    registry: ToolRegistry,
    *,
    prompts: PromptManager | None = None,
    tracer: Tracer | None = None,
    names: Sequence[str] | None = None,
    strict: bool = False,
) -> ExtensionManager:
    """便捷入口：根据 ENABLED_EXTENSIONS（或显式 names）构造并加载扩展管理器。"""
    ext_ctx = ExtensionContext(
        settings=settings,
        registry=registry,
        prompts=prompts,
        tracer=tracer,
    )
    manager = ExtensionManager(ext_ctx)
    manager.load(names=names, strict=strict)
    return manager
