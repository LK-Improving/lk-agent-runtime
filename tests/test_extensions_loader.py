from __future__ import annotations

import subprocess
import sys
import types

import pytest

from config.settings import Settings
from core.registry import ToolRegistry
from extensions.loader import ExtensionContext, ExtensionManager, load_enabled_extensions


def test_empty_enabled_extensions_loads_nothing() -> None:
    settings = Settings(enabled_extensions="")
    reg = ToolRegistry()
    manager = load_enabled_extensions(settings, reg)

    assert manager.loaded_names == []
    assert manager.get_results() == []
    assert reg.list_tools() == []


def test_missing_pruned_extension_skips_safely() -> None:
    settings = Settings(enabled_extensions="nonexistent_pruned_plugin")
    reg = ToolRegistry()
    manager = load_enabled_extensions(settings, reg)

    results = manager.get_results()
    assert len(results) == 1
    assert results[0].name == "nonexistent_pruned_plugin"
    assert results[0].status == "skipped_missing"
    assert manager.loaded_names == []


def test_invalid_extension_name_rejected_safely() -> None:
    settings = Settings(enabled_extensions="../escape,bad;cmd")
    reg = ToolRegistry()
    manager = load_enabled_extensions(settings, reg)

    results = manager.get_results()
    assert len(results) == 2
    assert all(r.status == "skipped_invalid" for r in results)
    assert manager.loaded_names == []


def test_missing_optional_dependency_degrades_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_import(name: str):
        if name == "extensions.heavy_demo":
            raise ModuleNotFoundError("No module named 'fake_heavy_sdk'", name="fake_heavy_sdk")
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr("extensions.loader.importlib.import_module", fake_import)

    settings = Settings(enabled_extensions="heavy_demo")
    reg = ToolRegistry()
    manager = load_enabled_extensions(settings, reg)

    results = manager.get_results()
    assert len(results) == 1
    assert results[0].status == "skipped_missing_dependency"
    assert "uv sync --extra heavy_demo" in results[0].message
    assert manager.loaded_names == []


@pytest.mark.asyncio
async def test_extension_setup_startup_shutdown_lifecycle_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def build_fake_module(ext_name: str) -> types.ModuleType:
        mod = types.ModuleType(f"extensions.{ext_name}")
        mod.EXTENSION_VERSION = "1.2.3"  # type: ignore[attr-defined]

        def setup(ext_ctx: ExtensionContext) -> None:
            events.append(f"setup:{ext_name}")
            ext_ctx.registry.register_dynamic_tool(
                name=f"tool_{ext_name}",
                description=f"tool from {ext_name}",
                parameters_schema={"type": "object", "properties": {}},
                handler=lambda args, ctx: "ok",
                roles=["admin"],
            )

        async def startup(_ext_ctx: ExtensionContext) -> None:
            events.append(f"startup:{ext_name}")

        async def shutdown(_ext_ctx: ExtensionContext) -> None:
            events.append(f"shutdown:{ext_name}")

        mod.setup = setup  # type: ignore[attr-defined]
        mod.startup = startup  # type: ignore[attr-defined]
        mod.shutdown = shutdown  # type: ignore[attr-defined]
        return mod

    fake_modules = {
        "extensions.alpha": build_fake_module("alpha"),
        "extensions.beta": build_fake_module("beta"),
    }
    monkeypatch.setattr(
        "extensions.loader.importlib.import_module",
        lambda name: fake_modules[name],
    )

    settings = Settings(enabled_extensions="alpha,beta")
    reg = ToolRegistry()
    manager = ExtensionManager(ExtensionContext(settings=settings, registry=reg))
    results = manager.load()

    assert [r.status for r in results] == ["loaded", "loaded"]
    assert results[0].registered_tools == ["tool_alpha"]
    assert results[1].registered_tools == ["tool_beta"]
    assert manager.loaded_names == ["alpha", "beta"]

    await manager.startup()
    await manager.shutdown()

    assert events == [
        "setup:alpha",
        "setup:beta",
        "startup:alpha",
        "startup:beta",
        "shutdown:beta",
        "shutdown:alpha",
    ]


def test_core_imports_without_extensions_or_domain() -> None:
    """强隔离校验：独立子进程导入 core 时，sys.modules 绝不包含 extensions 或 domain。"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, core; "
                "bad = [m for m in sys.modules if m == 'extensions' or m.startswith('extensions.') "
                "or m == 'domain' or m.startswith('domain.')]; "
                "assert not bad, f'Leaked modules: {bad}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
