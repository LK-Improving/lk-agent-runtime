"""可插拔扩展层（严禁在此文件静态导入具体插件子目录，确保任意目录裁剪零 ImportError）。"""

from extensions.loader import (
    ExtensionContext,
    ExtensionLoadResult,
    ExtensionManager,
    load_enabled_extensions,
)

__all__ = [
    "ExtensionContext",
    "ExtensionLoadResult",
    "ExtensionManager",
    "load_enabled_extensions",
]
