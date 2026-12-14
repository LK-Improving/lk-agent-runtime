from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment
from pydantic import BaseModel, Field


class PromptNotFoundError(KeyError):
    """指定提示词文件或模板键不存在。"""


class PromptDocument(BaseModel):
    """单个 YAML 提示词文件解析结果。"""

    name: str
    version: str = "1.0"
    description: str = ""
    templates: dict[str, str] = Field(default_factory=dict)
    source_path: str = ""


class PromptManager:
    """YAML + Jinja2 提示词加载器，支持运行时缓存与 /reload 热重载。"""

    def __init__(self, prompts_dir: Path | str) -> None:
        self.prompts_dir = Path(prompts_dir)
        self._env = Environment(
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._cache: dict[str, PromptDocument] = {}

    def _find_prompt_file(self, name: str) -> Path:
        for suffix in (".yaml", ".yml"):
            candidate = self.prompts_dir / f"{name}{suffix}"
            if candidate.is_file():
                return candidate
        raise PromptNotFoundError(f"未找到提示词文件: {self.prompts_dir / name}.yaml")

    def _load_file(self, path: Path) -> PromptDocument:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"提示词文件格式无效（需为 YAML 映射）: {path}")

        reserved_meta = {"name", "version", "description"}
        templates: dict[str, str] = {}
        for key, value in raw.items():
            if key in reserved_meta:
                continue
            if isinstance(value, str):
                templates[key] = value
            elif isinstance(value, dict):
                # 兼容嵌套分组模板，例如 prompts: {system: "..."}
                for sub_k, sub_v in value.items():
                    if isinstance(sub_v, str):
                        templates[f"{key}.{sub_k}"] = sub_v

        prompt_name = str(raw.get("name") or path.stem)
        return PromptDocument(
            name=prompt_name,
            version=str(raw.get("version", "1.0")),
            description=str(raw.get("description", "")),
            templates=templates,
            source_path=str(path),
        )

    def get(self, name: str) -> PromptDocument:
        if name not in self._cache:
            path = self._find_prompt_file(name)
            self._cache[name] = self._load_file(path)
        return self._cache[name]

    def has_template(self, name: str, key: str = "system") -> bool:
        try:
            doc = self.get(name)
        except PromptNotFoundError:
            return False
        return key in doc.templates

    def render(self, name: str, key: str = "system", **variables: Any) -> str:
        doc = self.get(name)
        if key not in doc.templates:
            raise PromptNotFoundError(
                f"提示词 '{name}' 中不存在模板键 '{key}'（可用键: {list(doc.templates.keys())}）"
            )
        template = self._env.from_string(doc.templates[key])
        return template.render(**variables).strip()

    def reload(self) -> dict[str, str]:
        """清空缓存并全量重读 prompts_dir 下所有 YAML 提示词（用于 /reload 热重载）。"""
        fresh: dict[str, PromptDocument] = {}
        if self.prompts_dir.exists():
            for path in sorted(self.prompts_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in {".yaml", ".yml"}:
                    doc = self._load_file(path)
                    fresh[path.stem] = doc
                    if doc.name != path.stem:
                        fresh[doc.name] = doc
        self._cache = fresh
        return {doc.name: doc.version for doc in {d.source_path: d for d in fresh.values()}.values()}
