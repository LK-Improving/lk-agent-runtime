from __future__ import annotations

import re
from abc import ABC, abstractmethod

from core.context import RuntimeContext
from extensions.memory.models import MemoryCandidate


class BaseMemoryExtractor(ABC):
    """从单轮对话中抽取长期用户画像与偏好的抽象接口（可替换为 LLM 抽取器）。"""

    @abstractmethod
    async def extract(
        self,
        user_message: str,
        assistant_message: str,
        ctx: RuntimeContext,
    ) -> list[MemoryCandidate]:
        """抽取高价值长期记忆候选列表（无信号时返回空列表）。"""


class HeuristicMemoryExtractor(BaseMemoryExtractor):
    """零依赖确定性规则抽取器：支持中英文画像、语言/风格偏好、忌口/禁忌与显式“记住”指令。"""

    _NAME_RE = re.compile(
        r"(?:我叫|叫我|我的名字是|my name is\s+)([A-Za-z\u4e00-\u9fff][\w\u4e00-\u9fff-]{0,20})",
        re.IGNORECASE,
    )
    _CITY_RE = re.compile(
        r"(?:我(?:现在)?住在|我搬到了|我在|I live in\s+|I moved to\s+)([A-Za-z\u4e00-\u9fff]{2,20})(?:工作|生活|定居|上班)?",
        re.IGNORECASE,
    )
    _ROLE_RE = re.compile(
        r"(?:我是(?:一名|一个)?|我的职业是|I work as (?:a |an )?)([A-Za-z\u4e00-\u9fff\s]{2,24}?(?:工程师|开发者|架构师|产品经理|设计师|分析师|学生|研究员|engineer|developer|designer|manager))",
        re.IGNORECASE,
    )
    _REMEMBER_RE = re.compile(
        r"(?:请记住|记住|帮我记住|remember that)[:：,\s]*(.+)",
        re.IGNORECASE,
    )
    _ALLERGY_RE = re.compile(
        r"(?:我对)([\u4e00-\u9fffA-Za-z0-9]+)(?:过敏|忌口)",
        re.IGNORECASE,
    )
    _PREF_GENERIC_RE = re.compile(
        r"(?:我喜欢|我偏好|我习惯|I prefer\s+)([^，。,.!！?？;\n]{2,40})",
        re.IGNORECASE,
    )

    async def extract(
        self,
        user_message: str,
        assistant_message: str,
        ctx: RuntimeContext,
    ) -> list[MemoryCandidate]:
        _ = assistant_message, ctx
        text = user_message.strip()
        if not text:
            return []

        candidates: list[MemoryCandidate] = []
        lower = text.lower()

        # 1. 用户称呼 / 姓名（槽位 profile:name，后说覆盖先说）
        if m := self._NAME_RE.search(text):
            name = m.group(1).strip()
            candidates.append(
                MemoryCandidate(
                    content=f"用户称呼为 {name}",
                    category="profile",
                    memory_key="profile:name",
                    importance=0.90,
                    tags=["profile", "name"],
                )
            )

        # 2. 居住 / 工作城市（槽位 profile:location，搬家后自动冲突覆盖）
        if m := self._CITY_RE.search(text):
            city = m.group(1).strip()
            candidates.append(
                MemoryCandidate(
                    content=f"用户所在城市为 {city}",
                    category="profile",
                    memory_key="profile:location",
                    importance=0.85,
                    tags=["profile", "location"],
                )
            )

        # 3. 职业 / 角色（槽位 profile:role）
        if m := self._ROLE_RE.search(text):
            role_title = m.group(1).strip()
            candidates.append(
                MemoryCandidate(
                    content=f"用户职业/角色为 {role_title}",
                    category="profile",
                    memory_key="profile:role",
                    importance=0.85,
                    tags=["profile", "role"],
                )
            )

        # 4. 回复语言偏好（槽位 pref:language，中英文切换自动冲突覆盖）
        if any(k in lower for k in ("用英文", "用英语", "英文回复", "prefer english", "reply in english")):
            candidates.append(
                MemoryCandidate(
                    content="用户偏好使用英文回复",
                    category="preference",
                    memory_key="pref:language",
                    importance=0.92,
                    tags=["preference", "language"],
                )
            )
        elif any(k in lower for k in ("用中文", "中文回复", "prefer chinese", "reply in chinese")):
            candidates.append(
                MemoryCandidate(
                    content="用户偏好使用中文回复",
                    category="preference",
                    memory_key="pref:language",
                    importance=0.92,
                    tags=["preference", "language"],
                )
            )

        # 5. 回复风格偏好（槽位 pref:response_style）
        if any(k in lower for k in ("简洁", "简短", "言简意赅", "concise", "brief")):
            candidates.append(
                MemoryCandidate(
                    content="用户偏好简洁精炼的回复风格",
                    category="preference",
                    memory_key="pref:response_style",
                    importance=0.88,
                    tags=["preference", "style"],
                )
            )
        elif any(k in lower for k in ("详细", "展开讲", "深入一点", "detailed")):
            candidates.append(
                MemoryCandidate(
                    content="用户偏好详细展开的回复风格",
                    category="preference",
                    memory_key="pref:response_style",
                    importance=0.88,
                    tags=["preference", "style"],
                )
            )

        # 6. 主题偏好（槽位 pref:theme）
        if any(k in lower for k in ("深色模式", "暗黑模式", "dark mode")):
            candidates.append(
                MemoryCandidate(
                    content="用户偏好深色模式（Dark Mode）",
                    category="preference",
                    memory_key="pref:theme",
                    importance=0.75,
                    tags=["preference", "theme"],
                )
            )
        elif any(k in lower for k in ("浅色模式", "明亮模式", "light mode")):
            candidates.append(
                MemoryCandidate(
                    content="用户偏好浅色模式（Light Mode）",
                    category="preference",
                    memory_key="pref:theme",
                    importance=0.75,
                    tags=["preference", "theme"],
                )
            )

        # 7. 过敏 / 禁忌约束
        if m := self._ALLERGY_RE.search(text):
            allergen = m.group(1).strip()
            candidates.append(
                MemoryCandidate(
                    content=f"用户对{allergen}过敏/忌口",
                    category="constraint",
                    memory_key=f"constraint:allergy:{allergen.lower()}",
                    importance=0.95,
                    tags=["constraint", "allergy"],
                )
            )

        # 8. 显式“记住：...”指令（支持 `记住：key=value` 走槽位覆盖或自由事实去重）
        if m := self._REMEMBER_RE.search(text):
            remembered = m.group(1).strip().rstrip("。.")
            if remembered:
                kv_match = re.match(r"^([a-zA-Z0-9_:-]{2,32})\s*=\s*(.+)$", remembered)
                if kv_match:
                    slot = kv_match.group(1).strip().lower()
                    val = kv_match.group(2).strip()
                    candidates.append(
                        MemoryCandidate(
                            content=f"{slot} 为 {val}",
                            category="fact",
                            memory_key=f"fact:{slot}",
                            importance=0.90,
                            tags=["fact", "explicit"],
                        )
                    )
                else:
                    candidates.append(
                        MemoryCandidate(
                            content=remembered,
                            category="fact",
                            memory_key=None,
                            importance=0.88,
                            tags=["fact", "explicit"],
                        )
                    )

        # 9. 兜底通用偏好提取（当未命中上述显式槽位时）
        if not candidates and (m := self._PREF_GENERIC_RE.search(text)):
            pref_val = m.group(1).strip()
            if pref_val:
                candidates.append(
                    MemoryCandidate(
                        content=f"用户偏好：{pref_val}",
                        category="preference",
                        memory_key=None,
                        importance=0.72,
                        tags=["preference"],
                    )
                )

        return candidates
