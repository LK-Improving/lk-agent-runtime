from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from core.context import AgentState, RuntimeContext
from core.engine import GraphEngine
from core.llm import LLMClient, LLMResponse, LLMStreamChunk
from core.prompts import PromptManager
from core.registry import ToolRegistry
from domain.graphs.sample_graph import build_sample_graph
from extensions.loader import load_enabled_extensions
from extensions.skills import (
    InvalidSkillNameError,
    MemoryDynamicSkillRepository,
    SkillsConfig,
    SkillService,
    SQLiteDynamicSkillRepository,
    StaticSkillLoader,
    make_skills_before_run_hook,
    register_skill_tools,
    validate_skill_name,
)


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "../etc/passwd",
        "..\\secret",
        "/etc/passwd",
        "foo/bar",
        "foo\\bar",
        "order..sop",
        ".hidden_skill",
        "bad\x00name",
        "skill with space",
        "bad;cmd",
        "a" * 65,
    ],
)
def test_validate_skill_name_blocks_path_traversal(bad_name: str) -> None:
    with pytest.raises(InvalidSkillNameError):
        validate_skill_name(bad_name)


def test_static_sample_skill_exists_and_loads() -> None:
    loader = StaticSkillLoader("domain/skills")
    guest_ctx = RuntimeContext(user_id="guest1", roles=("guest",))

    catalog = loader.list_catalog(guest_ctx)
    names = [entry.name for entry in catalog]
    assert "order_refund_sop" in names

    entry = next(e for e in catalog if e.name == "order_refund_sop")
    assert "【退款审批前四步核验清单】" not in entry.description
    assert "\n" not in entry.description

    doc = loader.load("order_refund_sop", guest_ctx)
    assert doc is not None
    assert doc.source == "static"
    assert "【退款审批前四步核验清单】" in doc.content


class _CaptureSystemPromptLLM(LLMClient):
    """捕获发送给 LLM 的 system prompt，验证渐进式披露只注入目录、不注入正文。"""

    def __init__(self) -> None:
        super().__init__(mock_mode=True)
        self.captured_system_prompts: list[str] = []

    async def astream_chat(self, messages: list[dict[str, Any]], tools=None, **kwargs):
        sys_msg = next((str(m.get("content", "")) for m in messages if m.get("role") == "system"), "")
        self.captured_system_prompts.append(sys_msg)
        reply = "已收到请求。"
        yield LLMStreamChunk(type="text_delta", delta=reply)
        yield LLMStreamChunk(
            type="done",
            response=LLMResponse(content=reply, tool_calls=[], finish_reason="stop"),
        )


@pytest.mark.asyncio
async def test_progressive_disclosure_before_run_hook_injects_only_catalog(tmp_path: Path) -> None:
    repo = SQLiteDynamicSkillRepository(tmp_path / "skills.db")
    service = SkillService(
        static_loader=StaticSkillLoader("domain/skills"),
        dynamic_repo=repo,
    )
    alice_ctx = RuntimeContext(user_id="alice", roles=("user",), session_id="s_prog")
    service.save_personal_skill(
        ctx=alice_ctx,
        skill_name="my_briefing",
        description="按个人偏好生成每日简报。",
        content="FULL_SECRET_PERSONAL_BODY_ONLY_FOR_LOAD_SKILL",
    )

    reg = ToolRegistry()
    register_skill_tools(reg, service)
    capture_llm = _CaptureSystemPromptLLM()

    engine = GraphEngine(
        build_sample_graph(),
        llm=capture_llm,
        registry=reg,
        prompts=PromptManager("domain/prompts"),
        before_run_hooks=[make_skills_before_run_hook(service)],
    )

    state = AgentState()
    await engine.arun(state, alice_ctx, user_input="你好")

    # 1. before_run Hook 注入了合并后的极简目录（静态 + 个人），绝不含完整正文
    assert len(capture_llm.captured_system_prompts) == 1
    sys_prompt = capture_llm.captured_system_prompts[0]
    assert "order_refund_sop" in sys_prompt
    assert "my_briefing" in sys_prompt
    assert "【退款审批前四步核验清单】" not in sys_prompt
    assert "FULL_SECRET_PERSONAL_BODY_ONLY_FOR_LOAD_SKILL" not in sys_prompt

    catalog_data = state.data["skills_catalog"]
    assert all("content" not in item and "instructions" not in item for item in catalog_data)

    # 2. 只有调用 load_skill 时才按需加载完整 SKILL.md 正文
    static_res = await reg.execute_tool("load_skill", {"skill_name": "order_refund_sop"}, alice_ctx)
    assert static_res.ok is True
    static_payload = json.loads(static_res.content)
    assert static_payload["source"] == "static"
    assert "【退款审批前四步核验清单】" in static_payload["instructions"]

    personal_res = await reg.execute_tool("load_skill", {"skill_name": "my_briefing"}, alice_ctx)
    assert personal_res.ok is True
    personal_payload = json.loads(personal_res.content)
    assert personal_payload["source"] == "personal"
    assert "FULL_SECRET_PERSONAL_BODY_ONLY_FOR_LOAD_SKILL" in personal_payload["instructions"]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_personal_skills_user_and_tenant_isolation_and_override(
    backend: str,
    tmp_path: Path,
) -> None:
    repo = (
        MemoryDynamicSkillRepository()
        if backend == "memory"
        else SQLiteDynamicSkillRepository(tmp_path / "personal.db")
    )
    service = SkillService(
        static_loader=StaticSkillLoader("domain/skills"),
        dynamic_repo=repo,
    )

    alice = RuntimeContext(user_id="alice", roles=("user",), tenant_id="t1")
    bob = RuntimeContext(user_id="bob", roles=("user",), tenant_id="t1")
    alice_other_tenant = RuntimeContext(user_id="alice", roles=("user",), tenant_id="t2")

    # Alice 创建专属技能与同名覆盖技能
    service.save_personal_skill(
        ctx=alice,
        skill_name="alice_private_sop",
        description="Alice 私有工作流",
        content="ALICE_ONLY_STEPS",
    )
    service.save_personal_skill(
        ctx=alice,
        skill_name="order_refund_sop",
        description="Alice 定制版退款核验",
        content="ALICE_CUSTOM_REFUND_SOP",
    )

    # 1. Alice 目录同时包含个人私有技能，且同名技能优先命中 personal
    alice_catalog = {e.name: e for e in service.list_catalog(alice)}
    assert "alice_private_sop" in alice_catalog
    assert alice_catalog["order_refund_sop"].source == "personal"
    assert service.load_skill("order_refund_sop", alice).content == "ALICE_CUSTOM_REFUND_SOP"

    # 2. Bob 完全看不到、也加载不到、也删不掉 Alice 的个人技能；同名技能仍命中静态版本
    bob_catalog = {e.name: e for e in service.list_catalog(bob)}
    assert "alice_private_sop" not in bob_catalog
    assert bob_catalog["order_refund_sop"].source == "static"
    assert "【退款审批前四步核验清单】" in service.load_skill("order_refund_sop", bob).content

    with pytest.raises(FileNotFoundError):
        service.load_skill("alice_private_sop", bob)
    assert service.delete_personal_skill(ctx=bob, skill_name="alice_private_sop") is False

    # 3. 同 user_id 不同 tenant_id 同样严格隔离
    with pytest.raises(FileNotFoundError):
        service.load_skill("alice_private_sop", alice_other_tenant)

    # 4. Alice 删除自己的覆盖技能后，自动回落到静态版本
    assert service.delete_personal_skill(ctx=alice, skill_name="order_refund_sop") is True
    assert service.load_skill("order_refund_sop", alice).source == "static"


@pytest.mark.asyncio
async def test_static_skill_rbac_and_tool_security(tmp_path: Path) -> None:
    static_dir = tmp_path / "static_skills"
    admin_skill_dir = static_dir / "prod_hotfix"
    admin_skill_dir.mkdir(parents=True)
    (admin_skill_dir / "SKILL.md").write_text(
        "---\nname: prod_hotfix\ndescription: 生产环境紧急止血手册\nroles:\n  - admin\n---\n\n# 仅管理员可见 SOP\n",
        encoding="utf-8",
    )

    service = SkillService(
        static_loader=StaticSkillLoader(static_dir),
        dynamic_repo=MemoryDynamicSkillRepository(),
        config=SkillsConfig(static_dir=str(static_dir), dynamic_backend="memory"),
    )
    reg = ToolRegistry()
    register_skill_tools(reg, service)

    guest_ctx = RuntimeContext(user_id="g1", roles=("guest",))
    admin_ctx = RuntimeContext(user_id="a1", roles=("admin",))

    # 1. 所有技能工具 OpenAI Schema 均自动隐藏 ctx
    for schema in reg.get_openai_tools(admin_ctx):
        params = schema["function"]["parameters"]
        assert "ctx" not in params.get("properties", {})
        assert "ctx" not in params.get("required", [])

    # 2. guest 看不到且无法调用 save_personal_skill / delete_personal_skill（双重 RBAC）
    guest_tool_names = [t["function"]["name"] for t in reg.get_openai_tools(guest_ctx)]
    assert "load_skill" in guest_tool_names
    assert "save_personal_skill" not in guest_tool_names
    assert "delete_personal_skill" not in guest_tool_names

    denied_save = await reg.execute_tool(
        "save_personal_skill",
        {"skill_name": "hack", "description": "x", "content": "y"},
        guest_ctx,
    )
    assert denied_save.permission_denied is True

    # 3. 静态技能 RBAC：guest 看不到且加载 admin-only 技能被拒绝，admin 正常加载
    assert service.list_catalog(guest_ctx) == []
    denied_load = await reg.execute_tool("load_skill", {"skill_name": "prod_hotfix"}, guest_ctx)
    assert denied_load.ok is False
    assert "权限不足" in denied_load.content

    ok_load = await reg.execute_tool("load_skill", {"skill_name": "prod_hotfix"}, admin_ctx)
    assert ok_load.ok is True
    assert "仅管理员可见 SOP" in ok_load.content

    # 4. 路径穿越攻击通过 load_skill 工具调用被直接拦截
    traversal_res = await reg.execute_tool(
        "load_skill",
        {"skill_name": "../../.env"},
        admin_ctx,
    )
    assert traversal_res.ok is False
    assert "非法路径字符" in traversal_res.content


@pytest.mark.asyncio
async def test_loader_loads_and_unloads_skills_extension(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SKILLS_DYNAMIC_BACKEND", "sqlite")
    monkeypatch.setenv("SKILLS_DYNAMIC_DB_PATH", str(tmp_path / "ext_skills.db"))

    settings = Settings(enabled_extensions="skills")
    reg = ToolRegistry()

    manager = load_enabled_extensions(settings, reg)
    assert manager.loaded_names == ["skills"]
    assert len(manager.context.before_run_hooks) == 1
    assert {"load_skill", "save_personal_skill", "delete_personal_skill"} <= {
        t["name"] for t in reg.list_tools()
    }

    await manager.startup()
    await manager.shutdown()
    assert manager.context.before_run_hooks == []
    assert reg.list_tools() == []
