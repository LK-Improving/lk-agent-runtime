"""契约模型、状态机与版本观察基础单元测试。"""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from agent_runtime.contracts.evaluation_versions import ExecutionVersion
from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.release import BudgetProfile, CapabilityProfile, ReleaseManifest
from agent_runtime.contracts.snapshots import JsonSnapshot
from agent_runtime.contracts.specs import (
    AgentSpec,
    CostSpec,
    Effect,
    RetryPolicy,
    ToolBinding,
    ToolSpec,
)
from agent_runtime.contracts.state import RunState, validate_transition
from pydantic import ValidationError


def _sample_manifest() -> ReleaseManifest:
    spec = AgentSpec(
        agent_id="assistant",
        release_id="rel-001",
        graph_template="bounded_tool_agent",
        graph_version="1",
        prompt_ref="assistant@1",
        model_profile_ref="default@1",
        allowed_tools=(ToolBinding(name="lookup", version="1", max_operations_per_run=3),),
        policy_profile_ref="policy@1",
        budget_profile_ref="budget@1",
        memory_profile_ref="memory@1",
        evaluation_profile_ref="eval@1",
        completion_validator_ref="validator@1",
        timeout_profile_ref="timeout@1",
        stream_profile_ref="stream@1",
    )
    digest = canonical_hash({"seed": "demo"})
    return ReleaseManifest(
        spec=spec,
        source_revision=None,
        source_tree_hash=digest,
        dependency_lock_hash=digest,
        prompt_hash=digest,
        tool_schema_hashes={"lookup@1": digest},
        model_profile={"provider": "stub", "model": "demo"},
        profiles={"environment": {"env": "test"}},
        environment_profile_hash=digest,
    )


def test_json_snapshot_detaches_mutation_and_rejects_nan() -> None:
    raw: dict[str, Any] = {"nested": [1, 2], "flag": True}
    snap = JsonSnapshot.capture(raw)
    raw["nested"].append(3)
    assert snap.as_object() == {"nested": [1, 2], "flag": True}

    with pytest.raises((ValidationError, ValueError)):
        JsonSnapshot.capture({"bad": float("nan")})


def test_tool_spec_write_constraints() -> None:
    with pytest.raises(ValidationError, match="写工具必须声明审批"):
        ToolSpec(
            name="mutate_order",
            version="1",
            handler_ref="demo.write@1",
            effect=Effect.WRITE,
            input_schema={},
            output_schema={},
            authorization_policy_ref="auth@1",
            timeout_ms=5000,
            cost=CostSpec(billable=False, upper_bound=Decimal("0")),
        )

    with pytest.raises(ValidationError, match="写工具不能使用普通只读重试"):
        ToolSpec(
            name="mutate_order",
            version="1",
            handler_ref="demo.write@1",
            effect=Effect.WRITE,
            input_schema={},
            output_schema={},
            authorization_policy_ref="auth@1",
            approval_policy_ref="approval@1",
            business_action_key_resolver_ref="key@1",
            reconcile_handler_ref="reconcile@1",
            timeout_ms=5000,
            retry=RetryPolicy(max_attempts_per_operation=2, strategy="bounded_read"),
            cost=CostSpec(billable=False, upper_bound=Decimal("0")),
        )


def test_agent_spec_and_profile_validation() -> None:
    with pytest.raises(ValidationError, match="知识模板必须绑定知识快照"):
        AgentSpec(
            agent_id="kb",
            release_id="rel-kb",
            graph_template="rag_chat",
            graph_version="1",
            prompt_ref="kb@1",
            model_profile_ref="m@1",
            policy_profile_ref="p@1",
            budget_profile_ref="b@1",
            memory_profile_ref="mem@1",
            evaluation_profile_ref="e@1",
            completion_validator_ref="v@1",
            timeout_profile_ref="t@1",
            stream_profile_ref="s@1",
        )

    with pytest.raises(ValidationError, match="不能超过整轮"):
        BudgetProfile(
            version="b@1",
            max_input_tokens=800,
            max_output_tokens=500,
            max_total_tokens=1000,
            execution_budget_ms=10000,
        )

    with pytest.raises(ValidationError, match="开发身份只能用于显式开发环境"):
        CapabilityProfile(environment="production", auth_mode="development")


def test_run_state_transitions() -> None:
    validate_transition(RunState.QUEUED, RunState.RUNNING)
    validate_transition(RunState.RUNNING, RunState.COMMITTING)
    validate_transition(RunState.COMMITTING, RunState.SUCCEEDED)

    with pytest.raises(ValueError, match="存在未知副作用时必须先核对"):
        validate_transition(RunState.RUNNING, RunState.COMMITTING, has_unknown=True)

    validate_transition(RunState.RUNNING, RunState.RECONCILING, has_unknown=True)

    with pytest.raises(ValueError, match="终态不可重新执行"):
        validate_transition(RunState.SUCCEEDED, RunState.RUNNING)


def test_execution_version_differences() -> None:
    manifest = _sample_manifest()
    matched = ExecutionVersion(
        observed_at=datetime.now(UTC),
        observed_manifest_hash=manifest.content_hash(),
        source_tree_hash=manifest.source_tree_hash,
        dependency_lock_hash=manifest.dependency_lock_hash,
        prompt_hash=manifest.prompt_hash,
        tool_schema_hashes_hash=canonical_hash(manifest.tool_schema_hashes.as_object()),
        model_profile_hash=canonical_hash(manifest.model_profile.as_object()),
        profiles_hash=canonical_hash(manifest.profiles.as_object()),
        environment_profile_hash=manifest.environment_profile_hash,
        configuration_consistent=True,
    )
    assert matched.differences(manifest) == ()

    drifted = matched.model_copy(update={"configuration_consistent": False, "prompt_hash": "0" * 64})
    assert drifted.differences(manifest) == ("prompt_hash", "configuration_consistent")
