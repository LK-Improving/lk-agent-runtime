"""Worker 专属的逐 Agent 执行装配：装配图引擎、模型网关、上下文流水线与工具执行协调器。

API 启动路径不得调用本模块；本模块基于 SharedRuntimeAssembly 的共享资源与发布清单，
按 agent_id 逐个装配独立执行引擎，并安装仅在 Worker 执行/提交阶段使用的存储权威钩子。
"""

from __future__ import annotations

from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any

from agent_runtime.adapters.context_postgres import PostgresContextSource
from agent_runtime.adapters.summaries_postgres import PostgresSummaryStore
from agent_runtime.bootstrap.shared import SharedRuntimeAssembly
from agent_runtime.bootstrap.versioning import AgentReleaseRecord
from agent_runtime.context.pipeline import ContextPipeline
from agent_runtime.contracts.hashing import canonical_hash
from agent_runtime.contracts.plugins import CompletionValidator, TaskGuard
from agent_runtime.contracts.runtime import AnswerCandidate, ClaimedRun, RuntimeFault
from agent_runtime.contracts.specs import ToolSpec
from agent_runtime.contracts.state import ValidationReport
from agent_runtime.graphs.agent import AgentEngine
from agent_runtime.runtime.extensions import ExtensionChain
from agent_runtime.runtime.models import GovernedModelGateway
from agent_runtime.runtime.registry import AgentBundle, AgentRegistry
from agent_runtime.tools.reads import ReadCoordinator
from agent_runtime.tools.user_memory import UserMemoryCoordinator
from agent_runtime.tools.writes import WriteCoordinator

if TYPE_CHECKING:
    from agent_runtime.knowledge.completion import KnowledgeCompletionValidator
    from agent_runtime.knowledge.context import KnowledgeContext


class WorkerExecutionAssembly:
    """逐 Agent 执行组件装配器；仅由 Worker 与受控恢复（resume-run）使用。"""

    def __init__(
        self,
        shared: SharedRuntimeAssembly,
        *,
        owner: str,
        checkpointer: Any,
    ) -> None:
        self.shared = shared
        self.owner = owner
        self.store = shared.store
        self.summary_store = PostgresSummaryStore(self.store)

        self.knowledge_validator: KnowledgeCompletionValidator | None = None
        self.knowledge_contexts: dict[str, KnowledgeContext] = {}
        self.context_pipelines: dict[str, ContextPipeline] = {}
        self.engines: dict[str, AgentEngine] = {}
        self.registry = AgentRegistry()

        for record in shared.records:
            self._assemble_agent(record, checkpointer=checkpointer)

        # 全部 Agent 执行组件装配成功后再挂接 Worker 专属存储权威钩子，避免中途失败污染共享 store。
        self.store.summary_authority = self.summary_store.commit_in_transaction
        self.store.summary_authority_ref = shared.summary_commit_profile.version
        self.store.delegated_read_hashes = shared.delegated_read_hashes
        if shared.retrieval is not None:
            self.store.answer_authority = self.authorize_answer

    def _assemble_agent(self, record: AgentReleaseRecord, *, checkpointer: Any) -> None:
        agent_id = record.agent_id
        agent_extensions = ExtensionChain(
            record.extension_registrations,
            record_decision=partial(self.store.record_extension, self.owner),
        )

        plugin_validators: list[CompletionValidator] = [
            plugin.validator for plugin in record.plugins if plugin.validator is not None
        ]
        if len(plugin_validators) > 1:
            raise ValueError(f"Agent {agent_id} 仅允许注册一个自定义完成校验器插件")
        agent_validator: CompletionValidator | None = (
            plugin_validators[0] if plugin_validators else None
        )

        plugin_guards: list[TaskGuard] = [
            plugin.task_guard for plugin in record.plugins if plugin.task_guard is not None
        ]
        if record.rag_enabled:
            from agent_runtime.knowledge.retrieval import require_query

            if self.shared.retrieval is None:
                raise RuntimeFault("KNOWLEDGE_RUNTIME_REQUIRED", 503)
            # RAG 必需的 query 守卫与插件自定义守卫组合执行，不得被其他插件静默覆盖。
            plugin_guards.append(require_query)

        task_guard: TaskGuard | None = None
        if plugin_guards:
            guards_snapshot = tuple(plugin_guards)

            def _combined_guard(
                run: ClaimedRun,
                spec: ToolSpec,
                args: dict[str, Any],
                *,
                _guards: tuple[TaskGuard, ...] = guards_snapshot,
            ) -> None:
                for guard in _guards:
                    guard(run, spec, args)

            task_guard = _combined_guard

        agent_reads = ReadCoordinator(
            self.store,
            record.read_entries,
            extensions=agent_extensions,
            task_guard=task_guard,
        )
        agent_writes: WriteCoordinator | None = (
            WriteCoordinator(
                self.store,
                record.write_registry,
                extensions=agent_extensions,
                task_guard=task_guard,
            )
            if record.write_registry is not None
            else None
        )

        knowledge_context: KnowledgeContext | None = None
        knowledge_validator: KnowledgeCompletionValidator | None = None
        if record.rag_enabled:
            from agent_runtime.knowledge.completion import KnowledgeCompletionValidator
            from agent_runtime.knowledge.context import KnowledgeContext

            if self.shared.retrieval is None:
                raise RuntimeFault("KNOWLEDGE_RUNTIME_REQUIRED", 503)
            knowledge_validator = KnowledgeCompletionValidator(
                self.store, self.shared.retrieval.service
            )
            knowledge_context = KnowledgeContext(
                agent_reads, knowledge_validator, self.shared.artifacts
            )
            self.knowledge_contexts[agent_id] = knowledge_context
            if self.knowledge_validator is None:
                self.knowledge_validator = knowledge_validator

        gateway = GovernedModelGateway(
            self.store,
            record.model_runtime.transport,
            record.model_profile,
            agent_extensions,
            release_guard=self.shared.assert_compatible,
            context_authority=self.authorize_model_context,
        )
        agent_user_memory = self.shared.user_memory if record.user_memory_enabled else None
        if record.user_memory_enabled and agent_user_memory is None:
            raise RuntimeFault("USER_MEMORY_NOT_INSTALLED", 503)
        agent_user_memory_coordinator: UserMemoryCoordinator | None = (
            UserMemoryCoordinator(
                agent_user_memory,
                record.user_memory_entries,
                extensions=agent_extensions,
                task_guard=task_guard,
            )
            if agent_user_memory is not None and record.user_memory_entries
            else None
        )
        context_pipeline = ContextPipeline(
            PostgresContextSource(self.store),
            self.shared.artifacts,
            gateway.complete_summary,
            record.model_profile,
            record.context_profile,
            self.shared.summary_prompt,
            self.summary_store,
            user_memory=agent_user_memory,
        )
        gateway.context_builder = context_pipeline
        self.context_pipelines[agent_id] = context_pipeline

        async def _agent_validate(
            run: ClaimedRun,
            candidate: AnswerCandidate,
            *,
            _validator: CompletionValidator | None = agent_validator,
            _kb_validator: KnowledgeCompletionValidator | None = knowledge_validator,
            _owner: str = self.owner,
        ) -> ValidationReport:
            if _validator is not None:
                return await _validator(run, candidate)
            if _kb_validator is not None:
                return await _kb_validator.validate(run, _owner, candidate)
            return await self._default_validate(run, candidate)

        engine = AgentEngine(
            self.store,
            gateway,
            agent_reads,
            agent_writes,
            checkpointer,
            self.owner,
            {record.manifest.spec.release_id: record.manifest},
            record.prompts,
            _agent_validate,
            task_guard,
            agent_extensions,
            release_guard=self.shared.assert_compatible,
            prepare_context=knowledge_context.prepare if knowledge_context else None,
            authorize_context=self.authorize_model_context,
            artifact_projector=self.shared.artifacts,
            user_memory=agent_user_memory_coordinator,
        )
        self.engines[agent_id] = engine
        self.registry.register(
            AgentBundle(
                agent_id=agent_id,
                profile_name=record.profile_name,
                manifest=record.manifest,
                engine=engine,
                reads=agent_reads,
                writes=agent_writes,
                extensions=agent_extensions,
                context_profile=record.context_profile,
                agent_path=record.agent_path,
                agent_file_hash=record.agent_file_hash,
                prompt_paths=record.prompt_paths,
                prompt_files=record.prompt_files,
                prompts=record.prompts,
                rag_enabled=record.rag_enabled,
                plugins=record.plugins,
                model_profile=record.model_profile,
                model_binding_snapshot=record.model_binding_snapshot,
            )
        )

    def engine_for(self, agent_id: str) -> AgentEngine:
        engine = self.engines.get(agent_id)
        if engine is None:
            raise RuntimeFault("AGENT_NOT_REGISTERED", 503)
        return engine

    def attach_checkpointer(self, checkpointer: Any) -> None:
        for engine in self.engines.values():
            engine.checkpointer = checkpointer

    async def authorize_model_context(self, run: ClaimedRun, owner: str) -> None:
        agent_id = run.manifest.spec.agent_id
        pipeline = self.context_pipelines.get(agent_id)
        if pipeline is None:
            raise RuntimeFault("AGENT_NOT_REGISTERED", 503)
        await self.shared.artifacts.authorize_context(run, owner)
        await pipeline.authorize(run, owner)
        knowledge_context = self.knowledge_contexts.get(agent_id)
        if knowledge_context is not None:
            await knowledge_context.authorize(run, owner)

    async def _default_validate(
        self, run: ClaimedRun, candidate: AnswerCandidate
    ) -> ValidationReport:
        receipts = await self.store.write_receipts(run.principal, run.run_id)
        reads = await self.store.read_receipts(run.principal, run.run_id)
        checks = {"task_source": candidate.task.source_turn_id == run.run_id}
        if candidate.task_outcome == "achieved":
            checks["answer_present"] = (
                candidate.answer_kind == "answer" and bool(candidate.answer.strip())
            )
        else:
            checks["no_unreported_write"] = not receipts
            checks["outcome_consistent"] = (candidate.answer_kind, candidate.task_outcome) in {
                ("clarification", "needs_input"),
                ("abstention", "not_achieved"),
            }
        passed = all(checks.values())
        return ValidationReport(
            validator_ref=run.manifest.spec.completion_validator_ref,
            input_hash=canonical_hash(candidate.validation_input()),
            verdict=("needs_clarification" if candidate.answer_kind == "clarification" else "pass")
            if passed
            else "fail",
            checks=checks,
            evidence_refs=tuple(item.operation_id for item in reads),
            checked_at=datetime.now(UTC),
        )

    async def validate(self, run: ClaimedRun, candidate: AnswerCandidate) -> ValidationReport:
        return await self._default_validate(run, candidate)

    async def authorize_answer(
        self, conn: Any, owner: str, run: ClaimedRun, candidate: AnswerCandidate
    ) -> None:
        """答案公开与业务 commit 事务内复查；仅对启用知识检索的 Agent 执行。"""
        bundle = self.registry.get(run.manifest.spec.agent_id)
        if not bundle.rag_enabled:
            return
        if self.shared.retrieval is None:
            raise RuntimeFault("KNOWLEDGE_AUTHORITY_NOT_INSTALLED", 503)
        from agent_runtime.adapters.postgres.queries import PostgresEvidenceQueries
        from agent_runtime.knowledge.completion import knowledge_receipts, validate_knowledge
        from agent_runtime.knowledge.retrieval import receipt_output

        receipts = knowledge_receipts(await PostgresEvidenceQueries.read_receipts(conn, run.run_id))
        outputs = tuple(receipt_output(run, receipt) for receipt in receipts)
        for output in outputs:
            for result in output.results:
                await self.shared.retrieval.repository.authorize_result_in_transaction(
                    conn, run.principal, owner, run.run_id, result
                )
        report = validate_knowledge(run, candidate, outputs, receipts)
        if (
            report.verdict not in {"pass", "needs_clarification"}
            or not all(report.checks.values())
            or report.input_hash != candidate.validation.input_hash
            or report.checks != candidate.validation.checks
            or report.evidence_refs != candidate.validation.evidence_refs
        ):
            raise RuntimeFault("KNOWLEDGE_COMPLETION_AUTHORITY_CHANGED", 403)
