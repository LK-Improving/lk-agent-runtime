-- LK Agent Runtime 核心数据库基线迁移（合并自原 0001 ~ 0010）

-- === 0001_runtime.sql ===
-- M1 业务表。显式运行迁移；不修改官方 checkpoint 表。
CREATE SCHEMA IF NOT EXISTS runtime;
CREATE TABLE runtime.schema_versions (
    version integer PRIMARY KEY, installed_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE runtime.tenant_admission (
    tenant_id text PRIMARY KEY
);
CREATE TABLE runtime.request_windows (
    tenant_id text NOT NULL, subject_id text NOT NULL, application_id text NOT NULL,
    window_start timestamptz NOT NULL, used integer NOT NULL CHECK (used > 0),
    PRIMARY KEY (tenant_id, subject_id, application_id)
);
CREATE TABLE runtime.releases (
    tenant_id text NOT NULL, application_id text NOT NULL, release_id text NOT NULL,
    agent_id text NOT NULL, manifest_hash text NOT NULL, manifest jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (tenant_id, application_id, release_id)
);
CREATE TABLE runtime.active_releases (
    tenant_id text NOT NULL, application_id text NOT NULL, agent_id text NOT NULL,
    release_id text NOT NULL,
    PRIMARY KEY (tenant_id, application_id, agent_id),
    FOREIGN KEY (tenant_id, application_id, release_id)
        REFERENCES runtime.releases (tenant_id, application_id, release_id)
);
CREATE TABLE runtime.evaluation_contexts (
    context_id text PRIMARY KEY, tenant_id text NOT NULL, subject_id text NOT NULL,
    application_id text NOT NULL, release_id text NOT NULL, context jsonb NOT NULL,
    expires_at timestamptz NOT NULL, revoked_at timestamptz,
    FOREIGN KEY (tenant_id, application_id, release_id)
        REFERENCES runtime.releases (tenant_id, application_id, release_id)
);
CREATE TABLE runtime.sessions (
    session_id text PRIMARY KEY, tenant_id text NOT NULL, subject_id text NOT NULL,
    application_id text NOT NULL, agent_id text NOT NULL, release_id text NOT NULL,
    evaluation_context_id text REFERENCES runtime.evaluation_contexts (context_id),
    revision bigint NOT NULL DEFAULT 0 CHECK (revision >= 0), active_run_id text,
    FOREIGN KEY (tenant_id, application_id, release_id)
        REFERENCES runtime.releases (tenant_id, application_id, release_id)
);
CREATE TABLE runtime.runs (
    run_id text PRIMARY KEY, session_id text NOT NULL REFERENCES runtime.sessions,
    request_id text NOT NULL, request_hash text NOT NULL, request jsonb NOT NULL,
    manifest_hash text NOT NULL, environment_profile_hash text NOT NULL,
    principal jsonb NOT NULL, status text NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued','running','succeeded','partial','failed','cancelled','expired')),
    revision bigint NOT NULL DEFAULT 0, event_seq bigint NOT NULL DEFAULT 0,
    event_floor bigint NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    queue_deadline timestamptz NOT NULL, expires_at timestamptz NOT NULL,
    execution_deadline timestamptz, execution_started_at timestamptz,
    execution_used_ms bigint NOT NULL DEFAULT 0,
    owner_id text, cancel_requested boolean NOT NULL DEFAULT false,
    recovery_required boolean NOT NULL DEFAULT false, result jsonb, error_code text,
    UNIQUE (session_id, request_id)
);
CREATE INDEX runs_queue ON runtime.runs (created_at,run_id) WHERE status = 'queued';
ALTER TABLE runtime.sessions ADD CONSTRAINT sessions_active_run_fk
    FOREIGN KEY (active_run_id) REFERENCES runtime.runs (run_id);
CREATE TABLE runtime.events (
    run_id text NOT NULL REFERENCES runtime.runs, seq bigint NOT NULL,
    type text NOT NULL, payload jsonb NOT NULL,
    timestamp timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (run_id,seq)
);
CREATE UNIQUE INDEX events_terminal ON runtime.events (run_id)
    WHERE type IN ('run.completed','run.failed','run.cancelled','run.expired');
CREATE TABLE runtime.commits (
    commit_id text PRIMARY KEY, run_id text NOT NULL UNIQUE REFERENCES runtime.runs,
    candidate_hash text NOT NULL, validation jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE runtime.turns (
    session_id text NOT NULL REFERENCES runtime.sessions, revision bigint NOT NULL,
    run_id text NOT NULL UNIQUE REFERENCES runtime.runs, messages jsonb NOT NULL,
    PRIMARY KEY (session_id,revision)
);
CREATE TABLE runtime.cancel_requests (
    run_id text NOT NULL REFERENCES runtime.runs, request_id text NOT NULL,
    PRIMARY KEY (run_id,request_id)
);
CREATE TABLE runtime.worker_registration (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    identity text NOT NULL, heartbeat_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    active_run_id text REFERENCES runtime.runs,
    state text NOT NULL CHECK (state IN ('idle','running','draining'))
);
CREATE TABLE runtime.audit (
    audit_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id text, subject_id text, action text NOT NULL, resource_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

-- === 0002_writes.sql ===
-- M2 追加业务表；不改写历史0001或官方checkpoint内部表。
ALTER TABLE runtime.runs DROP CONSTRAINT runs_status_check;
ALTER TABLE runtime.runs ADD CONSTRAINT runs_status_check CHECK (
    status IN ('queued','running','waiting_approval','reconciling','succeeded','partial','failed','cancelled','expired')
);
ALTER TABLE runtime.runs ADD COLUMN tool_dispatches integer NOT NULL DEFAULT 0;
ALTER TABLE runtime.runs ADD COLUMN suspension jsonb;
CREATE TABLE runtime.operations (
    operation_id text PRIMARY KEY, run_id text NOT NULL REFERENCES runtime.runs,
    logical_call_id text NOT NULL, principal jsonb NOT NULL, tool jsonb NOT NULL,
    tool_hash text NOT NULL, arguments jsonb NOT NULL, args_hash text NOT NULL,
    action_key text NOT NULL, plan_hash text NOT NULL, binding_hash text NOT NULL,
    approval_id text NOT NULL UNIQUE,
    state text NOT NULL CHECK (state IN ('prepared','dispatched','unknown','succeeded','not_executed','rejected')),
    attempts integer NOT NULL DEFAULT 0, first_dispatch_at timestamptz,
    receipt jsonb, output_error text, reconcile_count integer NOT NULL DEFAULT 0,
    reconcile_token text, UNIQUE(run_id,logical_call_id)
);
CREATE INDEX operations_run_state ON runtime.operations(run_id,state);
CREATE TABLE runtime.approvals (
    approval_id text PRIMARY KEY, operation_id text NOT NULL UNIQUE REFERENCES runtime.operations,
    binding_hash text NOT NULL, revision bigint NOT NULL DEFAULT 0,
    state text NOT NULL DEFAULT 'pending' CHECK(state IN ('pending','approved','rejected')),
    expires_at timestamptz NOT NULL, decided_by text,
    decision_request_id text, decision_hash text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE runtime.business_action_guards (
    tenant_id text NOT NULL, application_id text NOT NULL, action_key text NOT NULL,
    operation_id text NOT NULL REFERENCES runtime.operations,
    PRIMARY KEY(tenant_id,application_id,action_key)
);
CREATE TABLE runtime.tool_attempts (
    attempt_id text PRIMARY KEY, operation_id text NOT NULL REFERENCES runtime.operations,
    ordinal integer NOT NULL, state text NOT NULL CHECK(state IN ('dispatched','unknown','succeeded','not_executed')),
    dispatched_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at timestamptz, UNIQUE(operation_id,ordinal)
);
CREATE TABLE runtime.reconciliation_records (
    token text PRIMARY KEY, operation_id text NOT NULL REFERENCES runtime.operations,
    run_id text NOT NULL REFERENCES runtime.runs,
    request_id text NOT NULL, actor text NOT NULL,
    result jsonb, created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(run_id,request_id)
);

-- === 0003_execution.sql ===
-- 开发执行装配：持久模型/只读工具尝试、预算及本机终止证明。
ALTER TABLE runtime.runs ADD COLUMN model_steps integer NOT NULL DEFAULT 0;
ALTER TABLE runtime.runs ADD COLUMN model_reserved_tokens bigint NOT NULL DEFAULT 0;
ALTER TABLE runtime.worker_registration ADD COLUMN process jsonb;
ALTER TABLE runtime.tool_attempts ADD COLUMN requires_reconciliation boolean NOT NULL DEFAULT false;
CREATE TABLE runtime.model_calls (
    model_call_id text PRIMARY KEY, run_id text NOT NULL REFERENCES runtime.runs,
    input_hash text NOT NULL, request_fingerprint text NOT NULL, request jsonb NOT NULL,
    state text NOT NULL CHECK(state IN ('dispatched','succeeded','failed','unknown')),
    result jsonb, failure jsonb, retry_intent text NOT NULL DEFAULT 'never',
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(run_id,input_hash)
);
CREATE TABLE runtime.read_operations (
    operation_id text PRIMARY KEY, run_id text NOT NULL REFERENCES runtime.runs,
    logical_call_id text NOT NULL, tool_name text NOT NULL, spec_hash text NOT NULL,
    args_hash text NOT NULL, arguments jsonb NOT NULL, attempt_id text NOT NULL,
    state text NOT NULL CHECK(state IN ('dispatched','succeeded','failed','unknown')),
    receipt jsonb, UNIQUE(run_id,logical_call_id)
);
CREATE TABLE runtime.terminated_workers (
    identity text PRIMARY KEY, process jsonb NOT NULL, proof jsonb NOT NULL,
    actor jsonb NOT NULL, verified_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE runtime.answer_drafts (
    run_id text PRIMARY KEY REFERENCES runtime.runs, draft_id text NOT NULL UNIQUE,
    model_attempt_id text NOT NULL, candidate_hash text NOT NULL, candidate jsonb NOT NULL,
    published_offset integer NOT NULL DEFAULT 0,
    state text NOT NULL CHECK(state IN ('published','committed','invalid'))
);
CREATE TABLE runtime.read_windows (
    tenant_id text NOT NULL, subject_id text NOT NULL, application_id text NOT NULL,
    window_start timestamptz NOT NULL, used integer NOT NULL,
    PRIMARY KEY(tenant_id,subject_id,application_id)
);
CREATE TABLE runtime.sse_connections (
    token text PRIMARY KEY, tenant_id text NOT NULL, subject_id text NOT NULL,
    application_id text NOT NULL, expires_at timestamptz NOT NULL
);

-- === 0004_extensions.sql ===
-- 关键扩展决定为私有运行审计；同输入重放只能复用相同决定。
CREATE TABLE runtime.extension_decisions (
    run_id text NOT NULL REFERENCES runtime.runs(run_id),
    extension_id text NOT NULL,
    extension_version text NOT NULL,
    invocation_fingerprint text NOT NULL,
    stage text NOT NULL,
    spec jsonb NOT NULL,
    invocation jsonb NOT NULL,
    decision jsonb NOT NULL,
    decision_hash text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY(run_id, extension_id, extension_version, invocation_fingerprint)
);

-- === 0005_artifacts.sql ===
-- 产物正文只追加；撤权字段允许单向更新，清理在M4-06另行实现。
CREATE TABLE runtime.artifacts (
    artifact_ref text PRIMARY KEY,
    run_id text NOT NULL REFERENCES runtime.runs(run_id),
    session_id text NOT NULL REFERENCES runtime.sessions(session_id),
    operation_id text NOT NULL,
    receipt_hash text NOT NULL,
    media_type text NOT NULL CHECK (media_type IN ('text/plain','application/json')),
    body text NOT NULL,
    content_hash text NOT NULL CHECK (content_hash ~ '^[a-f0-9]{64}$'),
    total_chars integer NOT NULL CHECK (total_chars=char_length(body)),
    total_bytes integer NOT NULL CHECK (total_bytes=octet_length(body) AND total_bytes<=1048576),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    expires_at timestamptz NOT NULL,
    revoked_at timestamptz,
    UNIQUE(run_id,operation_id)
);
CREATE INDEX artifacts_session ON runtime.artifacts(session_id);
CREATE FUNCTION runtime.protect_artifact_content() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(NEW)-'revoked_at') IS DISTINCT FROM (to_jsonb(OLD)-'revoked_at')
       OR (OLD.revoked_at IS NOT NULL AND NEW.revoked_at IS DISTINCT FROM OLD.revoked_at) THEN
        RAISE EXCEPTION 'artifact content is immutable';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER artifacts_immutable BEFORE UPDATE ON runtime.artifacts
    FOR EACH ROW EXECUTE FUNCTION runtime.protect_artifact_content();

-- === 0006_artifact_retention.sql ===
-- 只登记删除意图及撤权；完整正文副本传播/清理器留待M4-06。
CREATE TABLE runtime.artifact_deletion_requests (
    session_id text NOT NULL REFERENCES runtime.sessions(session_id),
    request_id text NOT NULL,
    artifact_ref text NOT NULL REFERENCES runtime.artifacts(artifact_ref),
    request_hash text NOT NULL CHECK (request_hash ~ '^[a-f0-9]{64}$'),
    expected_content_hash text NOT NULL CHECK (expected_content_hash ~ '^[a-f0-9]{64}$'),
    actor jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY(session_id,request_id)
);
CREATE INDEX artifact_deletion_ref ON runtime.artifact_deletion_requests(artifact_ref);
CREATE INDEX read_operations_artifact_ref ON runtime.read_operations((arguments->>'artifact_ref'))
    WHERE tool_name='read_artifact';
CREATE FUNCTION runtime.protect_artifact_deletion() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'artifact deletion intent is immutable';
END;
$$;
CREATE TRIGGER artifact_deletion_immutable BEFORE UPDATE OR DELETE ON runtime.artifact_deletion_requests
    FOR EACH ROW EXECUTE FUNCTION runtime.protect_artifact_deletion();
CREATE FUNCTION runtime.require_artifact_cleanup() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'artifact cleanup executor is not installed';
END;
$$;
CREATE TRIGGER artifacts_cleanup_required BEFORE DELETE ON runtime.artifacts
    FOR EACH ROW EXECUTE FUNCTION runtime.require_artifact_cleanup();

-- === 0007_context_purpose.sql ===
-- 不改变v1供应商请求/指纹；摘要身份在父run的同一调用账本中独立持久绑定。
ALTER TABLE runtime.model_calls ADD COLUMN purpose text NOT NULL DEFAULT 'answer'
    CHECK (purpose IN ('answer','context_summary'));
ALTER TABLE runtime.model_calls ADD COLUMN purpose_ref text;
ALTER TABLE runtime.model_calls ADD COLUMN purpose_binding jsonb;
ALTER TABLE runtime.model_calls ADD CONSTRAINT model_call_purpose_binding CHECK (
    (purpose='answer' AND purpose_ref IS NULL AND purpose_binding IS NULL)
    OR (purpose='context_summary' AND purpose_ref IS NOT NULL AND purpose_binding IS NOT NULL)
);
CREATE UNIQUE INDEX model_calls_summary_identity ON runtime.model_calls(run_id,purpose_ref)
    WHERE purpose='context_summary';

-- === 0008_context_summaries.sql ===
-- 候选为运行审计；会话摘要和游标只随成功业务事务发布。
ALTER TABLE runtime.sessions ADD COLUMN summary_cursor_hash text;
CREATE TABLE runtime.summary_candidates (
    run_id text PRIMARY KEY REFERENCES runtime.runs(run_id),
    session_id text NOT NULL REFERENCES runtime.sessions(session_id),
    source_revision bigint NOT NULL CHECK (source_revision>=0),
    expected_cursor_hash text,
    candidate jsonb NOT NULL,
    candidate_hash text NOT NULL CHECK (candidate_hash ~ '^[a-f0-9]{64}$'),
    state text NOT NULL DEFAULT 'staged' CHECK (state IN ('staged','committed','invalid')),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    expires_at timestamptz NOT NULL,
    invalidation_code text,
    commit_id text REFERENCES runtime.commits(commit_id),
    CHECK ((state='staged' AND commit_id IS NULL AND invalidation_code IS NULL)
        OR (state='committed' AND commit_id IS NOT NULL AND invalidation_code IS NULL)
        OR (state='invalid' AND commit_id IS NULL AND invalidation_code IS NOT NULL))
);
CREATE TABLE runtime.session_summaries (
    session_id text PRIMARY KEY REFERENCES runtime.sessions(session_id),
    candidate jsonb NOT NULL,
    covered_revision bigint NOT NULL CHECK (covered_revision>=1),
    committed_revision bigint NOT NULL,
    cursor_hash text NOT NULL CHECK (cursor_hash ~ '^[a-f0-9]{64}$'),
    commit_run_id text NOT NULL REFERENCES runtime.runs(run_id),
    commit_id text NOT NULL REFERENCES runtime.commits(commit_id),
    CHECK (committed_revision>covered_revision)
);
CREATE FUNCTION runtime.protect_summary_candidate() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(NEW)-ARRAY['state','invalidation_code','commit_id']) IS DISTINCT FROM
       (to_jsonb(OLD)-ARRAY['state','invalidation_code','commit_id'])
       OR (OLD.state<>'staged' AND NEW IS DISTINCT FROM OLD)
       OR (OLD.state='staged' AND NEW.state NOT IN ('staged','committed','invalid')) THEN
        RAISE EXCEPTION 'summary candidate is immutable';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER summary_candidate_immutable BEFORE UPDATE ON runtime.summary_candidates
    FOR EACH ROW EXECUTE FUNCTION runtime.protect_summary_candidate();

-- === 0009_retention.sql ===
-- 显式保留管理；不改官方saver，不级联审批、回执、guard或知识表。
ALTER TABLE runtime.sessions ADD COLUMN created_at timestamptz NOT NULL DEFAULT clock_timestamp();
ALTER TABLE runtime.sessions ADD COLUMN revoked_at timestamptz;
ALTER TABLE runtime.sessions ADD COLUMN purged_at timestamptz;
ALTER TABLE runtime.sessions ADD COLUMN retain_until timestamptz;
ALTER TABLE runtime.sessions ADD COLUMN legal_hold boolean NOT NULL DEFAULT false;
ALTER TABLE runtime.sessions ADD COLUMN retention_policy jsonb NOT NULL DEFAULT
    '{"version":"core-retention@1","session_seconds":2592000,"event_seconds":604800,"trace_seconds":604800,"private_seconds":7776000,"max_runs":256,"max_jobs":256,"max_attempts":3,"recheck_seconds":300,"external_trace_copies":false}';
CREATE TABLE runtime.cleanup_jobs (
    job_id text PRIMARY KEY,
    session_id text NOT NULL REFERENCES runtime.sessions,
    request_id text NOT NULL, request_hash text NOT NULL CHECK(request_hash ~ '^[a-f0-9]{64}$'),
    request jsonb NOT NULL, policy jsonb NOT NULL,
    kind text NOT NULL CHECK(kind IN ('session','events','artifact','trace','extensions')),
    phase text NOT NULL DEFAULT 'copies' CHECK(phase IN ('copies','payloads','done')),
    state text NOT NULL DEFAULT 'pending'
        CHECK(state IN ('pending','blocked','running','retry','manual','completed')),
    attempts integer NOT NULL DEFAULT 0 CHECK(attempts BETWEEN 0 AND 3),
    reasons jsonb NOT NULL DEFAULT '[]', target jsonb,
    token text, next_check_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(session_id,request_id)
);
CREATE INDEX cleanup_session ON runtime.cleanup_jobs(session_id,state);
ALTER TABLE runtime.artifacts ADD COLUMN purged_at timestamptz;
ALTER TABLE runtime.artifacts ALTER COLUMN body DROP NOT NULL;
ALTER TABLE runtime.artifacts ADD CONSTRAINT artifact_body_lifecycle CHECK
    ((body IS NOT NULL AND purged_at IS NULL) OR
     (body IS NULL AND purged_at IS NOT NULL AND revoked_at IS NOT NULL));
-- 原身份/hash/大小保留。清空只在已锁定会话、运行及running任务的业务事务中允许。
CREATE OR REPLACE FUNCTION runtime.protect_artifact_content() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(NEW)-ARRAY['revoked_at','purged_at','body']) IS DISTINCT FROM
       (to_jsonb(OLD)-ARRAY['revoked_at','purged_at','body'])
       OR (OLD.revoked_at IS NOT NULL AND NEW.revoked_at IS DISTINCT FROM OLD.revoked_at)
       OR (OLD.purged_at IS NOT NULL AND NEW IS DISTINCT FROM OLD) THEN
        RAISE EXCEPTION 'artifact content is immutable';
    END IF;
    IF NEW.body IS DISTINCT FROM OLD.body OR NEW.purged_at IS DISTINCT FROM OLD.purged_at THEN
        IF NEW.body IS NOT NULL OR NEW.purged_at IS NULL OR NOT EXISTS (
            SELECT 1 FROM runtime.cleanup_jobs j WHERE j.job_id=current_setting('runtime.cleanup_job',true)
              AND j.session_id=OLD.session_id AND j.state='running' AND j.phase='payloads'
              AND (j.kind='session' OR (j.kind='artifact' AND j.request->>'artifact_ref'=OLD.artifact_ref))
        ) THEN
            RAISE EXCEPTION 'authorized cleanup required';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;
CREATE FUNCTION runtime.protect_cleanup_identity() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(NEW)-ARRAY['phase','state','attempts','reasons','target','token','next_check_at','updated_at'])
        IS DISTINCT FROM
       (to_jsonb(OLD)-ARRAY['phase','state','attempts','reasons','target','token','next_check_at','updated_at'])
       OR NEW.attempts<OLD.attempts OR (OLD.state='completed' AND NEW IS DISTINCT FROM OLD)
       OR (OLD.target IS NOT NULL AND NEW.target IS DISTINCT FROM OLD.target) THEN
        RAISE EXCEPTION 'immutable cleanup identity';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER cleanup_identity BEFORE UPDATE ON runtime.cleanup_jobs
FOR EACH ROW EXECUTE FUNCTION runtime.protect_cleanup_identity();
CREATE FUNCTION runtime.protect_session_revocation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (OLD.revoked_at IS NOT NULL AND NEW.revoked_at IS DISTINCT FROM OLD.revoked_at)
       OR (OLD.purged_at IS NOT NULL AND NEW.purged_at IS DISTINCT FROM OLD.purged_at)
       OR NEW.created_at IS DISTINCT FROM OLD.created_at OR NEW.retention_policy IS DISTINCT FROM OLD.retention_policy THEN
        RAISE EXCEPTION 'session lifecycle cannot be reset';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER session_revocation BEFORE UPDATE ON runtime.sessions
FOR EACH ROW EXECUTE FUNCTION runtime.protect_session_revocation();

-- === 0010_evaluation_contexts.sql ===
-- M5-02：累计评测准入与单向撤销；只追加，不修改旧迁移或官方checkpoint。
ALTER TABLE runtime.evaluation_contexts
    ADD COLUMN session_count bigint NOT NULL DEFAULT 0 CHECK (session_count >= 0),
    ADD COLUMN run_count bigint NOT NULL DEFAULT 0 CHECK (run_count >= 0);

UPDATE runtime.evaluation_contexts e SET
    session_count=(SELECT count(*) FROM runtime.sessions s WHERE s.evaluation_context_id=e.context_id),
    run_count=(SELECT count(*) FROM runtime.runs r JOIN runtime.sessions s USING(session_id)
               WHERE s.evaluation_context_id=e.context_id);

CREATE TABLE runtime.evaluation_revocations (
    context_id text NOT NULL REFERENCES runtime.evaluation_contexts(context_id),
    request_id text NOT NULL,
    request_hash text NOT NULL CHECK (request_hash ~ '^[a-f0-9]{64}$'),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY(context_id,request_id)
);
CREATE INDEX evaluation_contexts_owner
    ON runtime.evaluation_contexts(tenant_id,application_id,subject_id,expires_at);

INSERT INTO runtime.schema_versions (version) VALUES (1) ON CONFLICT (version) DO NOTHING;
