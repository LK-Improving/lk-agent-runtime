-- LK Agent Runtime 用户长期记忆可选扩展基线迁移
-- 独立 Schema（runtime_user_memory），与 core Schema（runtime）及官方 checkpoint 表解耦，不随 core 迁移自动执行。

CREATE SCHEMA IF NOT EXISTS runtime_user_memory;

CREATE TABLE IF NOT EXISTS runtime_user_memory.schema_versions (
    version integer PRIMARY KEY,
    installed_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE runtime_user_memory.user_memory_items (
    memory_id text PRIMARY KEY,
    tenant_id text NOT NULL,
    subject_id text NOT NULL,
    application_id text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('constraint', 'preference')),
    item_key text,
    text text CHECK (text IS NULL OR length(text) BETWEEN 1 AND 200),
    content_hash text NOT NULL CHECK (content_hash ~ '^[a-f0-9]{64}$'),
    source_kind text NOT NULL CHECK (source_kind IN ('user_api', 'confirmed_proposal')),
    source_ref jsonb NOT NULL DEFAULT '{}'::jsonb,
    revision integer NOT NULL DEFAULT 1 CHECK (revision >= 1),
    state text NOT NULL DEFAULT 'active' CHECK (state IN ('active', 'deleted')),
    idempotency_key text NOT NULL,
    request_fingerprint text NOT NULL CHECK (request_fingerprint ~ '^[a-f0-9]{64}$'),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    deleted_at timestamptz,
    purged_at timestamptz,
    UNIQUE (tenant_id, subject_id, application_id, idempotency_key),
    CHECK (
        (state = 'active' AND text IS NOT NULL AND deleted_at IS NULL AND purged_at IS NULL)
        OR (state = 'deleted' AND text IS NULL AND deleted_at IS NOT NULL AND purged_at IS NOT NULL)
    )
);

CREATE INDEX user_memory_items_active_scope_idx
    ON runtime_user_memory.user_memory_items (tenant_id, subject_id, application_id, kind)
    WHERE state = 'active';

CREATE UNIQUE INDEX user_memory_items_active_key_uidx
    ON runtime_user_memory.user_memory_items (tenant_id, subject_id, application_id, kind, item_key)
    WHERE state = 'active' AND item_key IS NOT NULL;

CREATE TABLE runtime_user_memory.user_memory_proposals (
    proposal_id text PRIMARY KEY,
    tenant_id text NOT NULL,
    subject_id text NOT NULL,
    application_id text NOT NULL,
    run_id text NOT NULL REFERENCES runtime.runs(run_id),
    session_id text NOT NULL REFERENCES runtime.sessions(session_id),
    operation_id text NOT NULL,
    logical_call_id text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('constraint', 'preference')),
    item_key text,
    text text CHECK (text IS NULL OR length(text) BETWEEN 1 AND 200),
    request_fingerprint text NOT NULL CHECK (request_fingerprint ~ '^[a-f0-9]{64}$'),
    state text NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'confirmed', 'rejected', 'expired')),
    expires_at timestamptz NOT NULL,
    memory_id text REFERENCES runtime_user_memory.user_memory_items(memory_id),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    decided_at timestamptz,
    purged_at timestamptz,
    UNIQUE (run_id, logical_call_id),
    CHECK ((state = 'confirmed') = (memory_id IS NOT NULL)),
    CHECK (state NOT IN ('rejected', 'expired') OR (text IS NULL AND purged_at IS NOT NULL)),
    CHECK (state = 'pending' OR decided_at IS NOT NULL)
);

CREATE INDEX user_memory_proposals_scope_idx
    ON runtime_user_memory.user_memory_proposals (tenant_id, subject_id, application_id, state, expires_at);

CREATE INDEX user_memory_proposals_session_idx
    ON runtime_user_memory.user_memory_proposals (session_id);

CREATE TABLE runtime_user_memory.run_user_memory_snapshots (
    run_id text PRIMARY KEY REFERENCES runtime.runs(run_id),
    session_id text NOT NULL REFERENCES runtime.sessions(session_id),
    payload jsonb,
    content_hash text NOT NULL CHECK (content_hash ~ '^[a-f0-9]{64}$'),
    captured_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    purged_at timestamptz,
    CHECK ((payload IS NULL) = (purged_at IS NOT NULL))
);

CREATE INDEX run_user_memory_snapshots_session_idx
    ON runtime_user_memory.run_user_memory_snapshots (session_id);

CREATE OR REPLACE FUNCTION runtime_user_memory.protect_snapshot_content() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'run user memory snapshot cannot be deleted';
    END IF;
    IF OLD.payload IS NOT NULL AND NEW.payload IS NULL AND NEW.purged_at IS NOT NULL
       AND (to_jsonb(OLD) - ARRAY['payload', 'purged_at']) = (to_jsonb(NEW) - ARRAY['payload', 'purged_at'])
       AND EXISTS (
           SELECT 1 FROM runtime.cleanup_jobs j
           WHERE j.job_id = current_setting('runtime.cleanup_job', true)
             AND j.session_id = OLD.session_id
             AND j.kind = 'session'
             AND j.state = 'running'
             AND j.phase = 'payloads'
       ) THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION 'run user memory snapshot is immutable except authorized session cleanup';
END;
$$;

CREATE TRIGGER protect_run_user_memory_snapshot
    BEFORE UPDATE OR DELETE ON runtime_user_memory.run_user_memory_snapshots
    FOR EACH ROW EXECUTE FUNCTION runtime_user_memory.protect_snapshot_content();

INSERT INTO runtime_user_memory.schema_versions (version) VALUES (1) ON CONFLICT (version) DO NOTHING;
