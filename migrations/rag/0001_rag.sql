-- LK Agent Runtime RAG 可选扩展数据库基线迁移（合并自原 rag/0001 ~ 0005）

-- === 0001_retrieval_models.sql ===
-- 可选检索调用账本，与core schema4和官方checkpoint表独立。
CREATE SCHEMA IF NOT EXISTS runtime_rag;
CREATE TABLE IF NOT EXISTS runtime_rag.schema_versions (
    version integer PRIMARY KEY,
    installed_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE runtime_rag.model_contexts (
    context_id text PRIMARY KEY,
    tenant_id text NOT NULL,
    application_id text NOT NULL,
    owner_kind text NOT NULL CHECK (owner_kind IN ('run','ingestion_job')),
    owner_id text NOT NULL,
    knowledge_base_id text NOT NULL,
    scope jsonb NOT NULL,
    limits jsonb NOT NULL,
    calls_used integer NOT NULL DEFAULT 0 CHECK(calls_used >= 0),
    input_bytes_used bigint NOT NULL DEFAULT 0 CHECK(input_bytes_used >= 0),
    deadline timestamptz NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(tenant_id,application_id,owner_kind,owner_id,knowledge_base_id)
);
CREATE TABLE runtime_rag.model_calls (
    context_id text NOT NULL REFERENCES runtime_rag.model_contexts(context_id),
    call_id text NOT NULL,
    attempt_id text NOT NULL UNIQUE,
    request_fingerprint text NOT NULL,
    binding_hash text NOT NULL,
    task_type text NOT NULL CHECK(task_type IN ('embedding','rerank')),
    input_bytes bigint NOT NULL CHECK(input_bytes > 0),
    state text NOT NULL CHECK(state IN ('reserved','succeeded','failed')),
    result jsonb,
    failure jsonb,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at timestamptz,
    PRIMARY KEY(context_id,call_id),
    CHECK((state='succeeded') = (result IS NOT NULL)),
    CHECK((state='failed') = (failure IS NOT NULL))
);

-- === 0002_ingestion.sql ===
-- 正式入库独立前向迁移；正文/版本不可变，状态与撤权字段只由受控仓库方法更新。
CREATE TABLE runtime_rag.knowledge_bases (
    tenant_id text NOT NULL,
    application_id text NOT NULL,
    knowledge_base_id text NOT NULL,
    created_by text NOT NULL,
    revoked_at timestamptz,
    PRIMARY KEY(tenant_id, application_id, knowledge_base_id)
);
CREATE TABLE runtime_rag.knowledge_grants (
    tenant_id text NOT NULL,
    application_id text NOT NULL,
    knowledge_base_id text NOT NULL,
    subject_id text NOT NULL,
    PRIMARY KEY(tenant_id, application_id, knowledge_base_id, subject_id),
    FOREIGN KEY(tenant_id, application_id, knowledge_base_id)
      REFERENCES runtime_rag.knowledge_bases
);
CREATE TABLE runtime_rag.documents (
    tenant_id text NOT NULL,
    application_id text NOT NULL,
    knowledge_base_id text NOT NULL,
    document_id text NOT NULL,
    revoked_at timestamptz,
    PRIMARY KEY(tenant_id, application_id, knowledge_base_id, document_id),
    FOREIGN KEY(tenant_id, application_id, knowledge_base_id)
      REFERENCES runtime_rag.knowledge_bases
);
CREATE TABLE runtime_rag.ingestion_jobs (
    job_id text PRIMARY KEY,
    tenant_id text NOT NULL,
    application_id text NOT NULL,
    knowledge_base_id text NOT NULL,
    document_id text NOT NULL,
    subject_id text NOT NULL,
    request_id text NOT NULL,
    fingerprint text NOT NULL,
    version_id text NOT NULL UNIQUE,
    source jsonb NOT NULL,
    upload jsonb NOT NULL,
    profile jsonb NOT NULL,
    state text NOT NULL CHECK(state IN ('queued','storing','parsing','persisting','succeeded','failed')),
    chunks_written integer NOT NULL DEFAULT 0 CHECK(chunks_written >= 0),
    error_code text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(tenant_id, application_id, knowledge_base_id, request_id),
    FOREIGN KEY(tenant_id, application_id, knowledge_base_id, document_id)
      REFERENCES runtime_rag.documents,
    CHECK((state='failed') = (error_code IS NOT NULL))
);
CREATE TABLE runtime_rag.document_versions (
    version_id text PRIMARY KEY REFERENCES runtime_rag.ingestion_jobs(version_id),
    job_id text NOT NULL UNIQUE REFERENCES runtime_rag.ingestion_jobs(job_id),
    source jsonb NOT NULL,
    parser_profile jsonb NOT NULL,
    content_hash text NOT NULL,
    chunk_count integer NOT NULL CHECK(chunk_count BETWEEN 1 AND 1000),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE runtime_rag.chunks (
    chunk_id text PRIMARY KEY,
    version_id text NOT NULL REFERENCES runtime_rag.document_versions,
    ordinal integer NOT NULL CHECK(ordinal BETWEEN 0 AND 999),
    start_offset integer NOT NULL CHECK(start_offset >= 0),
    end_offset integer NOT NULL CHECK(end_offset > start_offset),
    body text NOT NULL CHECK(length(body) BETWEEN 1 AND 8000),
    body_hash text NOT NULL,
    UNIQUE(version_id, ordinal),
    CHECK(length(body) = end_offset - start_offset)
);
CREATE FUNCTION runtime_rag.reject_content_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'immutable ingestion content';
END;
$$;
CREATE TRIGGER immutable_document_version BEFORE UPDATE ON runtime_rag.document_versions
FOR EACH ROW EXECUTE FUNCTION runtime_rag.reject_content_update();
CREATE TRIGGER immutable_chunk BEFORE UPDATE ON runtime_rag.chunks
FOR EACH ROW EXECUTE FUNCTION runtime_rag.reject_content_update();

-- === 0003_index_snapshots.sql ===
-- 可选正式双路索引；不修改既有正文/切片与官方saver。
ALTER TABLE runtime_rag.chunks ADD CONSTRAINT chunk_version_hash_identity
UNIQUE(version_id,chunk_id,body_hash);
CREATE TABLE runtime_rag.index_jobs (
    job_id text PRIMARY KEY,
    generation_id text NOT NULL UNIQUE,
    tenant_id text NOT NULL,
    application_id text NOT NULL,
    knowledge_base_id text NOT NULL,
    subject_id text NOT NULL,
    request_id text NOT NULL,
    fingerprint text NOT NULL,
    version_ids jsonb NOT NULL,
    binding jsonb NOT NULL,
    scope jsonb NOT NULL,
    members_hash text NOT NULL,
    chunk_count integer NOT NULL CHECK(chunk_count BETWEEN 1 AND 1000),
    state text NOT NULL CHECK(state IN ('queued','building','ready','failed','offline')),
    batches_written integer NOT NULL DEFAULT 0 CHECK(batches_written >= 0),
    batches_expected integer NOT NULL DEFAULT 0 CHECK(batches_expected BETWEEN 0 AND 128),
    error_code text,
    readiness jsonb,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(tenant_id,application_id,knowledge_base_id,request_id),
    UNIQUE(tenant_id,application_id,knowledge_base_id,generation_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id) REFERENCES runtime_rag.knowledge_bases,
    CHECK((state='failed') = (error_code IS NOT NULL)),
    CHECK(state NOT IN ('ready','offline') OR readiness IS NOT NULL)
);
CREATE TABLE runtime_rag.generation_members (
    generation_id text NOT NULL REFERENCES runtime_rag.index_jobs(generation_id),
    chunk_id text NOT NULL REFERENCES runtime_rag.chunks,
    version_id text NOT NULL REFERENCES runtime_rag.document_versions,
    body_hash text NOT NULL,
    PRIMARY KEY(generation_id,chunk_id),
    FOREIGN KEY(version_id,chunk_id,body_hash) REFERENCES runtime_rag.chunks(version_id,chunk_id,body_hash)
);
CREATE TABLE runtime_rag.knowledge_snapshots (
    snapshot_id text PRIMARY KEY,
    tenant_id text NOT NULL,
    application_id text NOT NULL,
    knowledge_base_id text NOT NULL,
    generation_id text NOT NULL REFERENCES runtime_rag.index_jobs(generation_id),
    content_hash text NOT NULL,
    state text NOT NULL CHECK(state IN ('published','offline')),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(generation_id),
    UNIQUE(tenant_id,application_id,knowledge_base_id,snapshot_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id,generation_id)
      REFERENCES runtime_rag.index_jobs(tenant_id,application_id,knowledge_base_id,generation_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id) REFERENCES runtime_rag.knowledge_bases
);
CREATE TABLE runtime_rag.snapshot_members (
    snapshot_id text NOT NULL REFERENCES runtime_rag.knowledge_snapshots,
    chunk_id text NOT NULL REFERENCES runtime_rag.chunks,
    version_id text NOT NULL REFERENCES runtime_rag.document_versions,
    body_hash text NOT NULL,
    PRIMARY KEY(snapshot_id,chunk_id),
    FOREIGN KEY(version_id,chunk_id,body_hash) REFERENCES runtime_rag.chunks(version_id,chunk_id,body_hash)
);
CREATE TABLE runtime_rag.active_snapshots (
    tenant_id text NOT NULL,
    application_id text NOT NULL,
    knowledge_base_id text NOT NULL,
    snapshot_id text REFERENCES runtime_rag.knowledge_snapshots,
    revision bigint NOT NULL DEFAULT 0 CHECK(revision >= 0),
    PRIMARY KEY(tenant_id,application_id,knowledge_base_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id,snapshot_id)
      REFERENCES runtime_rag.knowledge_snapshots(tenant_id,application_id,knowledge_base_id,snapshot_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id) REFERENCES runtime_rag.knowledge_bases
);
CREATE TABLE runtime_rag.index_audit (
    audit_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id text NOT NULL,
    application_id text NOT NULL,
    knowledge_base_id text NOT NULL,
    subject_id text NOT NULL,
    action text NOT NULL,
    resource_id text NOT NULL,
    details jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TRIGGER immutable_generation_member BEFORE UPDATE ON runtime_rag.generation_members
FOR EACH ROW EXECUTE FUNCTION runtime_rag.reject_content_update();
CREATE TRIGGER immutable_snapshot_member BEFORE UPDATE ON runtime_rag.snapshot_members
FOR EACH ROW EXECUTE FUNCTION runtime_rag.reject_content_update();
CREATE FUNCTION runtime_rag.protect_index_identity() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(OLD) - ARRAY['state','batches_written','batches_expected','error_code','readiness','updated_at'])
       IS DISTINCT FROM
       (to_jsonb(NEW) - ARRAY['state','batches_written','batches_expected','error_code','readiness','updated_at']) THEN
        RAISE EXCEPTION 'immutable index identity';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER immutable_index_identity BEFORE UPDATE ON runtime_rag.index_jobs
FOR EACH ROW EXECUTE FUNCTION runtime_rag.protect_index_identity();
CREATE FUNCTION runtime_rag.protect_snapshot_identity() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(OLD) - 'state') IS DISTINCT FROM (to_jsonb(NEW) - 'state') THEN
        RAISE EXCEPTION 'immutable snapshot identity';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER immutable_snapshot_identity BEFORE UPDATE ON runtime_rag.knowledge_snapshots
FOR EACH ROW EXECUTE FUNCTION runtime_rag.protect_snapshot_identity();

-- === 0004_retrieval.sql ===
-- 运行检索扩展；需先安装core业务迁移及rag0001～0003，不自动执行。
CREATE TABLE runtime_rag.knowledge_read_grants (
    tenant_id text NOT NULL, application_id text NOT NULL, knowledge_base_id text NOT NULL,
    subject_id text NOT NULL,
    PRIMARY KEY(tenant_id,application_id,knowledge_base_id,subject_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id) REFERENCES runtime_rag.knowledge_bases
);
CREATE TABLE runtime_rag.document_access (
    tenant_id text NOT NULL, application_id text NOT NULL, knowledge_base_id text NOT NULL,
    document_id text NOT NULL, restricted boolean NOT NULL DEFAULT true,
    PRIMARY KEY(tenant_id,application_id,knowledge_base_id,document_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id,document_id) REFERENCES runtime_rag.documents
);
CREATE TABLE runtime_rag.document_read_grants (
    tenant_id text NOT NULL, application_id text NOT NULL, knowledge_base_id text NOT NULL,
    document_id text NOT NULL, subject_id text NOT NULL,
    PRIMARY KEY(tenant_id,application_id,knowledge_base_id,document_id,subject_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id,document_id) REFERENCES runtime_rag.documents
);
CREATE TABLE runtime_rag.retrieval_requests (
    retrieval_id text PRIMARY KEY,
    run_id text NOT NULL REFERENCES runtime.runs,
    knowledge_base_id text NOT NULL,
    tenant_id text NOT NULL, application_id text NOT NULL, subject_id text NOT NULL,
    request_id text NOT NULL, fingerprint text NOT NULL,
    ticket jsonb NOT NULL,
    parent_reserved_tokens bigint NOT NULL CHECK(parent_reserved_tokens > 0),
    state text NOT NULL CHECK(state IN ('queued','running','succeeded','failed')),
    result jsonb, result_hash text, error_code text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(run_id,knowledge_base_id),
    CHECK((state='succeeded') = (result IS NOT NULL)),
    CHECK((state='succeeded') = (result_hash IS NOT NULL)),
    CHECK((state='failed') = (error_code IS NOT NULL)),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id) REFERENCES runtime_rag.knowledge_bases
);
CREATE TABLE runtime_rag.retrieval_stages (
    retrieval_id text NOT NULL REFERENCES runtime_rag.retrieval_requests,
    stage text NOT NULL CHECK(stage IN ('created','claimed','recall','evidence','completed','failed')),
    details jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY(retrieval_id,stage)
);
CREATE FUNCTION runtime_rag.protect_retrieval_identity() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(OLD) - ARRAY['state','result','result_hash','error_code','updated_at']) IS DISTINCT FROM
       (to_jsonb(NEW) - ARRAY['state','result','result_hash','error_code','updated_at']) THEN
        RAISE EXCEPTION 'immutable retrieval identity';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER immutable_retrieval_identity BEFORE UPDATE ON runtime_rag.retrieval_requests
FOR EACH ROW EXECUTE FUNCTION runtime_rag.protect_retrieval_identity();

-- === 0005_lifecycle.sql ===
-- 可选生命周期任务；不级联删除运行、审批、回执、模型计量或官方checkpoint。
CREATE FUNCTION runtime_rag.protect_document_tombstone() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(OLD) - 'revoked_at') IS DISTINCT FROM (to_jsonb(NEW) - 'revoked_at')
       OR (OLD.revoked_at IS NOT NULL AND NEW.revoked_at IS DISTINCT FROM OLD.revoked_at) THEN
        RAISE EXCEPTION 'immutable document revocation';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER immutable_document_revocation BEFORE UPDATE ON runtime_rag.documents
FOR EACH ROW EXECUTE FUNCTION runtime_rag.protect_document_tombstone();
-- 保留版本/切片身份和hash，只有已撤权文档允许单向清空正文。
ALTER TABLE runtime_rag.chunks ALTER COLUMN body DROP NOT NULL;
ALTER TABLE runtime_rag.chunks ADD COLUMN purged_at timestamptz;
ALTER TABLE runtime_rag.chunks ADD CONSTRAINT chunk_redaction_state
CHECK((body IS NULL) = (purged_at IS NOT NULL));
CREATE FUNCTION runtime_rag.protect_chunk_redaction() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.body IS NOT NULL AND NEW.body IS NULL AND NEW.purged_at IS NOT NULL
       AND (to_jsonb(OLD) - ARRAY['body','purged_at']) = (to_jsonb(NEW) - ARRAY['body','purged_at'])
       AND EXISTS(SELECT 1 FROM runtime_rag.ingestion_jobs j JOIN runtime_rag.documents d
           USING(tenant_id,application_id,knowledge_base_id,document_id)
           WHERE j.version_id=OLD.version_id AND d.revoked_at IS NOT NULL) THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION 'immutable chunk except revoked body redaction';
END;
$$;
DROP TRIGGER immutable_chunk ON runtime_rag.chunks;
CREATE TRIGGER immutable_chunk BEFORE UPDATE ON runtime_rag.chunks
FOR EACH ROW EXECUTE FUNCTION runtime_rag.protect_chunk_redaction();
CREATE TABLE runtime_rag.cleanup_jobs (
    job_id text PRIMARY KEY,
    tenant_id text NOT NULL, application_id text NOT NULL, knowledge_base_id text NOT NULL,
    document_id text NOT NULL, subject_id text NOT NULL, request_id text NOT NULL,
    fingerprint text NOT NULL, retain_until timestamptz NOT NULL,
    state text NOT NULL DEFAULT 'pending' CHECK(state IN ('pending','blocked','manual','succeeded')),
    reason text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(tenant_id,application_id,knowledge_base_id,request_id),
    UNIQUE(tenant_id,application_id,knowledge_base_id,document_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id,document_id) REFERENCES runtime_rag.documents
);
CREATE TABLE runtime_rag.cleanup_steps (
    step_id text PRIMARY KEY, job_id text NOT NULL REFERENCES runtime_rag.cleanup_jobs,
    position integer NOT NULL, kind text NOT NULL CHECK(kind IN ('index','source','postgres')),
    target jsonb NOT NULL,
    state text NOT NULL DEFAULT 'pending' CHECK(state IN ('pending','running','failed','succeeded','retained')),
    attempts integer NOT NULL DEFAULT 0 CHECK(attempts BETWEEN 0 AND 3),
    error_code text,
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(job_id,position)
);
-- 明确保留原因由可信管理面登记；普通TTL不得删除活动证据。
CREATE TABLE runtime_rag.retention_holds (
    tenant_id text NOT NULL, application_id text NOT NULL, knowledge_base_id text NOT NULL,
    document_id text NOT NULL, hold_id text NOT NULL, reason_code text NOT NULL,
    until_at timestamptz NOT NULL,
    PRIMARY KEY(tenant_id,application_id,knowledge_base_id,document_id,hold_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id,document_id) REFERENCES runtime_rag.documents
);
CREATE TABLE runtime_rag.source_releases (
    tenant_id text NOT NULL, application_id text NOT NULL, knowledge_base_id text NOT NULL,
    document_id text NOT NULL, object_id text NOT NULL,
    released_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY(tenant_id,application_id,knowledge_base_id,document_id,object_id),
    FOREIGN KEY(tenant_id,application_id,knowledge_base_id,document_id) REFERENCES runtime_rag.documents
);
CREATE FUNCTION runtime_rag.protect_cleanup_identity() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(OLD) - ARRAY['state','reason','updated_at']) IS DISTINCT FROM
       (to_jsonb(NEW) - ARRAY['state','reason','updated_at']) THEN
        RAISE EXCEPTION 'immutable cleanup identity';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER immutable_cleanup_job BEFORE UPDATE ON runtime_rag.cleanup_jobs
FOR EACH ROW EXECUTE FUNCTION runtime_rag.protect_cleanup_identity();
CREATE FUNCTION runtime_rag.protect_cleanup_step() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(OLD) - ARRAY['state','attempts','error_code','updated_at']) IS DISTINCT FROM
       (to_jsonb(NEW) - ARRAY['state','attempts','error_code','updated_at']) THEN
        RAISE EXCEPTION 'immutable cleanup target';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER immutable_cleanup_target BEFORE UPDATE ON runtime_rag.cleanup_steps
FOR EACH ROW EXECUTE FUNCTION runtime_rag.protect_cleanup_step();

INSERT INTO runtime_rag.schema_versions (version) VALUES (1) ON CONFLICT (version) DO NOTHING;
