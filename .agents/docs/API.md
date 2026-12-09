# lk-agent-runtime HTTP / SSE 接口文档

> 事实来源：`packages/agent_runtime/bootstrap/api.py`、`packages/agent_runtime/bootstrap/auth.py`、`apps/api/__main__.py`。

## 1. 基础信息与通用约定

- **监听地址**：`http://127.0.0.1:18080`（仅本机监听，FastAPI `title="LK Agent Runtime"`，`version="0.1.0"`）。
- **请求体上限**：`BodyLimitMiddleware` 限制单次 HTTP 请求体不超过 `262144` 字节（256 KiB），超限返回 `413` + `{"code": "REQUEST_TOO_LARGE"}`。
- **鉴权**：除健康检查外，所有 `/api/v1/**` 端点读取 `Authorization` 请求头并解析为 `Principal`：
  - `AGENT_RUNTIME_AUTH_MODE=development`：映射 `AGENT_RUNTIME_DEV_IDENTITY_FILE` 中的本地 Token 与身份。
  - `AGENT_RUNTIME_AUTH_MODE=jwt`：HS256 JWT 验签（`AGENT_RUNTIME_JWT_SECRET`，可选校验 `iss`/`aud`）。
- **路径参数格式**：
  - `ResourceId`：匹配 `^[\w.@:/-]+$`，长度 `1..128`（`Identifier`）。
  - `ArtifactId`（保留/删除端点）：匹配 `^artifact-[a-f0-9]{32}$`。
- **统一错误响应**：
  - 业务/运行时错误（`RuntimeFault`）：`{"code": "<ERROR_CODE>"}`（对应状态码）。
  - 请求校验失败（`422`）：`{"code": "INVALID_REQUEST", "fields": [{"loc": [...], "type": "..."}]}`（不回显原始 `input`）。
  - 未预期异常（`503`）：`{"code": "DEPENDENCY_OR_INTERNAL_FAILURE"}`。
  - 可选能力未安装（`503`）：`RETENTION_MANAGER_NOT_INSTALLED`、`ARTIFACT_RETENTION_NOT_INSTALLED`、`ARTIFACT_READER_NOT_INSTALLED`、`ACTIVATION_NOT_CONFIGURED`、`WRITE_CAPABILITY_NOT_INSTALLED`、`RECONCILIATION_ADAPTER_NOT_INSTALLED`、`USER_MEMORY_NOT_INSTALLED`、`USER_MEMORY_SCHEMA_NOT_INSTALLED`。

## 2. 端点清单

### 健康检查（无鉴权）

| 方法 | 路径 | 成功状态 | 说明 |
| --- | --- | --- | --- |
| `GET` | `/api/health/live` | `200` | 存活探针，返回 `{"live": true}` |
| `GET` | `/api/health/ready` | `200` / `503` | 就绪探针，检查 `database`、`schema`、`worker_registered`、`worker_fresh`、`checkpoint` 及 `model_ready`，返回 `{"ready": bool}` |

### 发布与激活

| 方法 | 路径 | 成功状态 | 请求体 / 说明 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/agents/{agent_id}/releases` | `201` | 请求体 `ReleaseManifest`（`agent_id` 须与 `body.spec.agent_id` 一致，否则 `422 AGENT_ID_MISMATCH`）；返回 `{"release_id", "manifest_hash"}` |
| `POST` | `/api/v1/agents/{agent_id}/activations` | `200` | 请求体 `ActivationRequest`；激活指定发布版本（需配置 `AGENT_RUNTIME_ACTIVATION_DIRECTORY`） |

### 会话与运行

| 方法 | 路径 | 成功状态 | 请求体 / 说明 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/sessions` | `201` | 请求体 `SessionRequest`；返回 `{"session_id", "revision": 0}` |
| `POST` | `/api/v1/sessions/{session_id}/runs` | `202` | 请求体 `RunRequest`；返回运行视图及 `events_url`（`/api/v1/runs/{run_id}/events`） |
| `GET` | `/api/v1/runs/{run_id}` | `200` | 查询运行状态与详情 |
| `POST` | `/api/v1/runs/{run_id}/cancel` | `200` | 请求体 `CancelRequest`；请求取消运行 |
| `GET` | `/api/v1/runs/{run_id}/events` | `200` | SSE 事件流（详见第 3 节） |

### 审批与写操作核对

| 方法 | 路径 | 成功状态 | 请求体 / 说明 |
| --- | --- | --- | --- |
| `GET` | `/api/v1/approvals` | `200` | 查询参数 `after`（最长 128，超长 `422 INVALID_PAGE_CURSOR`）、`limit`（默认 50）；返回 `{"items": [...]}` |
| `POST` | `/api/v1/approvals/{approval_id}/decisions` | `200` | 请求体 `ApprovalDecisionRequest`；提交人工审批决定 |
| `POST` | `/api/v1/runs/{run_id}/reconciliations` | `200` | 请求体 `ReconcileRequest`；仅返回 `{"operation_id", "state", "output_error"}` |

### 产物与清理保留

| 方法 | 路径 | 成功状态 | 请求体 / 说明 |
| --- | --- | --- | --- |
| `GET` | `/api/v1/sessions/{session_id}/artifacts/{artifact_ref}` | `200` | 分页读回产物，查询参数 `offset=0`、`limit=2000`（非法返回 `422 ARTIFACT_PAGE_INVALID`）；响应头 `Cache-Control: no-store` |
| `GET` | `/api/v1/sessions/{session_id}/artifacts/{artifact_ref}/retention` | `200` | 查看产物保留状态；响应头 `Cache-Control: no-store` |
| `POST` | `/api/v1/sessions/{session_id}/artifacts/{artifact_ref}/deletion-requests` | `202` | 请求体 `ArtifactDeletionRequest`；响应头 `Cache-Control: no-store` |
| `POST` | `/api/v1/sessions/{session_id}/cleanup-requests` | `200` | 请求体 `CleanupRequest`；创建会话清理任务 |
| `GET` | `/api/v1/cleanup-requests/{job_id}` | `200` | 查询清理任务状态 |

### 用户长期记忆（可选，`AGENT_RUNTIME_USER_MEMORY_ENABLED=true`）

> 范围身份固定取自服务端 `Principal`（`tenant_id + subject_id + application_id`），请求体不得透传范围字段；未安装时以下端点均返回 `503 USER_MEMORY_NOT_INSTALLED`，全部响应设置 `Cache-Control: no-store`。

| 方法 | 路径 | 成功状态 | 请求体 / 说明 |
| --- | --- | --- | --- |
| `GET` | `/api/v1/user-memory` | `200` | 列出当前主体的活跃条目，可选查询参数 `kind`（`constraint` / `preference`）；返回 `{"items": [...]}` |
| `POST` | `/api/v1/user-memory` | `201` | 请求体 `CreateUserMemoryRequest`（`kind`、`text`、`item_key?`、`idempotency_key`）；配额超限返回 `422 USER_MEMORY_LIMIT_EXCEEDED`，键/幂等冲突返回 `409 USER_MEMORY_KEY_CONFLICT` / `USER_MEMORY_IDEMPOTENCY_CONFLICT` |
| `PATCH` | `/api/v1/user-memory/{memory_id}` | `200` | 请求体 `UpdateUserMemoryRequest`（`expected_revision`、`text`）；版本冲突返回 `409 USER_MEMORY_REVISION_CONFLICT` |
| `DELETE` | `/api/v1/user-memory/{memory_id}` | `200` | 请求体 `DeleteUserMemoryRequest`（`expected_revision`）；立即置空正文并释放 `item_key` |
| `GET` | `/api/v1/user-memory/proposals` | `200` | 列出当前主体提议，可选查询参数 `state`、`session_id`、`run_id`；返回 `{"items": [...]}` |
| `POST` | `/api/v1/user-memory/proposals/{proposal_id}/confirmation` | `201` | 请求体 `ConfirmMemoryProposalRequest`（`idempotency_key`）；确认提议并同事务写入活跃档案，返回 `{"proposal": ..., "item": ...}`；已关闭/过期返回 `409 USER_MEMORY_PROPOSAL_CLOSED` |
| `POST` | `/api/v1/user-memory/proposals/{proposal_id}/rejection` | `200` | 拒绝待确认提议并置空正文；已关闭/过期返回 `409 USER_MEMORY_PROPOSAL_CLOSED` |

### 评测上下文与证据

| 方法 | 路径 | 成功状态 | 请求体 / 说明 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/evaluation-contexts` | `201` | 请求体 `EvaluationRequest`；创建评测上下文 |
| `GET` | `/api/v1/evaluation-contexts/{context_id}` | `200` | 查看评测上下文；响应头 `Cache-Control: no-store` |
| `POST` | `/api/v1/evaluation-contexts/{context_id}/revocations` | `200` | 请求体 `EvaluationRevocationRequest`；撤销评测上下文；响应头 `Cache-Control: no-store` |
| `GET` | `/api/v1/runs/{run_id}/evaluation-evidence` | `200` | 获取运行评测证据；响应头 `Cache-Control: no-store` |
| `GET` | `/api/v1/runs/{run_id}/evaluation-judge-responses/{call_id}` | `200` | 获取单次 Judge 模型响应；响应头 `Cache-Control: no-store` |
| `GET` | `/api/v1/runs/{run_id}/evaluation-judge-material` | `200` | 获取 Judge 源材料；响应头 `Cache-Control: no-store` |

## 3. SSE 事件流协议

- **端点**：`GET /api/v1/runs/{run_id}/events`
- **响应头**：`Content-Type: text/event-stream`、`Cache-Control: no-cache, no-store`、`X-Accel-Buffering: no`。
- **断线续传**：通过请求头 `Last-Event-ID` 传递非负十进制整数游标（最长 18 位，非法返回 `422 INVALID_EVENT_CURSOR`）。
- **帧格式**：
  ```text
  id: <seq>
  event: <event_type>
  data: <JSON>
  ```
- **用户记忆提议事件**：启用 `user-memory@1` 的发布通过 `user_memory_propose` 工具持久化待确认提议时，同事务写入并推送 `user_memory.proposed` 事件，载荷仅包含 `{"proposal_id", "kind", "item_key", "expires_at"}`（不含正文 `text`）。
- **保活与结束**：无新事件时每秒轮询并发送 `: keepalive\n\n`；推送 `run.completed`、`run.failed`、`run.cancelled`、`run.expired` 之一，或运行已进入终态（`succeeded`、`failed`、`cancelled`、`expired`、`partial`）且无待推送事件时关闭流。
