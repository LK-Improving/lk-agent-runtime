# HTTP 与 SSE 接口契约 (`.agents/docs/API.md`)

> 本文档为 `lk-agent-runtime` HTTP/SSE 接口字段、请求头、事件流与错误码的唯一文档来源，与 `server/` 实现及运行时 `/openapi.json` 保持同步。

## 1. 通用约定

- **基础路由前缀**：`/api/v1`（系统探针 `/health` 位于根路径）。
- **默认身份与请求头**（`server/dependencies.py`）：
  - 未传身份头时默认低权限：`user_id=local_guest`、`roles=["guest"]`、`tenant_id="default"`。
  - 当 `SERVER_ALLOW_HEADER_IDENTITY=true`（仅开发联调）时可识别：`X-User-Id`、`X-User-Roles`（逗号分隔）、`X-Tenant-Id`、`X-Session-Id`。
  - 生产环境应关闭该开关并接入统一鉴权中间件（待确认）。
- **同会话并发锁中间件**（`server/middleware.py`）：
  - 保护路径前缀：`/api/v1/chat`、`/api/v1/resume`（写方法 `POST`/`PUT`/`PATCH`/`DELETE`）。
  - `session_id` 提取优先级：`X-Session-Id` 请求头 → `?session_id=` 查询参数 → JSON Body `session_id`。
  - 响应头：`X-Session-Lock: acquired`（成功持锁）或 `X-Session-Lock: conflict`（并发冲突）。

---

## 2. 系统健康检查

### `GET /health`
- **200 响应字段**：`status`（`"ok"`）、`service`（`"lk-agent-runtime"`）、`app_env`、`llm_mock_mode`、`checkpoint_backend`、`tracing_enabled`、`tracing_backend`、`tracing_degraded`、`enabled_extensions`、`loaded_extensions`、`active_locked_sessions`。

---

## 3. 对话与会话管理（`server/chat.py`）

### `POST /api/v1/chat`（SSE 流式）
- **请求体（`ChatRequest`）**：
  - `message: str`（必填，非空）
  - `session_id: str | None`（可选，同会话自动加载最新 Checkpoint）
  - `attachments: list[dict] | None`（可选，仅接受 `AttachmentRef` 引用，必须包含 `attachment_id` 与 `attachment://` 前缀 `storage_uri`，严禁内联 Base64）
  - `max_steps: int | None`（可选，`1..50`）
- **成功响应**：`200 OK`，`Content-Type: text/event-stream`，响应头含 `Cache-Control: no-cache`、`X-Accel-Buffering: no`、`X-Session-Id`、`X-Trace-Id`、`X-Session-Lock: acquired`。
- **SSE 帧格式**（`core/events.py` `AgentEvent.to_sse()`）：
  ```text
  event: <EventType>
  data: {"type":"...","data":{...},"trace_id":"...","session_id":"...","node":null,"timestamp":0.0}
  ```
- **SSE `EventType` 枚举**：`run_start`、`node_start`、`node_end`、`thinking`、`text_delta`、`text_done`、`tool_call`、`tool_result`、`permission_denied`、`approval_required`、`approval_resolved`、`max_steps_fallback`、`error`、`run_end`。

### `POST /api/v1/chat/sync`（同步 JSON）
- **请求体**：同 `ChatRequest`。
- **200 响应（`ChatSyncResponse`）**：`session_id`、`trace_id`、`status`、`answer`、`total_steps`、`checkpoint_id`、`pending_approval`。

### `GET /api/v1/sessions/{session_id}`
- **200 响应**：`session_id`、`checkpoint_id`、`parent_checkpoint_id`、`graph_name`、`user_id`、`status`、`created_at`、`state_summary`、`pending_approval`。

### `DELETE /api/v1/sessions/{session_id}`
- **200 响应**：`{"session_id": "...", "deleted_checkpoints": <int>}`。

---

## 4. 人工审批恢复（`server/resume.py`）

### `GET /api/v1/approvals/{session_id}`
- **200 响应**：`ApprovalRecord`（`approval_id`、`session_id`、`checkpoint_id`、`tool_call_id`、`tool_name`、`arguments`、`requested_by`、`required_roles`、`status`、`reviewer_id`、`review_comment`、`created_at`、`resolved_at`）。

### `POST /api/v1/resume`
- **请求体（`ResumeRequest`）**：
  - `session_id: str`（必填）
  - `approved: bool`（必填，`true` 批准执行 / `false` 拒绝执行）
  - `approval_id: str | None`（可选，传入时必须与当前挂起审批单一致）
  - `comment: str | None`（可选）
  - `edited_arguments: dict | None`（可选，批准时覆盖挂起工具入参）
  - `stream: bool = true`（`true` 返回 SSE 事件流，响应头含 `X-Session-Id`、`X-Approval-Id`；`false` 返回 `ResumeSyncResponse` JSON）
  - `max_steps: int | None`（可选，`1..50`）
- **鉴权规则**：打开流之前校验审批人 `RuntimeContext` 必须满足挂起工具所需 `roles`，不满足返回 `403`。

---

## 5. 附件管理（`server/api/files.py`，仅 `extensions/files` 存在时挂载）

### `POST /api/v1/files/upload`
- **请求格式**：`multipart/form-data`，字段 `file`（必填）与 `session_id`（可选）。
- **201 响应（`AttachmentRef`）**：`attachment_id`、`filename`、`content_type`、`kind`（`image|table|document|text|binary`）、`size_bytes`、`sha256`、`storage_uri`（固定 `attachment://<id>`）、`session_id`、`owner_user_id`、`owner_tenant_id`、`allowed_roles`、`metadata`、`created_at`。图片严禁返回 Base64。

### `GET /api/v1/files`
- **查询参数**：`session_id`（可选）。
- **200 响应**：`{"count": <int>, "attachments": [AttachmentRef, ...]}`（仅返回当前身份有权访问的附件）。

### `GET /api/v1/files/{attachment_id}` / `DELETE /api/v1/files/{attachment_id}`
- `GET` 返回单个 `AttachmentRef`；`DELETE` 返回 `{"attachment_id": "...", "deleted": true}`（删除仅限上传者本人或 `admin`）。

---

## 6. 统一错误码表

> FastAPI `HTTPException` 返回 `{"detail": {"error": "...", "message": "..."}}`；中间件拦截返回顶层 `{"error": "...", "message": "...", "session_id": "..."}`。

| HTTP 状态码 | 错误码 (`error`) | 触发场景 |
| --- | --- | --- |
| `400` | `INLINE_BASE64_FORBIDDEN` | 对话 `attachments` 中夹带 Base64 / `data:URI` |
| `400` | `INVALID_ATTACHMENT_REF` | `attachments` 缺少 `attachment_id` 或非法 `storage_uri` |
| `400` | `APPROVAL_ID_MISMATCH` | `/resume` 传入的 `approval_id` 与当前挂起审批单不匹配 |
| `400` | `EMPTY_FILE` / `INVALID_ATTACHMENT` | 上传空文件或非法附件元数据 |
| `403` | `APPROVAL_PERMISSION_DENIED` | 审批人角色不满足挂起工具所需 `roles` |
| `403` | `ATTACHMENT_FORBIDDEN` | 跨用户访问或删除无权附件 |
| `404` | `SESSION_NOT_FOUND` | 查询不存在的会话 Checkpoint |
| `404` | `NO_PENDING_APPROVAL` | 会话无待人工审批任务 |
| `404` | `ATTACHMENT_NOT_FOUND` | 附件不存在 |
| `409` | `SESSION_CONCURRENT_CONFLICT` | 同 `session_id` 已有在途写/流式请求 |
| `409` | `PENDING_APPROVAL_EXISTS` | 会话处于挂起审批状态时直接发起新对话 |
| `413` | `FILE_TOO_LARGE` | 上传文件超过 `FILES_MAX_UPLOAD_MB` 上限 |
