# HTTP 与 SSE 接口契约 (`.agents/docs/API.md`)

> 本文档为 `lk-agent-runtime` HTTP/SSE 接口字段、请求头、事件流与错误码的唯一文档来源，与 `server/` 实现及运行时 `/openapi.json` 保持同步。

## 1. 通用约定

- **基础路由前缀**：`/api/v1`（系统探针 `/health` 位于根路径）。
- **HTTP 认证**（`server/auth.py`、`server/middleware.py`、`server/dependencies.py`）
  - 仅 `GET /health` 匿名开放。业务、SSE、附件、Swagger 和 OpenAPI 均要求单个 `Authorization: Bearer <token>`。客户端应通过 HTTPS 发送凭证，原生 EventSource 无法携带此头时用 fetch 流式读取。禁止将凭证放入 URL。
  - 外部身份服务验证登录、租户成员关系和该租户的角色后，使用专用 RSA 私钥签发短期访问令牌。此服务仅用本地公钥验签，不保管私钥，不提供注册、登录或签发端点。
  - 仅接受 RS256。必填 `iss` 和单一字符串 `aud` 必须精确匹配配置。必填 `exp` 和可选 `nbf`、`iat` 使用整数 Unix 秒，按请求开始时间校验。
  - 必填 `sub`、`tenant_id` 为 1 至 128 字符的可打印标识，无首尾空白。每枚令牌仅绑定一个租户。必填 `tenant_roles` 为非空字符串数组，仅接受 `guest`、`user`、`admin`，映射到 RuntimeContext.roles。签发方须从可信成员记录生成，不能从客户端资料复制。切换租户需重新签发。
  - `platform_roles` 和通用 `roles` 一律忽略。平台管理员没有隐含的租户角色。旧 `X-User-Id`、`X-User-Roles`、`X-Tenant-Id` 不生效。`X-Session-Id` 仅用于定位。身份认证不保证会话、审批或附件归属隔离。
  - 本地 Mock 也要求 Bearer 凭证，仅允许回环客户端，身份固定为 `mock/local_guest`，角色为 `guest`。配置见 README。所有模式均在读取请求体、会话加锁和开流之前认证。
- **同会话并发锁中间件**（`server/middleware.py`）：
  - 保护路径前缀：`/api/v1/chat`、`/api/v1/resume`（写方法 `POST`/`PUT`/`PATCH`/`DELETE`）。
  - 注意：`POST /api/v1/sessions/{session_id}/cancel` **不受**写锁拦截，确保客户端在 SSE 流推送期间点击暂停能立即触达后端取消管理器，并在流收尾后由中间件 `finally` 立即释放会话锁。
  - 会话锁优先使用 JSON 正文的非空 `session_id`，与实际写入目标一致。正文未指定时依次检查 `X-Session-Id` 和查询参数。查询参数仅用于锁定位。
  - 响应头：`X-Session-Lock: acquired`（成功持锁）或 `X-Session-Lock: conflict`（并发冲突）。

---

## 2. 系统健康检查

### `GET /health`
- **200 响应** 仅返回 `{"status":"ok"}`，不再公开会话、扩展或环境信息。

---

## 3. 对话、主动暂停与会话管理（`server/chat.py`）

### `POST /api/v1/chat`（SSE 流式，支持暂停后无缝续跑）
- **请求体（`ChatRequest`）**：
  - `message: str | None`（当 `resume_paused=false` 时必填且非空；当 `resume_paused=true` 直接续跑时可省略或为空字符串；也可在 `resume_paused=true` 时传入补充要求追加进 `AgentState` 微调续跑）
  - `session_id: str | None`（可选，同会话自动加载最新 Checkpoint；`resume_paused=true` 时需指向处于 `paused` 状态的会话）
  - `resume_paused: bool = false`（是否从 `paused` 暂停断点无损续跑：直接继续或带补充要求继续，均不重复调用已完成工具）
  - `attachments: list[dict] | None`（可选，仅接受 `AttachmentRef` 引用，必须包含 `attachment_id` 与 `attachment://` 前缀 `storage_uri`，严禁内联 Base64）
  - `max_steps: int | None`（可选，`1..50`）
- **成功响应**：`200 OK`，`Content-Type: text/event-stream`，响应头含 `Cache-Control: no-cache`、`X-Accel-Buffering: no`、`X-Session-Id`、`X-Trace-Id`、`X-Session-Lock: acquired`。
- **SSE 帧格式**（`core/events.py` `AgentEvent.to_sse()`）：
  ```text
  event: <EventType>
  data: {"type":"...","data":{...},"trace_id":"...","session_id":"...","node":null,"timestamp":0.0}
  ```
- **SSE `EventType` 枚举**：`run_start`、`node_start`、`node_end`、`thinking`、`text_delta`、`text_done`、`tool_call`、`tool_result`、`permission_denied`、`approval_required`、`approval_resolved`、`run_paused`、`max_steps_fallback`、`error`、`run_end`。
- **暂停收尾事件约定**：收到 `/cancel` 信号后，内核安全保存已完成工具结果与半截文本并落盘 `status="paused"` 的 Checkpoint，随后按序发送 `run_paused`（含 `checkpoint_id`、`reason`、`resume_node`、`partial_text`、`remaining_tool_calls_count`、`step`）与 `run_end`（`status="paused"`），最后立即释放 `SessionLockManager` 锁。
- 如果工具已启动但取消或断连导致结果未知，`run_paused.reason` 为 `tool_outcome_unknown`。直接续跑会保持暂停，不会重发该调用。请先核实外部操作结果，再通过 `message` 补充指令。
- 同一暂停快照只有一次续跑可以占用。过期快照返回 `error` 和 `run_end(status="error")`。结果未知时直接续跑复用原断点，不覆盖后续进度。
- 审批后同批工具尚未全部完成，若步级写入失败但暂停快照保存成功，`reason` 为 `checkpoint_failed`，直接续跑只继续未执行的工具。

### `POST /api/v1/chat/sync`（同步 JSON）
- **请求体**：同 `ChatRequest`（同样支持 `resume_paused` 续跑）。
- **200 响应（`ChatSyncResponse`）**：`session_id`、`trace_id`、`status`、`answer`、`total_steps`、`checkpoint_id`、`pending_approval`。

### `POST /api/v1/sessions/{session_id}/cancel`（显式暂停在途生成）
- **用途**：供客户端点击“暂停”按钮时立即触发后端取消信号，避免弱网或代理下的断流感知延迟。
- **请求体（可选 `CancelSessionRequest`）**：`{"reason": "..."}`（支持空 Body）。
- **200 响应（`CancelSessionResponse`）**：
  - 在途任务存在时：`{"session_id": "...", "cancelled": true, "status": "cancelling", "checkpoint_id": null, "message": "..."}`。
  - 无在途任务但会话存在时（幂等）：`{"session_id": "...", "cancelled": false, "status": "<latest_status>", "checkpoint_id": "...", "message": "..."}`。
- **404 响应**：会话不存在且无在途任务时返回 `SESSION_NOT_FOUND`。

### `GET /api/v1/sessions/{session_id}`
- **200 响应**：`session_id`、`checkpoint_id`、`parent_checkpoint_id`、`graph_name`、`user_id`、`status`、`created_at`、`state_summary`（含 `is_paused`、`paused_node`、`paused_partial_text`、`paused_remaining_tool_calls`）、`pending_approval`。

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
- `approval_resolved` 仅确认审批决定。只有本次成功更新 `pending` 的请求可以继续，执行结果以 `tool_result` 和断点记录为准。若恢复时审批已被处理或记录缺失，引擎返回 `error` 和 `run_end(status="error")`，同步响应的 `status` 为 `error`。外部写入仍需业务侧提供幂等保证。
- 若审批决定已保存但结果断点缺失，读取最新会话时从审批记录恢复暂停状态。已拒绝的调用标为未执行。已批准但缺少结果或审批记录缺失时，按结果未知处理，需人工核实。此时再次请求审批返回 `404 NO_PENDING_APPROVAL`。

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

> FastAPI `HTTPException` 返回 `{"detail": {"error": "...", "message": "..."}}`。中间件错误码位于顶层 `error`，只有会话锁冲突包含 `session_id`。

| HTTP 状态码 | 错误码 (`error`) | 触发场景 |
| --- | --- | --- |
| `400` | `INLINE_BASE64_FORBIDDEN` | 对话 `attachments` 中夹带 Base64 / `data:URI` |
| `400` | `INVALID_ATTACHMENT_REF` | `attachments` 缺少 `attachment_id` 或非法 `storage_uri` |
| `400` | `APPROVAL_ID_MISMATCH` | `/resume` 传入的 `approval_id` 与当前挂起审批单不匹配 |
| `400` | `EMPTY_FILE` / `INVALID_ATTACHMENT` | 上传空文件或非法附件元数据 |
| `401` | `UNAUTHENTICATED` | 凭证缺失、重复或无效，返回 `WWW-Authenticate: Bearer` |
| `503` | `AUTH_UNAVAILABLE` | 未运行 ASGI lifespan，认证组件不可用 |
| `403` | `APPROVAL_PERMISSION_DENIED` | 审批人角色不满足挂起工具所需 `roles` |
| `403` | `ATTACHMENT_FORBIDDEN` | 跨用户访问或删除无权附件 |
| `404` | `SESSION_NOT_FOUND` | 查询、取消或续跑不存在的会话 Checkpoint |
| `404` | `NO_PENDING_APPROVAL` | 会话无待人工审批任务 |
| `404` | `ATTACHMENT_NOT_FOUND` | 附件不存在 |
| `409` | `SESSION_CONCURRENT_CONFLICT` | 同 `session_id` 已有在途写/流式请求 |
| `409` | `PENDING_APPROVAL_EXISTS` | 会话处于挂起审批状态时直接发起新对话 |
| `409` | `SESSION_NOT_PAUSED` | 对非 `paused` 状态会话传 `resume_paused=true` |
| `413` | `FILE_TOO_LARGE` | 上传文件超过 `FILES_MAX_UPLOAD_MB` 上限 |
| `422` | `VALIDATION_ERROR` | 请求体校验失败（如 `resume_paused=false` 时 `message` 为空） |
