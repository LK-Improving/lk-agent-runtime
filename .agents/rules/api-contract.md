# 接口契约规则

在新增、修改或调用 HTTP/SSE 接口（`server/**` 或 `core/events.py`）时读取本规则。

## 项目约定

- 接口契约唯一文档来源：`.agents/docs/API.md` 与 FastAPI 运行时生成的 `/openapi.json`。
- 依赖注入规范：路由参数统一使用 `Annotated[..., Depends(...)]`（定义于 `server/dependencies.py` 的 `ContainerDep`、`RuntimeContextDep`）。
- 鉴权边界：`get_runtime_context` 默认构造低权限身份（`local_guest` / `guest`）；仅 `SERVER_ALLOW_HEADER_IDENTITY=true` 时允许通过请求头注入测试身份，生产接入统一鉴权前不得放松默认值。
- 扩展子路由（如 `server/api/files.py`）必须在 `server/app.py` 中使用 `contextlib.suppress(ImportError)` 条件挂载，确保裁剪对应扩展后主服务零报错启动。

## 约束

- 字段名、SSE 事件类型与错误码以 `.agents/docs/API.md` 为准，不猜测；任何接口或事件变更必须同步更新 `.agents/docs/API.md` 与调用方测试。
- **纯 ASGI SSE 流式与并发锁**：
  - 禁止将 `SessionConcurrencyLockMiddleware` 改为 Starlette `BaseHTTPMiddleware`（避免缓冲 SSE 流或提前释放锁）。
  - 同 `session_id` 并发写/流式请求必须在流结束或客户端断开前持续持锁并拒绝冲突请求；不同 `session_id` 必须保持并行无阻塞。
- **人工审批恢复安全**：`/api/v1/resume` 必须在打开 `StreamingResponse` 前完成挂起审批核验与审批人 RBAC 权限校验，确保越权审批直接返回结构化 HTTP 错误而非 200 流中断。
- **防 Base64 进 State**：对话接口接收 `attachments` 时必须拒绝内联 Base64 / `data:URI`，仅允许轻量 `AttachmentRef` 引用进入 `AgentState`。

## 验证清单

- 覆盖成功、参数校验失败、RBAC 越权、同会话并发冲突、挂起审批拦截、空态/不存在资源，以及 SSE 正常完成（`run_end`）、错误（`error`）与取消断连时的锁释放。
- 验证命令见 `AGENTS.md`「常用命令」。
