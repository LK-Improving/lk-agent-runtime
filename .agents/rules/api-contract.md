# 接口契约规则

在新增、修改或调整 HTTP / SSE 接口（`packages/agent_runtime/bootstrap/api.py`、`packages/agent_runtime/bootstrap/auth.py` 或 `packages/agent_runtime/contracts/**` 中请求/响应契约）时读取本规则。

## 项目约定

- 接口事实源：`packages/agent_runtime/bootstrap/api.py` 与 `.agents/docs/API.md`。
- 请求限制与鉴权：全局启用 `BodyLimitMiddleware`（默认 256 KiB，含无 `Content-Length` 分块请求）；所有业务端点通过 `Authorization` 头注入 `Principal`（由 `AGENT_RUNTIME_AUTH_MODE` 控制 `development` 或 `jwt` 模式）。
- 错误结构与缓存：统一返回 `{"code": ...}`；`RequestValidationError` 仅公开字段位置与类型，禁止回显原始 `input`；敏感只读/评测/产物端点必须设置 `Cache-Control: no-store`（详见 `.agents/docs/API.md`）。

## 约束

- 字段以契约模型（`Contract`，`extra="forbid"`）和 `.agents/docs/API.md` 为准，不猜测；缺失项标注 `待确认`。
- 接口路径、状态码、请求/响应字段或错误码变更时，同步更新 `packages/agent_runtime/contracts/**` 与 `.agents/docs/API.md`。
- 不在核对接口或错误响应中泄露内部主体、原始请求参数、凭据或供应商原始正文。
- SSE 端点（`GET /api/v1/runs/{run_id}/events`）必须保持：
  - 响应建立前先校验 `Last-Event-ID` 游标与权限，保证返回标准 403/404/410/422；
  - 每批与每条事件推送前复查鉴权与 SSE 连接租约；
  - 推送终态事件后结束流，并在 `finally` 中通过 `anyio.CancelScope(shield=True)` 限时释放连接租约。

## 验证

- 覆盖成功、校验失败（422）、鉴权失败（401/403）、请求体超限（413）、未安装可选能力（503），以及 SSE 断线续传/撤权中断/终态结束。
- 验证命令见 `AGENTS.md`「常用命令」。
