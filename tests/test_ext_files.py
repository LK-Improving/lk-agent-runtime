from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from config.settings import Settings
from core.checkpoint import MemoryCheckpointStore
from core.context import RuntimeContext
from core.registry import ToolRegistry
from extensions.files import (
    AttachmentRef,
    FilesConfig,
    FileStore,
    ReadOnlySQLViolationError,
    execute_readonly_table_query,
    register_file_tools,
    validate_readonly_sql,
)
from extensions.loader import load_enabled_extensions
from server.app import create_app


def _make_minimal_png(width: int = 640, height: int = 480) -> bytes:
    """构造带合法 IHDR 头的最小 PNG 字节流（零 Pillow 依赖）。"""
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    iend_chunk = struct.pack(">I", 0) + b"IEND" + b"\x00\x00\x00\x00"
    return signature + ihdr_chunk + iend_chunk


def _make_large_csv(rows: int = 500) -> bytes:
    lines = ["id,region,amount,note"]
    regions = ("north", "south", "east", "west")
    for i in range(1, rows + 1):
        lines.append(f"{i},{regions[i % 4]},{i * 10},order_note_{i}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_attachment_ref_rejects_inline_base64_and_raw_paths() -> None:
    with pytest.raises(ValidationError):
        AttachmentRef(
            attachment_id="att_0123456789ab",
            filename="photo.png",
            content_type="image/png",
            kind="image",
            size_bytes=100,
            sha256="a" * 64,
            storage_uri="data:image/png;base64,iVBORw0KGgo=",
            owner_user_id="alice",
        )

    with pytest.raises(ValidationError):
        AttachmentRef(
            attachment_id="att_0123456789ab",
            filename="photo.png",
            content_type="image/png",
            kind="image",
            size_bytes=100,
            sha256="a" * 64,
            storage_uri="attachment://att_0123456789ab",
            owner_user_id="alice",
            metadata={"image_base64": "AAAA"},
        )


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "DROP TABLE data",
        "DELETE FROM data WHERE id = 1",
        "INSERT INTO data VALUES (1, 'a', 10, 'x')",
        "UPDATE data SET amount = 0",
        "SELECT * FROM data; DROP TABLE data",
        "COPY data TO '/tmp/leak.csv'",
        "ATTACH '/tmp/evil.db' AS evil",
        "PRAGMA database_list",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_text('.env')",
        "SET enable_external_access = true",
    ],
)
def test_readonly_sql_validator_blocks_dangerous_queries(bad_sql: str) -> None:
    with pytest.raises(ReadOnlySQLViolationError):
        validate_readonly_sql(bad_sql)


def test_query_table_duckdb_and_sqlite_enforce_row_cap(tmp_path: Path) -> None:
    csv_path = tmp_path / "sales.csv"
    csv_path.write_bytes(_make_large_csv(rows=500))

    has_duckdb = importlib.util.find_spec("duckdb") is not None
    expected_primary_engine = "duckdb" if has_duckdb else "sqlite_readonly"

    # 1. prefer_duckdb=True：已装 duckdb 走主引擎，未装时自动降级 sqlite_readonly；均严格校验 hard_max_rows=30 截断
    res_duck = execute_readonly_table_query(
        csv_path,
        "SELECT * FROM data ORDER BY id ASC",
        max_rows=9999,
        hard_max_rows=30,
        prefer_duckdb=True,
    )
    assert res_duck["engine"] == expected_primary_engine
    assert res_duck["total_table_rows"] == 500
    assert res_duck["limit_applied"] == 30
    assert res_duck["row_count"] == 30
    assert res_duck["truncated"] is True
    assert res_duck["rows"][0]["id"] == 1

    # 2. 聚合查询（WITH CTE + GROUP BY）在主引擎与降级引擎下均一致
    agg_duck = execute_readonly_table_query(
        csv_path,
        "WITH scoped AS (SELECT region, amount FROM data WHERE id <= 100) "
        "SELECT region, COUNT(*) AS cnt, SUM(amount) AS total FROM scoped GROUP BY region ORDER BY region",
        max_rows=50,
        hard_max_rows=200,
        prefer_duckdb=True,
    )
    assert agg_duck["engine"] == expected_primary_engine
    assert agg_duck["row_count"] == 4
    assert agg_duck["truncated"] is False
    assert sum(r["cnt"] for r in agg_duck["rows"]) == 100

    # 3. 显式 prefer_duckdb=False 时强制走 SQLite C 级只读降级引擎，同样严格校验 hard_max_rows=30 截断
    res_sqlite = execute_readonly_table_query(
        csv_path,
        "SELECT id, region, amount FROM data ORDER BY id ASC",
        max_rows=100,
        hard_max_rows=30,
        prefer_duckdb=False,
    )
    assert res_sqlite["engine"] == "sqlite_readonly"
    assert res_sqlite["total_table_rows"] == 500
    assert res_sqlite["limit_applied"] == 30
    assert res_sqlite["row_count"] == 30
    assert res_sqlite["truncated"] is True


@pytest.mark.asyncio
async def test_file_tools_rbac_owner_isolation_and_no_base64(tmp_path: Path) -> None:
    cfg = FilesConfig(
        upload_dir=str(tmp_path / "uploads"),
        table_max_rows=20,
        table_hard_max_rows=25,
    )
    store = FileStore(cfg)
    reg = ToolRegistry()
    register_file_tools(reg, store)

    alice_ctx = RuntimeContext(user_id="alice", roles=("user",), session_id="s_alice")
    bob_ctx = RuntimeContext(user_id="bob", roles=("user",), session_id="s_bob")
    guest_ctx = RuntimeContext(user_id="guest1", roles=("guest",), session_id="s_guest")
    admin_ctx = RuntimeContext(user_id="admin1", roles=("admin",), session_id="s_admin")

    # 确认所有文件工具 OpenAI Schema 均自动隐藏 ctx
    for schema in reg.get_openai_tools(admin_ctx):
        params = schema["function"]["parameters"]
        assert "ctx" not in params.get("properties", {})
        assert "ctx" not in params.get("required", [])

    # 上传大 CSV、图片和文档
    csv_ref = store.save_bytes(
        _make_large_csv(rows=120),
        filename="orders.csv",
        content_type="text/csv",
        ctx=alice_ctx,
        session_id="s_alice",
    )
    img_ref = store.save_bytes(
        _make_minimal_png(800, 600),
        filename="receipt.png",
        content_type="image/png",
        ctx=alice_ctx,
        session_id="s_alice",
    )
    doc_ref = store.save_bytes(
        ("第一段业务说明。" * 300).encode("utf-8"),
        filename="policy.md",
        content_type="text/markdown",
        ctx=alice_ctx,
        session_id="s_alice",
    )

    # 1. guest 无权看到或执行 query_table（双重 RBAC 拦截）
    guest_tool_names = [t["function"]["name"] for t in reg.get_openai_tools(guest_ctx)]
    assert "query_table" not in guest_tool_names
    denied_guest = await reg.execute_tool(
        "query_table",
        {"attachment_id": csv_ref.attachment_id, "sql": "SELECT * FROM data LIMIT 5"},
        guest_ctx,
    )
    assert denied_guest.permission_denied is True

    # 2. Bob（同为 user 角色）不可越权查询 Alice 的私有附件
    denied_bob = await reg.execute_tool(
        "query_table",
        {"attachment_id": csv_ref.attachment_id, "sql": "SELECT * FROM data LIMIT 5"},
        bob_ctx,
    )
    assert denied_bob.ok is False
    assert "权限不足" in denied_bob.content

    # 3. Alice 正常查询自己的大表：超过 hard_max_rows=25 自动截断
    ok_alice = await reg.execute_tool(
        "query_table",
        {"attachment_id": csv_ref.attachment_id, "sql": "SELECT * FROM data", "max_rows": 500},
        alice_ctx,
    )
    assert ok_alice.ok is True
    alice_payload = json.loads(ok_alice.content)
    assert alice_payload["row_count"] == 25
    assert alice_payload["truncated"] is True
    assert alice_payload["total_table_rows"] == 120

    # 4. Alice 检查图片附件：只返回 AttachmentRef，绝不包含 Base64
    img_res = await reg.execute_tool(
        "inspect_image",
        {"attachment_id": img_ref.attachment_id},
        alice_ctx,
    )
    assert img_res.ok is True
    img_payload = json.loads(img_res.content)
    assert img_payload["base64_omitted"] is True
    assert img_payload["attachment_ref"]["storage_uri"] == f"attachment://{img_ref.attachment_id}"
    assert img_payload["attachment_ref"]["metadata"]["width"] == 800
    assert img_payload["attachment_ref"]["metadata"]["height"] == 600
    assert "data:image" not in img_res.content

    # 5. 文档分页读取
    doc_res = await reg.execute_tool(
        "read_document",
        {"attachment_id": doc_ref.attachment_id, "offset": 0, "max_chars": 200},
        alice_ctx,
    )
    assert doc_res.ok is True
    doc_payload = json.loads(doc_res.content)
    assert doc_payload["returned_chars"] == 200
    assert doc_payload["truncated"] is True


@pytest.mark.asyncio
async def test_files_upload_api_and_chat_base64_guard(tmp_path: Path) -> None:
    files_cfg = FilesConfig(upload_dir=str(tmp_path / "api_uploads"), max_upload_mb=1)
    files_store = FileStore(files_cfg)
    settings = Settings(
        llm_mock_mode=True,
        tracing_enabled=False,
        checkpoint_backend="memory",
        enabled_extensions="",
    )
    app = create_app(
        settings=settings,
        mock_mode=True,
        checkpoint_store=MemoryCheckpointStore(),
        files_store=files_store,
    )

    alice_hdrs = {"X-User-Id": "alice", "X-User-Roles": "user"}
    bob_hdrs = {"X-User-Id": "bob", "X-User-Roles": "user"}

    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        # 1. 上传图片 -> 201 且仅返回 AttachmentRef，不含 Base64
        png_bytes = _make_minimal_png(320, 240)
        up_img = await client.post(
            "/api/v1/files/upload",
            headers=alice_hdrs,
            data={"session_id": "sess_img_1"},
            files={"file": ("diagram.png", png_bytes, "image/png")},
        )
        assert up_img.status_code == 201
        img_ref = up_img.json()
        assert img_ref["kind"] == "image"
        assert img_ref["storage_uri"] == f"attachment://{img_ref['attachment_id']}"
        assert img_ref["metadata"]["width"] == 320
        assert img_ref["metadata"]["height"] == 240
        assert "base64," not in up_img.text

        # 2. 上传 CSV 表格 -> 201 且包含表头预览
        up_csv = await client.post(
            "/api/v1/files/upload",
            headers=alice_hdrs,
            data={"session_id": "sess_img_1"},
            files={"file": ("metrics.csv", _make_large_csv(20), "text/csv")},
        )
        assert up_csv.status_code == 201
        csv_ref = up_csv.json()
        assert csv_ref["kind"] == "table"
        assert csv_ref["metadata"]["columns_preview"] == ["id", "region", "amount", "note"]

        # 3. 空文件与超大文件拦截
        empty_res = await client.post(
            "/api/v1/files/upload",
            headers=alice_hdrs,
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert empty_res.status_code == 400

        oversize_res = await client.post(
            "/api/v1/files/upload",
            headers=alice_hdrs,
            files={"file": ("huge.bin", b"x" * (1024 * 1024 + 16), "application/octet-stream")},
        )
        assert oversize_res.status_code == 413

        # 4. 权限隔离：Bob 访问或删除 Alice 的附件返回 403
        bob_get = await client.get(f"/api/v1/files/{img_ref['attachment_id']}", headers=bob_hdrs)
        assert bob_get.status_code == 403
        bob_del = await client.delete(f"/api/v1/files/{img_ref['attachment_id']}", headers=bob_hdrs)
        assert bob_del.status_code == 403

        # 5. 对话接口严禁直接传 Base64 图片进 State（返回 400 INLINE_BASE64_FORBIDDEN）
        bad_chat = await client.post(
            "/api/v1/chat/sync",
            headers=alice_hdrs,
            json={
                "session_id": "sess_img_1",
                "message": "分析这张图",
                "attachments": [
                    {
                        "attachment_id": img_ref["attachment_id"],
                        "storage_uri": "data:image/png;base64,iVBORw0KGgo=",
                    }
                ],
            },
        )
        assert bad_chat.status_code == 400
        assert bad_chat.json()["detail"]["error"] == "INLINE_BASE64_FORBIDDEN"

        # 6. 仅传 AttachmentRef 进入对话 -> 200 且持久化到 State 的只有引用、无 Base64
        ok_chat = await client.post(
            "/api/v1/chat/sync",
            headers=alice_hdrs,
            json={
                "session_id": "sess_img_1",
                "message": "记录附件引用",
                "attachments": [img_ref],
            },
        )
        assert ok_chat.status_code == 200
        sess_res = await client.get("/api/v1/sessions/sess_img_1")
        assert sess_res.status_code == 200
        state_attachments = sess_res.json()["state_summary"]["data"]["attachments"]
        assert len(state_attachments) == 1
        assert state_attachments[0]["attachment_id"] == img_ref["attachment_id"]
        assert state_attachments[0]["storage_uri"] == f"attachment://{img_ref['attachment_id']}"
        assert "data:image" not in json.dumps(state_attachments)

        # 7. Alice 删除自己的附件 -> 200
        del_ok = await client.delete(f"/api/v1/files/{img_ref['attachment_id']}", headers=alice_hdrs)
        assert del_ok.status_code == 200


@pytest.mark.asyncio
async def test_loader_loads_and_unloads_files_extension(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("FILES_UPLOAD_DIR", str(tmp_path / "loader_uploads"))
    settings = Settings(enabled_extensions="files")
    reg = ToolRegistry()

    manager = load_enabled_extensions(settings, reg)
    assert manager.loaded_names == ["files"]
    loaded_tools = {t["name"] for t in reg.list_tools()}
    assert {"list_attachments", "inspect_image", "read_document", "query_table"} <= loaded_tools

    await manager.startup()
    await manager.shutdown()
    assert reg.list_tools() == []
