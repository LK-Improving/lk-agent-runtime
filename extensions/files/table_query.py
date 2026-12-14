from __future__ import annotations

import csv
import importlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any


class ReadOnlySQLViolationError(ValueError):
    """检测到非只读 SQL、多语句注入或外部文件读取函数时抛出。"""


# 禁止出现的写操作 / DDL / 配置修改 / 宿主机文件读取函数关键字
_FORBIDDEN_SQL_TOKENS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "MERGE",
        "UPSERT",
        "ATTACH",
        "DETACH",
        "COPY",
        "EXPORT",
        "IMPORT",
        "INSTALL",
        "LOAD",
        "PRAGMA",
        "CALL",
        "SET",
        "RESET",
        "VACUUM",
        "GRANT",
        "REVOKE",
        "EXEC",
        "EXECUTE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "CHECKPOINT",
        "READ_CSV",
        "READ_CSV_AUTO",
        "READ_PARQUET",
        "READ_JSON",
        "READ_JSON_AUTO",
        "READ_TEXT",
        "READ_BLOB",
        "GLOB",
        "LS",
        "SHELL",
        "SYSTEM",
    }
)

_ALLOWED_START_KEYWORDS = frozenset({"SELECT", "WITH"})


def _strip_sql_literals_and_comments(sql: str) -> str:
    """去除注释与单/双引号字符串字面量，仅保留结构化 SQL 词法用于安全校验。"""
    # 移除 /* ... */ 块注释与 -- ... 行注释
    no_comments = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_comments = re.sub(r"--[^\r\n]*", " ", no_comments)
    # 将字符串字面量替换为空占位符，避免字段内容触发误报或藏匿分号
    no_strings = re.sub(r"'(?:''|[^'])*'", "''", no_comments)
    return no_strings


def validate_readonly_sql(sql: str) -> str:
    """严格校验 SQL 必须为单条只读查询（SELECT / WITH），拒绝任何写操作、多语句及文件读取函数。"""
    cleaned = sql.strip()
    if not cleaned:
        raise ReadOnlySQLViolationError("SQL 语句不能为空。")

    # 允许末尾至多一个分号
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    structural = _strip_sql_literals_and_comments(cleaned)
    if ";" in structural:
        raise ReadOnlySQLViolationError("禁止多语句 SQL 执行（检测到额外的 ';' 分隔符）。")

    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", structural)
    if not tokens:
        raise ReadOnlySQLViolationError("SQL 语句无效，未解析到有效关键字。")

    first_kw = tokens[0].upper()
    if first_kw not in _ALLOWED_START_KEYWORDS:
        raise ReadOnlySQLViolationError(
            f"仅允许只读查询语句（SELECT / WITH），已拦截非法起始关键字: {first_kw}"
        )

    for tok in tokens:
        upper = tok.upper()
        if upper in _FORBIDDEN_SQL_TOKENS:
            raise ReadOnlySQLViolationError(
                f"检测到被禁止的非只读或高危 SQL 关键字/函数: {upper}"
            )

    return cleaned


def _normalize_cell(val: Any, *, cell_max_chars: int) -> Any:
    if val is None or isinstance(val, (bool, int, float)):
        return val
    text = str(val)
    if len(text) > cell_max_chars:
        return text[:cell_max_chars] + "...(truncated)"
    return text


def _apply_row_and_budget_limits(
    columns: list[str],
    raw_rows: list[tuple[Any, ...]],
    *,
    effective_limit: int,
    cell_max_chars: int,
    max_response_chars: int,
) -> tuple[list[dict[str, Any]], bool]:
    truncated = len(raw_rows) > effective_limit
    bounded = raw_rows[:effective_limit]

    result_rows: list[dict[str, Any]] = []
    used_chars = 0
    for row in bounded:
        row_dict = {
            col: _normalize_cell(val, cell_max_chars=cell_max_chars)
            for col, val in zip(columns, row, strict=False)
        }
        row_json_len = len(json.dumps(row_dict, ensure_ascii=False, default=str))
        if result_rows and (used_chars + row_json_len) > max_response_chars:
            truncated = True
            break
        result_rows.append(row_dict)
        used_chars += row_json_len

    return result_rows, truncated


def _load_xlsx_rows(path: Path) -> tuple[list[str], list[list[Any]]]:
    try:
        openpyxl = importlib.import_module("openpyxl")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "解析 .xlsx 表格需要可选依赖 `openpyxl`，请执行 `uv sync --extra files`。",
            name="openpyxl",
        ) from exc

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = wb.active
        iterator = sheet.iter_rows(values_only=True)
        raw_header = next(iterator, None)
        if raw_header is None:
            return [], []
        headers = [str(c).strip() if c is not None else f"col_{i}" for i, c in enumerate(raw_header)]
        rows = [list(r) for r in iterator]
        return headers, rows
    finally:
        wb.close()


def _infer_scalar(raw: str) -> Any:
    text = raw.strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return raw


def _query_with_duckdb(
    path: Path,
    sql: str,
    *,
    effective_limit: int,
    cell_max_chars: int,
    max_response_chars: int,
) -> dict[str, Any]:
    duckdb = importlib.import_module("duckdb")
    conn = duckdb.connect(":memory:")
    try:
        ext = path.suffix.lower()
        escaped_path = str(path.resolve()).replace("'", "''")

        if ext in {".csv", ".tsv"}:
            delim_opt = ", delim='\\t'" if ext == ".tsv" else ""
            conn.execute(
                f"CREATE TABLE data AS SELECT * FROM read_csv_auto('{escaped_path}'{delim_opt})"
            )
        elif ext == ".parquet":
            conn.execute(f"CREATE TABLE data AS SELECT * FROM read_parquet('{escaped_path}')")
        elif ext in {".json", ".jsonl"}:
            conn.execute(f"CREATE TABLE data AS SELECT * FROM read_json_auto('{escaped_path}')")
        elif ext in {".xlsx", ".xls"}:
            headers, rows = _load_xlsx_rows(path)
            if not headers:
                raise ValueError("Excel 工作表为空，无法建表查询。")
            cols_ddl = ", ".join(f'"{h.replace(chr(34), chr(34) * 2)}" VARCHAR' for h in headers)
            conn.execute(f"CREATE TABLE data ({cols_ddl})")
            if rows:
                placeholders = ", ".join(["?"] * len(headers))
                normalized_rows = [
                    [None if v is None else str(v) for v in (r[: len(headers)] + [None] * max(0, len(headers) - len(r)))]
                    for r in rows
                ]
                conn.executemany(f"INSERT INTO data VALUES ({placeholders})", normalized_rows)
        else:
            raise ValueError(f"不支持的表格文件格式: '{ext}'（支持 .csv/.tsv/.parquet/.xlsx/.json）。")

        # 关键安全加固：表加载完成后立即关闭外部文件/网络访问并锁定配置，杜绝 DuckDB 文件读取越权
        conn.execute("SET enable_external_access = false")
        conn.execute("SET lock_configuration = true")

        total_rows = int(conn.execute("SELECT COUNT(*) FROM data").fetchone()[0])
        desc_rows = conn.execute("DESCRIBE data").fetchall()
        table_columns = [{"name": str(r[0]), "type": str(r[1])} for r in desc_rows]

        cursor = conn.execute(sql)
        columns = [str(col[0]) for col in (cursor.description or [])]
        fetched = cursor.fetchmany(effective_limit + 1)

        rows, truncated = _apply_row_and_budget_limits(
            columns,
            fetched,
            effective_limit=effective_limit,
            cell_max_chars=cell_max_chars,
            max_response_chars=max_response_chars,
        )
        return {
            "engine": "duckdb",
            "table_name": "data",
            "total_table_rows": total_rows,
            "table_columns": table_columns,
            "columns": columns,
            "row_count": len(rows),
            "limit_applied": effective_limit,
            "truncated": truncated,
            "rows": rows,
            "sql_executed": sql,
        }
    finally:
        conn.close()


def _query_with_sqlite_readonly(
    path: Path,
    sql: str,
    *,
    effective_limit: int,
    cell_max_chars: int,
    max_response_chars: int,
) -> dict[str, Any]:
    """当未安装可选依赖 duckdb 时的零依赖只读 SQL 降级引擎（SQLite C 级 authorizer 强制只读）。"""
    ext = path.suffix.lower()
    if ext in {".csv", ".tsv"}:
        delimiter = "\t" if ext == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.reader(fp, delimiter=delimiter)
            headers = next(reader, [])
            raw_rows = [[_infer_scalar(c) for c in row] for row in reader]
    elif ext in {".xlsx", ".xls"}:
        headers, raw_rows = _load_xlsx_rows(path)
    else:
        raise ModuleNotFoundError(
            f"查询 '{ext}' 格式表格需要可选依赖 `duckdb`，请执行 `uv sync --extra files`。",
            name="duckdb",
        )

    if not headers:
        raise ValueError("表格为空或缺少表头行。")

    conn = sqlite3.connect(":memory:")
    try:
        safe_cols = [h.strip() or f"col_{i}" for i, h in enumerate(headers)]
        cols_ddl = ", ".join(f'"{c.replace(chr(34), chr(34) * 2)}"' for c in safe_cols)
        conn.execute(f"CREATE TABLE data ({cols_ddl})")
        if raw_rows:
            placeholders = ", ".join(["?"] * len(safe_cols))
            padded = [
                r[: len(safe_cols)] + [None] * max(0, len(safe_cols) - len(r))
                for r in raw_rows
            ]
            conn.executemany(f"INSERT INTO data VALUES ({placeholders})", padded)
        conn.commit()

        total_rows = int(conn.execute("SELECT COUNT(*) FROM data").fetchone()[0])
        table_columns = [
            {"name": str(r[1]), "type": str(r[2] or "ANY")}
            for r in conn.execute("PRAGMA table_info(data)").fetchall()
        ]

        # C 引擎级只读拦截器：加载完数据后仅放行 SELECT / READ / FUNCTION
        allowed_actions = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
        }

        def _readonly_authorizer(
            action_code: int,
            _arg1: str | None,
            _arg2: str | None,
            _db_name: str | None,
            _trigger_name: str | None,
        ) -> int:
            return sqlite3.SQLITE_OK if action_code in allowed_actions else sqlite3.SQLITE_DENY

        conn.set_authorizer(_readonly_authorizer)

        cursor = conn.execute(sql)
        columns = [str(col[0]) for col in (cursor.description or [])]
        fetched = cursor.fetchmany(effective_limit + 1)

        rows, truncated = _apply_row_and_budget_limits(
            columns,
            fetched,
            effective_limit=effective_limit,
            cell_max_chars=cell_max_chars,
            max_response_chars=max_response_chars,
        )
        return {
            "engine": "sqlite_readonly",
            "table_name": "data",
            "total_table_rows": total_rows,
            "table_columns": table_columns,
            "columns": columns,
            "row_count": len(rows),
            "limit_applied": effective_limit,
            "truncated": truncated,
            "rows": rows,
            "sql_executed": sql,
        }
    finally:
        conn.close()


def execute_readonly_table_query(
    path: Path,
    sql: str,
    *,
    max_rows: int = 50,
    hard_max_rows: int = 200,
    cell_max_chars: int = 500,
    max_response_chars: int = 16000,
    prefer_duckdb: bool = True,
) -> dict[str, Any]:
    """对表格文件执行受限只读 SQL 查询：优先 DuckDB，缺依赖时自动降级为只读 SQLite。"""
    validated_sql = validate_readonly_sql(sql)
    effective_limit = max(1, min(int(max_rows), int(hard_max_rows)))

    if prefer_duckdb:
        try:
            importlib.import_module("duckdb")
        except ModuleNotFoundError:
            pass
        else:
            return _query_with_duckdb(
                path,
                validated_sql,
                effective_limit=effective_limit,
                cell_max_chars=cell_max_chars,
                max_response_chars=max_response_chars,
            )

    return _query_with_sqlite_readonly(
        path,
        validated_sql,
        effective_limit=effective_limit,
        cell_max_chars=cell_max_chars,
        max_response_chars=max_response_chars,
    )
