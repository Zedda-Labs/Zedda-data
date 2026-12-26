import ast
import sqlite3
import duckdb
import polars as pl
import pytest

from services import code_export_service, connector_service, federation_service, visual_sql_service


def test_connector_ast_allowlist_blocks_dangerous_sql_and_obeys_limit(tmp_path):
    """SEC-13: Block pg_read_file, COPY, PRAGMA, multi-stmt, INTO OUTFILE; enforce LIMIT on SELECT 1 AS limit_x."""
    evil_queries = [
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_ls_dir('.')",
        "SELECT load_file('/etc/passwd')",
        "SELECT * FROM users INTO OUTFILE '/tmp/dump.txt'",
        "COPY users TO '/tmp/x.csv'",
        "PRAGMA table_info('users')",
        "CALL system_exec('id')",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT 1; DROP TABLE users",
        "SELECT 1 /* comment */; ATTACH '/tmp/evil.db' AS e",
        "DELETE FROM users",
        "UPDATE users SET role='admin'",
    ]
    for q in evil_queries:
        with pytest.raises(ValueError):
            connector_service._build_read_query(q, limit=50, dialect="postgres")

    # SELECT 1 AS limit_x MUST still get outer row limit wrapped cleanly
    limited = connector_service._build_read_query("SELECT 1 AS limit_x", limit=25, dialect="sqlite")
    assert limited.endswith("LIMIT 25")

    # Real SQLite read-only connection works for legitimate SELECT & WITH queries and rejects writes at DB level
    db_file = tmp_path / "ro_test.db"
    rw = sqlite3.connect(str(db_file))
    rw.execute("CREATE TABLE metrics (id INT, score DOUBLE)")
    rw.executemany("INSERT INTO metrics VALUES (?, ?)", [(i, float(i) * 1.5) for i in range(1, 20)])
    rw.commit()
    rw.close()

    df = connector_service.snapshot_to_polars(
        "sqlite",
        {"path": str(db_file)},
        "WITH filtered AS (SELECT id, score FROM metrics WHERE id >= 2) SELECT id, score AS limit_col FROM filtered",
        limit=5,
    )
    assert df.height == 5
    assert list(df.columns) == ["id", "limit_col"]

    # Database connection opened by _connect_sql refuses writes even on :memory:
    ro_conn = connector_service._connect_sql("sqlite", {"path": ":memory:"})
    try:
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("CREATE TABLE hack (x INT)")
    finally:
        ro_conn.close()


def test_duckdb_sandbox_and_attach_dsn_validation(monkeypatch):
    """SEC-13: Strict exp.Func allowlist, fail-closed DuckDB sandbox, and Postgres DSN delimiter blocking."""
    for bad_expr in (
        "read_csv('/etc/passwd')",
        "glob('/*')",
        "read_parquet('https://evil.example/x.parquet')",
        "getenv('SECRET_KEY')",
    ):
        with pytest.raises(ValueError):
            visual_sql_service.validate_safe_expression(bad_expr, allowed_columns={"a"})

    # Malicious @/?/# in Postgres host rejected by _build_attach_dsn
    for bad_host in ("pg.internal@evil.com", "evil.com?sslmode=disable", "evil.com#frag"):
        with pytest.raises(ValueError):
            federation_service._build_attach_dsn(
                "postgres",
                {"host": bad_host, "port": 5432, "database": "db", "user": "u", "password": "p"},
            )

    # Normal visual SQL expression evaluation succeeds inside locked-down DuckDB
    df = pl.DataFrame({"a": [10.0, 20.0], "b": [2.0, 4.0]})
    out = visual_sql_service.evaluate_sql_expression_column(df, "ratio", "ROUND(a / NULLIF(b, 0), 2)")
    assert out["ratio"].to_list() == [5.0, 5.0]

    # Fail-closed check: if DuckDB security setting throws, evaluate_sql_expression_column MUST fail closed
    class _BrokenCon:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql):
            raise RuntimeError("cannot disable external access")

    monkeypatch.setattr(duckdb, "connect", lambda *a, **kw: _BrokenCon())
    with pytest.raises(RuntimeError, match="cannot disable external access"):
        visual_sql_service.evaluate_sql_expression_column(df, "ratio", "ROUND(a, 1)")


def test_python_pipeline_export_prevents_code_injection():
    """SEC-14: Untrusted project name, model name, and dataset filename stay literals/comments, never statements."""
    evil_project = 'proj"; __import__("os").system("whoami"); #\nprint("pwned")\n"""break'
    evil_model = 'Random Forest"; raise RuntimeError("pwned"); #\nimport os'
    evil_filename = '../../etc/data"); __import__("os").system("id"); ("x.csv'

    script = code_export_service.generate_python_script(
        project_name=evil_project,
        filename=evil_filename,
        file_format="csv",
        cleaning_steps=[{"type": "fill_missing", "column": 'col"); __import__("os").system("id")', "params": {"strategy": "constant", "value": 'x"); raise Exception()' }}],
        feature_steps=[{"op": "log_transform", "sourceColumns": ['a"; print(1); #'], "outputColumn": 'b\n__import__("os").system("id")'}],
        target_column='target"); __import__("os").system("id")',
        feature_columns=['f1', 'col"); __import__("os").system("id")'],
        problem_type="classification",
        best_model_name=evil_model,
        best_model_metrics={"accuracy": 0.91},
        numeric_cols=['f1'],
        categorical_cols=['c"); import os; #'],
    )

    # Script must parse cleanly as valid Python AST with ZERO injected Calls to __import__ or system!
    tree = ast.parse(script)
    imported_names = []
    call_func_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                call_func_names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                call_func_names.append(node.func.attr)
        elif isinstance(node, ast.Raise):
            raise AssertionError("Injected raise statement found in generated AST!")

    assert "os" not in imported_names
    assert "__import__" not in call_func_names
    assert "system" not in call_func_names
    # Ensure model_path contains no traversal or code chars
    assert "../" not in script.split("MODEL_OUTPUT_PATH = ", 1)[1].splitlines()[0]

