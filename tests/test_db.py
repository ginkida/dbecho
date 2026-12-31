import os

import psycopg
import pytest
from unittest.mock import patch, MagicMock
from contextlib import contextmanager

from psycopg.sql import SQL, Identifier

import dbecho.server as server
from dbecho.db import (
    DatabaseManager,
    _MAX_FIND_RESULTS,
    _SAFE_TABLE_RE,
    _escape_like,
    _is_sensitive_column,
    _safe_conn_error,
    _strip_strings_and_comments,
)
from dbecho.config import Config, DatabaseConfig, Settings


def make_manager(schema: str = "public", **kwargs) -> DatabaseManager:
    config = Config(
        databases=[
            DatabaseConfig(name="test", url="postgres://localhost/test", schema=schema)
        ],
        settings=Settings(**kwargs),
    )
    return DatabaseManager(config)


def make_mock_cursor(rows_by_query: list[list[tuple]]):
    """Create a mock cursor that returns different results for sequential execute() calls.

    rows_by_query: list of row-lists. Each execute() consumes the next entry.
    """
    cur = MagicMock()
    call_index = [0]

    def on_execute(sql, params=None):
        pass

    def on_fetchone():
        idx = call_index[0]
        call_index[0] += 1
        if idx < len(rows_by_query) and rows_by_query[idx]:
            return rows_by_query[idx][0]
        return None

    def on_fetchall():
        idx = call_index[0]
        call_index[0] += 1
        if idx < len(rows_by_query):
            return rows_by_query[idx]
        return []

    def on_fetchmany(size=None):
        idx = call_index[0]
        call_index[0] += 1
        if idx < len(rows_by_query):
            return rows_by_query[idx][:size] if size else rows_by_query[idx]
        return []

    cur.execute = MagicMock(side_effect=on_execute)
    cur.fetchone = MagicMock(side_effect=on_fetchone)
    cur.fetchall = MagicMock(side_effect=on_fetchall)
    cur.fetchmany = MagicMock(side_effect=on_fetchmany)
    cur.description = [("col1",), ("col2",)]

    return cur, call_index


# ---------------------------------------------------------------------------
# Basic tests (no mocking needed)
# ---------------------------------------------------------------------------


class TestValidateSql:
    def test_select_allowed(self):
        assert DatabaseManager.validate_sql("SELECT 1") == "SELECT 1"

    def test_with_allowed(self):
        result = DatabaseManager.validate_sql(
            "WITH cte AS (SELECT 1) SELECT * FROM cte"
        )
        assert result.startswith("WITH")

    def test_show_allowed(self):
        assert (
            DatabaseManager.validate_sql("SHOW server_version") == "SHOW server_version"
        )

    def test_explain_select_allowed(self):
        result = DatabaseManager.validate_sql("EXPLAIN SELECT 1")
        assert result == "EXPLAIN SELECT 1"

    def test_explain_analyze_select_allowed(self):
        result = DatabaseManager.validate_sql("EXPLAIN ANALYZE SELECT 1")
        assert result == "EXPLAIN ANALYZE SELECT 1"

    def test_explain_analyze_delete_blocked(self):
        with pytest.raises(ValueError, match="only allowed with SELECT"):
            DatabaseManager.validate_sql("EXPLAIN ANALYZE DELETE FROM users")

    def test_explain_analyse_update_blocked(self):
        with pytest.raises(ValueError, match="only allowed with SELECT"):
            DatabaseManager.validate_sql("EXPLAIN ANALYSE UPDATE users SET x=1")

    def test_delete_blocked(self):
        with pytest.raises(ValueError, match="Only SELECT"):
            DatabaseManager.validate_sql("DELETE FROM users")

    def test_insert_blocked(self):
        with pytest.raises(ValueError, match="Only SELECT"):
            DatabaseManager.validate_sql("INSERT INTO users VALUES (1)")

    def test_update_blocked(self):
        with pytest.raises(ValueError, match="Only SELECT"):
            DatabaseManager.validate_sql("UPDATE users SET x=1")

    def test_drop_blocked(self):
        with pytest.raises(ValueError, match="Only SELECT"):
            DatabaseManager.validate_sql("DROP TABLE users")

    def test_semicolon_blocked(self):
        with pytest.raises(ValueError, match="Multiple statements"):
            DatabaseManager.validate_sql("SELECT 1; DROP TABLE users")

    def test_empty_blocked(self):
        with pytest.raises(ValueError, match="Empty query"):
            DatabaseManager.validate_sql("   ")

    def test_trailing_semicolon_stripped(self):
        assert DatabaseManager.validate_sql("SELECT 1;") == "SELECT 1"

    def test_case_insensitive(self):
        assert DatabaseManager.validate_sql("select 1") == "select 1"

    def test_semicolon_in_string_literal_passes(self):
        assert (
            DatabaseManager.validate_sql("SELECT 'a;b' FROM t") == "SELECT 'a;b' FROM t"
        )

    def test_escaped_quote_in_string_passes(self):
        result = DatabaseManager.validate_sql("SELECT 'he''llo' AS x")
        assert "he''llo" in result

    def test_leading_line_comment_passes(self):
        result = DatabaseManager.validate_sql("-- hello\nSELECT 1")
        assert "SELECT 1" in result

    def test_leading_block_comment_passes(self):
        result = DatabaseManager.validate_sql("/* hello */ SELECT 1")
        assert "SELECT 1" in result

    def test_nested_block_comment_passes(self):
        result = DatabaseManager.validate_sql("/* /* nested */ */ SELECT 1")
        assert "SELECT 1" in result

    def test_dollar_quoted_string_with_semicolon_passes(self):
        result = DatabaseManager.validate_sql("SELECT $$a;b$$ AS x")
        assert "$$a;b$$" in result

    def test_dollar_quoted_tagged_string_passes(self):
        result = DatabaseManager.validate_sql("SELECT $tag$a;b$tag$ AS x")
        assert "$tag$" in result

    def test_explain_paren_analyze_delete_blocked(self):
        with pytest.raises(ValueError, match="only allowed with SELECT"):
            DatabaseManager.validate_sql("EXPLAIN (ANALYZE) DELETE FROM users")

    def test_explain_paren_analyze_buffers_select_passes(self):
        result = DatabaseManager.validate_sql("EXPLAIN (ANALYZE, BUFFERS) SELECT 1")
        assert result.startswith("EXPLAIN")

    def test_explain_paren_format_json_select_passes(self):
        result = DatabaseManager.validate_sql("EXPLAIN (FORMAT JSON) SELECT 1")
        assert result.startswith("EXPLAIN")

    def test_explain_plain_delete_blocked(self):
        with pytest.raises(ValueError, match="only allowed with SELECT"):
            DatabaseManager.validate_sql("EXPLAIN DELETE FROM users")

    @pytest.mark.parametrize(
        "options",
        ['("analyze")', '("analyze" true)', '(verbose, "analyze")', "(COSTS OFF)"],
    )
    @pytest.mark.parametrize(
        "body, error",
        [
            ("DELETE FROM t", "only allowed with SELECT"),
            ("WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x", "data-modifying"),
            ('SELECT pg_catalog."pg_terminate_backend"(NULL)', "blocked function"),
        ],
    )
    def test_explain_checks_every_body_before_connect(self, options, body, error):
        with patch.object(DatabaseManager, "_connect") as connect:
            with pytest.raises(ValueError, match=error):
                make_manager().query("test", f"EXPLAIN {options} {body}")
            connect.assert_not_called()

    @pytest.mark.parametrize(
        "sql",
        [
            'EXPLAIN ("analyze" false, COSTS OFF) SELECT "delete" FROM t',
            "EXPLAIN (SELECT 1) UNION ALL (SELECT 2)",
            "EXPLAIN (FORMAT JSON) (SELECT 1)",
            "EXPLAIN VERBOSE SELECT(1)",
            "EXPLAIN ANALYSE VERBOSE WITH x AS (SELECT 1) SELECT * FROM x",
            "EXPLAIN ANALYZE(SELECT 1)",
            "EXPLAIN VERBOSE(SELECT 1)",
            "EXPLAIN ANALYSE VERBOSE(SELECT 1)",
            "EXPLAIN (FORMAT JSON) SELECT 'pg_file_write(' /* DELETE */",
        ],
    )
    def test_read_only_explain_forms(self, sql):
        assert DatabaseManager.validate_sql(sql) == sql

    def test_parenthesized_body_still_checked(self):
        with pytest.raises(ValueError, match="data-modifying"):
            DatabaseManager.validate_sql("EXPLAIN (SELECT * INTO tmp FROM t)")
        with pytest.raises(ValueError, match="blocked function"):
            DatabaseManager.validate_sql(
                'EXPLAIN ("analyze") (SELECT pg_file_write(NULL))'
            )
        with pytest.raises(ValueError, match="data-modifying"):
            DatabaseManager.validate_sql("EXPLAIN ANALYZE(SELECT 1 INTO tmp)")
        with pytest.raises(ValueError, match="blocked function"):
            DatabaseManager.validate_sql("EXPLAIN VERBOSE(SELECT pg_file_unlink(NULL))")

    def test_writable_cte_blocked(self):
        # PostgreSQL executes writes inside CTEs; first-keyword check alone
        # would let this through and rely solely on the read-only connection.
        with pytest.raises(ValueError, match="Data-modifying"):
            DatabaseManager.validate_sql(
                "WITH x AS (DELETE FROM users RETURNING *) SELECT * FROM x"
            )

    def test_writable_cte_insert_blocked(self):
        with pytest.raises(ValueError, match="Data-modifying"):
            DatabaseManager.validate_sql(
                "WITH x AS (INSERT INTO logs VALUES (1) RETURNING *) SELECT * FROM x"
            )

    def test_select_into_blocked(self):
        # SELECT ... INTO creates a table — a write hidden behind SELECT.
        with pytest.raises(ValueError, match="Data-modifying"):
            DatabaseManager.validate_sql("SELECT * INTO new_table FROM users")

    def test_explain_analyze_writable_cte_blocked(self):
        # EXPLAIN ANALYZE executes the body, so writable CTEs must be blocked.
        with pytest.raises(ValueError, match="data-modifying"):
            DatabaseManager.validate_sql(
                "EXPLAIN ANALYZE WITH x AS (UPDATE users SET a = 1 RETURNING *) "
                "SELECT * FROM x"
            )

    def test_set_transaction_read_write_blocked(self):
        # Pins that SET can never reach the DB (first word not whitelisted) —
        # with one statement per connection this is what keeps read-only safe.
        with pytest.raises(ValueError, match="Only SELECT"):
            DatabaseManager.validate_sql("SET TRANSACTION READ WRITE")
        with pytest.raises(ValueError, match="Only SELECT"):
            DatabaseManager.validate_sql("SET transaction_read_only = off")

    def test_blocked_function_pg_read_file(self):
        with pytest.raises(ValueError, match="blocked function"):
            DatabaseManager.validate_sql("SELECT pg_read_file('/etc/passwd')")

    def test_blocked_function_set_config(self):
        with pytest.raises(ValueError, match="blocked function"):
            DatabaseManager.validate_sql(
                "SELECT set_config('default_transaction_read_only', 'off', false)"
            )

    def test_blocked_function_lo_export(self):
        with pytest.raises(ValueError, match="blocked function"):
            DatabaseManager.validate_sql("SELECT lo_export(1234, '/tmp/x')")

    def test_blocked_function_dblink(self):
        with pytest.raises(ValueError, match="blocked function"):
            DatabaseManager.validate_sql(
                "SELECT * FROM dblink('host=evil', 'SELECT 1') AS t(x int)"
            )

    @pytest.mark.parametrize("prefix", ["", "EXPLAIN ", "EXPLAIN (ANALYZE) "])
    def test_dollar_in_identifier_is_not_a_keyword_boundary(self, prefix):
        sql = prefix + "SELECT 1 AS last$update, 2 AS delete$count"
        assert DatabaseManager.validate_sql(sql) == sql
        with pytest.raises(ValueError, match='double-quote it: "update"'):
            DatabaseManager.validate_sql(prefix + "SELECT 1 AS update")
        assert DatabaseManager.validate_sql(prefix + 'SELECT 1 AS "update"')

    def test_write_keywords_in_identifiers_pass(self):
        # Keyword-lookalike identifiers must not false-positive (\b + stripping).
        DatabaseManager.validate_sql("SELECT update_time, created_at FROM updates")
        DatabaseManager.validate_sql("SELECT * FROM copy_of_users")
        DatabaseManager.validate_sql("SELECT deleted_at FROM grants_log")
        DatabaseManager.validate_sql("SELECT dblink_count FROM stats")
        DatabaseManager.validate_sql("SELECT into_total, account_into FROM ledger")

    def test_nonreserved_keyword_columns_pass(self):
        # COPY and MERGE are non-reserved keywords — legal unquoted column
        # names (e.g. ad "copy") that cannot modify data mid-SELECT.
        DatabaseManager.validate_sql(
            "SELECT a.copy, count(*) FROM ad_creatives a GROUP BY a.copy"
        )
        DatabaseManager.validate_sql("SELECT merge FROM git_merges")

    def test_blocked_function_name_as_bare_column_passes(self):
        # Only a function CALL is dangerous; a column named set_config is not.
        DatabaseManager.validate_sql("SELECT set_config FROM app_settings")
        DatabaseManager.validate_sql("SELECT dblink FROM connections")

    def test_write_keywords_in_strings_pass(self):
        DatabaseManager.validate_sql("SELECT 'DELETE FROM users' AS note")
        DatabaseManager.validate_sql("SELECT 1 WHERE action = 'drop table'")

    def test_write_keywords_in_quoted_identifiers_pass(self):
        DatabaseManager.validate_sql('SELECT "delete" FROM audit_log')

    def test_positional_param_not_treated_as_dollar_quote(self):
        # $1 is a positional parameter in PostgreSQL, not a dollar-quote tag;
        # a ";" after it must still be caught as multi-statement.
        with pytest.raises(ValueError, match="Multiple statements"):
            DatabaseManager.validate_sql("SELECT $1; DROP TABLE users")


class TestIdentifierValidation:
    def test_valid_identifiers(self):
        mgr = make_manager()
        assert mgr._validate_identifier("users") == "users"
        assert mgr._validate_identifier("my_table") == "my_table"
        assert mgr._validate_identifier("_private") == "_private"
        assert mgr._validate_identifier("Table123") == "Table123"

    def test_invalid_identifiers(self):
        mgr = make_manager()
        for bad in [
            "table name",
            "123start",
            "table;drop",
            "",
            'table"name',
            "a-b",
            "a.b",
        ]:
            with pytest.raises(ValueError, match="Invalid identifier"):
                mgr._validate_identifier(bad)

    def test_trailing_newline_rejected(self):
        # $ matches before a trailing \n in Python; \Z must not.
        mgr = make_manager()
        with pytest.raises(ValueError, match="Invalid identifier"):
            mgr._validate_identifier("users\n")


class TestDatabaseLookup:
    def test_get_known(self):
        mgr = make_manager()
        db = mgr.get_database("test")
        assert db.name == "test"

    def test_get_unknown(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="Unknown database"):
            mgr.get_database("nonexistent")

    def test_names(self):
        config = Config(
            databases=[
                DatabaseConfig(name="a", url="postgres://localhost/a"),
                DatabaseConfig(name="b", url="postgres://localhost/b"),
            ]
        )
        mgr = DatabaseManager(config)
        assert mgr.database_names == ["a", "b"]


class TestRegex:
    def test_safe_table_regex(self):
        assert _SAFE_TABLE_RE.match("users")
        assert _SAFE_TABLE_RE.match("_private")
        assert _SAFE_TABLE_RE.match("MyTable123")
        assert not _SAFE_TABLE_RE.match("")
        assert not _SAFE_TABLE_RE.match("123abc")
        assert not _SAFE_TABLE_RE.match("has space")
        assert not _SAFE_TABLE_RE.match("semi;colon")
        assert not _SAFE_TABLE_RE.match("quote'mark")
        assert not _SAFE_TABLE_RE.match("dash-name")


# ---------------------------------------------------------------------------
# Mocked database tests
# ---------------------------------------------------------------------------


@contextmanager
def mock_connection(cursor):
    """Patch DatabaseManager._connect to return a mock connection with given cursor."""
    conn = MagicMock()
    conn.cursor.return_value.__enter__ = MagicMock(return_value=cursor)
    conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

    @contextmanager
    def fake_connect(self, db):
        yield conn

    with patch.object(DatabaseManager, "_connect", fake_connect):
        yield conn


class TestCheckConnection:
    @pytest.mark.parametrize(
        "privilege",
        [
            "SUPERUSER",
            "REPLICATION",
            "pg_read_server_files",
            "pg_write_server_files",
            "pg_execute_server_program",
        ],
    )
    def test_privileged_connection_warns(self, privilege):
        cur = MagicMock()
        cur.fetchone.side_effect = [("PostgreSQL 16", "db"), ("7 MB",), (privilege,)]
        with mock_connection(cur):
            result = make_manager().check_connection("test")
        assert result["status"] == "ok"
        assert privilege in result["warning"]
        assert privilege in cur.execute.call_args.args[0]

    def test_restricted_role_probe_keeps_health_and_sanitizes_error(self):
        cur = MagicMock()
        cur.fetchone.side_effect = [
            ("PostgreSQL 16", "db"),
            ("7 MB",),
            Exception("secret connection details"),
        ]
        with mock_connection(cur):
            result = make_manager().check_connection("test")
        assert result["status"] == "ok"
        assert "privileges" in result["warning"] and "secret" not in str(result)

    def test_success(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                ("PostgreSQL 16.2, compiled by gcc", "testdb"),
                ("120 MB",),
                ("",),  # no elevated privileges
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.check_connection("test")

        assert result["status"] == "ok"
        assert "PostgreSQL 16.2" in result["version"]
        assert result["database"] == "testdb"
        assert result["size"] == "120 MB"
        assert "warning" not in result

    def test_size_fails_gracefully(self):
        cur = MagicMock()

        def fake_execute(sql, params=None):
            if isinstance(sql, str) and "pg_size_pretty" in sql:
                raise Exception("permission denied")

        cur.execute = MagicMock(side_effect=fake_execute)
        cur.fetchone.side_effect = [("PostgreSQL 16.2, compiled", "testdb"), ("",)]

        conn = MagicMock()
        conn.cursor.return_value.__enter__ = MagicMock(return_value=cur)
        conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

        @contextmanager
        def fake_connect(self, db):
            yield conn

        with patch.object(DatabaseManager, "_connect", fake_connect):
            mgr = make_manager()
            result = mgr.check_connection("test")

        assert result["status"] == "ok"
        assert result["size"] == "unknown"

    def test_connection_fails(self):
        @contextmanager
        def fail_connect(self, db):
            raise Exception("connection refused")
            yield  # noqa: F841

        with patch.object(DatabaseManager, "_connect", fail_connect):
            mgr = make_manager()
            result = mgr.check_connection("test")

        assert result["status"] == "error"
        assert "connection refused" in result["error"]


class TestQuery:
    @pytest.mark.parametrize(
        "call", ["pg_file_write(NULL)", "pg_drop_replication_slot(NULL)"]
    )
    def test_blocked_calls_never_reach_a_connection(self, call, monkeypatch):
        monkeypatch.setattr(server, "_manager", make_manager())
        sql = f"SELECT {call}"
        with patch.object(DatabaseManager, "_connect") as connect:
            assert "blocked function" in server.query("test", sql)
            assert "blocked function" in server.compare(sql)
            assert "blocked function" in server.explain("test", sql)
            connect.assert_not_called()

    def test_fetch_stops_after_page_and_lookahead(self):
        cur = MagicMock()
        cur.description = [("id",)]
        closed = []

        def stream(sql):
            try:
                yield (1,)
                yield (2,)
                yield (3,)
                pytest.fail("read past row_limit + 1")
            finally:
                closed.append(True)

        cur.stream.side_effect = stream
        with mock_connection(cur):
            result = make_manager(row_limit=2).query("test", "SELECT id FROM t")

        assert result.rows == [[1], [2]] and result.truncated
        assert closed == [True]
        cur.stream.assert_called_once_with("SELECT id FROM t")
        assert cur.execute.call_count == 1
        assert "SET LOCAL statement_timeout" in repr(cur.execute.call_args)

    def test_empty_stream_describes_the_statement_without_reexecuting(self):
        cur = MagicMock()
        cur.description = None
        cur.connection.info.encoding = "utf-8"
        describe = cur.connection.pgconn.describe_prepared
        describe.return_value.status = psycopg.pq.ExecStatus.COMMAND_OK
        describe.return_value.nfields = 2
        describe.return_value.fname.side_effect = [b"id", "café".encode()]
        sql = 'SELECT 1 AS id, 2 AS "café" WHERE false'
        with mock_connection(cur):
            result = make_manager().query("test", sql)
        assert result.columns == ["id", "café"]
        assert result.rows == [] and not result.truncated
        cur.stream.assert_called_once_with(sql)
        describe.assert_called_once_with(b"")
        assert cur.execute.call_count == 1
        assert "SET LOCAL statement_timeout" in repr(cur.execute.call_args)

    def test_large_cells_bound_the_page_even_below_row_limit(self, monkeypatch):
        monkeypatch.setattr("dbecho.db._MAX_QUERY_BYTES", 6)
        cur = MagicMock()
        cur.description = [("value",)]
        cur.pgresult.get_value.return_value = b"abc"
        cur.stream.return_value = ((s,) for s in ("abc", "abc", "abc"))
        with mock_connection(cur):
            result = make_manager().query("test", "SELECT value FROM t")
        assert result.rows == [["abc"], ["abc"]] and result.truncated

    def test_oversized_first_row_does_not_suggest_same_offset(self, monkeypatch):
        monkeypatch.setattr("dbecho.db._MAX_QUERY_BYTES", 2)
        monkeypatch.setattr(server, "_manager", make_manager())
        cur = MagicMock()
        cur.description = [("value",)]
        cur.pgresult.get_value.return_value = b"abc"
        cur.stream.return_value = ((s,) for s in ("abc",))
        with mock_connection(cur):
            output = server.query("test", "SELECT value FROM t")
        assert "Query error" in output and "byte" in output and "offset=" not in output

    def test_basic_query(self):
        cur = MagicMock()
        cur.description = [("id",), ("name",)]
        cur.stream.return_value = (r for r in [(1, "Alice"), (2, "Bob")])

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.query("test", "SELECT id, name FROM users")

        assert result.columns == ["id", "name"]
        assert result.rows == [[1, "Alice"], [2, "Bob"]]
        assert result.row_count == 2
        assert not result.truncated

    def test_truncation(self):
        cur = MagicMock()
        cur.description = [("id",)]
        # row_limit=2, the third row signals truncation.
        cur.stream.return_value = ((n,) for n in (1, 2, 3))

        with mock_connection(cur):
            mgr = make_manager(row_limit=2)
            result = mgr.query("test", "SELECT id FROM users")

        assert result.row_count == 2
        assert result.truncated

    def test_no_results(self):
        cur = MagicMock()
        cur.description = None
        metadata = cur.connection.pgconn.describe_prepared.return_value
        metadata.status = psycopg.pq.ExecStatus.COMMAND_OK
        metadata.nfields = 0

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.query("test", "SELECT WHERE false")

        assert result.columns == []
        assert result.rows == []
        assert result.row_count == 0


class TestGetSchema:
    def test_schema_assembles_tables_columns_and_pks(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(
            side_effect=[
                # table_rows
                [("users", "User accounts", 100, 8192, False)],
                # col_rows
                [("users", "id", "integer", "NO", "nextval('users_id_seq')")],
                # pk_set
                [("users", "id")],
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            tables = mgr.get_schema("test")

        assert len(tables) == 1
        assert tables[0].name == "users"
        assert tables[0].comment == "User accounts"
        assert tables[0].row_count == 100
        assert tables[0].size_bytes == 8192
        assert len(tables[0].columns) == 1
        assert tables[0].columns[0].name == "id"
        assert tables[0].columns[0].is_primary_key

    def test_schema_is_always_re_read(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(
            side_effect=[
                [("posts", None, 50, 4096, False)],
                [("posts", "title", "text", "NO", None)],
                [],
                # Second call re-reads: no cache means a mid-conversation
                # migration can never be served from stale state.
                [("posts", None, 55, 4096, False)],
                [("posts", "title", "text", "NO", None)],
                [],
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            tables1 = mgr.get_schema("test")
            tables2 = mgr.get_schema("test")

        assert tables1[0].row_count == 50
        assert tables2[0].row_count == 55
        assert tables1 is not tables2


class TestGetForeignKeys:
    def test_returns_fk_list(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(
            return_value=[
                ("posts", "user_id", "users", "id"),
                ("comments", "post_id", "posts", "id"),
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            fks = mgr.get_foreign_keys("test")

        assert len(fks) == 2
        assert fks[0].source_table == "posts"
        assert fks[0].target_table == "users"

    def test_no_foreign_keys(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager()
            fks = mgr.get_foreign_keys("test")

        assert fks == []

    def test_uses_pg_catalog_mapping(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager()
            mgr.get_foreign_keys("test")

        sql = cur.execute.call_args[0][0]
        assert "pg_constraint" in sql
        assert "position_in_unique_constraint" not in sql


class TestGetTableStats:
    def test_basic_stats(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists check
                (100,),  # row count
                (5,),  # null count for 'id'
                (100,),  # distinct for 'id'
                (1, 100, 50.5),  # min/max/avg for 'id' (numeric)
            ]
        )
        cur.fetchall = MagicMock(
            side_effect=[
                [("id", "integer")],  # columns
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            stats = mgr.get_table_stats("test", "users")

        assert stats["table"] == "users"
        assert stats["database"] == "test"
        assert stats["row_count"] == 100
        assert "id" in stats["columns"]
        assert stats["columns"]["id"]["type"] == "integer"

    def test_table_not_found(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (0,),  # table does not exist
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            with pytest.raises(ValueError, match="not found"):
                mgr.get_table_stats("test", "nonexistent")

    def test_invalid_table_name(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="Invalid identifier"):
            mgr.get_table_stats("test", "table;drop")


class TestGetTrend:
    def test_database_limits_results_to_page_and_lookahead(self):
        cur = MagicMock()
        cur.description = [("period",), ("count",)]
        cur.fetchone.return_value = (1,)
        cur.fetchall.return_value = [("created_at", "date")]
        cur.fetchmany.return_value = [("2025-01-01", 5), ("2025-02-01", 7)]
        with mock_connection(cur):
            result = make_manager(row_limit=1).get_trend("test", "t", "created_at")
        assert result.rows == [["2025-01-01", 5]] and result.truncated
        query, params = cur.execute.call_args.args
        assert "LIMIT %s" in repr(query) and params == ("month", 2)

    def test_basic_trend(self):
        # Strict side_effect sequences: an added/missing/reordered fetch in
        # get_trend surfaces as StopIteration instead of silently passing.
        cur = MagicMock()
        cur.description = [("period",), ("count",)]
        cur.fetchone = MagicMock(side_effect=[(1,)])  # table exists
        cur.fetchall = MagicMock(
            side_effect=[[("created_at", "date")]]  # column type check
        )
        cur.fetchmany = MagicMock(
            side_effect=[
                [
                    ("2025-01-01", 42),
                    ("2025-02-01", 55),
                ]
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.get_trend("test", "users", "created_at")

        assert result.columns == ["period", "count"]
        assert len(result.rows) == 2

    def test_time_column_rejected_for_date_trunc(self):
        # time/timetz are temporal but date_trunc has no overload for them.
        cur = MagicMock()
        cur.fetchone = MagicMock(return_value=(1,))
        cur.fetchall = MagicMock(return_value=[("opened_at", "time without time zone")])

        with mock_connection(cur):
            mgr = make_manager()
            with pytest.raises(ValueError, match="expected a date/timestamp"):
                mgr.get_trend("test", "shifts", "opened_at")

    def test_invalid_period(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="Invalid period"):
            mgr.get_trend("test", "users", "created_at", period="hourly")

    def test_invalid_column(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="Invalid identifier"):
            mgr.get_trend("test", "users", "bad;col")

    def test_non_temporal_date_column_rejected(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(return_value=(1,))
        cur.fetchall = MagicMock(return_value=[("created_at", "integer")])

        with mock_connection(cur):
            mgr = make_manager()
            with pytest.raises(ValueError, match="expected a date/timestamp"):
                mgr.get_trend("test", "users", "created_at")

    def test_non_numeric_value_column_rejected(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(return_value=(1,))
        cur.fetchall = MagicMock(
            return_value=[("created_at", "date"), ("name", "text")]
        )

        with mock_connection(cur):
            mgr = make_manager()
            with pytest.raises(ValueError, match="expected a numeric"):
                mgr.get_trend("test", "users", "created_at", value_column="name")

    def test_missing_date_column_rejected(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(return_value=(1,))
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager()
            with pytest.raises(ValueError, match="not found"):
                mgr.get_trend("test", "users", "ghost_column")

    def test_bad_value_column_rejected_before_connect(self):
        mgr = make_manager()
        with patch.object(DatabaseManager, "_connect") as mock_connect:
            with pytest.raises(ValueError, match="Invalid identifier"):
                mgr.get_trend("test", "users", "created_at", value_column='x"; DROP')
            mock_connect.assert_not_called()


class TestGetSample:
    def test_basic_sample(self):
        cur = MagicMock()
        cur.description = [("id",), ("name",)]
        cur.fetchone = MagicMock(return_value=(1,))
        cur.fetchall = MagicMock(return_value=[(1, "Alice"), (2, "Bob")])

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.get_sample("test", "users", 5)

        assert result.columns == ["id", "name"]
        assert len(result.rows) == 2

    def test_limit_capped(self):
        cur = MagicMock()
        cur.description = [("id",)]
        cur.fetchone = MagicMock(return_value=(1,))
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager(row_limit=10)
            mgr.get_sample("test", "users", 999)

        # Check LIMIT was capped to row_limit (10)
        call_args = cur.execute.call_args
        assert call_args[0][1] == (10,)


class TestFindAnomalies:
    def test_empty_table(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (0,),  # row count = 0
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_anomalies("test", "empty_table")

        assert result["row_count"] == 0
        assert result["anomalies"] == []

    def test_high_null_rate(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                (80,),  # null count for 'bio' = 80%
                (20,),  # distinct for 'bio'
            ]
        )
        cur.fetchall = MagicMock(
            side_effect=[
                [("bio", "text")],
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_anomalies("test", "users")

        anomaly_types = [a["type"] for a in result["anomalies"]]
        assert "high_null_rate" in anomaly_types

    def test_single_value(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                (0,),  # null count = 0
                (1,),  # distinct = 1 → single_value
            ]
        )
        cur.fetchall = MagicMock(
            side_effect=[
                [("status", "text")],
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_anomalies("test", "orders")

        anomaly_types = [a["type"] for a in result["anomalies"]]
        assert "single_value" in anomaly_types

    def test_invalid_table(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="Invalid identifier"):
            mgr.find_anomalies("test", "bad;table")

    def test_id_substring_not_flagged_as_duplicate(self):
        # 'paid' contains 'id' as substring but is not an identifier column.
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                (0,),  # null count for 'paid'
                (50,),  # distinct for 'paid' — not unique
            ]
        )
        cur.fetchall = MagicMock(side_effect=[[("paid", "boolean")]])

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_anomalies("test", "orders")

        types = [a["type"] for a in result["anomalies"]]
        assert "possible_duplicates" not in types

    def test_fk_style_id_column_not_flagged_as_duplicate(self):
        # 'user_id' is an FK; duplicates are legitimate, not an anomaly.
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                (0,),  # null count
                (12,),  # distinct
                (None, None),  # percentile_cont — skip IQR
            ]
        )
        cur.fetchall = MagicMock(side_effect=[[("user_id", "integer")]])

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_anomalies("test", "posts")

        types = [a["type"] for a in result["anomalies"]]
        assert "possible_duplicates" not in types

    def test_email_column_flagged_as_duplicate(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                (0,),  # null count
                (50,),  # distinct — duplicates present
            ]
        )
        cur.fetchall = MagicMock(side_effect=[[("user_email", "text")]])

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_anomalies("test", "users")

        types = [a["type"] for a in result["anomalies"]]
        assert "possible_duplicates" in types

    def test_bare_id_column_flagged_as_duplicate(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                (0,),  # null count
                (80,),  # distinct — duplicates present
                (None, None),  # percentile_cont — skip IQR
            ]
        )
        cur.fetchall = MagicMock(side_effect=[[("id", "integer")]])

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_anomalies("test", "users")

        types = [a["type"] for a in result["anomalies"]]
        assert "possible_duplicates" in types


class TestTimeoutBudget:
    def test_empty_stream_and_description_share_deadline(self):
        cur = MagicMock()
        cur.description = None
        with (
            mock_connection(cur),
            patch("dbecho.db.time.monotonic", side_effect=[0.0, 1.0, 11.0]),
        ):
            with pytest.raises(TimeoutError, match="10s query timeout"):
                make_manager(query_timeout=10).query("test", "SELECT 1 WHERE false")
        cur.stream.assert_called_once_with("SELECT 1 WHERE false")
        cur.connection.pgconn.describe_prepared.assert_not_called()

    def test_execute_rejects_expired_deadline(self):
        mgr = make_manager()
        cur = MagicMock()

        with patch("dbecho.db.time.monotonic", return_value=10.0):
            with pytest.raises(TimeoutError, match="query timeout"):
                mgr._execute(cur, "SELECT 1", deadline=10.0)

        cur.execute.assert_not_called()

    def test_timeout_message_includes_budget(self):
        mgr = make_manager(query_timeout=7)
        cur = MagicMock()

        with patch("dbecho.db.time.monotonic", return_value=10.0):
            with pytest.raises(TimeoutError, match="7s query timeout"):
                mgr._execute(cur, "SELECT 1", deadline=10.0)

    def test_set_local_statement_timeout_emitted_before_query(self):
        # statement_timeout is the only bound on query wall-time; dropping the
        # deadline= arg must be visible to tests.
        mgr = make_manager()
        cur = MagicMock()

        deadline = mgr._new_deadline()
        mgr._execute(cur, "SELECT 1", deadline=deadline)

        assert cur.execute.call_count == 2
        first_call_sql = cur.execute.call_args_list[0][0][0]
        assert "statement_timeout" in repr(first_call_sql)
        assert cur.execute.call_args_list[1][0][0] == "SELECT 1"

    def test_no_set_local_without_deadline(self):
        mgr = make_manager()
        cur = MagicMock()

        mgr._execute(cur, "SELECT 1")

        assert cur.execute.call_count == 1

    def test_budget_shared_across_queries(self):
        mgr = make_manager(query_timeout=10)
        cur = MagicMock()

        # t=0: deadline set to 10. t=5: first query fits. t=12: budget gone.
        with patch("dbecho.db.time.monotonic", side_effect=[0.0, 5.0, 12.0]):
            deadline = mgr._new_deadline()
            mgr._execute(cur, "SELECT 1", deadline=deadline)
            with pytest.raises(TimeoutError, match="10s query timeout"):
                mgr._execute(cur, "SELECT 2", deadline=deadline)


class TestConnectionOptions:
    def test_readonly_and_timeouts_set(self):
        # The read-only option is the load-bearing write barrier — a refactor
        # that drops it must fail this test.
        mgr = make_manager()
        db = mgr.get_database("test")
        fake_conn = MagicMock()

        with patch("dbecho.db.psycopg.connect", return_value=fake_conn) as mock_conn:
            with mgr._connect(db) as conn:
                assert conn is fake_conn

        fake_conn.close.assert_called_once()
        assert mock_conn.call_args.args[0] == "postgres://localhost/test"
        options = mock_conn.call_args.kwargs["options"]
        assert "-c default_transaction_read_only=on" in options
        assert "statement_timeout=30000" in options
        assert "idle_in_transaction_session_timeout=30000" in options
        assert mock_conn.call_args.kwargs["connect_timeout"] == 10

    def test_connection_closed_on_error(self):
        mgr = make_manager()
        db = mgr.get_database("test")
        fake_conn = MagicMock()

        with patch("dbecho.db.psycopg.connect", return_value=fake_conn):
            with pytest.raises(RuntimeError):
                with mgr._connect(db):
                    raise RuntimeError("boom")

        fake_conn.close.assert_called_once()


class TestSchemaScoping:
    def test_search_path_set_for_non_public_schema(self):
        mgr = make_manager(schema="analytics")
        db = mgr.get_database("test")
        fake_conn = MagicMock()

        with patch("dbecho.db.psycopg.connect", return_value=fake_conn) as mock_conn:
            with mgr._connect(db):
                pass

        options = mock_conn.call_args.kwargs["options"]
        assert "-c search_path=analytics,public" in options

    def test_search_path_not_set_for_public_schema(self):
        mgr = make_manager()
        db = mgr.get_database("test")
        fake_conn = MagicMock()

        with patch("dbecho.db.psycopg.connect", return_value=fake_conn) as mock_conn:
            with mgr._connect(db):
                pass

        assert "search_path" not in mock_conn.call_args.kwargs["options"]

    def test_sample_qualifies_table_with_schema(self):
        cur = MagicMock()
        cur.description = [("id",)]
        cur.fetchone = MagicMock(return_value=(1,))
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            mgr.get_sample("test", "events", 5)

        executed = [c.args[0] for c in cur.execute.call_args_list]
        assert (
            SQL("SELECT * FROM {} LIMIT %s").format(Identifier("analytics", "events"))
            in executed
        )

    def test_table_existence_check_uses_schema(self):
        cur = MagicMock()
        cur.description = [("id",)]
        cur.fetchone = MagicMock(return_value=(1,))
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            mgr.get_sample("test", "events", 5)

        checks = [
            c
            for c in cur.execute.call_args_list
            if isinstance(c.args[0], str) and "pg_tables" in c.args[0]
        ]
        assert checks and checks[0].args[1] == ("analytics", "events")

    def test_table_not_found_mentions_schema(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(0,)])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            with pytest.raises(ValueError, match="schema 'analytics'"):
                mgr.get_table_stats("test", "missing")

    @staticmethod
    def _assert_no_hardcoded_public(cur):
        # Kills "param passed but SQL still hardcodes 'public'" mutants: a
        # query that gained a schema parameter must not keep the literal too.
        assert not any(
            "'public'" in c.args[0]
            for c in cur.execute.call_args_list
            if isinstance(c.args[0], str)
        )

    def test_get_schema_filters_by_configured_schema(self):
        cur, _ = make_mock_cursor([[], [], []])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            assert mgr.get_schema("test") == []

        tables_query = [
            c
            for c in cur.execute.call_args_list
            if isinstance(c.args[0], str) and "information_schema.tables" in c.args[0]
        ]
        assert tables_query and tables_query[0].args[1][0] == "analytics"
        self._assert_no_hardcoded_public(cur)

    def test_foreign_keys_filter_by_schema(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            assert mgr.get_foreign_keys("test") == []

        fk_query = [
            c
            for c in cur.execute.call_args_list
            if isinstance(c.args[0], str) and "pg_constraint" in c.args[0]
        ]
        assert fk_query and fk_query[0].args[1][:2] == ("analytics", "analytics")
        self._assert_no_hardcoded_public(cur)

    def test_indexes_filter_by_schema(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            assert mgr.get_indexes("test") == []

        idx_query = [
            c
            for c in cur.execute.call_args_list
            if isinstance(c.args[0], str) and "pg_index" in c.args[0]
        ]
        assert idx_query and idx_query[0].args[1][0] == "analytics"
        self._assert_no_hardcoded_public(cur)

    def test_trend_qualifies_table_with_schema(self):
        cur = MagicMock()
        cur.description = [("period",), ("count",)]
        cur.fetchone = MagicMock(return_value=(1,))
        cur.fetchall = MagicMock(
            return_value=[("created_at", "timestamp with time zone")]
        )
        cur.fetchmany = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            mgr.get_trend("test", "events", "created_at")

        assert any(
            "Identifier('analytics', 'events')" in repr(c.args[0])
            for c in cur.execute.call_args_list
        )
        self._assert_no_hardcoded_public(cur)

    def test_anomalies_qualifies_table_with_schema(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (5,)])
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            result = mgr.find_anomalies("test", "events")

        assert result["anomalies"] == []
        assert any(
            "Identifier('analytics', 'events')" in repr(c.args[0])
            for c in cur.execute.call_args_list
        )
        self._assert_no_hardcoded_public(cur)

    def test_table_stats_qualifies_table_with_schema(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (5,)])
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            stats = mgr.get_table_stats("test", "events")

        assert stats["columns"] == {}
        assert any(
            "Identifier('analytics', 'events')" in repr(c.args[0])
            for c in cur.execute.call_args_list
        )
        self._assert_no_hardcoded_public(cur)

    def test_describe_filters_by_schema(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (None, 0, 0, False)])
        cur.fetchall = MagicMock(return_value=[])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            info = mgr.get_table_schema("test", "events")

        assert info.columns == []
        meta_calls = [
            c
            for c in cur.execute.call_args_list
            if isinstance(c.args[0], str) and "information_schema" in c.args[0]
        ]
        assert meta_calls and all(c.args[1][0] == "analytics" for c in meta_calls)
        self._assert_no_hardcoded_public(cur)


class TestRedaction:
    CAMEL_SECRETS = ["accessToken", "sessionToken", "clientSecret", "apiKey"]
    SNAKE_SECRETS = ["access_token", "session_token", "client_secret", "api_key"]

    @pytest.mark.parametrize(
        "secrets, metrics",
        [
            (CAMEL_SECRETS, ["tokenUsage", "costPerToken", "tokenCount7d"]),
            (SNAKE_SECRETS, ["token_usage", "cost_per_token", "token_count_7d"]),
        ],
    )
    def test_metrics_and_secrets_in_query_and_sample(
        self, monkeypatch, secrets, metrics
    ):
        monkeypatch.setattr(server, "_manager", make_manager())
        cur = MagicMock()
        columns = secrets + metrics + ["tokenCount", "passwordChangedAt"]
        cur.description = [(name,) for name in columns]
        row = ("hidden",) * len(secrets) + (113, 224, 335, 12, "2025-01-01")
        cur.fetchone.return_value = (1,)
        cur.fetchall.return_value = [row]
        cur.stream.return_value = (r for r in [row])
        with mock_connection(cur):
            query = server.query("test", "SELECT * FROM users", format="json")
            sample = server.sample("test", "users")
        for output in (query, sample):
            assert "hidden" not in output and output.count("<redacted>") == len(secrets)
            assert all(str(n) in output for n in (113, 224, 335))
            assert "12" in output and "2025-01-01" in output

    @pytest.mark.parametrize("name", ["otp", "cvv", "ssn", "userOTP"])
    def test_sensitive_numeric_stats_omit_values(self, name, monkeypatch):
        monkeypatch.setattr(server, "_manager", make_manager())
        cur = MagicMock()
        cur.fetchall.return_value = [(name, "numeric")]
        cur.fetchone.side_effect = [(1,), (1,), (0,), (1,), (481516, 481516, 481516)]
        with mock_connection(cur):
            output = server.analyze("test", "users")
        assert f"{name} (numeric)" in output and "distinct: 1" in output
        assert "481516" not in output and "avg:" not in output
        assert not any("MIN(" in repr(c) for c in cur.execute.call_args_list)

    @pytest.mark.parametrize("name", CAMEL_SECRETS + SNAKE_SECRETS)
    def test_sensitive_text_stats_render_only_marker(self, name, monkeypatch):
        monkeypatch.setattr(server, "_manager", make_manager())
        cur = MagicMock()
        cur.fetchall.side_effect = [[(name, "text")], [("hidden", 1)]]
        cur.fetchone.side_effect = [(1,), (1,), (0,), (1,)]
        with mock_connection(cur):
            output = server.analyze("test", "users")
        assert "top: <redacted>" in output and "hidden" not in output

    def test_sensitive_outliers_report_counts_without_bounds(self, monkeypatch):
        monkeypatch.setattr(server, "_manager", make_manager())
        cur = MagicMock()
        cur.fetchall.return_value = [("userOTP", "integer")]
        cur.fetchone.side_effect = [(1,), (100,), (0,), (60,), (10, 30), (3,)]
        with mock_connection(cur):
            output = server.anomalies("test", "users")
        assert "3 outliers" in output and "IQR" not in output

    @pytest.mark.parametrize("name", ["otp", "cardCVV"] + CAMEL_SECRETS + SNAKE_SECRETS)
    def test_sensitive_trend_rejected_before_connect(self, name, monkeypatch):
        monkeypatch.setattr(server, "_manager", make_manager())
        with patch.object(DatabaseManager, "_connect") as connect:
            output = server.trend("test", "users", "created", name, format="json")
        assert "Trend error" in output and "sensitive" in output
        connect.assert_not_called()

    @pytest.mark.parametrize(
        "name, redact",
        [
            ("otp", False),
            ("tokenCount", True),
            ("amount", True),
            ("tokenUsage", True),
            ("costPerToken", True),
            ("tokenCount7d", True),
            ("token_usage", True),
            ("cost_per_token", True),
            ("token_count7d", True),
            ("token_count_7d", True),
        ],
    )
    def test_numeric_stats_and_trends_still_available(self, name, redact):
        cur = MagicMock()
        cur.description = [("period",), ("count",), ("avg_value",), ("total",)]
        cur.fetchone.side_effect = [(1,), (1,), (0,), (1,), (42, 42, 42), (1,)]
        cur.fetchall.side_effect = [
            [(name, "integer")],
            [("created", "date"), (name, "integer")],
        ]
        cur.fetchmany.return_value = [("2025-01-01", 1, 42, 42)]
        with mock_connection(cur):
            mgr = make_manager(redact_sensitive=redact)
            stats = mgr.get_table_stats("test", "users")
            trend = mgr.get_trend("test", "users", "created", name)
        assert stats["columns"][name]["avg"] == 42
        assert trend.rows == [["2025-01-01", 1, 42, 42]]

    def test_is_sensitive_column(self):
        for name in [
            "password",
            "password_hash",
            "user_passwd",
            "api_key",
            "apikey",
            "access_token",
            "refresh_token",
            "client_secret",
            "secret",
            "reset_token",
            "password_reset_token",
            "otp_code",
            "credential",
            "ssn",
            "APIKey",
            "PassWord",
        ]:
            assert _is_sensitive_column(name), name

    def test_is_not_sensitive_column(self):
        for name in [
            "author",
            "session_id",
            "sort_key",
            "pinned_at",
            "email",
            "name",
            "tokenizer",
            "stock_count",
        ]:
            assert not _is_sensitive_column(name), name

    def test_secret_metadata_columns_not_redacted(self):
        # Counts/flags/timestamps ABOUT secrets are legitimate analytics
        # columns (LLM token usage!), not the secrets themselves.
        for name in [
            "token_count",
            "token_type",
            "tokens_used",
            "password_changed_at",
            "password_reset_at",
            "has_password",
            "is_password",
            "otp_enabled",
            "token_expires_at",
            "hasPassword",
            "OTPEnabled",
            "login_attempts",
        ]:
            assert not _is_sensitive_column(name), name

    def test_query_redacts_sensitive_columns(self):
        cur = MagicMock()
        cur.description = [("id",), ("password_hash",), ("email",)]
        cur.stream.return_value = (r for r in [(1, "bcrypt$abc", "a@b.c")])

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.query("test", "SELECT * FROM users")

        assert result.rows == [[1, "<redacted>", "a@b.c"]]

    def test_query_redaction_keeps_nulls(self):
        cur = MagicMock()
        cur.description = [("token",)]
        cur.stream.return_value = ((value,) for value in (None, "tok123"))

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.query("test", "SELECT token FROM sessions")

        assert result.rows == [[None], ["<redacted>"]]

    def test_query_redaction_can_be_disabled(self):
        cur = MagicMock()
        cur.description = [("password",)]
        cur.stream.return_value = (r for r in [("hunter2",)])

        with mock_connection(cur):
            mgr = make_manager(redact_sensitive=False)
            result = mgr.query("test", "SELECT password FROM users")

        assert result.rows == [["hunter2"]]

    def test_sample_redacts_sensitive_columns(self):
        cur = MagicMock()
        cur.description = [("id",), ("api_key",)]
        cur.fetchone = MagicMock(return_value=(1,))  # table exists
        cur.fetchall = MagicMock(return_value=[(1, "sk-live-abc")])

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.get_sample("test", "integrations", 5)

        assert result.rows == [[1, "<redacted>"]]


class TestQueryOffset:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT id FROM t ORDER BY id",
            "WITH x AS (SELECT id FROM t) SELECT id FROM x",
            "SHOW ALL",
            "EXPLAIN SELECT id FROM t",
        ],
    )
    def test_offset_skips_streamed_rows_before_counting_the_page(self, sql):
        cur = MagicMock()
        cur.description = [("id",)]
        cur.stream.return_value = ((n,) for n in (1, 2, 3, 4, 5))

        with mock_connection(cur):
            result = make_manager(row_limit=2).query("test", sql, offset=2)

        cur.stream.assert_called_once_with(sql)
        cur.fetchmany.assert_not_called()
        assert result.rows == [[3], [4]]
        assert result.truncated

    def test_no_extra_fetch_without_offset(self):
        cur = MagicMock()
        cur.description = [("id",)]
        cur.stream.return_value = (r for r in [(1,)])

        with mock_connection(cur):
            mgr = make_manager()
            mgr.query("test", "SELECT id FROM t")

        cur.stream.assert_called_once_with("SELECT id FROM t")
        assert cur.execute.call_count == 1

    def test_negative_offset_rejected(self):
        mgr = make_manager()
        with patch.object(DatabaseManager, "_connect") as mock_connect:
            with pytest.raises(ValueError, match="offset must be"):
                mgr.query("test", "SELECT 1", offset=-1)
            mock_connect.assert_not_called()


class TestIdentifierBoundary:
    def test_get_sample_rejects_bad_table_before_connect(self):
        mgr = make_manager()
        with patch.object(DatabaseManager, "_connect") as mock_connect:
            with pytest.raises(ValueError, match="Invalid identifier"):
                mgr.get_sample("test", 'users"; DROP TABLE x; --')
            mock_connect.assert_not_called()

    def test_get_table_stats_rejects_bad_table_before_connect(self):
        mgr = make_manager()
        with patch.object(DatabaseManager, "_connect") as mock_connect:
            with pytest.raises(ValueError, match="Invalid identifier"):
                mgr.get_table_stats("test", "users; DROP")
            mock_connect.assert_not_called()


class TestProfileRowLimit:
    def test_stats_gated_on_huge_tables(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (5_000,)])

        with mock_connection(cur):
            mgr = make_manager(max_profile_rows=1_000)
            with pytest.raises(ValueError, match="for full profiling"):
                mgr.get_table_stats("test", "events")

    def test_anomalies_gated_on_huge_tables(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (5_000,)])

        with mock_connection(cur):
            mgr = make_manager(max_profile_rows=1_000)
            with pytest.raises(ValueError, match="for full profiling"):
                mgr.find_anomalies("test", "events")

    def test_default_limit_allows_normal_tables(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (100,)])
        cur.fetchall = MagicMock(side_effect=[[]])  # no columns

        with mock_connection(cur):
            mgr = make_manager()
            stats = mgr.get_table_stats("test", "users")

        assert stats["row_count"] == 100


class TestSavepointIsolation:
    def test_failed_column_probe_is_skipped(self):
        # First column's probe errors (e.g. unorderable type); the second
        # column must still be profiled instead of the whole call failing.
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                Exception("operator does not exist"),  # col1 null probe fails
                (0,),  # col2 null count
                (60,),  # col2 distinct (>50: no top_values fetch)
            ]
        )
        cur.fetchall = MagicMock(
            side_effect=[[("weird", "integer"), ("status", "text")]]
        )

        with mock_connection(cur):
            mgr = make_manager()
            stats = mgr.get_table_stats("test", "orders")

        assert "status" in stats["columns"]
        assert "weird" not in stats["columns"]
        assert stats["skipped_columns"] == ["weird"]

        # Pin the isolation MECHANISM, not just the skip behavior: the failed
        # column must be wrapped in SAVEPOINT → ROLLBACK TO → RELEASE so the
        # transaction survives, and the next column gets its own savepoint.
        executed = [repr(c[0][0]) for c in cur.execute.call_args_list]
        assert any("SAVEPOINT" in s and "dbecho_col_0" in s for s in executed)
        assert any(
            "ROLLBACK TO SAVEPOINT" in s and "dbecho_col_0" in s for s in executed
        )
        assert any("RELEASE SAVEPOINT" in s and "dbecho_col_0" in s for s in executed)
        assert any("SAVEPOINT" in s and "dbecho_col_1" in s for s in executed)

    def test_timeout_during_probe_propagates(self):
        # A timeout must abort the whole profile, not silently skip columns.
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),
                (100,),
                TimeoutError("Operation exceeded the 30s query timeout"),
            ]
        )
        cur.fetchall = MagicMock(side_effect=[[("amount", "integer")]])

        with mock_connection(cur):
            mgr = make_manager()
            with pytest.raises(TimeoutError):
                mgr.get_table_stats("test", "orders")

    def test_anomalies_failed_column_probe_is_skipped(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                Exception("boom"),  # col1 null probe fails
                (80,),  # col2 null count -> high null rate
                (5,),  # col2 distinct
            ]
        )
        cur.fetchall = MagicMock(side_effect=[[("weird", "integer"), ("bio", "text")]])

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_anomalies("test", "users")

        assert result["skipped_columns"] == ["weird"]
        types = [a["type"] for a in result["anomalies"]]
        assert "high_null_rate" in types


class TestGetTableSchema:
    def test_describe_single_table(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                ("User accounts", 100, 8192, False),  # comment, rows, size, partitioned
            ]
        )
        cur.fetchall = MagicMock(
            side_effect=[
                [
                    ("id", "integer", "NO", "nextval('users_id_seq')"),
                    ("email", "text", "YES", None),
                ],
                [("id",)],  # primary key
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            info = mgr.get_table_schema("test", "users")

        assert info.name == "users"
        assert info.comment == "User accounts"
        assert info.row_count == 100
        assert info.size_bytes == 8192
        assert len(info.columns) == 2
        assert info.columns[0].is_primary_key
        assert not info.columns[1].is_primary_key

    def test_invalid_table_rejected(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="Invalid identifier"):
            mgr.get_table_schema("test", "bad;table")

    def test_missing_table_rejected(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(0,)])

        with mock_connection(cur):
            mgr = make_manager()
            with pytest.raises(ValueError, match="not found"):
                mgr.get_table_schema("test", "ghost")


class TestGetIndexes:
    def test_returns_indexes(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(
            return_value=[
                ("users", "users_email_key", True, "email"),
                ("posts", "posts_created_idx", False, "created_at"),
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            indexes = mgr.get_indexes("test")

        assert indexes == [
            {
                "table": "users",
                "name": "users_email_key",
                "unique": True,
                "columns": "email",
            },
            {
                "table": "posts",
                "name": "posts_created_idx",
                "unique": False,
                "columns": "created_at",
            },
        ]

    def test_invalid_table_rejected(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="Invalid identifier"):
            mgr.get_indexes("test", "bad;name")


class TestEscapeLike:
    def test_metacharacters_escaped(self):
        assert _escape_like("100%") == "100\\%"
        assert _escape_like("a_b") == "a\\_b"
        assert _escape_like("a\\b") == "a\\\\b"

    def test_plain_text_unchanged(self):
        assert _escape_like("email") == "email"


class TestFindObjects:
    def test_finds_tables_and_columns(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(
            side_effect=[
                # matching tables
                [("user_emails",)],
                # matching columns
                [
                    ("users", "email", "character varying"),
                    ("subscribers", "email", "text"),
                ],
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_objects("test", "email")

        assert result["database"] == "test"
        assert result["tables"] == ["user_emails"]
        assert result["columns"] == [
            {"table": "users", "column": "email", "type": "character varying"},
            {"table": "subscribers", "column": "email", "type": "text"},
        ]
        assert result["truncated"] is False

    def test_pattern_wildcards_matched_literally(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(side_effect=[[], []])

        with mock_connection(cur):
            mgr = make_manager()
            mgr.find_objects("test", "100%_done")

        like_params = [
            call.args[1]
            for call in cur.execute.call_args_list
            if len(call.args) > 1 and call.args[1]
        ]
        assert like_params, "expected parametrized ILIKE queries"
        for params in like_params:
            assert params[1] == "%100\\%\\_done%"

    def test_empty_pattern_rejected(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="non-empty"):
            mgr.find_objects("test", "   ")

    def test_long_pattern_rejected(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="too long"):
            mgr.find_objects("test", "x" * 201)

    def test_truncation_flag_and_cap(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(
            side_effect=[
                [(f"t{i}",) for i in range(_MAX_FIND_RESULTS + 1)],
                [],
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.find_objects("test", "t")

        assert result["truncated"] is True
        assert len(result["tables"]) == _MAX_FIND_RESULTS

    def test_targets_configured_schema(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(side_effect=[[], []])

        with mock_connection(cur):
            mgr = make_manager(schema="analytics")
            mgr.find_objects("test", "ev")

        for call in cur.execute.call_args_list:
            if len(call.args) > 1 and call.args[1]:
                assert call.args[1][0] == "analytics"

    def test_unknown_database(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="Unknown database"):
            mgr.find_objects("nope", "email")


class TestExplain:
    def test_explain_select(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            return_value=(
                [
                    {
                        "Plan": {
                            "Node Type": "Seq Scan",
                            "Total Cost": 15.5,
                            "Plan Rows": 100,
                        }
                    }
                ],
            )
        )

        with mock_connection(cur):
            mgr = make_manager()
            result = mgr.explain("test", "SELECT * FROM users")

        assert result["node_type"] == "Seq Scan"
        assert result["total_cost"] == 15.5
        assert result["estimated_rows"] == 100

        # Pin that the query is PLANNED, not executed: the statement sent to
        # the cursor must be the EXPLAIN (FORMAT JSON) wrapper around the SQL.
        last_sql = repr(cur.execute.call_args_list[-1][0][0])
        assert "EXPLAIN (FORMAT JSON)" in last_sql
        assert "SELECT * FROM users" in last_sql

    def test_explain_rejects_show(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="SELECT and WITH"):
            mgr.explain("test", "SHOW server_version")

    def test_explain_rejects_writes(self):
        mgr = make_manager()
        with pytest.raises(ValueError, match="Only SELECT"):
            mgr.explain("test", "DELETE FROM users")


class TestSafeConnError:
    def test_auth_error_does_not_leak_username(self):
        msg = _safe_conn_error(
            Exception('FATAL: password authentication failed for user "admin"')
        )
        assert msg == "authentication failed"
        assert "admin" not in msg

    def test_unknown_database(self):
        msg = _safe_conn_error(Exception('database "prod_secret" does not exist'))
        assert msg == "database not found"
        assert "prod_secret" not in msg

    def test_host_resolution(self):
        assert (
            _safe_conn_error(
                Exception('could not translate host name "db.internal" to address')
            )
            == "host resolution failed"
        )

    def test_refused(self):
        assert (
            _safe_conn_error(
                Exception("connection to server at 10.0.0.5 port 5432 refused")
            )
            == "connection refused"
        )

    def test_timeout(self):
        assert (
            _safe_conn_error(Exception("connection timed out"))
            == "connection timed out"
        )

    def test_fallback_is_generic(self):
        msg = _safe_conn_error(Exception("weird ssl thing at host 10.1.2.3"))
        assert msg == "connection error"
        assert "10.1.2.3" not in msg


class TestPartitionedTables:
    """Partition children are hidden from listings and a parent's stats are
    summed across its tree — the parent itself stores nothing, so the raw
    catalog reports the biggest table in a partitioned database as empty.
    Semantics were validated against a real PostgreSQL 16 (multi-level tree,
    empty parent); these tests pin the plumbing and the SQL guards.
    """

    def test_schema_marks_parent_and_keeps_aggregate(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(
            side_effect=[
                [
                    ("events", "partitioned parent", 194_727, 112_197_632, True),
                    ("projects", None, 6, 8192, False),
                ],
                [("events", "occurred_at", "timestamp with time zone", "NO", None)],
                [],
            ]
        )

        with mock_connection(cur):
            mgr = make_manager()
            tables = mgr.get_schema("test")

        by_name = {t.name: t for t in tables}
        assert by_name["events"].is_partitioned is True
        assert by_name["events"].row_count == 194_727
        assert by_name["events"].size_bytes == 112_197_632
        assert by_name["projects"].is_partitioned is False

    def test_schema_query_hides_children_and_sums_tree(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(side_effect=[[], [], []])

        with mock_connection(cur):
            make_manager().get_schema("test")

        # execute() also emits SET LOCAL statement_timeout — keep only real SQL.
        metadata_sql = [
            c.args[0]
            for c in cur.execute.call_args_list
            if isinstance(c.args[0], str) and "information_schema" in c.args[0]
        ]
        table_sql = metadata_sql[0]
        assert "NOT c.relispartition" in table_sql
        assert "pg_partition_tree" in table_sql
        assert "leaf.isleaf" in table_sql

    def test_describe_reports_partitioned_parent(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[(1,), ("event store", 194_727, 112_197_632, True)]
        )
        cur.fetchall = MagicMock(side_effect=[[], []])

        with mock_connection(cur):
            info = make_manager().get_table_schema("test", "events")

        assert info.is_partitioned is True
        assert info.row_count == 194_727

    def test_describe_of_a_child_still_works(self):
        # Children are hidden from listings, not made unreachable: naming one
        # explicitly must still describe it (relkind 'r' -> not partitioned).
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (None, 12_000, 8_192, False)])
        cur.fetchall = MagicMock(side_effect=[[], []])

        with mock_connection(cur):
            info = make_manager().get_table_schema("test", "events_2026_06")

        assert info.name == "events_2026_06"
        assert info.is_partitioned is False
        assert info.row_count == 12_000

    def test_find_queries_exclude_children(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(side_effect=[[], []])

        with mock_connection(cur):
            make_manager().find_objects("test", "occurred")

        table_sql, column_sql = [
            c.args[0]
            for c in cur.execute.call_args_list
            if isinstance(c.args[0], str) and "information_schema" in c.args[0]
        ][:2]
        assert "NOT c.relispartition" in table_sql
        assert "NOT c.relispartition" in column_sql

    def test_partition_queries_stay_schema_scoped(self):
        # The pg_catalog joins must not become a way to leak other schemas.
        cur = MagicMock()
        cur.fetchall = MagicMock(side_effect=[[], [], []])

        with mock_connection(cur):
            make_manager(schema="analytics").get_schema("test")

        for call in cur.execute.call_args_list:
            sql = call.args[0]
            if isinstance(sql, str) and "information_schema" in sql:
                assert "'public'" not in sql
                assert call.args[1][0] == "analytics"


class TestStripStringsAndComments:
    """The stripper is what `_WRITE_RE` and `_BLOCKED_FUNC_RE` actually see, so
    its edge cases are security-relevant in both directions: swallowing too
    little lets a keyword hide inside a literal (false negative on data),
    swallowing too much would blind the denylist. Behaviour pinned as observed.
    """

    def test_escaped_single_quote(self):
        assert _strip_strings_and_comments("SELECT 'it''s fine' AS x") == (
            "SELECT   AS x"
        )

    def test_escaped_double_quote_in_identifier(self):
        assert _strip_strings_and_comments('SELECT "weird""col" FROM t') == (
            "SELECT   FROM t"
        )

    def test_dollar_quoted_block_with_tag(self):
        # A write keyword inside a dollar-quoted literal is data, not a statement.
        assert _strip_strings_and_comments(
            "SELECT $tag$ DELETE FROM users $tag$ AS payload"
        ) == ("SELECT   AS payload")

    def test_anonymous_dollar_quote(self):
        assert _strip_strings_and_comments("SELECT $$ DROP TABLE t $$ AS s") == (
            "SELECT   AS s"
        )

    def test_positional_parameters_survive(self):
        # $1 is a placeholder, not a quote tag — treating it as one would
        # swallow the rest of the query and diverge from the server's parsing.
        sql = "SELECT * FROM t WHERE id = $1 AND x = $2"
        assert _strip_strings_and_comments(sql) == sql

    def test_dollar_sign_without_closing_tag_is_left_alone(self):
        # Not a dollar quote, so a following keyword stays visible (conservative).
        assert "DELETE" in _strip_strings_and_comments("SELECT $notatag DELETE")

    def test_unterminated_constructs_are_refused(self):
        # Swallowing the remainder would hide it from every later check.
        for sql in ("SELECT 'oops", 'SELECT "oops', "SELECT $tag$ oops", "SELECT /* x"):
            with pytest.raises(ValueError, match="Unterminated"):
                _strip_strings_and_comments(sql)

    def test_text_after_a_literal_stays_visible_where_postgres_sees_it(self):
        for sql in (
            r"SELECT E'\'' ; DELETE FROM t --'",
            "SELECT 1 AS a$b$ ; DELETE FROM t -- $b$",
            "SELECT 1 -- note\r; DELETE FROM t",
            "SELECT 1 AS \u00e9$b$ ; DELETE FROM t -- $b$",
        ):
            assert "DELETE" in _strip_strings_and_comments(sql), sql

    def test_backslash_is_literal_outside_escape_strings(self):
        # name'...' is not an E-string: the e belongs to the identifier.
        for sql in (r"SELECT '\' ; DELETE FROM t", r"SELECT date'\' ; DELETE FROM t"):
            assert "DELETE" in _strip_strings_and_comments(sql), sql

    def test_continued_escape_string_is_refused(self):
        with pytest.raises(ValueError, match="continuation"):
            _strip_strings_and_comments("SELECT E'a'\n'b\\' ; DELETE FROM t --'")

    def test_line_and_block_comments(self):
        assert _strip_strings_and_comments("SELECT 1 -- DELETE FROM users").strip() == (
            "SELECT 1"
        )
        assert _strip_strings_and_comments("SELECT /* DELETE */ 1") == "SELECT   1"

    def test_nested_block_comments(self):
        assert _strip_strings_and_comments(
            "SELECT /* nested /* inner */ still */ 1"
        ) == ("SELECT   1")


class TestValidateSqlStringHandling:
    def test_comment_only_query_is_empty(self):
        for sql in ("-- just a comment", "/* just a comment */"):
            with pytest.raises(ValueError, match="Empty query"):
                DatabaseManager.validate_sql(sql)

    def test_semicolon_inside_a_literal_is_not_multi_statement(self):
        assert DatabaseManager.validate_sql("SELECT ';' AS semi")

    def test_write_keyword_inside_a_literal_is_allowed(self):
        # Otherwise `SELECT 'DELETE'` — legitimate data — would be refused.
        assert DatabaseManager.validate_sql("SELECT 'DELETE FROM users' AS label")
        assert DatabaseManager.validate_sql("SELECT 1 -- DELETE FROM users")
        assert DatabaseManager.validate_sql(
            "SELECT $tag$ DROP TABLE users $tag$ AS payload"
        )

    def test_blocked_function_inside_a_comment_is_allowed(self):
        assert DatabaseManager.validate_sql("SELECT 1 /* pg_read_file( */")

    def test_write_keyword_after_a_bare_dollar_is_still_rejected(self):
        with pytest.raises(ValueError, match="Data-modifying"):
            DatabaseManager.validate_sql("SELECT $notatag DELETE")

    def test_explain_option_list_is_parsed(self):
        # ANALYZE inside the paren option list still guards the body...
        with pytest.raises(ValueError, match="EXPLAIN ANALYZE"):
            DatabaseManager.validate_sql("EXPLAIN (ANALYZE, BUFFERS) DELETE FROM t")
        # ...while a plan-only option list is fine.
        assert DatabaseManager.validate_sql("EXPLAIN (FORMAT JSON) SELECT 1")


class TestSavepointCleanupFailure:
    def test_original_probe_error_survives_a_failed_rollback(self):
        # A dead connection can make ROLLBACK TO SAVEPOINT fail too; that must
        # not replace the error the caller is trying to handle.
        cur = MagicMock()
        calls = []

        def execute(query, *args, **kwargs):
            text = str(query)
            calls.append(text)
            if "ROLLBACK TO SAVEPOINT" in text:
                raise RuntimeError("connection is dead")

        cur.execute = MagicMock(side_effect=execute)
        mgr = make_manager()

        with pytest.raises(ValueError, match="probe blew up"):
            with mgr._savepoint(cur, "probe"):
                raise ValueError("probe blew up")

        assert any("SAVEPOINT" in c for c in calls)

    def test_release_runs_on_success(self):
        cur = MagicMock()
        mgr = make_manager()
        with mgr._savepoint(cur, "probe"):
            pass
        assert any(
            "RELEASE SAVEPOINT" in str(c.args[0]) for c in cur.execute.call_args_list
        )


class TestSchemaTableCap:
    def test_over_cap_is_truncated_and_flagged(self):
        from dbecho.db import _MAX_SCHEMA_TABLES

        over = [(f"t{i}", None, 0, 0, False) for i in range(_MAX_SCHEMA_TABLES + 5)]
        cur = MagicMock()
        cur.fetchall = MagicMock(side_effect=[over, [], []])

        with mock_connection(cur):
            mgr = make_manager()
            tables = mgr.get_schema("test")

        assert len(tables) == _MAX_SCHEMA_TABLES
        assert mgr.schema_truncated("test") is True

    def test_under_cap_is_not_flagged(self):
        cur = MagicMock()
        cur.fetchall = MagicMock(side_effect=[[("t", None, 0, 0, False)], [], []])

        with mock_connection(cur):
            mgr = make_manager()
            mgr.get_schema("test")

        assert mgr.schema_truncated("test") is False

    def test_unknown_database_is_not_reported_as_truncated(self):
        assert make_manager().schema_truncated("never_fetched") is False


class TestAnomalyDetectors:
    def test_numeric_outliers_via_iqr(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                (0,),  # nulls
                (60,),  # distinct (> 4 so the IQR probe runs)
                (10, 30),  # q1, q3 -> iqr 20 -> bounds -20..60
                (3,),  # outliers outside the bounds
            ]
        )
        cur.fetchall = MagicMock(side_effect=[[("amount", "integer")]])

        with mock_connection(cur):
            result = make_manager().find_anomalies("test", "orders")

        outliers = [a for a in result["anomalies"] if a["type"] == "outliers"]
        assert outliers and outliers[0]["column"] == "amount"
        assert "IQR: -20.0..60.0" in outliers[0]["detail"]

    def test_zero_iqr_skips_the_outlier_probe(self):
        # q1 == q3 means no spread; dividing the world at 1.5*0 would flag
        # every row that isn't the median.
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[(1,), (100,), (0,), (60,), (5, 5)],
        )
        cur.fetchall = MagicMock(side_effect=[[("amount", "integer")]])

        with mock_connection(cur):
            result = make_manager().find_anomalies("test", "orders")

        assert not [a for a in result["anomalies"] if a["type"] == "outliers"]

    def test_null_percentiles_skip_the_outlier_probe(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (100,), (0,), (60,), (None, None)])
        cur.fetchall = MagicMock(side_effect=[[("amount", "numeric")]])

        with mock_connection(cur):
            result = make_manager().find_anomalies("test", "orders")

        assert not [a for a in result["anomalies"] if a["type"] == "outliers"]

    def test_future_dates_use_the_matching_now_per_type(self):
        # NOW() is a timestamptz; comparing a date or timestamp-without-tz
        # column against it is session-timezone dependent, hence the mapping.
        expected = {
            "date": "CURRENT_DATE",
            "timestamp without time zone": "LOCALTIMESTAMP",
            "timestamp with time zone": "NOW()",
        }
        for data_type, now_expr in expected.items():
            cur = MagicMock()
            cur.fetchone = MagicMock(side_effect=[(1,), (100,), (0,), (50,), (7,)])
            cur.fetchall = MagicMock(side_effect=[[("created_at", data_type)]])

            with mock_connection(cur):
                result = make_manager().find_anomalies("test", "events")

            future = [a for a in result["anomalies"] if a["type"] == "future_dates"]
            assert future, data_type
            assert "7 rows with dates in the future" in future[0]["detail"]
            assert any(
                now_expr in str(c.args[0]) for c in cur.execute.call_args_list
            ), data_type

    def test_no_future_probe_for_non_temporal_types(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (100,), (0,), (50,)])
        cur.fetchall = MagicMock(side_effect=[[("name", "text")]])

        with mock_connection(cur):
            result = make_manager().find_anomalies("test", "users")

        assert not [a for a in result["anomalies"] if a["type"] == "future_dates"]


class TestColumnStatsBranches:
    def test_temporal_column_reports_a_range_not_an_average(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[
                (1,),  # table exists
                (100,),  # row count
                (0,),  # nulls
                (90,),  # distinct
                ("2024-01-01", "2026-07-01"),  # MIN/MAX (no AVG for dates)
            ]
        )
        cur.fetchall = MagicMock(side_effect=[[("created_at", "date")]])

        with mock_connection(cur):
            stats = make_manager().get_table_stats("test", "posts")

        col = stats["columns"]["created_at"]
        assert col["min"] == "2024-01-01" and col["max"] == "2026-07-01"
        assert "avg" not in col

    def test_null_temporal_bounds_stay_none(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (100,), (100,), (0,), (None, None)])
        # information_schema spells it out in full; the short "timestamp" form
        # never reaches here, which is why TEMPORAL_TYPES holds the long names.
        cur.fetchall = MagicMock(
            side_effect=[[("deleted_at", "timestamp without time zone")]]
        )

        with mock_connection(cur):
            stats = make_manager().get_table_stats("test", "posts")

        col = stats["columns"]["deleted_at"]
        assert col["min"] is None and col["max"] is None

    def test_low_cardinality_text_gets_top_values(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (100,), (0,), (2,)])
        cur.fetchall = MagicMock(
            side_effect=[
                [("lang", "text")],
                [("ru", 70), ("en", 30)],  # top values
            ]
        )

        with mock_connection(cur):
            stats = make_manager().get_table_stats("test", "posts")

        assert stats["columns"]["lang"]["top_values"] == [
            {"value": "ru", "count": 70, "pct": 70.0},
            {"value": "en", "count": 30, "pct": 30.0},
        ]

    def test_high_cardinality_text_skips_top_values(self):
        # Listing the top of 5000 distinct free-text values is noise, and the
        # GROUP BY would scan the whole table for nothing.
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (100,), (0,), (5000,)])
        cur.fetchall = MagicMock(side_effect=[[("body", "text")]])

        with mock_connection(cur):
            stats = make_manager().get_table_stats("test", "posts")

        assert "top_values" not in stats["columns"]["body"]

    def test_empty_table_skips_top_values(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (0,)])
        cur.fetchall = MagicMock(side_effect=[[("lang", "text")]])

        with mock_connection(cur):
            stats = make_manager().get_table_stats("test", "posts")

        assert stats["row_count"] == 0
        assert stats["columns"] == {}

    def test_sensitive_top_values_are_redacted(self):
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (100,), (0,), (3,)])
        cur.fetchall = MagicMock(
            side_effect=[
                [("api_key", "text")],
                [("sk-live-abc", 60), ("sk-live-def", 40)],
            ]
        )

        with mock_connection(cur):
            stats = make_manager().get_table_stats("test", "tokens")

        values = [v["value"] for v in stats["columns"]["api_key"]["top_values"]]
        assert values == ["<redacted>", "<redacted>"]
        assert all("sk-live" not in str(v) for v in values)


class TestWideTableProfiling:
    """A table wider than the probe cap used to raise, leaving the agent with
    nothing. It is now capped: the first N columns are profiled, the rest are
    named back so the tool layer can state the omission. The cost ceiling is
    unchanged — still at most _MAX_COLUMNS_FOR_STATS probed columns.
    """

    def _wide_columns(self, n):
        # jsonb: no numeric/temporal/text branch, so exactly two probes each.
        return [(f"c{i}", "jsonb") for i in range(n)]

    def test_analyze_profiles_the_cap_and_names_the_rest(self):
        from dbecho.db import _MAX_COLUMNS_FOR_STATS

        total = _MAX_COLUMNS_FOR_STATS + 10
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[(1,), (100,)] + [(0,), (5,)] * _MAX_COLUMNS_FOR_STATS
        )
        cur.fetchall = MagicMock(side_effect=[self._wide_columns(total)])

        with mock_connection(cur):
            stats = make_manager().get_table_stats("test", "wide")

        assert len(stats["columns"]) == _MAX_COLUMNS_FOR_STATS
        assert stats["column_count"] == total
        assert stats["omitted_columns"] == [
            f"c{i}" for i in range(_MAX_COLUMNS_FOR_STATS, total)
        ]

    def test_anomalies_checks_the_cap_and_names_the_rest(self):
        from dbecho.db import _MAX_COLUMNS_FOR_STATS

        total = _MAX_COLUMNS_FOR_STATS + 3
        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[(1,), (100,)] + [(0,), (5,)] * _MAX_COLUMNS_FOR_STATS
        )
        cur.fetchall = MagicMock(side_effect=[self._wide_columns(total)])

        with mock_connection(cur):
            result = make_manager().find_anomalies("test", "wide")

        assert result["column_count"] == total
        assert len(result["omitted_columns"]) == 3

    def test_exactly_at_the_cap_omits_nothing(self):
        from dbecho.db import _MAX_COLUMNS_FOR_STATS

        cur = MagicMock()
        cur.fetchone = MagicMock(
            side_effect=[(1,), (100,)] + [(0,), (5,)] * _MAX_COLUMNS_FOR_STATS
        )
        cur.fetchall = MagicMock(
            side_effect=[self._wide_columns(_MAX_COLUMNS_FOR_STATS)]
        )

        with mock_connection(cur):
            stats = make_manager().get_table_stats("test", "exact")

        assert "omitted_columns" not in stats
        assert stats["column_count"] == _MAX_COLUMNS_FOR_STATS

    def test_cap_helper_is_pure(self):
        from dbecho.db import _MAX_COLUMNS_FOR_STATS

        cols = self._wide_columns(_MAX_COLUMNS_FOR_STATS + 2)
        kept, omitted = DatabaseManager._cap_profile_columns("wide", cols)
        assert len(kept) == _MAX_COLUMNS_FOR_STATS
        assert omitted == [
            f"c{_MAX_COLUMNS_FOR_STATS}",
            f"c{_MAX_COLUMNS_FOR_STATS + 1}",
        ]
        assert len(cols) == _MAX_COLUMNS_FOR_STATS + 2  # input untouched

    def test_row_limit_refusal_is_actionable(self):
        # Row count is a different kind of limit: profiling 50M rows exactly
        # cannot be made cheap, so this one still refuses — but it must say
        # which knob raises it and what to use instead.
        cur = MagicMock()
        cur.fetchone = MagicMock(side_effect=[(1,), (9_000_000,)])

        with mock_connection(cur):
            mgr = make_manager(max_profile_rows=5_000_000)
            with pytest.raises(ValueError) as exc:
                mgr.get_table_stats("test", "huge")

        message = str(exc.value)
        assert "9,000,000 rows" in message
        assert "max_profile_rows" in message
        for alternative in ("sample", "trend", "query"):
            assert alternative in message


class TestValidatorBypasses:
    @pytest.mark.parametrize(
        "sql",
        [
            r"SELECT E'\'' ; COMMIT; DELETE FROM t --'",
            "SELECT 1 AS a$b$ ; COMMIT; DELETE FROM t -- $b$",
            "SELECT 1 -- x\r; COMMIT; DELETE FROM t",
        ],
    )
    def test_hidden_second_statement_is_refused(self, sql):
        with pytest.raises(ValueError, match="Multiple statements"):
            DatabaseManager.validate_sql(sql)

    @pytest.mark.parametrize(
        "call",
        [
            "\"pg_read_file\"('/etc/passwd')",
            "pg_catalog.\"pg_read_file\" ('/etc/passwd')",
            "pg_ls_logdir()",
            "pg_ls_waldir()",
            "lo_open(1, 262144)",
            "loread(0, 10)",
            "dblink_connect('c', 'dbname=x')",
            "dblink_send_query('c', 'select 1')",
            "query_to_xml('select 1', true, true, '')",
            "ts_stat('select 1')",
            "pg_terminate_backend(1)",
            'pg_catalog."pg_file_write"(NULL, NULL, false)',
            "pg_file_rename(NULL, NULL, NULL)",
            "pg_file_sync(NULL)",
            "pg_file_unlink(NULL)",
            "pg_file_read(NULL, NULL, NULL)",
            "pg_file_length(NULL)",
            "pg_logfile_rotate()",
            "pg_catalog.pg_drop_replication_slot /* comment */ (NULL)",
            "pg_logdir_ls()",
            "pg_create_logical_replication_slot(NULL, NULL)",
            "pg_copy_physical_replication_slot(NULL, NULL)",
            "pg_replication_slot_advance(NULL, NULL)",
            "pg_replication_origin_session_setup(NULL)",
            "pg_sync_replication_slots()",
            "pg_logical_emit_message(NULL, NULL, NULL)",
            "pg_logical_slot_get_changes(NULL, NULL, NULL)",
            'pg_catalog."pg_logical_slot_get_binary_changes"(NULL, NULL, NULL)',
            "pg_wal_replay_pause()",
            "pg_wal_replay_resume()",
            "pg_backup_start(NULL)",
            "pg_stat_reset()",
            "pg_stat_reset_shared(NULL)",
            "pg_stat_reset_single_table_counters(NULL)",
        ],
    )
    @pytest.mark.parametrize("prefix", ["SELECT ", "EXPLAIN ANALYZE SELECT "])
    def test_blocked_function_families(self, prefix, call):
        with pytest.raises(ValueError, match="blocked function"):
            DatabaseManager.validate_sql(prefix + call)

    def test_unicode_quoted_identifier_is_refused(self):
        with pytest.raises(ValueError, match="U&"):
            DatabaseManager.validate_sql("SELECT U&\"pg\\005fread_file\"('/x')")

    @pytest.mark.parametrize(
        "sql",
        [
            'SELECT "update", "pg_read_file" FROM t',
            "SELECT dblink_count, set_config_value, lo_id FROM t",
            "SELECT pg_size_pretty(pg_database_size('x'))",
            'SELECT pg_file_write, "pg_drop_replication_slot" FROM audit',
            "WITH pg_file_sizes(bytes) AS (SELECT 1) SELECT * FROM pg_file_sizes",
            'SELECT 1 AS "pg_file_size (bytes)"',
            "SELECT * FROM pg_logical_slot_peek_changes('slot', NULL, 1)",
            'SELECT * FROM pg_catalog."pg_logical_slot_peek_binary_changes"(NULL, NULL, 1)',
            'SELECT 1 AS "pg_wal_replay_time (ms)", 2 AS "pg_stat_reset_time (s)"',
            "SELECT pg_is_in_recovery(), pg_last_wal_replay_lsn()",
            "SELECT pg_replication_origin_oid('origin'), pg_replication_origin_session_is_setup()",
            "SELECT pg_backup_start_time()",
            "SELECT 'pg_drop_replication_slot(' /* pg_file_write( */",
            r"SELECT E'line\n' || 'it''s' FROM t",
            "SELECT $q$ ; DELETE $q$",
        ],
    )
    def test_ordinary_queries_still_pass(self, sql):
        assert DatabaseManager.validate_sql(sql) == sql

    def test_user_sql_uses_the_single_statement_protocol(self):
        mgr = DatabaseManager.__new__(DatabaseManager)
        cur = MagicMock()
        mgr._execute(cur, "SELECT 1", single_statement=True)
        assert cur.execute.call_args.kwargs == {"prepare": True}


@pytest.mark.skipif(
    not os.environ.get("DBECHO_TEST_DSN"), reason="needs DBECHO_TEST_DSN (scratch DB)"
)
class TestServerRefusesMultipleStatements:
    """The guarantee must hold even when the validator is wrong."""

    @pytest.fixture
    def mgr(self):
        dsn = os.environ["DBECHO_TEST_DSN"]
        return DatabaseManager(
            Config(
                databases=[DatabaseConfig(name="t", url=dsn)],
                settings=Settings(row_limit=2),
            )
        )

    def test_batch_is_refused_and_writes_nothing(self, mgr, monkeypatch):
        monkeypatch.setattr(DatabaseManager, "validate_sql", staticmethod(lambda s: s))
        with pytest.raises(psycopg.Error, match="multiple commands"):
            mgr.query(
                "t", "SELECT 1; COMMIT; BEGIN READ WRITE; CREATE TABLE pwned(); COMMIT"
            )
        with pytest.raises(psycopg.Error, match="multiple commands"):
            mgr.explain(
                "t", "SELECT 1; COMMIT; BEGIN READ WRITE; CREATE TABLE pwned(); COMMIT"
            )
        assert mgr.query("t", "SELECT to_regclass('pwned')").rows == [[None]]

    @pytest.mark.parametrize(
        "sql",
        [
            "WITH x AS (SELECT 1) SELECT * FROM x",
            "SHOW transaction_read_only",
            "EXPLAIN SELECT 1",
        ],
    )
    def test_streams_use_extended_protocol(self, mgr, monkeypatch, sql):
        monkeypatch.setattr(DatabaseManager, "validate_sql", staticmethod(lambda s: s))
        with pytest.raises(psycopg.Error, match="multiple commands"):
            mgr.query("t", sql + "; SELECT 2")

    def test_stream_stops_after_lookahead(self, mgr):
        # The client must stop before consuming the fourth row's error.
        result = mgr.query("t", "SELECT 12 / (4 - i) FROM generate_series(1,4) i")
        assert result.rows == [[4], [6]] and result.truncated
        assert mgr.query(
            "t", "SELECT current_setting('transaction_read_only')"
        ).rows == [["on"]]

    def test_stream_has_no_named_cursor_and_keeps_empty_columns(self, mgr):
        result = mgr.query("t", "SELECT count(*) FROM pg_cursors WHERE name <> ''")
        assert result.rows == [[0]]
        empty = mgr.query("t", 'SELECT 1 AS id, 2 AS "café" WHERE false')
        assert empty.columns == ["id", "café"] and empty.rows == []

    def test_show_and_explain_offsets(self, mgr):
        for sql in ("SHOW ALL", "EXPLAIN VERBOSE SELECT 1"):
            first = mgr.query("t", sql)
            second = mgr.query("t", sql, offset=1)
            assert second.columns == first.columns
            assert second.rows[0] == first.rows[1]

    def test_ordered_pages_and_empty_result_keep_metadata(self, mgr):
        sql = (
            "/* page */ WITH x AS (SELECT generate_series(1,5) AS n) "
            "SELECT * FROM x ORDER BY n LIMIT 4"
        )
        page = mgr.query("t", sql, offset=2)
        assert page.rows == [[3], [4]] and not page.truncated
        empty = mgr.query("t", sql, offset=10)
        assert empty.columns == ["n"] and empty.rows == [] and not empty.truncated

    def test_every_allowed_statement_kind_still_works(self, mgr):
        assert mgr.query("t", "SELECT 1").rows == [[1]]
        assert mgr.query("t", "WITH a AS (SELECT 2 AS x) SELECT x FROM a").rows == [[2]]
        assert mgr.query("t", "SHOW default_transaction_read_only").rows == [["on"]]
        assert mgr.query("t", "EXPLAIN SELECT 1").row_count >= 1
        assert mgr.explain("t", "SELECT 1")["node_type"] == "Result"
        assert mgr.query("t", "SELECT '50%' LIKE '%0\\%'").rows == [[True]]
