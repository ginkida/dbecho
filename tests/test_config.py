import pytest
from pathlib import Path
from dbecho.config import load_config, find_config


def write_toml(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "dbecho.toml"
    p.write_text(content, encoding="utf-8")
    return p


def test_load_valid_config(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.blog]
url = "postgres://localhost:5432/blog"
description = "My blog"

[databases.app]
url = "postgres://localhost:5432/app"

[settings]
row_limit = 100
query_timeout = 10
""",
    )
    config = load_config(p)
    assert len(config.databases) == 2
    assert config.databases[0].name == "blog"
    assert config.databases[0].url == "postgres://localhost:5432/blog"
    assert config.databases[0].description == "My blog"
    assert config.databases[1].name == "app"
    assert config.databases[1].description == ""
    assert config.settings.row_limit == 100
    assert config.settings.query_timeout == 10


def test_load_default_settings(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
""",
    )
    config = load_config(p)
    assert config.settings.row_limit == 500
    assert config.settings.query_timeout == 30


def test_missing_url(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
description = "no url"
""",
    )
    with pytest.raises(ValueError, match="missing required 'url'"):
        load_config(p)


def test_empty_url(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = ""
""",
    )
    with pytest.raises(ValueError, match="non-empty string"):
        load_config(p)


def test_no_databases(tmp_path):
    p = write_toml(
        tmp_path,
        """
[settings]
row_limit = 100
""",
    )
    with pytest.raises(ValueError, match="No databases configured"):
        load_config(p)


def test_unknown_settings(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"

[settings]
row_limit = 100
unknown_key = true
""",
    )
    with pytest.raises(ValueError, match="Unknown settings"):
        load_config(p)


def test_invalid_row_limit(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"

[settings]
row_limit = 0
""",
    )
    with pytest.raises(ValueError, match="row_limit"):
        load_config(p)


def test_invalid_query_timeout(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"

[settings]
query_timeout = -1
""",
    )
    with pytest.raises(ValueError, match="query_timeout"):
        load_config(p)


def test_non_integer_setting_rejected(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"

[settings]
row_limit = true
""",
    )
    with pytest.raises(ValueError, match="integer"):
        load_config(p)


def test_invalid_databases_type(tmp_path):
    p = write_toml(
        tmp_path,
        """
databases = "not a table"
""",
    )
    with pytest.raises(ValueError, match="must be a table"):
        load_config(p)


def test_env_var_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_DB_URL", "postgres://localhost/fromenv")
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "${TEST_DB_URL}"
""",
    )
    config = load_config(p)
    assert config.databases[0].url == "postgres://localhost/fromenv"


def test_env_var_partial_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PASS", "secret123")
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://user:${DB_PASS}@localhost/db"
""",
    )
    config = load_config(p)
    assert config.databases[0].url == "postgres://user:secret123@localhost/db"


def test_env_var_missing(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "${DEFINITELY_NOT_SET_12345}"
""",
    )
    with pytest.raises(ValueError, match="Environment variable"):
        load_config(p)


def test_unknown_database_key_rejected(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
descreption = "typo"
""",
    )
    with pytest.raises(ValueError, match="unknown keys.*descreption"):
        load_config(p)


def test_non_string_description_rejected(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
description = 42
""",
    )
    with pytest.raises(ValueError, match="description must be a string"):
        load_config(p)


def test_schema_defaults_to_public(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
""",
    )
    config = load_config(p)
    assert config.databases[0].schema == "public"


def test_schema_custom_value(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
schema = "analytics"
""",
    )
    config = load_config(p)
    assert config.databases[0].schema == "analytics"


def test_schema_invalid_identifier_rejected(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
schema = "bad-name; drop"
""",
    )
    with pytest.raises(ValueError, match="schema must be a plain lowercase"):
        load_config(p)


def test_schema_non_string_rejected(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
schema = 42
""",
    )
    with pytest.raises(ValueError, match="schema must be a plain lowercase"):
        load_config(p)


def test_schema_leading_digit_rejected(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
schema = "1analytics"
""",
    )
    with pytest.raises(ValueError, match="schema must be a plain lowercase"):
        load_config(p)


def test_schema_uppercase_rejected(tmp_path):
    # Unquoted search_path case-folds, so an uppercase schema would silently
    # diverge from the case-preserving parametrized metadata queries.
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
schema = "Analytics"
""",
    )
    with pytest.raises(ValueError, match="schema must be a plain lowercase"):
        load_config(p)


def test_schema_trailing_newline_rejected(tmp_path):
    # Pins the \\Z anchor: a $-anchored regex would accept "analytics\n",
    # which is interpolated into the libpq options string (search_path).
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
schema = "analytics\\n"
""",
    )
    with pytest.raises(ValueError, match="schema must be a plain lowercase"):
        load_config(p)


def test_no_env_var_plain_url(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/plain"
""",
    )
    config = load_config(p)
    assert config.databases[0].url == "postgres://localhost/plain"


def test_env_var_whitespace_stripped(tmp_path, monkeypatch):
    monkeypatch.setenv("SPACED_URL", "postgres://localhost/spaced")
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "${ SPACED_URL }"
""",
    )
    config = load_config(p)
    assert config.databases[0].url == "postgres://localhost/spaced"


def test_empty_env_placeholder_rejected(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "${ }"
""",
    )
    with pytest.raises(ValueError, match="Empty"):
        load_config(p)


def test_row_limit_upper_bound(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"

[settings]
row_limit = 100000000
""",
    )
    with pytest.raises(ValueError, match="row_limit must not exceed"):
        load_config(p)


def test_query_timeout_upper_bound(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"

[settings]
query_timeout = 7200
""",
    )
    with pytest.raises(ValueError, match="query_timeout must not exceed"):
        load_config(p)


def test_max_profile_rows_setting(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"

[settings]
max_profile_rows = 1000
""",
    )
    config = load_config(p)
    assert config.settings.max_profile_rows == 1000


def test_redact_sensitive_defaults_to_true(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"
""",
    )
    assert load_config(p).settings.redact_sensitive is True


def test_redact_sensitive_can_be_disabled(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"

[settings]
redact_sensitive = false
""",
    )
    assert load_config(p).settings.redact_sensitive is False


def test_redact_sensitive_non_bool_rejected(tmp_path):
    p = write_toml(
        tmp_path,
        """
[databases.db1]
url = "postgres://localhost/db1"

[settings]
redact_sensitive = 1
""",
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        load_config(p)


# --------------------------------------------------------------------------
# find_config: both per-user locations take precedence over the working directory.
# --------------------------------------------------------------------------


def _isolate(monkeypatch, cwd, home):
    monkeypatch.setattr(Path, "cwd", staticmethod(lambda: cwd))
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))


def test_find_config_uses_cwd_as_last_resort(tmp_path, monkeypatch):
    cwd, home = tmp_path / "proj", tmp_path / "home"
    (cwd).mkdir()
    (home / ".config" / "dbecho").mkdir(parents=True)
    local = cwd / "dbecho.toml"
    local.write_text("")
    xdg = home / ".config" / "dbecho" / "config.toml"
    xdg.write_text("")
    dotfile = home / ".dbecho.toml"
    dotfile.write_text("")
    _isolate(monkeypatch, cwd, home)

    assert find_config() == xdg
    xdg.unlink()
    assert find_config() == dotfile
    dotfile.unlink()
    assert find_config() == local


def test_find_config_falls_back_to_xdg_then_dotfile(tmp_path, monkeypatch):
    cwd, home = tmp_path / "proj", tmp_path / "home"
    cwd.mkdir()
    xdg_dir = home / ".config" / "dbecho"
    xdg_dir.mkdir(parents=True)
    xdg = xdg_dir / "config.toml"
    xdg.write_text("")
    dotfile = home / ".dbecho.toml"
    dotfile.write_text("")
    _isolate(monkeypatch, cwd, home)

    assert find_config() == xdg

    xdg.unlink()
    assert find_config() == dotfile


def test_find_config_returns_none_when_nothing_exists(tmp_path, monkeypatch):
    cwd, home = tmp_path / "proj", tmp_path / "home"
    cwd.mkdir()
    home.mkdir()
    _isolate(monkeypatch, cwd, home)

    assert find_config() is None


def test_settings_section_must_be_a_table(tmp_path):
    p = write_toml(tmp_path, 'settings = "nope"\n')
    with pytest.raises(ValueError, match=r"\[settings\] must be a table, got str"):
        load_config(p)


def test_databases_section_must_be_a_table(tmp_path):
    p = write_toml(tmp_path, "databases = 5\n")
    with pytest.raises(ValueError, match=r"\[databases\] must be a table, got int"):
        load_config(p)


def test_database_entry_must_be_a_table(tmp_path):
    p = write_toml(tmp_path, 'databases = { db1 = "postgres://localhost/db1" }\n')
    with pytest.raises(ValueError, match=r"\[databases.db1\] must be a table"):
        load_config(p)


def test_url_must_be_a_non_empty_string(tmp_path):
    p = write_toml(tmp_path, "[databases.db1]\nurl = 42\n")
    with pytest.raises(ValueError, match="must be a non-empty string"):
        load_config(p)

    p = write_toml(tmp_path, '[databases.db1]\nurl = "   "\n')
    with pytest.raises(ValueError, match="must be a non-empty string"):
        load_config(p)


def test_description_must_be_a_string(tmp_path):
    p = write_toml(
        tmp_path, '[databases.db1]\nurl = "postgres://localhost/db1"\ndescription = 7\n'
    )
    with pytest.raises(ValueError, match="description must be a string"):
        load_config(p)
