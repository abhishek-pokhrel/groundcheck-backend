from app.db import normalize_url


def test_pgbouncer_flag_removed():
    url = "postgresql://u:p@host:6543/postgres?pgbouncer=true"
    assert normalize_url(url) == "postgresql://u:p@host:6543/postgres"


def test_other_params_kept():
    url = "postgresql://u:p@host:6543/postgres?pgbouncer=true&sslmode=require"
    assert normalize_url(url) == "postgresql://u:p@host:6543/postgres?sslmode=require"


def test_plain_url_unchanged():
    url = "postgresql://u:p@host:5432/postgres"
    assert normalize_url(url) == url
