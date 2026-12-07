from urllib.parse import urlparse, urlunparse

from sqlalchemy import create_engine, pool

from alembic import context
from app.config import get_settings


def database_url() -> str:
    """DATABASE_URL -> SQLAlchemy psycopg URL, without the pgbouncer-only query string."""
    parsed = urlparse(get_settings().database_url)
    if not parsed.scheme:
        raise RuntimeError("DATABASE_URL is not set")
    return urlunparse(parsed._replace(scheme="postgresql+psycopg", query=""))


def run_migrations_online() -> None:
    engine = create_engine(
        database_url(), poolclass=pool.NullPool, connect_args={"prepare_threshold": None}
    )
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=None)
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()
