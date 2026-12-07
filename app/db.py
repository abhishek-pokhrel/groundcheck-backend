"""Postgres access (psycopg, Supabase transaction pooler).

The `postgres` role bypasses RLS, so EVERY query here filters by user_id (directly, or through
documents/checks for chunks and claims). Never add a query that doesn't.
"""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from functools import lru_cache
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app.config import get_settings

Row = dict[str, Any]

DOCUMENT_SUMMARY = "id, name, source_type, page_count, char_count, created_at, updated_at"
CHECK_SUMMARY = (
    "id, document_id, document_name, question, left(answer, 160) as answer_preview, "
    "grounded_score, supported_count, contradicted_count, not_found_count, created_at"
)


def normalize_url(url: str) -> str:
    """Drop `pgbouncer=true` (a Prisma-style flag psycopg rejects); keep other parameters."""
    parsed = urlparse(url)
    query = [(k, v) for k, v in parse_qsl(parsed.query) if k != "pgbouncer"]
    return urlunparse(parsed._replace(query=urlencode(query)))


@lru_cache(maxsize=1)
def get_pool() -> ConnectionPool:
    pool = ConnectionPool(
        normalize_url(get_settings().database_url),
        min_size=0,
        max_size=3,
        open=False,
        kwargs={"row_factory": dict_row, "prepare_threshold": None},  # pgbouncer: no prepared stmts
        check=ConnectionPool.check_connection,  # drop connections that died while Lambda was frozen
    )
    pool.open()
    return pool


ConnectionFactory = Callable[[], AbstractContextManager[psycopg.Connection]]


def _pool_connection() -> AbstractContextManager[psycopg.Connection]:
    return get_pool().connection()


class Repository:
    """All database operations. Methods take `user_id` first and never return other users' rows."""

    def __init__(self, connection: ConnectionFactory = _pool_connection) -> None:
        self._connection = connection

    # ---- documents -------------------------------------------------------------------------

    def create_document(
        self,
        user_id: str,
        *,
        name: str,
        source_type: str,
        page_count: int | None,
        content: str,
        chunks: list[Row],
    ) -> Row:
        """Insert the document and its chunks in ONE transaction.

        chunks: dicts with chunk_index, text, start_char, end_char, page, embedding (list[float]).
        """
        with self._connection() as conn, conn.transaction():
            doc = conn.execute(
                "insert into public.documents "
                "(user_id, name, source_type, page_count, char_count, content) "
                "values (%s, %s, %s, %s, %s, %s) returning *",
                (user_id, name, source_type, page_count, len(content), content),
            ).fetchone()
            assert doc is not None
            with conn.cursor() as cur:
                cur.executemany(
                    "insert into public.document_chunks "
                    "(document_id, chunk_index, text, start_char, end_char, page, embedding) "
                    "values (%s, %s, %s, %s, %s, %s, %s::real[])",
                    [
                        (
                            doc["id"],
                            c["chunk_index"],
                            c["text"],
                            c["start_char"],
                            c["end_char"],
                            c["page"],
                            [float(x) for x in c["embedding"]],
                        )
                        for c in chunks
                    ],
                )
            return doc

    def list_documents(self, user_id: str) -> list[Row]:
        with self._connection() as conn:
            return conn.execute(
                f"select {DOCUMENT_SUMMARY} from public.documents "
                "where user_id = %s order by created_at desc",
                (user_id,),
            ).fetchall()

    def get_document(self, user_id: str, document_id: str) -> Row | None:
        with self._connection() as conn:
            return conn.execute(
                "select * from public.documents where id = %s and user_id = %s",
                (document_id, user_id),
            ).fetchone()

    def rename_document(self, user_id: str, document_id: str, name: str) -> Row | None:
        with self._connection() as conn:
            return conn.execute(
                "update public.documents set name = %s, updated_at = now() "
                f"where id = %s and user_id = %s returning {DOCUMENT_SUMMARY}",
                (name, document_id, user_id),
            ).fetchone()

    def delete_document(self, user_id: str, document_id: str) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                "delete from public.documents where id = %s and user_id = %s returning id",
                (document_id, user_id),
            ).fetchone()
            return row is not None

    def get_chunks(self, user_id: str, document_id: str) -> list[Row]:
        """Chunks (with embeddings) of one of the user's documents, in order."""
        with self._connection() as conn:
            return conn.execute(
                "select c.chunk_index, c.text, c.start_char, c.end_char, c.page, c.embedding "
                "from public.document_chunks c join public.documents d on d.id = c.document_id "
                "where c.document_id = %s and d.user_id = %s order by c.chunk_index",
                (document_id, user_id),
            ).fetchall()

    # ---- checks ----------------------------------------------------------------------------

    def create_check(
        self,
        user_id: str,
        *,
        document_id: str | None,
        document_name: str,
        question: str | None,
        answer: str,
        grounded_score: float,
        counts: dict[str, int],
        settings: dict[str, Any],
        latency_ms: int,
        claims: list[Row],
    ) -> Row:
        """Insert the check and its claims in ONE transaction.

        claims: dicts with index, text, start_char, end_char, label, confidence, evidence (JSON).
        """
        with self._connection() as conn, conn.transaction():
            if document_id is not None:  # a check may only point at the user's own document
                owned = conn.execute(
                    "select 1 from public.documents where id = %s and user_id = %s",
                    (document_id, user_id),
                ).fetchone()
                if owned is None:
                    document_id = None
            check = conn.execute(
                "insert into public.checks (user_id, document_id, document_name, question, "
                "answer, grounded_score, supported_count, contradicted_count, not_found_count, "
                "settings, latency_ms) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "returning *",
                (
                    user_id,
                    document_id,
                    document_name,
                    question,
                    answer,
                    grounded_score,
                    counts["supported"],
                    counts["contradicted"],
                    counts["not_found"],
                    Jsonb(settings),
                    latency_ms,
                ),
            ).fetchone()
            assert check is not None
            with conn.cursor() as cur:
                cur.executemany(
                    "insert into public.claims (check_id, claim_index, text, start_char, "
                    "end_char, label, confidence, evidence) "
                    "values (%s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        (
                            check["id"],
                            c["index"],
                            c["text"],
                            c["start_char"],
                            c["end_char"],
                            c["label"],
                            c["confidence"],
                            Jsonb(c["evidence"]),
                        )
                        for c in claims
                    ],
                )
            return check

    def list_checks(self, user_id: str, limit: int, offset: int) -> tuple[list[Row], int]:
        with self._connection() as conn:
            items = conn.execute(
                f"select {CHECK_SUMMARY} from public.checks where user_id = %s "
                "order by created_at desc limit %s offset %s",
                (user_id, limit, offset),
            ).fetchall()
            total = conn.execute(
                "select count(*) as n from public.checks where user_id = %s", (user_id,)
            ).fetchone()
            return items, int(total["n"]) if total else 0

    def get_check(self, user_id: str, check_id: str) -> tuple[Row, list[Row]] | None:
        """The check and its claims ordered by claim_index, or None (also for other users')."""
        with self._connection() as conn:
            check = conn.execute(
                "select * from public.checks where id = %s and user_id = %s",
                (check_id, user_id),
            ).fetchone()
            if check is None:
                return None
            claims = conn.execute(
                "select claim_index, text, start_char, end_char, label, confidence, evidence "
                "from public.claims where check_id = %s order by claim_index",
                (check_id,),
            ).fetchall()
            return check, claims

    def delete_check(self, user_id: str, check_id: str) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                "delete from public.checks where id = %s and user_id = %s returning id",
                (check_id, user_id),
            ).fetchone()
            return row is not None


def get_repository() -> Repository:
    """FastAPI dependency (tests override it with a fake)."""
    return Repository()


@contextmanager
def single_connection(conn: psycopg.Connection) -> Iterator[psycopg.Connection]:
    """Connection factory that reuses one connection and never commits (used by DB tests)."""
    yield conn
