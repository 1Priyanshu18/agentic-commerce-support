import psycopg
import pytest

from support import settings
from support.store import build_store


@pytest.fixture
def conn():
    # a separate schema, so tests don't wipe the store being used for development
    with psycopg.connect(settings.DATABASE_URL, autocommit=True) as conn:
        conn.execute("create schema if not exists test")
        conn.execute("set search_path to test")
        build_store(conn)
        yield conn
