import os

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

os.environ["LANGSMITH_TRACING"] = "false"

from support import settings  # noqa: E402
from support.store import build_store  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def test_database():
    # a separate database, so tests don't wipe the store being used for development
    with psycopg.connect(settings.DATABASE_URL, autocommit=True) as conn:
        if not conn.execute("select 1 from pg_database where datname = 'support_test'").fetchone():
            conn.execute("create database support_test")
    settings.DATABASE_URL = make_conninfo(settings.DATABASE_URL, dbname="support_test")


@pytest.fixture
def conn():
    with psycopg.connect(settings.DATABASE_URL, autocommit=True) as conn:
        build_store(conn)
        yield conn
