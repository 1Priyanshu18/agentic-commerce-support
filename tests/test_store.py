from datetime import timedelta

import psycopg
import pytest

from support import settings
from support.store import build_store, read_policies

TABLES = "customers", "products", "orders", "returns", "refunds", "policy_sections"


@pytest.fixture(scope="module")
def conn():
    # a separate schema, so tests don't wipe the store being used for development
    with psycopg.connect(settings.DATABASE_URL, autocommit=True) as conn:
        conn.execute("create schema if not exists test")
        conn.execute("set search_path to test")
        build_store(conn)
        yield conn


def count(conn, query):
    return conn.execute(f"select count(*) from {query}").fetchone()[0]


def test_store_size(conn):
    assert count(conn, "customers") == 50
    assert count(conn, "products") == 30
    assert count(conn, "orders") == 200
    assert count(conn, "orders where payment = 'prepaid'") == 120


def test_rebuild_gives_the_same_store(conn):
    def snapshot():
        return {t: conn.execute(f"select * from {t} order by 1, 2").fetchall() for t in TABLES}

    before = snapshot()
    conn.execute("update orders set status = 'cancelled', delivered_on = null")
    build_store(conn)
    assert snapshot() == before


def test_test_orders_sit_on_the_limits(conn):
    last_day = settings.TODAY - timedelta(days=settings.RETURN_DAYS)
    for delivered_on in (last_day, last_day - timedelta(days=1)):
        assert count(conn, f"orders where delivered_on = '{delivered_on}' and id <= 1080") >= 3
    for amount in (settings.AUTO_REFUND_LIMIT, settings.AUTO_REFUND_LIMIT + 1):
        assert count(conn, f"orders where amount = {amount} and id <= 1080") >= 3


def test_headphones_order(conn):
    row = conn.execute(
        "select customer_id, amount, status, name from orders o"
        " join products p on p.id = product_id where o.id = 1043"
    ).fetchone()
    assert row == ("C017", 4500, "delivered", "Noise Cancelling Headphones")


def test_dates_make_sense(conn):
    today = settings.TODAY
    assert count(conn, f"orders where ordered_on > '{today}' or delivered_on > '{today}'") == 0
    assert count(conn, "orders where delivered_on < ordered_on") == 0


def test_policies_use_the_limits_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "RETURN_DAYS", 11)
    monkeypatch.setattr(settings, "AUTO_REFUND_LIMIT", 3456)
    text = {(policy, section): body for policy, section, _, body in read_policies()}
    assert "within 11 days" in text["returns", 1]
    assert "₹3,456" in text["refunds", 2]
