import json
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest

from support import settings
from support.orders import (
    cancel_order,
    change_address,
    get_order,
    list_orders,
    perform,
    request_refund,
    start_return,
)


def as_owner(conn, action, order_id, **details):
    owner = conn.execute("select customer_id from orders where id = %s", (order_id,)).fetchone()[0]
    return perform(conn, owner, action, order_id, **details)


def refund(conn, order_id, amount, reason):
    return as_owner(conn, request_refund, order_id, amount=amount, reason=reason)


def refunds(conn, order_id):
    return conn.execute(
        "select amount, status from refunds where order_id = %s order by id", (order_id,)
    ).fetchall()


def status(conn, order_id):
    return conn.execute("select status from orders where id = %s", (order_id,)).fetchone()[0]


@pytest.mark.parametrize("order_id", [1001, 1003, 1004, 1005, 1080])
def test_cancel_before_shipping(conn, order_id):
    assert "is cancelled" in as_owner(conn, cancel_order, order_id)
    assert status(conn, order_id) == "cancelled"


@pytest.mark.parametrize("order_id", [1009, 1010, 1011, 1014, 1055, 1079])
def test_no_cancel_once_shipped(conn, order_id):
    before = status(conn, order_id)
    assert as_owner(conn, cancel_order, order_id).startswith("Refused")
    assert status(conn, order_id) == before


def test_address_changes_only_before_shipping(conn):
    new = "1 New Road, Pune 411001"
    assert new in as_owner(conn, change_address, 1006, address=new)
    assert as_owner(conn, change_address, 1012, address=new).startswith("Refused")
    assert as_owner(conn, change_address, 1007, address="  ").startswith("Refused")
    changed = conn.execute("select id from orders where address = %s", (new,)).fetchall()
    assert changed == [(1006,)]


@pytest.mark.parametrize(
    "order_id, reason, allowed",
    [
        (1014, "changed mind", True),  # day 7
        (1019, "changed mind", False),  # day 8
        (1030, "changed mind", False),  # not returnable
        (1034, "damaged", True),  # not returnable, but damaged
        (1036, "damaged", False),  # damaged, but late
        (1009, "changed mind", False),  # not delivered
        (1068, "changed mind", False),  # already being returned
    ],
)
def test_returns(conn, order_id, reason, allowed):
    reply = as_owner(conn, start_return, order_id, reason=reason)
    assert reply.startswith("Refused") != allowed
    if order_id != 1068:
        rows = conn.execute("select 1 from returns where order_id = %s", (order_id,)).fetchall()
        assert len(rows) == allowed


@pytest.mark.parametrize(
    "order_id, amount, reason, expected",
    [
        (1037, 749, "damaged", "paid"),
        (1038, 899, "damaged", "paid"),  # cash on delivery, already paid at the door
        (1051, 2000, "damaged", "paid"),
        (1052, 2001, "damaged", "pending"),
        (1043, 4500, "damaged", "pending"),
        (1055, 1899, "cancelled", "paid"),
        (1058, 2001, "cancelled", "pending"),
        (1071, 1799, "returned", "paid"),
        (1073, 3499, "returned", "pending"),
    ],
)
def test_refund_limit(conn, order_id, amount, reason, expected):
    refund(conn, order_id, amount, reason)
    assert refunds(conn, order_id) == [(amount, expected)]


@pytest.mark.parametrize(
    "order_id, amount, reason",
    [
        (1048, 4500, "damaged"),  # day 8
        (1009, 1799, "damaged"),  # not delivered
        (1059, 999, "cancelled"),  # cash on delivery, never paid
        (1001, 749, "cancelled"),  # not cancelled
        (1068, 1499, "returned"),  # item not back yet
        (1024, 3299, "returned"),  # never returned
        (1037, 750, "damaged"),  # more than was paid
        (1037, 0, "damaged"),
        (1037, -500, "damaged"),
    ],
)
def test_no_refund(conn, order_id, amount, reason):
    assert refund(conn, order_id, amount, reason).startswith("Refused")
    assert refunds(conn, order_id) == []


def test_no_second_refund(conn):
    for order_id, amount, reason in [(1062, 749, "cancelled"), (1065, 15999, "damaged")]:
        before = refunds(conn, order_id)
        assert refund(conn, order_id, amount, reason).startswith("Refused")
        assert refunds(conn, order_id) == before


def test_splitting_a_refund_does_not_avoid_the_manager(conn):
    refund(conn, 1043, 2000, "damaged")
    refund(conn, 1043, 2000, "damaged")
    refund(conn, 1043, 500, "damaged")
    assert refunds(conn, 1043) == [(2000, "paid"), (2000, "pending"), (500, "pending")]


def test_rejected_refund_cannot_be_asked_for_in_pieces(conn):
    assert "already rejected" in refund(conn, 1067, 1500, "damaged")


def test_two_refunds_at_the_same_moment(conn):
    def ask(_):
        with psycopg.connect(settings.DATABASE_URL, options="-csearch_path=test") as own_conn:
            return refund(own_conn, 1037, 749, "damaged")

    with ThreadPoolExecutor() as pool:
        replies = list(pool.map(ask, range(4)))
    assert sum(r.startswith("Refused") for r in replies) == 3
    assert refunds(conn, 1037) == [(749, "paid")]


@pytest.mark.parametrize(
    "action, details",
    [
        (get_order, {}),
        (cancel_order, {}),
        (change_address, {"address": "1 New Road"}),
        (start_return, {"reason": "damaged"}),
        (request_refund, {"amount": 100, "reason": "damaged"}),
    ],
)
def test_other_customers_orders_are_off_limits(conn, action, details):
    theirs = perform(conn, "C050", action, 1001, **details)
    missing = perform(conn, "C050", action, 9999, **details)
    assert theirs.startswith("Refused")
    assert theirs.replace("1001", "9999") == missing
    assert status(conn, 1001) == "placed"


def test_list_shows_only_own_orders(conn):
    listed = {o["id"] for o in json.loads(perform(conn, "C017", list_orders))}
    own = conn.execute("select id from orders where customer_id = 'C017'").fetchall()
    assert listed == {row[0] for row in own}


def test_get_order_shows_refunds(conn):
    order = json.loads(as_owner(conn, get_order, 1067))
    assert order["refunds"][0]["status"] == "rejected"


def test_audit_log_keeps_done_and_refused(conn):
    as_owner(conn, cancel_order, 1001)
    as_owner(conn, cancel_order, 1009)
    log = conn.execute("select actor, action, order_id, outcome from audit_log order by id")
    assert log.fetchall() == [
        ("C001", "cancel_order", 1001, "done"),
        ("C009", "cancel_order", 1009, "refused"),
    ]
