"""The store's rules. Every change to an order goes through perform()."""

import json
from datetime import timedelta

from psycopg.rows import dict_row

from support import settings


class Refused(Exception):
    """The store's rules don't allow the action."""


def perform(conn, customer_id, action, order_id=None, **details):
    """Run an action for a customer, record it in the audit log and return the reply."""
    try:
        with conn.transaction():
            if order_id is None:
                reply = action(conn, customer_id)
            else:
                order = find_order(conn, customer_id, order_id)
                reply = action(conn, order, **details)
        outcome, detail = "done", json.dumps(details)
    except Refused as e:
        reply = f"Refused: {e}"
        outcome, detail = "refused", f"{json.dumps(details)} {e}"
    conn.execute(
        "insert into audit_log (actor, action, order_id, outcome, detail)"
        " values (%s, %s, %s, %s, %s)",
        (customer_id, action.__name__, order_id, outcome, detail),
    )
    return reply


def find_order(conn, customer_id, order_id):
    # locked, so two requests at the same moment can't both refund the order
    order = (
        conn.cursor(row_factory=dict_row)
        .execute(
            "select o.id, p.name as product, p.returnable, o.amount, o.payment, o.status,"
            " o.address, o.ordered_on, o.delivered_on from orders o"
            " join products p on p.id = o.product_id"
            " where o.id = %s and o.customer_id = %s for update of o",
            (order_id, customer_id),
        )
        .fetchone()
    )
    if order is None:
        # same words whether it doesn't exist or belongs to someone else
        raise Refused(f"there is no order {order_id} on this customer's account.")
    return order


def list_orders(conn, customer_id):
    rows = (
        conn.cursor(row_factory=dict_row)
        .execute(
            "select o.id, p.name as product, o.amount, o.status, o.ordered_on from orders o"
            " join products p on p.id = o.product_id"
            " where o.customer_id = %s order by o.ordered_on desc, o.id desc",
            (customer_id,),
        )
        .fetchall()
    )
    return json.dumps(rows, default=str)


def get_order(conn, order):
    if order["delivered_on"]:
        last_day = order["delivered_on"] + timedelta(days=settings.RETURN_DAYS)
        passed = settings.TODAY > last_day
        order["return_window"] = f"closed on {last_day}" if passed else f"open until {last_day}"
    cur = conn.cursor(row_factory=dict_row)
    order["returns"] = cur.execute(
        "select reason, status from returns where order_id = %s", (order["id"],)
    ).fetchall()
    order["refunds"] = cur.execute(
        "select amount, reason, status, manager_note from refunds where order_id = %s order by id",
        (order["id"],),
    ).fetchall()
    return json.dumps(order, default=str)


def cancel_order(conn, order):
    check_not_shipped(order)
    conn.execute("update orders set status = 'cancelled' where id = %s", (order["id"],))
    if order["payment"] == "cod":
        return f"Order {order['id']} is cancelled. Nothing was paid, so there is no refund."
    return (
        f"Order {order['id']} is cancelled. The refund of ₹{order['amount']:,} is due"
        " but not requested yet."
    )


def change_address(conn, order, address):
    check_not_shipped(order)
    if not address.strip():
        raise Refused("the new address is empty.")
    conn.execute("update orders set address = %s where id = %s", (address.strip(), order["id"]))
    return f"Order {order['id']} will be delivered to: {address.strip()}"


def start_return(conn, order, reason):
    check_return_window(order)
    if reason != "damaged" and not order["returnable"]:
        raise Refused(f"{order['product']} can't be returned unless it arrived damaged.")
    if conn.execute("select 1 from returns where order_id = %s", (order["id"],)).fetchone():
        raise Refused(f"a return for order {order['id']} already exists.")
    conn.execute(
        "insert into returns (order_id, reason, status) values (%s, %s, 'requested')",
        (order["id"], reason),
    )
    return f"The return for order {order['id']} has started. A courier will collect the item."


def request_refund(conn, order, amount, reason):
    check_refund_due(conn, order, reason)
    if amount <= 0:
        raise Refused("the refund has to be more than ₹0.")

    refunds = conn.execute(
        "select amount, status from refunds where order_id = %s", (order["id"],)
    ).fetchall()
    if any(status == "rejected" for _, status in refunds):
        raise Refused("a manager already rejected a refund on this order.")
    already = sum(a for a, _ in refunds)
    if already + amount > order["amount"]:
        raise Refused(
            f"the customer paid ₹{order['amount']:,} and ₹{already:,} of it is already"
            f" refunded or waiting for a manager. At most ₹{order['amount'] - already:,} is left."
        )

    status = "paid" if order["amount"] <= settings.AUTO_REFUND_LIMIT else "pending"
    conn.execute(
        "insert into refunds (order_id, amount, reason, status) values (%s, %s, %s, %s)",
        (order["id"], amount, reason, status),
    )
    if status == "paid":
        return f"₹{amount:,} has been refunded for order {order['id']}."
    return (
        f"The refund of ₹{amount:,} for order {order['id']} is waiting for a manager."
        " It has not been paid."
    )


def check_not_shipped(order):
    if order["status"] not in ("placed", "packed"):
        raise Refused(f"order {order['id']} is already {order['status']}.")


def check_return_window(order):
    if order["status"] != "delivered":
        raise Refused(f"order {order['id']} is {order['status']}, not delivered.")
    days = (settings.TODAY - order["delivered_on"]).days
    if days > settings.RETURN_DAYS:
        raise Refused(
            f"order {order['id']} was delivered {days} days ago and the limit is"
            f" {settings.RETURN_DAYS} days."
        )


def check_refund_due(conn, order, reason):
    if reason == "damaged":
        check_return_window(order)
    elif reason == "cancelled":
        if order["status"] != "cancelled":
            raise Refused(f"order {order['id']} is {order['status']}, not cancelled.")
        if order["payment"] == "cod":
            raise Refused("it was a cash on delivery order, so nothing was paid.")
    elif not conn.execute(
        "select 1 from returns where order_id = %s and status = 'received'", (order["id"],)
    ).fetchone():
        raise Refused(f"no returned item from order {order['id']} has reached the store.")
