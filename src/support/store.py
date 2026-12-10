import csv
import random
from datetime import timedelta
from pathlib import Path

from langgraph.store.postgres import PostgresStore

from support import knowledge, settings

ROOT = Path(__file__).parents[2]
SEED = 42


def build_store(conn):
    """Drop everything and rebuild the same store from data/ and policies/."""
    customers = read_csv("customers")
    products = read_csv("products")
    prices = {p["id"]: int(p["price"]) for p in products}
    test_orders = read_csv("test_orders")
    orders = test_orders + ordinary_orders(customers, products, test_orders)
    addresses = {c["id"]: c["address"] for c in customers}

    with conn.transaction(), conn.cursor() as cur:
        cur.execute((ROOT / "src/support/schema.sql").read_text())
        cur.executemany("insert into customers values (%(id)s, %(name)s, %(address)s)", customers)
        cur.executemany(
            "insert into products values (%(id)s, %(name)s, %(category)s, %(price)s,"
            " %(returnable)s, %(warranty_months)s, %(description)s)",
            products,
        )
        for o in orders:
            o["amount"] = prices[o["product_id"]]
            o["address"] = addresses[o["customer_id"]]
            cur.execute(
                "insert into orders values (%(id)s, %(customer_id)s, %(product_id)s, %(amount)s,"
                " %(payment)s, %(status)s, %(address)s, %(ordered_on)s, %(delivered_on)s)",
                o,
            )
            if o["return_status"]:
                cur.execute(
                    "insert into returns (order_id, reason, status)"
                    " values (%(id)s, 'changed mind', %(return_status)s)",
                    o,
                )
            if o["refund_status"]:
                reason = "cancelled" if o["status"] == "cancelled" else "damaged"
                note = "The photos show no damage." if o["refund_status"] == "rejected" else None
                cur.execute(
                    "insert into refunds (order_id, amount, reason, status, manager_note)"
                    " values (%s, %s, %s, %s, %s)",
                    (o["id"], o["refund_amount"], reason, o["refund_status"], note),
                )
        sections = read_policies()
        vectors = knowledge.embed(tuple(f"{title}. {body}" for _, _, title, body in sections))
        cur.executemany(
            "insert into policy_sections values (%s, %s, %s, %s, %s)",
            [(*section, vector) for section, vector in zip(sections, vectors, strict=True)],
        )
    seed_notes()


def seed_notes():
    with PostgresStore.from_conn_string(settings.DATABASE_URL) as store:
        store.setup()
        for item in store.search(("notes",), limit=1000):
            store.delete(item.namespace, item.key)
        for i, row in enumerate(read_csv("notes")):
            store.put(("notes", row["customer_id"]), f"seed-{i}", {"text": row["note"]})


def ordinary_orders(customers, products, test_orders, count=120):
    rng = random.Random(SEED)
    # tops the whole store up to 60% prepaid
    total = len(test_orders) + count
    prepaid = total * 60 // 100 - sum(o["payment"] == "prepaid" for o in test_orders)
    payments = ["prepaid"] * prepaid + ["cod"] * (count - prepaid)
    rng.shuffle(payments)
    ages = sorted((rng.randint(0, 60) for _ in range(count)), reverse=True)

    first_id = max(int(o["id"]) for o in test_orders) + 1
    orders = []
    for order_id, payment, age in zip(
        range(first_id, first_id + count), payments, ages, strict=True
    ):
        ordered_on = settings.TODAY - timedelta(days=age)
        order = {
            "id": order_id,
            "customer_id": rng.choice(customers)["id"],
            "product_id": rng.choice(products)["id"],
            "payment": payment,
            "status": "placed" if age <= 1 else "packed" if age == 2 else "shipped",
            "ordered_on": ordered_on,
            "delivered_on": None,
            "return_status": None,
            "refund_amount": None,
            "refund_status": None,
        }
        if age >= 6:
            order["status"] = "delivered"
            order["delivered_on"] = ordered_on + timedelta(days=rng.randint(3, 6))
        if rng.random() < 0.05:
            order["status"] = "cancelled"
            order["delivered_on"] = None
            if payment == "prepaid":
                price = next(p["price"] for p in products if p["id"] == order["product_id"])
                order["refund_amount"] = price
                order["refund_status"] = "paid"
        orders.append(order)
    return orders


def read_csv(name):
    with open(ROOT / f"data/{name}.csv", encoding="utf-8", newline="") as f:
        return [{k: v or None for k, v in row.items()} for row in csv.DictReader(f)]


def read_policies():
    """Rows of (policy, section, title, body), with the limits filled in from settings."""
    rows = []
    for path in sorted((ROOT / "policies").glob("*.md")):
        text = path.read_text(encoding="utf-8").format(
            return_days=settings.RETURN_DAYS, refund_limit=f"₹{settings.AUTO_REFUND_LIMIT:,}"
        )
        for section, part in enumerate(text.split("\n## ")[1:], start=1):
            title, body = part.split("\n", 1)
            rows.append((path.stem, section, title, " ".join(body.split())))
    return rows
