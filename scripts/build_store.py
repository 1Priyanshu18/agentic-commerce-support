import psycopg

from support.settings import DATABASE_URL
from support.store import build_store

with psycopg.connect(DATABASE_URL) as conn:
    build_store(conn)
    for table in ("customers", "products", "orders", "policy_sections"):
        count = conn.execute(f"select count(*) from {table}").fetchone()[0]
        print(f"{table}: {count}")
