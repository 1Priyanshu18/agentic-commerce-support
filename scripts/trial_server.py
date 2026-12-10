"""Toy MCP server for the Kaggle trial: one tool that reads an order from Postgres."""

import os

import psycopg
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("orders", port=8001, stateless_http=True, json_response=True)


@mcp.tool()
def get_order(order_id: int) -> dict:
    """Look up an order's product, price in rupees and status."""
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        row = conn.execute(
            "select product, price, status from orders where id = %s", (order_id,)
        ).fetchone()
    if row is None:
        return {"error": "no such order"}
    return dict(zip(["product", "price", "status"], row, strict=True))


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
