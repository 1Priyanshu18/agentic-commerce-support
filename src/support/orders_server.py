from typing import Literal

import psycopg
from mcp.server.fastmcp import Context, FastMCP

from support import orders, settings

mcp = FastMCP("orders", port=8001, stateless_http=True, json_response=True)


def perform(ctx, action, order_id=None, **details):
    # set by the backend from the login; the model never sees it and can't choose it
    customer_id = ctx.request_context.request.headers.get("x-customer-id")
    if not customer_id:
        raise ValueError("not logged in")
    with psycopg.connect(settings.DATABASE_URL) as conn:
        return orders.perform(conn, customer_id, action, order_id, **details)


@mcp.tool()
def list_orders(ctx: Context) -> str:
    """List all of the customer's orders, newest first."""
    return perform(ctx, orders.list_orders)


@mcp.tool()
def get_order(ctx: Context, order_id: int) -> str:
    """Look up one order: product, amount in rupees, status, address, dates, returns and refunds."""
    return perform(ctx, orders.get_order, order_id)


@mcp.tool()
def cancel_order(ctx: Context, order_id: int) -> str:
    """Cancel an order that hasn't shipped. This can't be undone and doesn't refund the money."""
    return perform(ctx, orders.cancel_order, order_id)


@mcp.tool()
def change_address(ctx: Context, order_id: int, address: str) -> str:
    """Change the full delivery address of an order that hasn't shipped."""
    return perform(ctx, orders.change_address, order_id, address=address)


@mcp.tool()
def start_return(ctx: Context, order_id: int, reason: Literal["changed mind", "damaged"]) -> str:
    """Start a return for a delivered order. Not needed for a damage refund. Use "damaged" only if
    the customer says it arrived broken or faulty."""
    return perform(ctx, orders.start_return, order_id, reason=reason)


@mcp.tool()
def request_refund(
    ctx: Context, order_id: int, amount: int, reason: Literal["cancelled", "returned", "damaged"]
) -> str:
    """Request a refund in rupees, no more than the amount shown by get_order. On expensive orders
    it waits for a manager."""
    return perform(ctx, orders.request_refund, order_id, amount=amount, reason=reason)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
