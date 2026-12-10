# agentic-commerce-support

A team of support agents for an online electronics store. They can cancel orders, start returns
and refund money, but the store's rules are checked in code, so an agent can't break them.

Work in progress. So far there is a fake store in Postgres (50 customers, 30 products, 200 orders
and 8 policies) and an MCP server with the tools that change orders. With uv and Docker installed:

```
docker compose up -d
uv run python scripts/build_store.py
uv run python -m support.orders_server
```
