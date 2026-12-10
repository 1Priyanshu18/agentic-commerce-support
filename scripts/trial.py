"""Kaggle trial: can Qwen, Postgres and an MCP server work together in one notebook?

Needs vLLM on port 8000, trial_server.py on port 8001 and DATABASE_URL set.
"""

import asyncio
import os
import time

import psycopg
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

STATUSES = ["placed", "packed", "shipped", "delivered"]
ORDERS = [(1000 + i, f"Product {i}", 500 + 250 * i, STATUSES[i % 4]) for i in range(20)]


def fill_database():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute("create extension if not exists vector")
        conn.execute("drop table if exists orders")
        conn.execute("create table orders (id int, product text, price int, status text)")
        conn.cursor().executemany("insert into orders values (%s, %s, %s, %s)", ORDERS)


async def ask(agent, limit, order):
    order_id, _, _, status = order
    async with limit:
        start = time.time()
        question = f"What is the status of my order {order_id}?"
        out = await agent.ainvoke({"messages": [("user", question)]})
    messages = out["messages"]
    used_tool = any(m.type == "tool" for m in messages)
    ok = used_tool and status in messages[-1].text.lower()
    tokens = sum(m.usage_metadata["total_tokens"] for m in messages if m.type == "ai")
    return ok, time.time() - start, tokens, messages[-1].text


async def main():
    fill_database()
    llm = ChatOpenAI(
        model="Qwen/Qwen3-8B-AWQ",
        base_url="http://127.0.0.1:8000/v1",
        api_key="none",
        temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    client = MultiServerMCPClient(
        {"orders": {"url": "http://127.0.0.1:8001/mcp", "transport": "streamable_http"}}
    )
    agent = create_agent(llm, await client.get_tools(), system_prompt="You help store customers.")

    for at_once in [1, 4, 8]:
        limit = asyncio.Semaphore(at_once)
        start = time.time()
        rows = await asyncio.gather(*(ask(agent, limit, o) for o in ORDERS))
        ok, seconds, tokens, replies = zip(*rows, strict=True)
        print(
            f"{at_once} at once: {sum(ok)}/{len(ok)} right, {time.time() - start:.0f} s total, "
            f"{sum(seconds) / len(seconds):.1f} s per reply, {sum(tokens)} tokens"
        )
    print("example:", replies[0])


if __name__ == "__main__":
    asyncio.run(main())
