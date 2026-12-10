import asyncio
import socket
import threading
import time

import pytest
import uvicorn
from langchain_mcp_adapters.client import MultiServerMCPClient

from support import settings
from support.orders_server import mcp


@pytest.fixture(scope="module")
def url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(mcp.streamable_http_app(), port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join()


@pytest.fixture(autouse=True)
def use_test_store(conn, monkeypatch):
    monkeypatch.setattr(
        settings, "DATABASE_URL", settings.DATABASE_URL + "?options=-csearch_path%3Dtest"
    )


def get_tools(url, headers):
    client = MultiServerMCPClient(
        {"orders": {"url": url, "transport": "streamable_http", "headers": headers}}
    )
    return {t.name: t for t in asyncio.run(client.get_tools())}


def call(tool, **args):
    result = asyncio.run(tool.ainvoke(args))
    return result if isinstance(result, str) else result[0]["text"]


def test_headphones_refund_waits_for_a_manager(conn, url):
    tools = get_tools(url, {"x-customer-id": "C017"})
    reply = call(tools["request_refund"], order_id=1043, amount=4500, reason="damaged")
    assert "waiting for a manager" in reply
    row = conn.execute("select amount, status from refunds where order_id = 1043").fetchone()
    assert row == (4500, "pending")


def test_identity_comes_from_the_login(url):
    tools = get_tools(url, {"x-customer-id": "C050"})
    # a model that makes up a customer_id gets nowhere
    assert call(tools["cancel_order"], order_id=1001, customer_id="C001").startswith("Refused")
    for tool in tools.values():
        assert "customer" not in str(tool.args)


def test_nothing_works_without_a_login(conn, url):
    reply = call(get_tools(url, {})["cancel_order"], order_id=1001)
    assert "not logged in" in reply
    row = conn.execute("select status from orders where id = 1001").fetchone()
    assert row == ("placed",)


def test_agents_have_no_approve_tool(url):
    assert set(get_tools(url, {})) == {
        "list_orders",
        "get_order",
        "cancel_order",
        "change_address",
        "start_return",
        "request_refund",
    }
