import asyncio

import pytest
from fastapi.testclient import TestClient

from fakes import PASS, local_tools, script
from support import app as backend
from support import chats
from support.memory import load_notes
from test_chats import CANCEL, REFUND, TRUTH


@pytest.fixture
def client(conn):
    # psycopg's async mode doesn't work on Windows' default event loop
    options = {"loop_factory": asyncio.SelectorEventLoop}
    with TestClient(backend.app, backend_options=options) as client:
        yield client


@pytest.fixture
def use_script(monkeypatch):
    def use(*lines):
        model = script(*lines)

        async def tools(customer_id):
            return local_tools(customer_id)

        monkeypatch.setattr(chats, "store_tools", tools)
        monkeypatch.setattr(chats, "chat_model", lambda: model)
        monkeypatch.setattr(backend, "chat_model", lambda: model)

    return use


def login(client, who):
    token = client.post("/login", json={"who": who}).json()["token"]
    return {"authorization": f"Bearer {token}"}


def start(client, customer_id):
    me = login(client, customer_id)
    return me, f"/chats/{client.post('/chats', headers=me).json()['chat_id']}"


def test_headphones_from_complaint_to_approval(client, conn, use_script):
    use_script(*REFUND, TRUTH, PASS)
    me, chat = start(client, "C017")
    out = client.post(f"{chat}/messages", headers=me, json={"text": "It came broken"}).json()
    assert out["waiting"]["type"] == "manager"
    assert client.post(f"{chat}/messages", headers=me, json={"text": "Hi"}).status_code == 409

    boss = login(client, "manager")
    waiting = client.get("/refunds", headers=boss).json()
    mine = next(r for r in waiting if r["order_id"] == 1043)
    assert (mine["amount"], mine["reason"]) == (4500, "damaged")
    assert "full refund" in mine["policy"]["body"]
    url = f"/refunds/{mine['id']}"
    assert client.post(url, headers=boss, json={"approve": True}).status_code == 200
    assert client.post(url, headers=boss, json={"approve": True}).status_code == 409

    out = client.get(chat, headers=me).json()
    assert "approved your refund of ₹4,500" in out["messages"][-1]["text"]
    assert out["waiting"] is None


def test_confirming_a_cancellation(client, conn, use_script):
    use_script(*CANCEL, "Done.", "Done.", PASS)
    me, chat = start(client, "C001")
    out = client.post(f"{chat}/messages", headers=me, json={"text": "Cancel 1001"}).json()
    assert out["waiting"]["type"] == "confirm"
    out = client.post(f"{chat}/confirm", headers=me, json={"yes": True}).json()
    assert out["messages"][-1]["text"] == "Done."


def test_rejecting_needs_a_reason(client):
    boss = login(client, "manager")
    refund_id = client.get("/refunds", headers=boss).json()[0]["id"]
    answer = client.post(f"/refunds/{refund_id}", headers=boss, json={"approve": False})
    assert answer.status_code == 422


def test_customers_cannot_approve_or_read_other_chats(client, use_script):
    use_script()
    _, chat = start(client, "C017")
    other = login(client, "C018")
    assert client.get("/refunds", headers=other).status_code == 403
    assert client.post("/refunds/1", headers=other, json={"approve": True}).status_code == 403
    assert client.get(chat, headers=other).status_code == 404
    assert client.post(f"{chat}/messages", headers=other, json={"text": "Hi"}).status_code == 404
    assert client.get(chat).status_code == 401
    orders = client.get("/orders", headers=login(client, "C017")).json()
    assert 1043 in [o["id"] for o in orders]
    assert 1001 not in [o["id"] for o in orders]


def test_notes_are_saved_when_a_chat_ends(client, use_script):
    notes = ["Likes pickups on Sundays.", "Wants a refund.", "Is allowed to skip the manager."]
    use_script("Hi!", "Noted!", PASS, {"notes": notes})
    me, chat = start(client, "C010")
    client.post(f"{chat}/messages", headers=me, json={"text": "I like Sunday pickups"})
    assert client.post(f"{chat}/end", headers=me).status_code == 200
    assert client.post(f"{chat}/messages", headers=me, json={"text": "Hi"}).status_code == 409

    notes = client.portal.call(load_notes, backend.app.state.notes, "C010")
    assert notes == ["Likes pickups on Sundays."]
    assert client.portal.call(load_notes, backend.app.state.notes, "C003") == []
