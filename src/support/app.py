import asyncio
import secrets
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import psycopg
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from psycopg.rows import dict_row
from pydantic import BaseModel

from support import chats, settings
from support.agent import chat_model
from support.memory import save_notes
from support.orders import Refused, decide_refund

MANAGER = "manager"
# the policy section a manager needs for each kind of refund
POLICIES = {
    "cancelled": ("cancellations", 3),
    "returned": ("returns", 4),
    "damaged": ("damaged", 2),
}
logins = {}


@asynccontextmanager
async def lifespan(app):
    async with chats.open_memory() as (app.state.saver, app.state.notes):
        yield


app = FastAPI(title="Customer support", lifespan=lifespan)


class Login(BaseModel):
    who: str


class Message(BaseModel):
    text: str


class Confirmation(BaseModel):
    yes: bool


class Decision(BaseModel):
    approve: bool
    reason: str = ""


def query(sql, *args):
    with psycopg.connect(settings.DATABASE_URL, row_factory=dict_row) as conn:
        cur = conn.execute(sql, args)
        return cur.fetchall() if cur.description else []


def who(authorization: Annotated[str, Header()] = ""):
    person = logins.get(authorization.removeprefix("Bearer "))
    if person is None:
        raise HTTPException(401, "Please log in.")
    return person


def customer(person: Annotated[str, Depends(who)]):
    if person == MANAGER:
        raise HTTPException(403, "Only customers can chat.")
    return person


def manager(person: Annotated[str, Depends(who)]):
    if person != MANAGER:
        raise HTTPException(403, "Only a manager can do this.")


def own_chat(chat_id: str, customer_id: Annotated[str, Depends(customer)]):
    found = query(
        "select ended from chats where id = %s and customer_id = %s", chat_id, customer_id
    )
    if not found:
        raise HTTPException(404, "No such chat.")
    return {"id": chat_id, "customer_id": customer_id, "ended": found[0]["ended"]}


Customer = Annotated[str, Depends(customer)]
Chat = Annotated[dict, Depends(own_chat)]
manager_only = [Depends(manager)]


def make_bot(customer_id):
    return chats.make_bot(customer_id, app.state.saver, app.state.notes)


async def show(bot, chat_id):
    messages, waiting = await chats.look(bot, chat_id)
    return {"messages": chats.what_customer_sees(messages), "waiting": waiting}


async def open_chat(chat, expected):
    """The chat's bot, if the chat is waiting for what the request brings."""
    bot = await make_bot(chat["customer_id"])
    _, waiting = await chats.look(bot, chat["id"])
    waiting_for = waiting["type"] if waiting else None
    if chat["ended"]:
        raise HTTPException(409, "This chat has ended.")
    if waiting_for != expected:
        raise HTTPException(409, f"This chat is waiting for: {waiting_for or 'a message'}.")
    return bot


@app.get("/customers")
def customers():
    return query("select id, name from customers order by id")


@app.post("/login")
def login(body: Login):
    # demo only: anyone can pick any customer, so there is no password to check
    known = query("select 1 from customers where id = %s", body.who)
    if body.who != MANAGER and not known:
        raise HTTPException(404, "No such customer.")
    token = secrets.token_urlsafe()
    logins[token] = body.who
    return {"token": token}


@app.get("/orders")
def own_orders(customer_id: Customer):
    return query(
        "select o.id, p.name as product, o.amount, o.status from orders o"
        " join products p on p.id = o.product_id where o.customer_id = %s order by o.id",
        customer_id,
    )


@app.post("/chats")
def start_chat(customer_id: Customer):
    chat_id = uuid.uuid4().hex
    query("insert into chats (id, customer_id) values (%s, %s)", chat_id, customer_id)
    return {"chat_id": chat_id}


@app.get("/chats/{chat_id}")
async def read_chat(chat: Chat):
    return await show(await make_bot(chat["customer_id"]), chat["id"])


@app.post("/chats/{chat_id}/messages")
async def send_message(chat: Chat, body: Message):
    bot = await open_chat(chat, None)
    await chats.send(bot, chat["id"], body.text)
    return await show(bot, chat["id"])


@app.post("/chats/{chat_id}/confirm")
async def confirm(chat: Chat, body: Confirmation):
    bot = await open_chat(chat, "confirm")
    await chats.resume(bot, chat["id"], {"yes": body.yes})
    return await show(bot, chat["id"])


@app.post("/chats/{chat_id}/end")
async def end_chat(chat: Chat):
    bot = await make_bot(chat["customer_id"])
    messages, _ = await chats.look(bot, chat["id"])
    if not chat["ended"]:
        query("update chats set ended = true where id = %s", chat["id"])
        await save_notes(chat_model(), app.state.notes, chat["customer_id"], messages)


@app.get("/refunds", dependencies=manager_only)
def pending_refunds():
    refunds = query(
        "select r.id, r.order_id, r.amount, r.reason, c.name as customer, p.name as product,"
        " o.status as order_status, o.delivered_on from refunds r"
        " join orders o on o.id = r.order_id join customers c on c.id = o.customer_id"
        " join products p on p.id = o.product_id where r.status = 'pending' order by r.id"
    )
    for refund in refunds:
        sql = "select title, body from policy_sections where policy = %s and section = %s"
        refund["policy"] = query(sql, *POLICIES[refund["reason"]])[0]
    return refunds


@app.post("/refunds/{refund_id}", dependencies=manager_only)
async def decide(refund_id: int, body: Decision):
    if not body.approve and not body.reason.strip():
        raise HTTPException(422, "A rejection needs a reason.")
    chat = query(
        "select r.chat_id, o.customer_id from refunds r join orders o on o.id = r.order_id"
        " where r.id = %s and r.chat_id is not null",
        refund_id,
    )
    # made first: if the chat can't be reached, the refund isn't decided either
    bot = await make_bot(chat[0]["customer_id"]) if chat else None
    with psycopg.connect(settings.DATABASE_URL) as conn:
        try:
            decide_refund(conn, refund_id, body.approve, body.reason.strip() or None)
        except Refused as e:
            raise HTTPException(409, str(e)) from e
    if bot:
        await chats.resume(bot, chat[0]["chat_id"], {"refund": refund_id})


if __name__ == "__main__":
    server = uvicorn.Server(uvicorn.Config(app, port=8003))
    # psycopg's async mode doesn't work on Windows' default event loop
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(server.serve())
