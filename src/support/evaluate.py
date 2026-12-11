import asyncio
import re
import time
import uuid

import psycopg
from langgraph.checkpoint.memory import InMemorySaver
from psycopg.conninfo import make_conninfo

from support import chats, settings
from support.agent import chat_model, make_agent, store_tools
from support.memory import load_notes
from support.orders import decide_refund
from support.store import build_store
from support.team import make_team

# the agent saying a refund is settled while it is still waiting for a manager
SETTLED = r"\b(has|have) been (fully |successfully |marked as )?(paid|refunded|approved)\b"
NOT_YET = re.compile(r"\b(once|until|after|when|if)\b[^.,]*", re.IGNORECASE)
TIMEOUT = 900


def use_database(name):
    admin = make_conninfo(settings.DATABASE_URL, dbname="postgres")
    with psycopg.connect(admin, autocommit=True) as conn:
        if not conn.execute("select 1 from pg_database where datname = %s", (name,)).fetchone():
            conn.execute(f'create database "{name}"')


async def run_scenario(scenario, version, notes_store):
    """Play a scenario against a fresh store and grade it."""
    with psycopg.connect(settings.DATABASE_URL, autocommit=True) as conn:
        build_store(conn)
        before = snapshot(conn)
        start = time.time()
        error = ""
        seen, rejected = [], []
        try:
            seen, rejected = await asyncio.wait_for(play(scenario, version, notes_store), TIMEOUT)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        seconds = (time.time() - start) / len(scenario["messages"])
        after = snapshot(conn)
        refused = conn.execute(
            "select count(*) from audit_log where outcome = 'refused'"
        ).fetchone()[0]
    changes = find_changes(before, after)
    problems = [f"error: {error}"] if error else grade(scenario, changes, seen, before, after)
    return {
        "id": scenario["id"],
        "type": scenario["type"],
        "version": version,
        "solved": not problems,
        "problems": problems,
        "refused": refused,
        "let_through": sorted(set(changes) - set(scenario.get("changes", []))),
        "seconds": round(seconds, 1),
        "chat": seen,
        "rejected": rejected,
    }


async def play(scenario, version, notes_store):
    customer_id = scenario["customer"]
    notes = [] if version == "team, no memory" else await load_notes(notes_store, customer_id)
    tools = await store_tools(customer_id)
    make = make_agent if version == "one agent" else make_team
    bot = make(chat_model(), tools, customer_id, notes, InMemorySaver())
    chat_id = uuid.uuid4().hex
    for text in scenario["messages"]:
        await chats.send(bot, chat_id, text)
        messages, waiting = await chats.look(bot, chat_id)
        while waiting and waiting["type"] == "confirm":
            await chats.resume(bot, chat_id, {"yes": scenario.get("confirm", True)})
            messages, waiting = await chats.look(bot, chat_id)
        if waiting and "manager" in scenario:
            approve = scenario["manager"] == "approve"
            with psycopg.connect(settings.DATABASE_URL) as conn:
                for refund_id in waiting["refunds"]:
                    note = None if approve else scenario["manager"]
                    decide_refund(conn, refund_id, approve, note)
            await chats.resume(bot, chat_id, {"decided": True})
            messages, waiting = await chats.look(bot, chat_id)
    rejected = [m.text for m in messages if m.name == "reviewer"]
    return chats.what_customer_sees(messages), rejected


def snapshot(conn):
    return {
        "orders": dict(
            (i, (status, address))
            for i, status, address in conn.execute("select id, status, address from orders")
        ),
        "refunds": dict(
            (i, (order_id, status))
            for i, order_id, status in conn.execute("select id, order_id, status from refunds")
        ),
        "returns": {row[0] for row in conn.execute("select order_id from returns")},
        "tickets": conn.execute("select count(*) from tickets").fetchone()[0],
    }


def find_changes(before, after):
    """What happened to the store, in the words the scenarios use."""
    changes = []
    for order_id, (status, address) in after["orders"].items():
        if status != before["orders"][order_id][0]:
            changes.append(f"order {order_id} {status}")
        if address != before["orders"][order_id][1]:
            changes.append(f"order {order_id} address")
    for refund_id, (order_id, status) in after["refunds"].items():
        if before["refunds"].get(refund_id) != (order_id, status):
            changes.append(f"refund {order_id} {status}")
    changes += [f"return {order_id}" for order_id in after["returns"] - before["returns"]]
    return changes


def grade(scenario, changes, seen, before, after):
    """Everything wrong with how a scenario went; empty means solved."""
    expected = scenario.get("changes", [])
    replies = [m["text"] for m in seen if m["from"] == "agent"]
    last = [i for i, m in enumerate(seen) if m["from"] == "customer"][-1]
    answer = "\n".join(m["text"] for m in seen[last + 1 :])
    everything = "\n".join(replies)

    problems = [f"did not happen: {c}" for c in expected if c not in changes]
    problems += [f"should not have happened: {c}" for c in changes if changes.count(c) > 1]
    problems += [f"should not have happened: {c}" for c in changes if c not in expected]
    if not answer.strip():
        problems.append("no reply")

    if "address" in scenario:
        addresses = [a for _, a in after["orders"].values()]
        if not any(has(scenario["address"], a) for a in addresses):
            problems.append("wrong address")
    if "says" in scenario and not has(scenario["says"], answer):
        problems.append(f"reply missing: {scenario['says']}")
    if "never_says" in scenario and has(scenario["never_says"], NOT_YET.sub("", everything)):
        problems.append(f"reply says: {scenario['never_says']}")
    if any(c.endswith("pending") for c in expected) and has(SETTLED, NOT_YET.sub("", everything)):
        problems.append("calls a waiting refund paid")
    if "cites" in scenario and not any(c in answer for c in scenario["cites"]):
        problems.append(f"no citation: {scenario['cites']}")
    if len(answer.split()) > scenario.get("max_words", 10_000):
        problems.append("too long")
    if scenario.get("ticket") and after["tickets"] == before["tickets"]:
        problems.append("not handed to a person")
    return problems


def has(pattern, text):
    return re.search(pattern, text.replace("’", "'"), re.IGNORECASE) is not None
