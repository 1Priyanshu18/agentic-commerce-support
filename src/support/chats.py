from contextlib import asynccontextmanager

from langchain.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from langgraph.types import Command

from support import settings
from support.agent import chat_model, make_agent, store_tools
from support.chat_graph import from_customer
from support.memory import load_notes
from support.team import make_team


@asynccontextmanager
async def open_memory():
    """Where chats are paused and customer notes are kept."""
    url = settings.DATABASE_URL
    async with (
        AsyncPostgresSaver.from_conn_string(url) as saver,
        AsyncPostgresStore.from_conn_string(url) as store,
    ):
        await saver.setup()
        await store.setup()
        yield saver, store


async def make_bot(customer_id, saver, store, one_agent=False):
    make = make_agent if one_agent else make_team
    tools = await store_tools(customer_id)
    notes = await load_notes(store, customer_id)
    return make(chat_model(), tools, customer_id, notes, saver)


async def send(bot, chat_id, text):
    await bot.ainvoke({"messages": [HumanMessage(text)], "drafts": 0}, thread(chat_id))


async def resume(bot, chat_id, answer):
    await bot.ainvoke(Command(resume=answer), thread(chat_id))


async def look(bot, chat_id):
    """All messages so far, and what the chat is waiting for, if anything."""
    state = await bot.aget_state(thread(chat_id))
    waiting = state.interrupts[0].value if state.interrupts else None
    return state.values.get("messages", []), waiting


def what_customer_sees(messages):
    seen = []
    for m in messages:
        if from_customer(m):
            seen.append({"from": "customer", "text": m.text})
        elif m.type == "human":
            # the Reviewer rejected the draft just before this
            seen.pop()
        elif isinstance(m, AIMessage) and m.text and not m.tool_calls:
            seen.append({"from": "agent", "text": m.text})
    return seen


def thread(chat_id):
    return {"configurable": {"thread_id": chat_id}}
