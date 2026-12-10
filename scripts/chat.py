"""Chat as one customer: uv run python scripts/chat.py C017 [--one-agent]"""

import asyncio
import socket
import subprocess
import sys
import time
import uuid

import psycopg
from langchain_core.messages import messages_from_dict

from support import chats, settings
from support.agent import chat_model
from support.chat_graph import HELPERS
from support.memory import load_notes, save_notes
from support.orders import decide_refund


def start_servers():
    modules = {8001: "support.orders_server", 8002: "support.knowledge_server"}
    servers = [
        subprocess.Popen(
            [sys.executable, "-m", m], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        for m in modules.values()
    ]
    for port in modules:
        while socket.socket().connect_ex(("127.0.0.1", port)):
            time.sleep(0.2)
    return servers


def show_work(messages, indent="  > "):
    for m in messages:
        if m.type == "human" and m.name == "reviewer":
            print(f"{indent}{m.text}")
        if m.type == "ai" and m.text:
            print(f"{indent}draft: {m.text}")
        for call in getattr(m, "tool_calls", []):
            print(f"{indent}{call['name']} {call['args']}")
        if m.type == "tool" and m.name in HELPERS:
            show_work(messages_from_dict(m.artifact or []), "  " + indent)
            print(f"{indent}answer: {m.text}")


def decide(refund_id):
    answer = input(f"\nManager: approve refund {refund_id}? (yes, or the reason to reject) ")
    with psycopg.connect(settings.DATABASE_URL) as conn:
        decide_refund(conn, refund_id, answer == "yes", None if answer == "yes" else answer)


async def chat(customer_id, one_agent):
    chat_id = uuid.uuid4().hex
    async with chats.open_memory() as (saver, store):
        bot = await chats.make_bot(customer_id, saver, store, one_agent)
        print(f"Logged in as {customer_id}. Type quit to stop.")
        for note in await load_notes(store, customer_id):
            print(f"  remembered: {note}")
        messages, waiting = [], None
        while True:
            shown = len(messages)
            if waiting is None:
                text = input("\nYou: ")
                if text == "quit":
                    break
                await chats.send(bot, chat_id, text)
                shown += 1
            elif waiting["type"] == "confirm":
                answer = input(f"\nAgent: {waiting['question']} (yes/no) ")
                await chats.resume(bot, chat_id, {"yes": answer == "yes"})
            else:
                for refund_id in waiting["refunds"]:
                    decide(refund_id)
                await chats.resume(bot, chat_id, {"decided": True})
            messages, waiting = await chats.look(bot, chat_id)
            show_work(messages[shown:])
            if len(messages) > shown and messages[-1].type == "ai":
                print(f"Agent: {messages[-1].text}")
        await save_notes(chat_model(), store, customer_id, messages)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    servers = start_servers()
    try:
        # psycopg's async mode doesn't work on Windows' default event loop
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(chat(sys.argv[1], "--one-agent" in sys.argv))
    finally:
        for server in servers:
            server.terminate()
