"""Chat with the agent as one customer: uv run python scripts/chat.py C017"""

import asyncio
import socket
import subprocess
import sys
import time

from langchain.messages import HumanMessage

from support.agent import chat_model, make_agent, reply, store_tools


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


async def chat(customer_id):
    agent = make_agent(chat_model(), await store_tools(customer_id), customer_id)
    messages = []
    print(f"Logged in as {customer_id}. Type quit to stop.")
    while (text := input("\nYou: ")) != "quit":
        before = len(messages) + 1
        messages = await reply(agent, customer_id, [*messages, HumanMessage(text)])
        for m in messages[before:]:
            for call in getattr(m, "tool_calls", []):
                print(f"  > {call['name']} {call['args']}")
        print(f"Agent: {messages[-1].text}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    servers = start_servers()
    try:
        asyncio.run(chat(sys.argv[1]))
    finally:
        for server in servers:
            server.terminate()
