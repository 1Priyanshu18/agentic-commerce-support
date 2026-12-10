"""Chat as one customer: uv run python scripts/chat.py C017 [--one-agent]"""

import asyncio
import socket
import subprocess
import sys
import time

from langchain.messages import HumanMessage

from support import agent, team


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
            print(f"{indent}Reviewer: {m.text}")
        if m.type == "ai" and m.text:
            print(f"{indent}draft: {m.text}")
        for call in getattr(m, "tool_calls", []):
            print(f"{indent}{call['name']} {call['args']}")
        if m.type == "tool" and m.name in ("ask_order_agent", "ask_policy_agent"):
            show_work(m.artifact, "  " + indent)
            print(f"{indent}answer: {m.text}")


async def chat(customer_id, one_agent):
    tools = await agent.store_tools(customer_id)
    if one_agent:
        bot, reply = agent.make_agent(agent.chat_model(), tools, customer_id), agent.reply
    else:
        bot, reply = team.make_team(agent.chat_model(), tools, customer_id), team.reply
    messages = []
    print(f"Logged in as {customer_id}. Type quit to stop.")
    while (text := input("\nYou: ")) != "quit":
        before = len(messages) + 1
        messages = await reply(bot, customer_id, [*messages, HumanMessage(text)])
        show_work(messages[before:-1])
        print(f"Agent: {messages[-1].text}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    servers = start_servers()
    try:
        asyncio.run(chat(sys.argv[1], "--one-agent" in sys.argv))
    finally:
        for server in servers:
            server.terminate()
