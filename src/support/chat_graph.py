"""One turn of a chat: the agent drafts a reply, it is checked, and large refunds wait."""

import re

import psycopg
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages import messages_from_dict
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

from support import settings

HAND_OVER = "I'm passing this to a colleague, who will get back to you."
CITATION = re.compile(r"\[\w+ §\d+\]")
HELPERS = ("ask_order_agent", "ask_policy_agent")


class State(MessagesState):
    drafts: int
    stuck: bool
    approved: bool
    waiting_refunds: list[int]


def build_chat(agent, check, customer_id, checkpointer):
    """agent answers the customer; check(messages) returns what is wrong with its draft, or ""."""

    async def draft(state):
        try:
            out = await agent.ainvoke({"messages": state["messages"]})
        except ModelCallLimitExceededError:
            return {"stuck": True}
        return {"messages": out["messages"], "stuck": False}

    async def review(state):
        messages, first = state["messages"], state["drafts"] == 0
        problem = (first and citation_problem(messages)) or await check(messages)
        update = {"drafts": state["drafts"] + 1, "approved": not problem}
        if problem:
            note = f"(From the Reviewer, not the customer) {problem}"
            note += " Write your whole reply again, without mentioning this."
            update["messages"] = [HumanMessage(note, name="reviewer")]
        elif made_up_citations(messages):
            reply = messages[-1].text
            for citation in made_up_citations(messages):
                reply = reply.replace(f" {citation}", "").replace(citation, "")
            update["messages"] = [AIMessage(reply, id=messages[-1].id)]
        return update

    def hand_over(state):
        asked = [m.text for m in state["messages"] if from_customer(m)]
        open_ticket(customer_id, f"The assistant got stuck on: {asked[-1]}")
        return {"messages": [AIMessage(HAND_OVER)]}

    def find_refunds(state, config):
        chat_id = config["configurable"]["thread_id"]
        order_ids = refund_requests(state["messages"])
        return {"waiting_refunds": claim_refunds(chat_id, customer_id, order_ids)}

    def wait_for_manager(state):
        interrupt({"type": "manager", "refunds": state["waiting_refunds"]})
        news, still_waiting = [], []
        for refund_id in state["waiting_refunds"]:
            text = decision(refund_id)
            if text:
                news.append(AIMessage(text))
            else:
                still_waiting.append(refund_id)
        return {"messages": news, "waiting_refunds": still_waiting}

    def after_draft(state):
        return "hand_over" if state["stuck"] else "review"

    def after_review(state):
        if state["approved"]:
            return "find_refunds"
        return "draft" if state["drafts"] < 2 else "hand_over"

    def still_waiting(state):
        return "wait_for_manager" if state["waiting_refunds"] else END

    graph = StateGraph(State)
    for node in (draft, review, hand_over, find_refunds, wait_for_manager):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "draft")
    graph.add_conditional_edges("draft", after_draft, ["review", "hand_over"])
    graph.add_conditional_edges("review", after_review, ["draft", "hand_over", "find_refunds"])
    graph.add_edge("hand_over", "find_refunds")
    graph.add_conditional_edges("find_refunds", still_waiting, ["wait_for_manager", END])
    graph.add_conditional_edges("wait_for_manager", still_waiting, ["wait_for_manager", END])
    return graph.compile(checkpointer=checkpointer)


def from_customer(message):
    return isinstance(message, HumanMessage) and message.name != "reviewer"


def with_helpers(messages):
    """Every message, including the helper agents' own work."""
    for m in messages:
        yield m
        if isinstance(m, ToolMessage) and m.name in HELPERS:
            yield from messages_from_dict(m.artifact or [])


def tool_results(messages):
    """What the store's own tools returned, not what the agents said about it."""
    return [
        m for m in with_helpers(messages) if isinstance(m, ToolMessage) and m.name not in HELPERS
    ]


def looked_up(messages):
    """The policy sections that searches returned, like {"[returns §1]"}."""
    searches = [m.text for m in tool_results(messages) if m.name == "search_policies"]
    return set(CITATION.findall("\n".join(searches)))


def made_up_citations(messages):
    return set(CITATION.findall(messages[-1].text)) - looked_up(messages)


def citation_problem(messages):
    made_up = made_up_citations(messages)
    if made_up:
        return f"Nobody looked up {', '.join(sorted(made_up))}, so look it up or leave it out."
    if looked_up(messages) and not CITATION.search(messages[-1].text):
        return "You used the store's policies but didn't cite them, like [returns §1]."
    return ""


def refund_requests(messages):
    """Order numbers the agents asked to refund or cancel."""
    return [
        call["args"].get("order_id")
        for m in with_helpers(messages)
        for call in getattr(m, "tool_calls", [])
        if call["name"] in ("request_refund", "cancel_order")
    ]


def claim_refunds(chat_id, customer_id, order_ids):
    """Tie the customer's pending refunds to this chat, so the decision comes back to it."""
    if not order_ids:
        return []
    with psycopg.connect(settings.DATABASE_URL) as conn:
        rows = conn.execute(
            "update refunds r set chat_id = %s from orders o"
            " where o.id = r.order_id and o.customer_id = %s and o.id = any(%s::int[])"
            " and r.status = 'pending' and r.chat_id is null returning r.id",
            (chat_id, customer_id, order_ids),
        ).fetchall()
    return [row[0] for row in rows]


def decision(refund_id):
    with psycopg.connect(settings.DATABASE_URL) as conn:
        order_id, amount, status, note = conn.execute(
            "select order_id, amount, status, manager_note from refunds where id = %s",
            (refund_id,),
        ).fetchone()
    if status == "paid":
        return f"Good news: a manager approved your refund of ₹{amount:,} for order {order_id}."
    if status == "rejected":
        return (
            f"A manager turned down your refund of ₹{amount:,} for order {order_id}."
            f" Their reason: {note}"
        )
    return None


def open_ticket(customer_id, summary):
    with psycopg.connect(settings.DATABASE_URL) as conn:
        conn.execute(
            "insert into tickets (customer_id, summary) values (%s, %s)", (customer_id, summary)
        )
