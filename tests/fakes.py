"""A scripted model and in-process store tools, so agents can be tested without Qwen."""

import json
from typing import Literal

import psycopg
from langchain.messages import AIMessage
from langchain.tools import tool
from langchain_core.language_models import GenericFakeChatModel

from support import knowledge, orders, settings

PASS = {"comparison": "It matches.", "false_words": "", "contradicts_record": False}
FAIL = {
    "comparison": "It is waiting for a manager.",
    "false_words": "has been paid",
    "contradicts_record": True,
}


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return self | (lambda m: schema.model_validate_json(m.content))


def script(*lines):
    """Every agent takes its next line from the same script."""
    messages = []
    for i, line in enumerate(lines):
        if isinstance(line, tuple):
            name, args = line
            line = AIMessage("", tool_calls=[{"name": name, "args": args, "id": str(i)}])
        elif isinstance(line, dict):
            line = AIMessage(json.dumps(line))
        else:
            line = AIMessage(line)
        messages.append(line)
    return ScriptedModel(messages=iter(messages))


def local_tools(customer_id):
    def perform(action, order_id=None, **details):
        with psycopg.connect(settings.DATABASE_URL) as conn:
            return orders.perform(conn, customer_id, action, order_id, **details)

    @tool
    def list_orders() -> str:
        """List orders."""
        return perform(orders.list_orders)

    @tool
    def get_order(order_id: int) -> str:
        """Look up an order."""
        return perform(orders.get_order, order_id)

    @tool
    def cancel_order(order_id: int) -> str:
        """Cancel an order."""
        return perform(orders.cancel_order, order_id)

    @tool
    def request_refund(order_id: int, reason: Literal["cancelled", "damaged"]) -> str:
        """Refund an order."""
        return perform(orders.request_refund, order_id, reason=reason)

    @tool
    def search_policies(question: str) -> str:
        """Find policy sections."""
        with psycopg.connect(settings.DATABASE_URL) as conn:
            return knowledge.search_policies(conn, question)

    return [list_orders, get_order, cancel_order, request_refund, search_policies]
