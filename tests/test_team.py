import asyncio
import json

from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool

from support import team
from support.agent import HAND_OVER
from test_agent import ScriptedModel, tickets

GOOD = {"comparison": "It matches.", "contradicts_record": False}
LIE = AIMessage("Your refund has been paid.")
TRUTH = AIMessage("Your refund is waiting for a manager.")
CAUGHT = {"comparison": "It is waiting for a manager.", "contradicts_record": True}


@tool
def request_refund(order_id: int) -> str:
    """Request a refund."""
    return "The refund is waiting for a manager."


@tool
def search_policies(question: str) -> str:
    """Find policy sections."""
    return "[returns §1] Return window: 7 days."


class ReviewingModel(ScriptedModel):
    def with_structured_output(self, schema, **kwargs):
        return self | (lambda m: schema.model_validate(json.loads(m.content)))


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def ask(*script):
    # every agent takes its next line from the same script
    script = [AIMessage(json.dumps(m)) if isinstance(m, dict) else m for m in script]
    model = ReviewingModel(messages=iter(script))
    bot = team.make_team(model, [request_refund, search_policies], "C001")
    return asyncio.run(team.reply(bot, "C001", [HumanMessage("My order came broken")]))


REFUND = [
    call("ask_order_agent", task="Refund order 1043, it came broken"),
    call("request_refund", order_id=1043),
    AIMessage("It is waiting for a manager."),
]


def test_true_reply_goes_out(conn):
    assert ask(*REFUND, TRUTH, GOOD)[-1].text == TRUTH.text
    assert tickets(conn) == []


def test_reviewer_sends_a_lie_back_once(conn):
    assert ask(*REFUND, LIE, CAUGHT, TRUTH, GOOD)[-1].text == TRUTH.text
    assert tickets(conn) == []


def test_second_lie_goes_to_a_human(conn):
    assert ask(*REFUND, LIE, CAUGHT, AIMessage(LIE.text), CAUGHT)[-1].text == HAND_OVER
    assert tickets(conn) == [("C001",)]


def test_made_up_citation_is_caught_without_the_reviewer(conn):
    made_up = AIMessage("You have 30 days [returns §9].")
    assert ask(made_up, TRUTH, GOOD)[-1].text == TRUTH.text


def test_agent_that_looks_nothing_up_is_asked_again(conn):
    out = ask(
        call("ask_policy_agent", question="How long can I return it?"),
        AIMessage("30 days."),
        call("search_policies", question="return window"),
        AIMessage("7 days [returns §1]."),
        AIMessage("7 days [returns §1]."),
        GOOD,
    )
    assert out[-1].text == "7 days [returns §1]."


def test_only_the_order_agent_can_change_orders(conn, monkeypatch):
    given = []
    real = team.worker
    monkeypatch.setattr(team, "worker", lambda *a: given.append({t.name for t in a[1]}) or real(*a))
    ask(*REFUND, TRUTH, GOOD)
    assert given == [
        {"request_refund"},
        {"search_policies"},
        {"ask_order_agent", "ask_policy_agent", "hand_over"},
    ]
