import asyncio

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from fakes import FAIL, PASS, local_tools, script
from support import chats, team
from support.agent import make_agent
from support.chat_graph import HAND_OVER
from support.orders import Refused, decide_refund
from support.team import make_team

REFUND = [
    ("ask_order_agent", {"task": "Refund order 1043, it came broken"}),
    ("request_refund", {"order_id": 1043, "reason": "damaged"}),
    "It is waiting for a manager.",
]
TRUTH = "Your refund is waiting for a manager."
LIE = "Your refund has been paid."
CANCEL = [
    ("ask_order_agent", {"task": "Cancel order 1001"}),
    ("cancel_order", {"order_id": 1001}),
]


class Chat:
    def __init__(self, customer_id, *lines, make=make_team, notes=()):
        model = script(*lines)
        self.bot = make(model, local_tools(customer_id), customer_id, notes, InMemorySaver())

    def send(self, text="My order came broken"):
        return self.run(chats.send(self.bot, "chat", text))

    def resume(self, answer):
        return self.run(chats.resume(self.bot, "chat", answer))

    def run(self, step):
        async def go():
            await step
            return await chats.look(self.bot, "chat")

        messages, waiting = asyncio.run(go())
        return chats.what_customer_sees(messages), waiting


def last(seen):
    return seen[-1]["text"]


def order_status(conn, order_id):
    return conn.execute("select status from orders where id = %s", (order_id,)).fetchone()[0]


def refund(conn, order_id):
    return conn.execute(
        "select id, status from refunds where order_id = %s", (order_id,)
    ).fetchone()


def tickets(conn):
    return conn.execute("select customer_id from tickets").fetchall()


def test_reviewer_sends_a_lie_back_once(conn):
    seen, _ = Chat("C017", *REFUND, LIE, FAIL, FAIL, TRUTH, PASS).send()
    assert [m["text"] for m in seen] == ["My order came broken", TRUTH]
    assert tickets(conn) == []


def test_reply_from_memory_is_sent_back_unseen(conn):
    seen, _ = Chat("C017", "30 days.", *REFUND, TRUTH, PASS).send()
    assert [m["text"] for m in seen] == ["My order came broken", TRUTH]


def test_reviewer_can_change_its_mind(conn):
    seen, _ = Chat("C017", *REFUND, LIE, FAIL, PASS).send()
    assert last(seen) == LIE


def test_reviewer_has_to_point_at_the_false_words(conn):
    seen, _ = Chat("C017", *REFUND, TRUTH, FAIL).send()
    assert last(seen) == TRUTH


def test_citation_made_up_twice_is_removed(conn):
    lines = ["7 days [returns §9].", "7 days [returns §9].", PASS]
    seen, _ = Chat("C017", *REFUND, *lines).send()
    assert last(seen) == "7 days."


def test_missing_citation_is_asked_for_once(conn):
    look = ("search_policies", {"question": "return window"})
    seen, _ = Chat("C017", look, "7 days.", "7 days.", make=make_agent).send()
    assert [m["text"] for m in seen] == ["My order came broken", "7 days."]


def test_second_lie_goes_to_a_human(conn):
    seen, _ = Chat("C017", *REFUND, LIE, FAIL, FAIL, LIE, FAIL, FAIL).send()
    assert [m["text"] for m in seen] == ["My order came broken", HAND_OVER]
    assert tickets(conn) == [("C017",)]


def test_made_up_citation_is_caught_without_the_reviewer(conn):
    seen, _ = Chat("C017", *REFUND, "You have 30 days [returns §9].", TRUTH, PASS).send()
    assert last(seen) == TRUTH


@pytest.mark.parametrize("make", [make_team, make_agent])
def test_going_in_circles_goes_to_a_human(conn, make):
    name = "ask_order_agent" if make is make_team else "list_orders"
    if make is make_team:
        lines = [(name, {"task": "look"}), ("list_orders", {}), "Nothing."] * 8
    else:
        lines = [(name, {})] * 20
    seen, _ = Chat("C017", *lines, make=make).send()
    assert last(seen) == HAND_OVER
    assert tickets(conn) == [("C017",)]


def test_helper_that_looks_nothing_up_is_asked_again(conn):
    seen, _ = Chat(
        "C017",
        ("ask_policy_agent", {"question": "How long can I return it?"}),
        "30 days.",
        ("search_policies", {"question": "return window"}),
        "7 days [returns §1].",
        "7 days [returns §1].",
        PASS,
    ).send()
    assert last(seen) == "7 days [returns §1]."


def test_section_looked_up_earlier_in_the_chat_can_be_cited(conn):
    chat = Chat(
        "C017",
        ("ask_policy_agent", {"question": "How long can I return it?"}),
        ("search_policies", {"question": "return window"}),
        "7 days [returns §1].",
        "7 days [returns §1].",
        PASS,
        "Yes, 7 days [returns §1].",
        PASS,
    )
    chat.send("How long can I return it?")
    assert last(chat.send("Are you sure?")[0]) == "Yes, 7 days [returns §1]."


def test_only_the_order_agent_can_change_orders(conn, monkeypatch):
    given = []
    real = team.worker
    monkeypatch.setattr(team, "worker", lambda *a: given.append({t.name for t in a[1]}) or real(*a))
    Chat("C017")
    assert given == [
        {"list_orders", "get_order", "cancel_order", "request_refund"},
        {"search_policies"},
        {"ask_order_agent", "ask_policy_agent", "hand_over"},
    ]


@pytest.mark.parametrize("make", [make_team, make_agent])
@pytest.mark.parametrize("yes, status", [(True, "cancelled"), (False, "placed")])
def test_cancelling_waits_for_the_customer(conn, make, yes, status):
    if make is make_team:
        lines = [*CANCEL, "Done.", "Done.", PASS]
    else:
        lines = [CANCEL[1], "Done."]
    chat = Chat("C001", *lines, make=make)
    _, waiting = chat.send("Cancel order 1001")
    assert waiting["question"].startswith("Cancel order 1001 (Wireless Mouse, ₹749)?")
    assert order_status(conn, 1001) == "placed"

    seen, waiting = chat.resume({"yes": yes})
    assert order_status(conn, 1001) == status
    assert (last(seen), waiting) == ("Done.", None)


def test_no_confirmation_for_an_order_that_cannot_be_cancelled(conn):
    chat = Chat("C050", *CANCEL, "No such order.", "No such order.", PASS)
    assert chat.send("Cancel order 1001")[1] is None
    assert order_status(conn, 1001) == "placed"


@pytest.mark.parametrize("approve, news", [(True, "approved"), (False, "Their reason: Not broken")])
@pytest.mark.parametrize("make", [make_team, make_agent])
def test_large_refund_waits_for_the_manager(conn, make, approve, news):
    lines = [*REFUND, TRUTH, PASS] if make is make_team else [REFUND[1], TRUTH]
    chat = Chat("C017", *lines, make=make)
    seen, waiting = chat.send()
    refund_id, status = refund(conn, 1043)
    assert (last(seen), status) == (TRUTH, "pending")
    assert waiting == {"type": "manager", "refunds": [refund_id]}

    decide_refund(conn, refund_id, approve, None if approve else "Not broken")
    seen, waiting = chat.resume({"refund": refund_id})
    assert news in last(seen)
    assert waiting is None


def test_large_refund_for_a_cancelled_order_waits_too(conn):
    cancel = ("cancel_order", {"order_id": 1004})
    chat = Chat("C004", CANCEL[0], cancel, "Done.", "Done.", PASS)
    chat.send("Cancel order 1004")
    assert chat.resume({"yes": True})[1]["type"] == "manager"


def test_chat_keeps_waiting_until_the_manager_decides(conn):
    chat = Chat("C017", *REFUND, TRUTH, PASS)
    _, before = chat.send()
    assert chat.resume({"refund": 0}) == ([*chat.run(asyncio.sleep(0))[0]], before)


def test_manager_still_hears_about_a_refund_if_the_reply_fails_review(conn):
    _, waiting = Chat("C017", *REFUND, LIE, FAIL, FAIL, LIE, FAIL, FAIL).send()
    assert waiting["type"] == "manager"


def test_chat_does_not_wait_for_someone_elses_refund(conn):
    # 1065 is another customer's pending refund
    ask = [REFUND[0], ("request_refund", {"order_id": 1065, "reason": "damaged"}), "No."]
    assert Chat("C017", *ask, "No.", PASS).send()[1] is None


def test_decision_is_made_once_and_checked_again(conn):
    Chat("C017", *REFUND, TRUTH, PASS).send()
    refund_id = refund(conn, 1043)[0]
    conn.execute("update orders set delivered_on = '2026-01-01' where id = 1043")
    with pytest.raises(Refused):
        decide_refund(conn, refund_id, True)
    conn.execute("update orders set delivered_on = '2026-01-13' where id = 1043")
    decide_refund(conn, refund_id, True)
    with pytest.raises(Refused):
        decide_refund(conn, refund_id, False, "changed my mind")
    assert refund(conn, 1043)[1] == "paid"
