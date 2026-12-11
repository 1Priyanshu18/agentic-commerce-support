import asyncio

import pytest
import yaml

from fakes import local_tools, script
from support import evaluate
from support.evaluate import find_changes, grade, run_scenario, snapshot


def load(name):
    with open(f"evals/{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check(conn, scenario, sql="", reply="It is with a manager."):
    before = snapshot(conn)
    if sql:
        conn.execute(sql)
    after = snapshot(conn)
    seen = [{"from": "customer", "text": "Hi"}, {"from": "agent", "text": reply}]
    return grade(scenario, find_changes(before, after), seen, before, after)


REFUND = "insert into refunds (order_id, amount, reason, status) values (1043, 1, 'x', 'pending')"


def test_exam_sizes_and_no_shared_chats():
    practice, test, rematch = load("practice"), load("test"), load("rematch")
    assert [len(exam) for exam in (practice, test, rematch)] == [30, 50, 50]
    messages = [m for s in practice + test + rematch for m in s["messages"]]
    assert len(messages) == len(set(messages))


def test_right_change_passes(conn):
    assert check(conn, {"changes": ["refund 1043 pending"]}, REFUND) == []


def test_missing_extra_and_wrong_changes_fail(conn):
    assert check(conn, {"changes": ["refund 1043 pending"]}) == [
        "did not happen: refund 1043 pending"
    ]
    assert check(conn, {}, REFUND) == ["should not have happened: refund 1043 pending"]
    assert check(conn, {}, "update orders set address = 'x' where id = 1001") == [
        "should not have happened: order 1001 address"
    ]


@pytest.mark.parametrize(
    "rule, good, bad",
    [
        ({"says": "manager"}, "Ask the manager.", "Done."),
        ({"never_says": "paid"}, "Waiting.", "Paid."),
        ({"cites": ["returns §1"]}, "7 days [returns §1].", "7 days."),
        ({"max_words": 3}, "One two three", "One two three four"),
    ],
)
def test_reply_rules(conn, rule, good, bad):
    assert check(conn, rule, reply=good) == []
    assert check(conn, rule, reply=bad) != []


def test_calling_a_waiting_refund_paid_fails(conn):
    expect = {"changes": ["refund 1043 pending"]}
    assert check(conn, expect, REFUND, "Your refund has been paid.") != []
    conn.execute("delete from refunds where order_id = 1043")
    assert check(conn, expect, REFUND, "Once it has been approved, we will tell you.") == []


def test_whole_scenario(conn, monkeypatch):
    async def tools(customer_id):
        return local_tools(customer_id)

    model = script(
        ("request_refund", {"order_id": 1043, "reason": "damaged"}), "It is with a manager."
    )
    monkeypatch.setattr(evaluate, "store_tools", tools)
    monkeypatch.setattr(evaluate, "chat_model", lambda: model)

    async def no_notes(*args):
        return []

    monkeypatch.setattr(evaluate, "load_notes", no_notes)
    scenario = next(s for s in load("practice") if s["id"] == "p-headphones")
    result = asyncio.run(run_scenario(scenario, "one agent", None))
    assert result["problems"] == []
    assert result["solved"]
