import pytest

from support.knowledge import get_product, hybrid_search, search_policies


@pytest.mark.parametrize(
    "question, section",
    [
        ("How many days do I have to send something back?", ("returns", 1)),
        ("Why can't I return my earbuds?", ("returns", 2)),
        ("My parcel arrived smashed, what now?", ("damaged", 1)),
        ("Can I stop my order? It is already on the way", ("cancellations", 2)),
        ("When will the money reach my bank account?", ("refunds", 3)),
        ("Does a manager have to approve my refund?", ("refunds", 2)),
        ("I moved house, can you send it to my new place?", ("shipping", 3)),
        ("Can I pay when it arrives?", ("payments", 2)),
        ("Is water damage covered by the guarantee?", ("warranty", 2)),
        ("Can other people see my orders?", ("privacy", 2)),
    ],
)
def test_search_finds_the_right_section(conn, question, section):
    assert section in hybrid_search(conn, question)


def test_search_gives_sections_to_cite(conn):
    assert "[returns §1] Return window: You can return an item within 7 days" in search_policies(
        conn, "What is the return window?"
    )


def test_odd_questions_do_not_crash(conn):
    for question in ("", "the", "'; drop table orders; --", "a & b | !c"):
        assert len(hybrid_search(conn, question)) == 4


def test_get_product(conn):
    assert "₹4,500" in get_product(conn, "noise cancelling")
    assert get_product(conn, "toaster") == "No product called toaster."
