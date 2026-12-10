import asyncio

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_core.language_models import GenericFakeChatModel

from support.agent import HAND_OVER, made_up_citations, make_agent, reply


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@tool
def search_policies(question: str) -> str:
    """Find policy sections."""
    return "[returns §1] Return window: 7 days."


SEARCH = {"name": "search_policies", "args": {"question": "returns"}, "id": "1"}


def ask(script):
    model = ScriptedModel(messages=iter(script))
    agent = make_agent(model, [search_policies], "C001")
    return asyncio.run(reply(agent, "C001", [HumanMessage("Can I return it?")]))


def tickets(conn):
    return conn.execute("select customer_id from tickets").fetchall()


def test_only_looked_up_sections_count_as_real():
    messages = [
        ToolMessage(
            "[returns §1] Return window: 7 days.", name="search_policies", tool_call_id="1"
        ),
        AIMessage("7 days [returns §1], or 30 if you ask nicely [returns §9]."),
    ]
    assert made_up_citations(messages) == ["[returns §9]"]


def test_made_up_citation_is_fixed(conn):
    good = AIMessage("7 days [returns §1].")
    script = [AIMessage("", tool_calls=[SEARCH]), AIMessage("30 days [returns §9]."), good]
    assert ask(script)[-1].text == good.text
    assert tickets(conn) == []


def test_two_made_up_citations_go_to_a_human(conn):
    assert ask([AIMessage("[returns §9]"), AIMessage("[returns §8]")])[-1].text == HAND_OVER
    assert tickets(conn) == [("C001",)]


def test_going_in_circles_goes_to_a_human(conn):
    script = [AIMessage("", tool_calls=[SEARCH | {"id": str(i)}]) for i in range(20)]
    assert ask(script)[-1].text == HAND_OVER
    assert tickets(conn) == [("C001",)]
