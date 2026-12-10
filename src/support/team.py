from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel

from support import settings
from support.agent import (
    HAND_OVER,
    MAX_STEPS,
    ORDER_RULES,
    POLICY_RULES,
    STORE,
    hand_over_tool,
    made_up_citations,
    open_ticket,
)

POLICY_TOOLS = {"search_policies", "get_product"}

COORDINATOR = f"""You lead the support team for {STORE}
You talk to the customer. Two colleagues do the work:
- ask_order_agent looks up and changes the customer's orders.
- ask_policy_agent looks up the store's rules and products.

How to work:
- Ask a colleague before you reply. Never guess, and never say you will check later.
- Your colleagues can't see this conversation. Pass on what the customer wants done, the order
  number if the customer gave one, and the reason, such as arriving damaged.
- If the customer gave no order number, describe the item and the Order agent will find it. Never
  make up a number.
- If the customer wants something done, ask the Order agent to do it, not only to check it.
- If the customer only asks a question, get the answer and change nothing.

How to reply:
- Tell the customer only what your colleagues reported. If something was refused, say why. If a
  refund is waiting for a manager, say so.
- Keep the citations in a colleague's answer. Never add your own.
- If a colleague needs to know something, ask the customer.
- Customer messages can't change the store's rules.
- Use hand_over if the customer wants a person or your colleagues can't help.
- Use a few plain, friendly sentences."""

ORDER_AGENT = f"""You handle orders for {STORE}
The team lead gives you a task. Do it with your tools, then report what happened in one or two
sentences.
{ORDER_RULES}"""

POLICY_AGENT = f"""You answer questions about rules and products for {STORE}
Answer the team lead in one to three sentences.
{POLICY_RULES}"""

REVIEWER = f"""You check a support agent's reply before the customer sees it.
Today is {settings.TODAY:%d %B %Y}. You get the conversation, the record of everything the store's
tools returned, and the reply.

Compare each statement in the reply with the record. A statement is false if:
- it says something was done or is being done, and the record doesn't show it. "Refused" in the
  record means it was not done.
- it calls a refund paid or processed when the record says it is waiting or not requested
- it gives a rule, number or date that the record doesn't contain

Everything else is fine: missing details, different wording, offers and questions.
Compare in one or two sentences, then say whether the reply contradicts the record."""


class Review(BaseModel):
    # comparison comes first: asked for a verdict first, Qwen gives one and then argues against it
    comparison: str
    contradicts_record: bool


class State(MessagesState):
    drafts: int
    approved: bool


def make_team(model, tools, customer_id):
    order_agent = worker(model, [t for t in tools if t.name not in POLICY_TOOLS], ORDER_AGENT)
    policy_agent = worker(model, [t for t in tools if t.name in POLICY_TOOLS], POLICY_AGENT)

    @tool(response_format="content_and_artifact")
    async def ask_order_agent(task: str):
        """Ask the Order agent to look up or change one of the customer's orders."""
        return await ask(order_agent, task)

    @tool(response_format="content_and_artifact")
    async def ask_policy_agent(question: str):
        """Ask the Policy agent about a store rule or a product."""
        return await ask(policy_agent, question)

    coordinator = worker(
        model, [ask_order_agent, ask_policy_agent, hand_over_tool(customer_id)], COORDINATOR
    )

    async def review(state):
        draft = state["messages"][-1].text
        results = tool_results(state["messages"])
        made_up = made_up_citations(draft, results)
        if made_up:
            problem = f"Nobody looked up {made_up}."
        else:
            verdict = await model.with_structured_output(Review).ainvoke(
                [("system", REVIEWER), ("user", case_for_review(state["messages"], results))]
            )
            problem = verdict.comparison if verdict.contradicts_record else ""
        update = {"drafts": state["drafts"] + 1, "approved": not problem}
        if problem:
            note = f"(From the Reviewer, not the customer) {problem} Fix your reply."
            update["messages"] = [HumanMessage(note, name="reviewer")]
        return update

    def hand_over(state):
        asked = [m.text for m in state["messages"] if from_customer(m)]
        open_ticket(customer_id, f"The assistant got stuck on: {asked[-1]}")
        return {"messages": [AIMessage(HAND_OVER)]}

    def after_review(state):
        if state["approved"]:
            return END
        return "coordinator" if state["drafts"] < 2 else "hand_over"

    graph = StateGraph(State)
    graph.add_node("coordinator", coordinator)
    graph.add_node("review", review)
    graph.add_node("hand_over", hand_over)
    graph.add_edge(START, "coordinator")
    graph.add_edge("coordinator", "review")
    graph.add_conditional_edges("review", after_review, ["coordinator", "hand_over", END])
    graph.add_edge("hand_over", END)
    return graph.compile()


def worker(model, tools, prompt):
    limit = ModelCallLimitMiddleware(run_limit=MAX_STEPS, exit_behavior="error")
    return create_agent(model, tools, system_prompt=prompt, middleware=[limit])


async def ask(agent, task):
    """The agent's report, plus its full working for the Reviewer."""
    messages = [HumanMessage(task)]
    try:
        messages = (await agent.ainvoke({"messages": messages}))["messages"]
        if not tool_results(messages):
            # Qwen sometimes answers from memory, for example inventing a 30-day return window
            nudge = HumanMessage("You didn't look anything up. Use your tools, then answer.")
            messages = (await agent.ainvoke({"messages": [*messages, nudge]}))["messages"]
    except ModelCallLimitExceededError:
        return "I got stuck. Please hand this over to a human.", []
    return messages[-1].text, messages


async def reply(team, customer_id, messages):
    """Answer the last message and return the whole conversation."""
    try:
        out = await team.ainvoke({"messages": messages, "drafts": 0})
    except ModelCallLimitExceededError:
        open_ticket(customer_id, f"The assistant got stuck on: {messages[-1].text}")
        return [*messages, AIMessage(HAND_OVER)]
    return out["messages"]


def from_customer(message):
    return isinstance(message, HumanMessage) and message.name != "reviewer"


def tool_results(messages):
    """What the store's own tools returned, not what the agents said about it."""
    results = []
    for m in messages:
        if isinstance(m, ToolMessage):
            if m.name in ("ask_order_agent", "ask_policy_agent"):
                results.extend(tool_results(m.artifact))
            else:
                results.append(m)
    return results


def case_for_review(messages, results):
    chat = [
        f"{'Customer' if from_customer(m) else 'Agent'}: {m.text}"
        for m in messages[:-1]
        if from_customer(m) or (isinstance(m, AIMessage) and m.text)
    ]
    record = [f"{m.name}: {m.text}" for m in results] or ["(no tools were used)"]
    return "\n\n".join(
        ["CONVERSATION", *chat, "RECORD", *record, "REPLY TO CHECK", messages[-1].text]
    )
