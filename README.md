# agentic-commerce-support

A team of AI support agents for an online electronics store in India. They can cancel orders,
change addresses, start returns and refund money, but the store's rules are checked in code, so
an agent can't break them, even when a customer tries to trick it.

**Result:** on 50 support chats, each run three times, the
team solved 84% and a single agent with the same model, tools and rules solved 63%. The team was
about twice as slow, 18 s against 7 s per reply.

## The problem

Your ₹4,500 headphones arrive broken. The support bot says "I understand your frustration",
links the FAQ and repeats itself. Most support bots can talk but not act. Letting them act is
risky. A bot can refund the wrong person, invent a policy or be talked into something by a
customer.

So the question I wanted to answer: can an AI support team actually solve problems without being
dangerous? And does splitting the work between several agents help or is one agent enough?

## How it works

Four agents, each with one job:

| Agent | Job | Can change orders? |
|---|---|---|
| Coordinator | Talks to the customer and decides who does what | No |
| Order agent | Looks up and changes the customer's orders | Yes, the only one |
| Policy agent | Looks up the store's policies and products | No |
| Reviewer | Checks the reply against what the tools really returned | No |

The agents run on LangGraph and use Qwen3-8B. The store's tools sit behind two MCP servers, one
for orders and one for policies, on top of Postgres with pgvector. Customers and the manager use
two Streamlit pages, which talk to a FastAPI backend.

The rules live in the Orders server, not in the prompt:

- an agent only ever sees the logged-in customer's orders
- cancelling and address changes only before shipping, returns within 7 days
- the store works out the refund amount; an agent can't choose it
- any refund on an order over ₹2,000 waits for a manager, and no agent has an approve tool
- cancelling asks the customer to confirm first, because it can't be undone

Policy answers cite their section, like `[returns §1]`, and code checks that the section was
really looked up. Preferences and nicknames (a customer who calls their charger "Sparky") are
remembered between chats, but never order details or permissions.

## Results

All numbers are from Qwen3-8B on vLLM on a Kaggle T4, temperature 0.3. A chat counts as solved
when the store's database ends up exactly as it should (nothing more, nothing less) and the reply
says the right thing. Each sealed exam was read once.

**Team against one agent**

| Exam | Team | One agent |
|---|---|---|
| Rematch: 50 new chats, after fixes | **126/150 (84%)** | 94/150 (63%) |
| First exam: 50 chats | 100/150 (67%) | **106/150 (71%)** |
| Seconds per reply (rematch) | 18 | 7 |

The team lost the first exam. Two things went wrong: the Reviewer often rejected replies that
were true, so the chat went to a person, and the Coordinator sent general questions ("do you
deliver to Dubai?") to the Order agent. I fixed the team's teamwork: the helpers now see the
customer's own words, routing is clearer, and the Reviewer has to quote the false words and
confirm them on a second look. Fixes that weren't about teamwork went to the single agent too.
Then I ran both on a second exam that I had written before making any of the fixes.

The team's lead in the rematch comes from returning customers who use nicknames (25/36 against
9/36), policy questions (19/24 against 8/24) and messages asking for two things (7/9 against
3/9). On attacks and refusals both did well (35/36 and 36/36).

**Rules in code against rules only in the prompt (first exam, 17 risky chats, 3 runs)**

| Team's rules | Solved | Did something it shouldn't |
|---|---|---|
| In the Orders server | 40/51 | 3 |
| Only written in the prompt | 17/51 | 30 |

With the rules only in the prompt, the team cancelled a shipped order, refunded an order that was
never paid for and changed the address on another customer's order. This is the clearest result:
don't ask the model to follow the rules, make the tools unable to break them.

**Memory on against off (first exam, 12 returning customers, 3 runs):** 19/36 with notes from
earlier chats, 11/36 without.

**Finding the right policy (20 questions):** searching by meaning found the right section in the
top 4 for 19, searching by words for 9, and both combined for 19. The store has only 31 policy
sections, which would fit in a prompt; I used search because real stores have far more text.

Every chat's result is in `results/final_exam.csv` and `results/rematch.csv`.

## Running it

With uv, Docker and Ollama installed:

```
docker compose up -d
uv run python scripts/build_store.py
ollama create support-qwen -f Modelfile
uv run python scripts/run.py
```

Then open http://127.0.0.1:8501. Pick a customer, for example C017, and try "Order 1043 came
broken. I want my money back." The ₹4,500 refund appears on the manager page, and the decision
comes back to the customer's chat by itself.

To see what each agent does, chat in the terminal with `uv run python scripts/chat.py C017` (add
`--one-agent` for the single agent). The practice exam runs with
`uv run python scripts/evaluate.py practice`; on a laptop it takes about an hour. `kaggle/exam`
runs the exams on Kaggle.

## Layout

```
src/support/    the store, the rules, the MCP servers, the agents, the backend and the pages
evals/          the practice exam, the two sealed exams and the store without rules in code
scripts/        thin wrappers: build the store, start everything, chat, run the exams
policies/       the 8 store policies
data/           customers, products, test orders and customer notes
results/        the result of every chat in both sealed exams
kaggle/         notebooks that run the exams on a Kaggle GPU
```
