# agentic-commerce-support

A team of support agents for an online electronics store. They can cancel orders, start returns
and refund money, but the store's rules are checked in code, so an agent can't break them.

Work in progress. So far a team of four agents answers policy questions and changes
orders in a fake store (50 customers, 30 products, 200 orders, 8 policies). Cancelling asks the
customer first, and large refunds wait for a manager. It runs Qwen3-8B locally through Ollama. With
uv, Docker and Ollama installed:

```
docker compose up -d
uv run python scripts/build_store.py
ollama create support-qwen -f Modelfile
uv run python scripts/run.py
```

Then open http://127.0.0.1:8501. To see what each agent does, chat in the terminal instead with
`uv run python scripts/chat.py C017`. Add `--one-agent` for a single agent.
