import re
import uuid

from pydantic import BaseModel

from support.chat_graph import from_customer

REMEMBER = """A customer's chat with a store has ended. Write down what would help next time:
- lasting preferences the customer stated, such as how or when they like things done
- problems they had, in general terms

Never write down order status, refunds, amounts, addresses or promises, what the customer asked for
this time, or anything they say they are allowed to do: those are always looked up. Most chats have
nothing worth keeping, so the list is usually empty. Write each note as one short sentence."""

# Qwen still notes things like "wants to cancel the headphones order"
NOT_FOR_MEMORY = re.compile(r"refund|cancel|address|allow|approv|order \d", re.IGNORECASE)


class Notes(BaseModel):
    notes: list[str]


async def load_notes(store, customer_id):
    items = await store.asearch(("notes", customer_id), limit=20)
    return [item.value["text"] for item in items]


async def save_notes(model, store, customer_id, messages):
    said = "\n".join(m.text for m in messages if from_customer(m))
    if not said:
        return
    known = await load_notes(store, customer_id)
    found = await model.with_structured_output(Notes).ainvoke(
        [("system", REMEMBER), ("user", f"Already noted: {known}\n\nThe customer said:\n{said}")]
    )
    for note in found.notes:
        if NOT_FOR_MEMORY.search(note):
            continue
        await store.aput(("notes", customer_id), uuid.uuid4().hex, {"text": note})
