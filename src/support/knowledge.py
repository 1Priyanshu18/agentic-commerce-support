from functools import cache
from pathlib import Path

from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"


@cache
def embedder():
    return TextEmbedding(MODEL, cache_dir=str(Path.home() / ".cache/fastembed"))


@cache
def embed(texts):
    return [str(vector.tolist()) for vector in embedder().embed(texts)]


def word_search(conn, question, limit=10):
    # plainto_tsquery wants every word to match; a question needs any of them to
    return conn.execute(
        "select policy, section from policy_sections,"
        " cast(replace(plainto_tsquery('english', %s)::text, '&', '|') as tsquery) query"
        " where words @@ query order by ts_rank(words, query) desc, policy, section limit %s",
        (question, limit),
    ).fetchall()


def meaning_search(conn, question, limit=10):
    return conn.execute(
        "select policy, section from policy_sections"
        " order by embedding <=> %s::vector, policy, section limit %s",
        (embed((question,))[0], limit),
    ).fetchall()


def hybrid_search(conn, question, limit=4):
    """Best sections by word and by meaning, merged by their rank in each list."""
    scores = {}
    for found in (word_search(conn, question), meaning_search(conn, question)):
        for rank, section in enumerate(found, start=1):
            scores[section] = scores.get(section, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:limit]


def search_policies(conn, question):
    parts = []
    for policy, section in hybrid_search(conn, question):
        title, body = conn.execute(
            "select title, body from policy_sections where policy = %s and section = %s",
            (policy, section),
        ).fetchone()
        parts.append(f"[{policy} §{section}] {title}: {body}")
    return "\n\n".join(parts)


def get_product(conn, name):
    rows = conn.execute(
        "select name, price, returnable, warranty_months, description from products"
        " where name ilike '%%' || %s || '%%' order by id limit 3",
        (name.strip(),),
    ).fetchall()
    if not rows:
        return f"No product called {name}."
    return "\n\n".join(
        f"{name}: ₹{price:,}, {'returnable' if returnable else 'not returnable'},"
        f" {warranty} months warranty. {description}"
        for name, price, returnable, warranty, description in rows
    )
