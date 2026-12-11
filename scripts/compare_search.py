"""How often each search finds the right policy section: uv run python scripts/compare_search.py"""

import csv

import psycopg

from support import settings
from support.knowledge import hybrid_search, meaning_search, word_search

with open("evals/search.csv", encoding="utf-8") as f:
    questions = list(csv.DictReader(f))

with psycopg.connect(settings.DATABASE_URL) as conn:
    for search in (word_search, meaning_search, hybrid_search):
        top = first = 0
        missed = []
        for q in questions:
            policy, section = q["section"].split()
            found = [(p, int(s)) for p, s in search(conn, q["question"], limit=4)]
            right = (policy, int(section))
            first += found[:1] == [right]
            top += right in found
            if right not in found:
                missed.append(q["question"])
        print(f"{search.__name__}: {first}/20 first, {top}/20 in the top 4")
        for question in missed:
            print(f"    missed: {question}")
