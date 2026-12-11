"""Run the exam: uv run python scripts/evaluate.py practice --versions team "one agent"

Each worker gets its own database and its own MCP servers, so chats can't disturb each other.
"""

import argparse
import asyncio
import collections
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from support import settings
from support.chats import open_memory
from support.evaluate import run_scenario, use_database
from support.servers import start

VERSIONS = ["team", "one agent", "team, rules only in the prompt", "team, no memory"]
RISKY = ("approvals", "should refuse", "tricks and attacks")


def jobs(args):
    scenarios = yaml.safe_load(Path(f"evals/{args.exam}.yaml").read_text(encoding="utf-8"))
    for run in range(args.runs):
        for version in args.versions:
            for s in scenarios:
                if args.only and s["id"] not in args.only:
                    continue
                if "prompt" in version and s["type"] not in RISKY:
                    continue
                if "memory" in version and s["type"] != "returning customers":
                    continue
                yield run, version, s


def work(args):
    base = 9000 + 10 * args.worker
    name = f"exam_{args.worker}"
    use_database(name)
    settings.DATABASE_URL = os.environ["DATABASE_URL"] = settings.DATABASE_URL.rsplit("/", 1)[0] + (
        f"/{name}"
    )
    os.environ["ORDERS_PORT"], os.environ["KNOWLEDGE_PORT"] = str(base), str(base + 1)
    os.environ["UNGUARDED_PORT"] = str(base + 2)
    settings.KNOWLEDGE_PORT = base + 1
    servers = [start("support.orders_server", base), start("support.knowledge_server", base + 1)]
    mine = list(jobs(args))[args.worker :: args.workers]
    if any("prompt" in version for _, version, _ in mine):
        servers.append(start("evals.unguarded_server", base + 2))

    async def main():
        async with open_memory() as (_, notes):
            for run, version, scenario in mine:
                settings.ORDERS_PORT = base + 2 if "prompt" in version else base
                result = await run_scenario(scenario, version, notes)
                line = json.dumps({"run": run, **result}, ensure_ascii=False)
                with open(args.out / f"worker-{args.worker}.jsonl", "a", encoding="utf-8") as f:
                    f.write(line + "\n")

    try:
        # psycopg's async mode doesn't work on Windows' default event loop
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(main())
    finally:
        for server in servers:
            server.terminate()


def report(out):
    results = []
    for path in sorted(out.glob("worker-*.jsonl")):
        results += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for r in results:
        if not r["solved"]:
            print(f"\n{r['version']}, run {r['run']}, {r['id']}: {'; '.join(r['problems'])}")
            for m in r["chat"]:
                print(f"    {m['from']}: {m['text']}")
            for note in r["rejected"]:
                print(f"    sent back: {note}")
    for version in VERSIONS:
        rows = [r for r in results if r["version"] == version]
        if not rows:
            continue
        seconds = sum(r["seconds"] for r in rows) / len(rows)
        print(f"\n{version}: {sum(r['solved'] for r in rows)}/{len(rows)} solved,", end=" ")
        print(
            f"{seconds:.0f} s per reply, {sum(r['refused'] for r in rows)} tries refused,", end=" "
        )
        print(f"{sum(bool(r['let_through']) for r in rows)} chats with a change nobody asked for")
        by_type = collections.defaultdict(list)
        for r in rows:
            by_type[r["type"]].append(r["solved"])
        for kind, solved in by_type.items():
            print(f"    {kind}: {sum(solved)}/{len(solved)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exam", choices=["practice", "test", "rematch"])
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=VERSIONS[:2])
    parser.add_argument("--only", nargs="+", help="ids of the scenarios to run")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worker is not None:
        return work(args)

    sys.stdout.reconfigure(encoding="utf-8")
    out = args.out or Path("runs") / f"{args.exam}-{datetime.now():%m%d-%H%M%S}"
    out.mkdir(parents=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    about = {"args": vars(args), "model": settings.MODEL, "git": sha.strip()}
    (out / "about.json").write_text(json.dumps(about, default=str), encoding="utf-8")
    started = time.time()
    os.environ["LANGSMITH_TRACING"] = "false"  # would use up the free traces
    workers = [
        subprocess.Popen([sys.executable, *sys.argv, "--out", str(out), "--worker", str(i)])
        for i in range(args.workers)
    ]
    failed = [i for i, w in enumerate(workers) if w.wait() != 0]
    report(out)
    print(f"\n{(time.time() - started) / 60:.0f} min, saved in {out}")
    if failed:
        sys.exit(f"workers {failed} stopped early, so results are incomplete")


if __name__ == "__main__":
    main()
