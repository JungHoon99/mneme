"""Synthetic retrieval challenge. No answers or keys passed to any engine."""

import json, os, subprocess, tempfile, argparse
from math import ceil, isfinite
from statistics import mean
from time import perf_counter as clock
from mneme.local import open_store, vector


def corpus():
    docs, queries, labels = [], [], []

    def doc(text):
        key = f"d{len(docs)}"
        docs.append(dict(id=key, text=text, vector=vector(text)))
        return key

    def ask(text, gold, kind, bad=None):
        queries.append(dict(text=text, vector=vector(text)))
        labels.append((gold, kind, bad))

    for i, name in enumerate(
        "Atlas Birch Coral Dawn Elm Flint Grove Harbor Iris Jade Kite Luna".split()
    ):
        old = doc(f"{name} production database port was {5100 + i} before migration.")
        new = doc(
            f"{name} production database port changed to {7100 + i} after migration."
        )
        other = doc(f"{name} operates the backup service for team T{i}.")
        lead = doc(f"{name} primary maintainer is engineer E{i}.")
        ko = doc(f"{name} 서비스의 기본 배포 지역은 zone-{i}으로 지정되어 있다.")
        doc(f"{name} staging database port is {8100 + i}.")
        ask(f"{name} production database port now", new, "update", old)
        ask(f"{name} primary maintainer", lead, "relation", other)
        ask(f"{name} 배포 지역", ko, "ko")
        ask(f"Who maintains {name}?", lead, "paraphrase")
    return dict(docs=docs, queries=queries), labels


def score(rows, labels):
    if len(rows) != len(labels):
        raise ValueError("query count")
    ranks = []
    errors = {"update": [], "relation": []}
    correct = []
    times = []
    for r, (gold, kind, bad) in zip(rows, labels):
        ids = r["ids"]
        if (
            len(ids) > 5
            or len(set(ids)) != len(ids)
            or not isfinite(r["ms"])
            or r["ms"] < 0
        ):
            raise ValueError(r)
        times.append(r["ms"])
        ranks.append(ids.index(gold) + 1 if gold in ids else 99)
        if bad:
            errors[kind].append(bad in ids[:3])
            if kind == "update":
                correct.append(gold in ids[:3] and bad not in ids[:3])
    times.sort()
    return {
        k: round(v, 4)
        for k, v in dict(
            **{f"r{k}": mean(r <= k for r in ranks) for k in (1, 3, 5)},
            mrr5=mean(1 / r if r <= 5 else 0 for r in ranks),
            stale3=mean(errors["update"]),
            clean3=mean(correct),
            related_decoy3=mean(errors["relation"]),
            p50=times[ceil(0.5 * len(times)) - 1],
            p95=times[ceil(0.95 * len(times)) - 1],
        ).items()
    }


def local(data, hybrid, keyed=False) -> dict:
    import numpy as np

    with tempfile.TemporaryDirectory() as path:
        docs = data["docs"]
        ids = {d["text"]: d["id"] for d in docs}
        if hybrid:
            db = open_store(path)
        start = clock()
        if hybrid:
            for d in docs:
                text = d["text"]
                key = (
                    text.split()[0].lower() + ".port"
                    if keyed and "production database port" in text
                    else ""
                )
                db.save(
                    text,
                    embedding=d["vector"],
                    memory_key=key,
                    value=text if key else "",
                    deduplicate=False,
                )
        else:
            matrix = np.array([d["vector"] for d in docs])
        write_ms = (clock() - start) * 1000
        rows = []
        for q in data["queries"]:
            start = clock()
            if hybrid:
                hits = [ids[m.content] for m, _ in db.search(q["text"], n_results=5)]
            else:
                hits = [
                    docs[i]["id"]
                    for i in np.argsort(-(matrix @ q["vector"]), kind="stable")[:5]
                ]
            rows.append(dict(ids=hits, ms=(clock() - start) * 1000))
        if hybrid:
            db.client.close()
        return dict(rows=rows, write_ms=write_ms)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--out")
    args = p.parse_args()
    data, labels = corpus()
    results = {}
    jobs: dict[str, list[str] | None] = {
        "vector": None,
        "mneme": None,
        "keyed_demo": None,
    }
    if args.all:
        jobs.update(
            mem0=[os.environ["MEM_PY"], "bench/mem.py"], slow=["node", "bench/slow.mjs"]
        )
    for name, command in jobs.items():
        result = (
            json.loads(
                subprocess.check_output(
                    command, input=json.dumps(data), text=True, timeout=180
                )
            )
            if command
            else local(data, name != "vector", name == "keyed_demo")
        )
        allowed = {d["id"] for d in data["docs"]}
        if not all(set(r["ids"]) <= allowed for r in result["rows"]):
            raise ValueError("unknown id")
        summary = score(result["rows"], labels)
        summary["write_ms"] = round(result["write_ms"], 3)
        print(name, summary, flush=True)
        results[name] = dict(summary=summary, hits=[r["ids"] for r in result["rows"]])
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
