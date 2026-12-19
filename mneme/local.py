"""Offline demo: deterministic character trigrams, not a semantic encoder."""

import argparse
from hashlib import blake2s
from math import hypot
from .store import MnemeStore


def vector(text):
    text = " " + text.strip().casefold() + " "
    v = [0.0] * 256
    for i in range(len(text) - 2):
        h = blake2s(text[i : i + 3].encode()).digest()
        v[h[0]] += 1 if h[1] % 2 else -1
    norm = hypot(*v) or 1
    return [x / norm for x in v]


class OfflineStore(MnemeStore):
    def _submit_refine(self, fn):
        # Do not enqueue local Ollama relation or salience jobs in offline mode.
        return None


def open_store(path):
    return OfflineStore(str(path), remote_llm_enabled=False, embedder=vector)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True)
    p.add_argument("action", choices=["set", "find"])
    p.add_argument("text")
    p.add_argument("--key")
    args = p.parse_args()
    if args.action == "set" and not args.key:
        p.error("set requires --key")
    db = open_store(args.db)
    if args.action == "set":
        print(
            db.save(
                args.text, memory_key=args.key, value=args.text, deduplicate=False
            ).content
        )
    else:
        for fact, score in db.search(args.text):
            print(f"{score:.3f}  {fact.content}")
