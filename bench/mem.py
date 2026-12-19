"""Mem0 OSS adapter (infer=False, supplied embeddings, local embedded Qdrant).
stdin:  {"docs":[{id,text,vector}], "queries":[{text,vector}]}
stdout: {"rows":[{"ids":[top5 doc ids],"ms":float}], "write_ms":float}
Run: /tmp/memenv/bin/python bench/mem.py < in.json
"""
import os, sys, json, time, tempfile, shutil

os.environ["MEM0_TELEMETRY"] = "False"
os.environ.setdefault("OPENAI_API_KEY", "sk-unused-no-calls")  # LLM never invoked (infer=False)

from mem0 import Memory  # noqa: E402


class SuppliedEmbedder:
    """Returns pre-computed vectors; raises on unknown text so no API call can happen."""
    def __init__(self):
        self.table = {}
    def embed(self, text, memory_action=None):
        return self.table[text]


def main():
    data = json.load(sys.stdin)
    docs, queries = data["docs"], data["queries"]
    dim = len(docs[0]["vector"])
    tmp = tempfile.mkdtemp(prefix="mem0bench_")
    try:
        m = Memory.from_config({
            "vector_store": {"provider": "qdrant", "config": {
                "collection_name": "bench", "path": os.path.join(tmp, "q"),
                "embedding_model_dims": dim, "on_disk": False}},
            "embedder": {"provider": "openai", "config": {"embedding_dims": dim}},
            "history_db_path": os.path.join(tmp, "hist.db"),
        })
        emb = SuppliedEmbedder()
        m.embedding_model = emb
        for d in docs:
            emb.table[d["text"]] = d["vector"]
        for q in queries:
            emb.table[q["text"]] = q["vector"]

        t0 = time.perf_counter()
        for d in docs:
            m.add([{"role": "user", "content": d["text"]}], user_id="bench",
                  infer=False, metadata={"doc_id": str(d["id"])})
        write_ms = (time.perf_counter() - t0) * 1000

        rows = []
        for q in queries:
            t = time.perf_counter()
            try:
                res = m.search(q["text"], filters={"user_id": "bench"}, top_k=5, threshold=0.0)
            except TypeError:
                res = m.search(q["text"], user_id="bench", limit=5)
            ms = (time.perf_counter() - t) * 1000
            items = res["results"] if isinstance(res, dict) else res
            rows.append({"ids": [str(r["metadata"]["doc_id"]) for r in items[:5]], "ms": ms})
        print(json.dumps({"rows": rows, "write_ms": write_ms}))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
