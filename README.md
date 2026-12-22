# Mneme · temporal memory for agents

A relevant memory can still be wrong. Mneme lets a caller replace a fact by a stable key, rather than guessing which similar sentence it supersedes. Python / ChromaDB.

## Try a correction locally

From a clone on macOS or Linux, with Python 3.11:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m mneme.local --db .demo set --key atlas.office 'The Atlas office is in Oslo'
python -m mneme.local --db .demo set --key atlas.office 'The Atlas office is in Lima'
python -m mneme.local --db .demo find 'Atlas office'
```

Expect Lima, not Oslo. Use a fresh directory and a different key for each independent fact. Supersession is not physical erasure. Keep the database private. The demo uses signed character trigrams, not semantic embeddings. Do not mix encoders in one database. The underlying store has optional model integrations; use `mneme.local.open_store` for the offline demo, not the default constructor.

```mermaid
flowchart LR
  A[Fact + optional key] --> B[Validation and noise filter]
  B --> C[(ChromaDB)]
  B --> D[Supersede previous keyed value]
  D --> C
  Q[Query] --> E[Key, lexical and vector candidates]
  C --> E --> F[Validity filtering and ranking] --> G[Top k]
```

## Checked corrections

`db.correct_turn(key, turn, verify=None)` checks one caller-selected key and a numeric change against the current record. It returns the replacement or `None`. An optional `verify(turn, key, value)` callback can veto the write. Use `mneme.local.open_store` for offline operation. This is a conservative heuristic, not a general intent classifier. For standalone quantity conversion, `mneme.quantity.reconcile("30 books", "12권")` returns `"30권"`.

## Can retrieval alone resolve updates?

In this small fixture, **no**. All four unkeyed configurations returned the obsolete port in the top three for 12/12 update queries. Supplying explicit port keys to Mneme at write time reduced this to 0/12 while retaining the new value in 12/12. This separate intervention uses extra information; it is not automatic contradiction detection.

| Offline configuration | R@1 | R@3 | R@5 | MRR@5 | p50 / p95 ms | Build or write ms |
|---|---:|---:|---:|---:|---:|---:|
| NumPy vector scan | .75 | .9167 | .9167 | .8264 | .008 / .010 | .26 |
| Mneme unkeyed | .75 | 1 | 1 | .875 | 4.04 / 4.58 | 3754 |
| Mem0 local vector | .75 | .9167 | .9167 | .8229 | .62 / .85 | 32.3 |
| slow-stack BM25 only | .50 | 1 | 1 | .75 | .015 / .034 | .33 |

[Ranked IDs and measurements](bench/results.json) · [Generator and scoring](bench/run.py)

72 synthetic records, 48 single-answer questions (12 names × update, relation, Korean lookup and paraphrase). Recall is the fraction containing the gold ID; reciprocal rank is zero beyond five. `stale3` and `related_decoy3` count designated decoys on their own 12-question subsets; `clean3` requires new without old. All four had zero related decoys, so that probe does not discriminate. Regular templates and tiny sample size limit generalization.

Single local run, nearest-rank percentiles. Three vector paths use the same 256-dimensional hash function; Mneme hashes queries online, others use prepared vectors. Persistent writes vs in-memory indexing are **not** comparable throughput tests. Mem0 uses infer=False, no spaCy or BM25 extras; slow-stack uses its lexical module only. No paid inference calls; electricity, hardware and production token costs not measured. Not a ranking of complete products.

## Reproduce

```sh
python -m unittest test_public
python -m bench.run
# Optional external adapters: Node 24, Git, uv
uv venv --python 3.11 .venv-mem
uv pip install --python .venv-mem/bin/python mem0ai==2.2.1
git clone https://github.com/slow-stack/mneme.git .local/slow
git -C .local/slow checkout 986a6d425e4ee237d38016281e79022a3c9fed7c
MEM_PY=.venv-mem/bin/python SLOW_ROOT=.local/slow/dsh-mneme python -m bench.run --all --out /tmp/mneme-results.json
```

Measured with ChromaDB 1.5.9. CI covers the local paths only. No personal memories, host plugin or private evaluation corpus are required.
