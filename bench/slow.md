# slow-stack adapter (`bench/slow.mjs`)

Runs slow-stack `dsh-mneme` native lexical retrieval (`createCorpusIndex` BM25 from `src/search/bm25.js`) against bench input.

- Source is loaded from `$SLOW_ROOT` at runtime (a local checkout of slow-stack/mneme); nothing is vendored.
- Mode: **exact** in-memory BM25 over doc `text`; query `vector`s are ignored (lexical only). No network, no credentials, no DB files written.
- `write_ms` = index build time; per-row `ms` = search only.

```sh
SLOW_ROOT=/path/to/dsh-mneme node bench/slow.mjs < input.json > out.json
```
Input: `{docs:[{id,text,vector}],queries:[{text,vector}]}` → Output: `{rows:[{ids:[top5],ms}],write_ms}`.
