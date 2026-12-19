#!/usr/bin/env node
// slow-stack (dsh-mneme) adapter: native BM25 lexical retrieval, exact (in-memory, no ANN).
// Loads source from $SLOW_ROOT at runtime; nothing vendored. Offline, no credentials.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { join } from "node:path";
const root = process.env.SLOW_ROOT;
if (!root) { console.error("SLOW_ROOT not set"); process.exit(2); }
const { createCorpusIndex } = await import(pathToFileURL(join(root, "src/search/bm25.js")).href);
const input = JSON.parse(readFileSync(0, "utf8"));
const t0 = performance.now();
const idx = createCorpusIndex();
for (const d of input.docs) idx.upsert({ id: String(d.id), title: "", content: d.text });
const write_ms = performance.now() - t0;
const rows = input.queries.map((q) => {
  const s = performance.now();
  const hits = idx.search(q.text, { limit: 5 });
  const ms = performance.now() - s;
  return { ids: hits.slice(0, 5).map((h) => String(h.id)), ms };
});
process.stdout.write(JSON.stringify({ rows, write_ms }));
