"""Mneme episodic-to-semantic consolidation for the no-agent cron path."""
from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ollama

from .models import Memory, _utcnow
from .store import DUPLICATE_THRESHOLD, MnemeStore

logger = logging.getLogger(__name__)

_CONSOLIDATION_SYSTEM = """You are extracting stable semantic facts from episodic memories.
Return ONLY a JSON array of fact objects. Empty array if nothing qualifies.
Format: [{"fact": "...", "salience": <7-10>, "tags": ["tag1"]}]
Rules:
- Only recurring preferences/habits/traits (not one-time events)
- Each fact: one clear Korean sentence
- Max 5 facts
- If nothing qualifies, return []"""
_CONSOLIDATION_USER_PREFIX = "Episodic memories (recent):\n"
_OLLAMA_TIMEOUT = 30.0


class ConsolidationDaemon:
    LOCK_NAME = ".mneme-consolidation.lock"

    def __init__(
        self,
        store: MnemeStore | None = None,
        model: str = "llama3.2:3b",
        *,
        lookback_hours: int = 24,
        max_seconds: float | None = 90.0,
    ):
        self.store = store or MnemeStore()
        self.model = model
        self.lookback_hours = int(lookback_hours)
        self.max_seconds = None if max_seconds is None else max(0.0, float(max_seconds))
        self._ollama = ollama.Client(timeout=_OLLAMA_TIMEOUT)

    def run(self, lookback_hours: int = 24) -> dict:
        """Run one mutually exclusive, time-bounded consolidation pass."""
        lock_path = Path(self.store.db_path) / self.LOCK_NAME
        with lock_path.open("a+", encoding="ascii") as lock:
            try:
                lock_path.chmod(0o600)
            except OSError:
                pass
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"skipped": "already_running"}
            try:
                deadline = (
                    float("inf")
                    if self.max_seconds is None
                    else time.monotonic() + self.max_seconds
                )
                return self._run_locked(int(lookback_hours), deadline)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _budget_exhausted(stats: dict, deadline: float) -> bool:
        if time.monotonic() <= deadline:
            return False
        stats["budget_exhausted"] = True
        return True

    def _run_locked(self, lookback_hours: int, deadline: float) -> dict:
        stats: dict = {
            "decay": {},
            "consolidated": 0,
            "new_semantic": 0,
            "skipped_dup": 0,
            "quarantined": 0,
        }

        try:
            stats["decay"] = self.store.run_decay()
        except Exception as exc:
            stats["decay"] = {"error": str(exc)}
            logger.warning("Mneme consolidation: decay failed: %s", exc)
        if self._budget_exhausted(stats, deadline):
            return stats

        if self.store.episodic.count() == 0:
            return stats
        results = self.store.episodic.get(include=["metadatas", "documents"])
        docs_all = results.get("documents") or []
        metas_all = results.get("metadatas") or []
        cutoff = _utcnow() - timedelta(hours=lookback_hours)
        unprocessed_ids: list[str] = []
        unprocessed_docs: list[str] = []
        for index, mem_id in enumerate(results.get("ids") or []):
            if index >= len(docs_all) or index >= len(metas_all):
                continue
            metadata = metas_all[index]
            if metadata is None or metadata.get("consolidated_at"):
                continue
            raw_created = metadata.get("created_at", "")
            if raw_created:
                try:
                    created = datetime.fromisoformat(str(raw_created))
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=timezone.utc)
                    if created < cutoff:
                        continue
                except (TypeError, ValueError):
                    pass
            unprocessed_ids.append(mem_id)
            unprocessed_docs.append(str(docs_all[index] or ""))

        if len(unprocessed_docs) < 3:
            return stats
        if self._budget_exhausted(stats, deadline):
            return stats

        batch = unprocessed_docs[:30]
        processed_ids = unprocessed_ids[:30]
        memories_text = "\n".join(f"- {memory}" for memory in batch)
        new_facts: list[dict] = []
        parsed_ok = False
        try:
            response = self._ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": _CONSOLIDATION_SYSTEM},
                    {
                        "role": "user",
                        "content": _CONSOLIDATION_USER_PREFIX + memories_text,
                    },
                ],
                options={"temperature": 0.2},
            )
            text = response["message"]["content"].strip()
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if match:
                candidates = json.loads(match.group())
                if not isinstance(candidates, list):
                    candidates = []
                for item in candidates:
                    if not isinstance(item, dict):
                        logger.debug("Mneme consolidation: non-dict item discarded: %r", item)
                        continue
                    fact = item.get("fact", "")
                    if not isinstance(fact, str) or not fact.strip():
                        logger.debug("Mneme consolidation: invalid fact field: %r", item)
                        continue
                    new_facts.append(item)
                parsed_ok = not candidates or bool(new_facts)
        except Exception as exc:
            stats["error"] = str(exc)
            return stats

        if self._budget_exhausted(stats, deadline):
            return stats
        if not parsed_ok:
            return stats

        for fact in new_facts:
            if self._budget_exhausted(stats, deadline):
                return stats
            content = str(fact.get("fact", "")).strip()
            if not content:
                continue
            try:
                embedding = self.store._embed(content)
                semantic_count = self.store.semantic.count()
                if semantic_count > 0:
                    existing = self.store.semantic.query(
                        query_embeddings=[embedding],
                        n_results=1,
                        include=["distances"],
                    )
                    if existing.get("distances") and existing["distances"][0]:
                        similarity = 1 - existing["distances"][0][0]
                        if similarity >= DUPLICATE_THRESHOLD:
                            existing_id = existing["ids"][0][0]
                            self.store._reinforce(existing_id, "semantic")
                            stats["skipped_dup"] += 1
                            continue



                memory = self.store.save(
                    content=content,
                    layer="semantic",
                    embedding=embedding,
                    min_salience=4.0,
                    quarantine_on_reject=True,
                )
                if memory.layer == "quarantine":
                    stats["quarantined"] += 1
                elif memory.layer == "semantic":
                    stats["new_semantic"] += 1
                else:
                    stats["skipped_dup"] += 1
            except Exception:
                logger.debug(
                    "Mneme consolidation: save failed for fact %r",
                    content[:60],
                    exc_info=True,
                )

        if self._budget_exhausted(stats, deadline):
            return stats

        now_iso = _utcnow().isoformat()
        try:
            with self.store._process_write_guard():
                result = self.store.episodic.get(
                    ids=processed_ids, include=["metadatas", "documents"]
                )
                got_ids = result.get("ids") or []
                got_docs = result.get("documents") or []
                got_metas = result.get("metadatas") or []
                update_ids: list[str] = []
                update_metas: list[dict] = []
                for index, mem_id in enumerate(got_ids):
                    if index >= len(got_docs) or index >= len(got_metas):
                        continue
                    if got_metas[index] is None:
                        continue
                    memory = Memory.from_metadata(
                        mem_id,
                        str(got_docs[index] or ""),
                        dict(got_metas[index]),
                    )
                    metadata = memory.to_metadata()
                    metadata["consolidated_at"] = now_iso
                    update_ids.append(mem_id)
                    update_metas.append(metadata)
                if update_ids:
                    with self.store._lock_for("episodic"):
                        self.store.episodic.update(
                            ids=update_ids, metadatas=update_metas
                        )
                    self.store._bump_generation()
        except Exception:
            logger.warning("Mneme consolidation: flagging failed", exc_info=True)
            return stats

        stats["consolidated"] = len(update_ids)
        return stats


def _main() -> int:
    db_path = os.environ.get("MNEME_DB_PATH") or os.path.expanduser("~/.mneme/db")


    store = MnemeStore(
        db_path=db_path,
        remote_llm_enabled=True,
    )
    try:
        result = ConsolidationDaemon(store=store).run()
        print(f"Consolidation complete: {result}")
        return 0
    finally:
        store.shutdown()


if __name__ == "__main__":
    raise SystemExit(_main())
