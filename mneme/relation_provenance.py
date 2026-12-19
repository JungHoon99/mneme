"""Relation evidence, independent of storage and retrieval implementations.

Origin/confidence/version describe one piece of evidence, not independent maxima.
Only trusted callers assign origin; model responses may never claim user evidence.
Legacy records acquire defaults on read without a migration or database write.
"""

VALID_ORIGINS = frozenset({"rule", "llm", "user", "unknown"})
VALID_CONFIDENCES = frozenset({"extracted", "inferred", "ambiguous"})
ORIGIN_PRIORITY = {"unknown": 0, "rule": 1, "llm": 2, "user": 3}
CONFIDENCE_PRIORITY = {"ambiguous": 0, "inferred": 1, "extracted": 2}
PROVENANCE_HOP_MULTIPLIER = {
    ("unknown", "ambiguous"): 0.85,
    ("rule", "extracted"): 1.00,
    ("rule", "inferred"): 0.92,
    ("llm", "inferred"): 0.95,
    ("llm", "extracted"): 0.97,
    ("user", "extracted"): 1.05,
    ("user", "inferred"): 1.00,
}


def _choice(value, allowed: frozenset, default: str) -> str:
    return value if isinstance(value, str) and value in allowed else default


def make_provenance(origin: str, confidence: str, version: int = 1) -> dict:
    """Project evidence onto a bounded, JSON-safe schema; invalid versions are legacy."""
    return {
        "origin": _choice(origin, VALID_ORIGINS, "unknown"),
        "confidence": _choice(confidence, VALID_CONFIDENCES, "ambiguous"),
        "version": version if type(version) is int and version >= 0 else 0,
    }


def normalize_relation_entry(
    raw: dict, *, origin: str = "unknown", confidence: str = "ambiguous",
) -> dict:
    result = dict(raw)
    result.update(make_provenance(
        _choice(raw.get("origin"), VALID_ORIGINS, origin),
        _choice(raw.get("confidence"), VALID_CONFIDENCES, confidence),
        raw.get("version", 0),
    ))
    return result


def normalize_relations(raw) -> list[dict]:
    """Tolerate malformed JSON containers without losing valid legacy entries."""
    if not isinstance(raw, list):
        return []
    return [normalize_relation_entry(item) for item in raw if isinstance(item, dict)]


def merge_provenance(existing: dict, incoming: dict) -> dict:
    """Prefer origin, then confidence, then schema version; keep the winning tuple.

    Combining a rule's 'extracted' with an LLM's 'inferred' would invent evidence.
    Version belongs to the winner, not to a discarded lower-trust observation.
    """
    def evidence(raw):
        return make_provenance(raw.get("origin"), raw.get("confidence"), raw.get("version", 0))

    def priority(item):
        return (ORIGIN_PRIORITY[item["origin"]], CONFIDENCE_PRIORITY[item["confidence"]], item["version"])

    return max((evidence(existing), evidence(incoming)), key=priority)


def tag_relation(raw: dict, origin: str, confidence: str) -> dict:
    """Assign producer-owned provenance, overriding any untrusted claimed origin."""
    return {**raw, **make_provenance(origin, confidence)}


def hop_provenance_multiplier(relation: dict, *, enabled: bool) -> float:
    if not enabled:
        return 1.0
    normalized = normalize_relation_entry(relation)
    return PROVENANCE_HOP_MULTIPLIER.get(
        (normalized["origin"], normalized["confidence"]), 0.90,
    )


def apply_relation_refinement(memory, other_id: str, relation: dict) -> bool:
    """Refine a live provisional edge, without inventing one or reviving history.

    A confirmed related_topic adds LLM evidence only: its weight stays unchanged
    so flag-OFF ranking retains the pre-provenance classifier's behavior.
    """
    for current in memory.relations:
        if current.get("id") != other_id or current.get("type") != "related_topic" or current.get("archived"):
            continue
        weight = current["weight"] if relation["type"] == "related_topic" else relation["weight"]
        memory.add_relation(other_id, relation["type"], weight, origin="llm", confidence="inferred")
        return True
    return False
