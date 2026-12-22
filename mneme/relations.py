"""Relation-first memory update: generic, domain-agnostic evidence binding.

Host integration pipeline (the public correct_turn API uses the strict path only):

1. ``store.relation_candidates`` retrieves existing live structured memories
   locally (embedding + exact key), for short and long turns alike.
2. A model *proposes* relations (``SalienceEngine.propose_relations``) using
   only the user turn and opaque candidate handles + slot names. Stored
   content/values never leave the machine.
3. :func:`grounded_proposals` deterministically derives correction proposals
   from the user turn alone (used when the model is disabled/empty).
   Every correction is then put to an independent model verdict
   (``SalienceEngine.verify_relation``). With a verdict, :func:`bind_verifiable`
   checks only objective contradictions; without one (model unavailable),
   :func:`bind` must recognise the wording itself.
4. :func:`bind` is the strict model-free authority: it binds a proposal to one candidate
   by entity / attribute / scope / unit / old value / new value, grounded in
   a single clause of the *user* utterance. Nothing here knows about ports,
   portfolios or any specific domain.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .quantity import parse, reconcile, same

RELATIONS = ("new", "complement", "correction", "temporary", "unrelated", "uncertain")

# Clause boundaries: punctuation plus generic Korean/English connectives.
_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;。？]\s+|[,;]\s*|\s+(?:and|but|while|whereas)\s+|"
    r"(?<=[가-힣])(?<!말)(?<!아니)(?:고|는데|지만|면서)\s+",
    re.IGNORECASE,
)
_PARTICLES = (
    "에서는", "으로는", "이에요", "예요", "이야", "이다", "에서", "으로", "에는",
    "은", "는", "이", "가", "을", "를", "의", "도", "로", "만", "야", "다", "요", "에",
)
_STOPWORDS = {
    "the", "a", "an", "our", "my", "is", "are", "was", "to", "of", "for", "on", "in",
    "now", "it", "its", "set", "use", "changed", "change", "actually", "not", "instead",
    "사용자", "사용자의", "user", "아니", "아니지", "정정할게", "정정", "그리고", "이제",
    "이다", "이야", "이에요", "예요", "입니다", "합니다", "했다", "한다", "정했다", "있다",
}
_LEAD_WORDS = {"actually", "no", "correction", "the", "our", "my", "so", "ok", "okay"}
# Negation right after a value: "8080이 아니라", "3000 말고", "8080, not".
_NEG_AFTER_RE = r"\s*(?:이|가|은|는)?\s*(?:아니|말고|대신)"
_NEG_BEFORE_RE = r"(?:\bnot|\binstead of|\brather than)\s*$"
_CHANGE_RE = re.compile(
    r"아니라|아니고|말고|바꿨|바꾸었|바뀌었|바꿀게|변경했|변경할게|변경됐|변경해|정정|고쳤|수정했|"
    r"올렸|내렸|늘렸|줄였|옮겼|이사했|이젠|이제|"
    r"\bchanged\b|\bnow\b|\bactually\b|\binstead\b|\bno longer\b|\bswitched\b|\bmoved\b|\bnot\b",
    re.IGNORECASE,
)
_UNSAFE_RE = re.compile(
    r"\?|？|하지\s*마|하지\s*않|안\s*하기로|않기로|않았|못\s*했|까\s*$|할까|일까|"
    r"었으면|았으면|했으면|꿨으면|뀌었으면|으면\s*어땠|었었|았었|였었|예전엔|예전에는|"
    r"고민|생각\s*중|할지|인지|\bmaybe\b|\bnot sure\b|\bdidn'?t\b|\bdon'?t\b|"
    r"\bwould\b|\bif\b|\bnever\b|\bshould i\b|\bwhether\b|"
    r"[가-힣](?:대|대요|래|래요|더라|답니다)(?:[.!]|$)|\bsaid\b|\bheard\b|\bclaims?\b",
    re.IGNORECASE,
)
_SELF_WORDS = {"사용자", "나", "내", "제", "저", "우리", "my", "our"}
_QUOTE_CHARS = "\"'“”‘’「」『』`"
_EPHEMERAL_RE = re.compile(
    r"일단\s*오늘은|이번만|오늘만|임시로|이번\s*세션에서만|당분간|이번\s*주만|"
    r"\bjust for now\b|\bfor this run only\b|\btemporarily\b|\bthis time only\b|\bonly for today\b|\bfor now\b",
    re.IGNORECASE,
)
_PERSIST_RE = re.compile(
    r"앞으로|계속|항상|영구|확정|\bpermanent|\bkeep\b|\balways\b|"
    r"(?:임시|이번|당분간|오늘)\S*\s*(?:가|이)?\s*아니",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)*)")


def ws(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def strip_particle(tok: str) -> str:
    if re.fullmatch(r"[가-힣]+", tok):
        for p in _PARTICLES:
            if tok.endswith(p) and len(tok) > len(p):
                return tok[: -len(p)]
    return tok


def tokens(text: str) -> list[str]:
    out = []
    for raw in re.findall(r"[A-Za-z][A-Za-z0-9_-]*|[가-힣]+", text):
        tok = strip_particle(raw.lower())
        if tok:
            out.append(tok)
    return out


def clauses(text: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT_RE.split(ws(text)) if c and c.strip()]


def value_unit(value: str) -> tuple[str, str]:
    """('30', '초') for '30초'; ('', '') if not numeric-leading."""
    m = re.fullmatch(r"\s*(\d+(?:[.,]\d+)*)\s*([^\d\s]*)\s*", str(value or ""))
    if not m:
        return "", ""
    return m.group(1), m.group(2).lower()


def _normalize_units(text: str) -> str:
    # English unit words -> compact suffix so "30 seconds" binds "30초"-style values
    text = re.sub(r"(\d)\s+seconds?\b", r"\1초", text, flags=re.I)
    text = re.sub(r"(\d)\s+minutes?\b", r"\1분", text, flags=re.I)
    for pat, unit in ((r"hours?", "시간"), (r"days?", "일"), (r"times", "회"), (r"percent", "%")):
        text = re.sub(rf"(\d)\s*{pat}\b", rf"\1{unit}", text, flags=re.I)
    return re.sub(r"(\d)\s+(?=(?:만|천|억|개|명|원|초|분|시간|일|회|번|kg|km|ms|gb|mb|%))", r"\1", text, flags=re.I)


# Words that may follow a bare number without being its unit.
_AFTER_BARE = {"now", "from", "for", "not", "instead", "permanently", "and", "but", "as", "on", "at", "in",
               "going", "starting", "since", "because", "to", "이", "가", "은", "는", "을", "를", "로", "으로",
               "이야", "야", "이다", "입니다", "이에요", "예요", "에서", "아니라", "아니고", "말고", "맞아"}


def _bare(value: str) -> str:
    return _normalize_units(re.sub(r"\s+(?:permanently|now|from now on)$", "", ws(value), flags=re.I))


def canonical_value(utterance: str, value: str, stored: str) -> str:
    """Value in the stored unit. A bare number inherits the stored unit only if
    the user attached no other unit-like word to it anywhere."""
    val = _bare(value)
    num, unit = value_unit(val)
    s_num, s_unit = value_unit(stored)
    if not num or unit or not s_num or not s_unit:
        return val
    for m in re.finditer(r"(?<![\d.,])" + re.escape(num) + r"(?!\d|[.,]\d)\s*([A-Za-z%]+|[가-힣]+)?",
                         _normalize_units(ws(utterance))):
        word = (m.group(1) or "").lower()
        if word and word not in _AFTER_BARE and not word.startswith(("으로", "로", "이", "에서", s_unit)):
            return val
    return num + ws(stored)[len(s_num):].strip()  # keep the stored unit's case (MB)


def value_positions(clause: str, value: str) -> list[int]:
    """Start offsets of ``value`` as a standalone token in ``clause``."""
    v = ws(value).lower()
    if not v:
        return []
    c = _normalize_units(clause).lower()
    if re.match(r"\d", v):
        pat = r"(?<![\d.,])" + re.escape(v) + r"(?![\d]|[.,]\d)"
        num, unit = value_unit(v)
        if not unit:
            # bare number must not be the prefix of a different unit amount
            pat += r"(?!\s*(?:만|천|억|%|개|명|원|초|분|시간|일|km|kg|ms|gb|mb))"
    else:
        pat = r"(?<![A-Za-z0-9_-])" + re.escape(v) + r"(?![A-Za-z0-9_-])"
    return [m.start() for m in re.finditer(pat, c)]


def value_negated(clause: str, value: str) -> bool:
    c = _normalize_units(clause).lower()
    for pos in value_positions(clause, value):
        after = c[pos + len(ws(value)):]
        if re.match(_NEG_AFTER_RE, after) or re.search(_NEG_BEFORE_RE, c[:pos]):
            return True
    return False


def in_quotes(utt: str, ev: str) -> bool:
    # apostrophes inside words (Vega's, I've) are not quotation marks
    utt, ev = (re.sub(r"(?<=\w)['’](?=\w)", "", t) for t in (utt, ev))
    i = utt.find(ev)
    if i < 0:
        return True
    before = re.sub(r"^\s*(?:correction|update|정정|수정)\s*:", "", utt[:i], flags=re.I)
    if re.search(r":", before) or any(q in ev for q in _QUOTE_CHARS):
        return True
    return sum(before.count(q) for q in "\"'`") % 2 == 1 or before.count("“") > before.count("”")


def scope_of_key(key: str, scope_aliases: dict) -> str:
    segs = key.split(".")
    for seg in segs[1:]:
        for canon, aliases in scope_aliases.items():
            if canon != "global" and (seg == canon or seg in aliases):
                return canon
    return ""


def clause_scopes(clause: str, scope_in_evidence) -> set[str]:
    return {sc for sc in ("local", "dev", "staging", "prod") if scope_in_evidence(sc, clause)}


def attribute_words(content: str, key: str, value: str, scope_aliases: dict) -> set[str]:
    """Words naming the attribute: from the stored content/key minus entity, value, scopes."""
    entity = key.split(".")[0] if "." in key else ""
    scope_words = {a.lower() for al in scope_aliases.values() for a in al} | set(scope_aliases)
    text = str(content or "")
    if value:
        text = text.replace(value, " ")
    words = set(tokens(text)) | {s for s in key.split(".")[1:] if re.fullmatch(r"[a-z]{2,}", s)}
    return {w for w in words if w != entity and w not in scope_words and w not in _STOPWORDS
            and w not in _PARTICLES and not re.fullmatch(r"\d.*", w)}


def change_marked(utterance: str, clause: str, old_value: str) -> bool:
    """Change marker in the bound clause, or in a sibling clause that carries
    no value other than (the number of) the old value, e.g. 'Actually, ... , not 30'."""
    if _CHANGE_RE.search(clause):
        return True
    o_num, _ = value_unit(old_value)
    for c in clauses(utterance):
        if c == clause or not _CHANGE_RE.search(c):
            continue
        nums = {m.group(1) for m in _NUMBER_RE.finditer(c)}
        if nums <= ({o_num} if o_num else set()):
            return True
    return False


def entity_of(key: str) -> str:
    seg = key.split(".")[0] if "." in key else ""
    return "" if seg in ("user", "") else seg


def foreign_subject(clause: str, entity: str, attrs: set[str], scope_aliases: dict) -> bool:
    """Another named subject (Latin name or Korean possessive 'X의') precedes
    the attribute and is not the target entity / the user."""
    for m in re.finditer(r"([가-힣A-Za-z][\w-]*)의\s", clause):
        owner = m.group(1).lower()
        if owner not in _SELF_WORDS and owner != entity and owner not in attrs:
            return True
    if re.search(r"\b(?:his|her|their|someone'?s|friend'?s)\b", clause, re.I):
        return True
    toks = tokens(clause)
    scope_words = {a.lower() for al in scope_aliases.values() for a in al} | set(scope_aliases)
    for tok in toks:
        if tok in attrs:
            return False
        if re.fullmatch(r"[a-z][a-z0-9_-]*", tok) and tok not in scope_words \
                and tok not in _LEAD_WORDS and tok not in _STOPWORDS and tok != entity:
            return True
    return False


def named_other(clause: str, entity: str, attrs: set[str], scope_aliases: dict) -> bool:
    """Objective sign of a different owner (not merely an unknown lead word)."""
    if re.search(r"\b(?:his|her|their|someone'?s|friend'?s)\b", clause, re.I):
        return True
    known = {entity} | attrs | _SELF_WORDS | _STOPWORDS | _LEAD_WORDS | set(scope_aliases) \
        | {a.lower() for al in scope_aliases.values() for a in al}
    owners = re.findall(r"([A-Za-z][\w-]*)['’]s\b", clause) + re.findall(r"([가-힣A-Za-z][\w-]*)의\s", clause)
    if any(o.lower() not in known for o in owners):
        return True
    hangul = bool(re.search(r"[가-힣]", clause))
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9_-]*", clause):
        w = m.group().lower()
        # a sentence-initial capital in English may just be a verb
        if w not in known and w != "i" and (hangul or m.start() > 0):
            return True
    return False


def clause_spans(text: str) -> list[tuple[int, int, str]]:
    text = ws(text)
    out, start = [], 0
    for m in _CLAUSE_SPLIT_RE.finditer(text):
        if text[start:m.start()].strip():
            out.append((start, m.start(), text[start:m.start()].strip()))
        start = m.end()
    if text[start:].strip():
        out.append((start, len(text), text[start:].strip()))
    return out


def grounded_clause(utterance: str, evidence: str, value: str) -> str | None:
    """The single user clause containing ``value`` that overlaps the evidence span."""
    utt, ev = ws(utterance), ws(evidence)
    i = utt.find(ev) if ev else 0
    lo, hi = (i, i + len(ev)) if ev and i >= 0 else (0, len(utt))
    hits = [c for s, e, c in clause_spans(utt) if s < hi and e > lo and value_positions(c, value)]
    return hits[0] if len(hits) == 1 else None


def ground_assignment(utterance: str, evidence: str, *, key: str, value: str, content: str,
                      scope_aliases: dict, soft: list | None = None) -> tuple[bool, str, str]:
    """Generic single-clause binding of ``value`` to the attribute/entity of
    ``key``/``content``: (ok, reason, clause). No domain knowledge."""
    utt = ws(utterance)
    ev = ws(evidence)
    if not ev or ev not in utt:
        return False, "evidence_not_user", ""
    if in_quotes(utt, ev):
        return False, "quoted", ""
    if not ws(value):
        return False, "no_new_value", ""
    clause = grounded_clause(utt, ev, value)
    if clause is None:
        return False, "value_not_in_single_clause", ""
    if _UNSAFE_RE.search(clause) or "?" in utt or "？" in utt:
        return False, "non_assertive", clause
    if value_negated(clause, value):
        return False, "new_value_negated", clause
    entity = entity_of(key)
    attrs = attribute_words(content, key, value, scope_aliases)
    if not (attrs & set(tokens(clause))):
        if soft is None:
            return False, "attribute_not_grounded", clause
        soft.append("attribute_not_grounded")
    # Reject extra qualifiers anywhere in the attribute phrase, not just
    # a foreign owner before the first shared word.
    prefix = re.split(r'(?<![a-zA-Z])\d', clause, maxsplit=1)[0]
    if value_unit(value)[0]:
        scopes = {w.lower() for names in scope_aliases.values() for w in names}
        neutral = _STOPWORDS | _LEAD_WORDS | _SELF_WORDS | set(_PARTICLES) | scopes | {entity, '임시', '오늘', '달', '이번만', '잠깐', '임시로', '당분간', '이번', '세션', '아니요'}
        if set(tokens(prefix)) - neutral - attrs:
            if soft is None:
                return False, 'attribute_qualifier_mismatch', clause
            soft.append('attribute_qualifier_mismatch')
    if foreign_subject(clause, entity, attrs, scope_aliases):
        if soft is None or named_other(clause, entity, attrs | set(tokens(value)), scope_aliases):
            return False, "foreign_entity", clause
        soft.append("foreign_entity")
    return True, "grounded", clause


@dataclass
class Candidate:
    id: str
    layer: str
    memory_key: str
    value: str
    content: str
    scope: str = ""
    is_user_corrected: bool = False
    updated_at: str = ""
    handle: str = ""


@dataclass
class Binding:
    ok: bool
    reason: str = ""
    clause: str = ""
    targets: list = field(default_factory=list)


def bind(utterance: str, prop: dict, cand: Candidate, *, scope_aliases: dict, scope_in_evidence,
         soft: list | None = None) -> Binding:
    """Deterministically verify that ``prop`` (correction/temporary/complement)
    refers to ``cand``. Uses only the user utterance."""
    utt = ws(utterance)
    ev = ws(prop.get("evidence")) or utt
    new = ws(prop.get("new_value"))
    old = ws(prop.get("old_value"))
    key = cand.memory_key
    # ``soft`` collects reasons that only mean "wording not recognised"; the
    # caller must get them confirmed independently. Objective conflicts
    # (owner, unit, scope, quote, question, temporary) always fail here.
    ok, reason, clause = ground_assignment(utt, ev, key=key, value=_bare(new), content=cand.content,
                                           scope_aliases=scope_aliases, soft=soft)
    if not ok:
        return Binding(False, reason, clause)
    old_raw = _normalize_units(old)
    new, old = canonical_value(utt, new, cand.value), canonical_value(utt, old, cand.value)
    cand_scope = cand.scope if cand.scope not in ("", "unknown", "global") else scope_of_key(key, scope_aliases)
    if clause_scopes(clause, scope_in_evidence) != ({cand_scope} if cand_scope else set()):
        return Binding(False, "scope_mismatch")
    if any(sc not in ({cand_scope} if cand_scope else set()) for sc in clause_scopes(utt, scope_in_evidence)) \
            and not clause_scopes(clause, scope_in_evidence):
        return Binding(False, "scope_elsewhere")
    n_num, n_unit = value_unit(new)
    o_num, o_unit = value_unit(cand.value)
    if bool(n_num) != bool(o_num) or n_unit != o_unit:
        return Binding(False, "unit_mismatch")
    if new.lower() == ws(cand.value).lower():
        return Binding(False, "same_value")
    if old:
        if old.lower() != ws(cand.value).lower():
            return Binding(False, "old_value_mismatch")
        if not (value_positions(utt, old) or value_positions(utt, old_raw)):
            return Binding(False, "old_value_not_in_turn")
    relation = prop.get("relation")
    if relation == "correction":
        if not change_marked(utt, clause, cand.value):
            if soft is None:
                return Binding(False, "no_change_marker")
            soft.append("no_change_marker")
        if _EPHEMERAL_RE.search(utt) and not _PERSIST_RE.search(utt):
            return Binding(False, "temporary_not_correction")
        if cand.is_user_corrected and not (old and value_negated(clause, old)):
            if soft is None:
                return Binding(False, "corrected_needs_explicit_old")
            soft.append("corrected_needs_explicit_old")
    elif relation == "temporary":
        if not _EPHEMERAL_RE.search(utt) or _PERSIST_RE.search(utt):
            return Binding(False, "not_temporary")
    return Binding(True, "bound", clause)


def bind_verifiable(utterance: str, prop: dict, cand: Candidate, *, entities: set[str], scope_aliases: dict,
                    scope_in_evidence) -> tuple[str | None, str]:
    """Objective checks for a model proposal that an independent verdict will
    still have to confirm: (value in stored format | None, reason).

    Only contradictions code can decide are checked here. Whether the wording
    is a decided, lasting change of this attribute is the verifier's job.
    """
    utt, raw = ws(utterance), ws(prop.get("raw_value") or prop.get("new_value"))
    if not raw or len(raw) > 60:
        return None, "no_new_value"
    squash = lambda t: re.sub(r"[\s,]", "", t).lower()
    if squash(raw) not in squash(utt):
        num = re.match(r"\d[\d,.]*", raw)
        if not num or not re.search(r"(?<![\d.,])" + re.escape(num.group()) + r"(?!\d|[.,]\d)", utt):
            return None, "value_not_user"
        raw = num.group()
    if _EPHEMERAL_RE.search(utt) and not _PERSIST_RE.search(utt):
        return None, "temporary_not_correction"
    if any(raw.lower() in s.lower() for s in re.findall(r"[^.!?？。]*(?:\.\d[^.!?？。]*)*[?？]", utt)):
        return None, "question"
    entity = entity_of(cand.memory_key)
    named = set(tokens(utt))
    # "Pico's cache size": a named owner directly on the attribute itself
    attrs = attribute_words(cand.content, cand.memory_key, cand.value, scope_aliases)
    for m in re.finditer(r"([A-Za-z][\w-]*)['’]s\s+([A-Za-z]+)|([A-Za-z가-힣][\w-]*)의\s+([가-힣A-Za-z]+)", utt):
        owner, word = (m[1] or m[3]).lower(), strip_particle((m[2] or m[4]).lower())
        if word in attrs and owner not in {entity} | attrs | _SELF_WORDS | _STOPWORDS:
            return None, "foreign_entity"
    if entity and entity not in named and named & (entities - {entity}):
        return None, "foreign_entity"
    cand_scope = cand.scope if cand.scope not in ("", "unknown", "global") else scope_of_key(cand.memory_key, scope_aliases)
    if clause_scopes(utt, scope_in_evidence) - ({cand_scope} if cand_scope else set()):
        return None, "scope_mismatch"
    value = reconcile(raw, cand.value, cand.content)
    if value is None:
        return None, "unit_mismatch"
    if ws(value).lower() == ws(cand.value).lower():
        return None, "same_value"
    old = ws(prop.get("old_value"))
    if old and parse(old) and parse(cand.value) and not same(old, cand.value):
        return None, "old_value_mismatch"
    return value, "ok"


def substitute_value(content: str, old: str, new: str) -> str | None:
    if not old or content.count(old) != 1:
        return None
    return content.replace(old, new)


def grounded_proposals(utterance: str, candidates: list[Candidate], *, scope_aliases, scope_in_evidence) -> list[dict]:
    """Model-free correction/temporary proposals from the user turn.

    For every candidate whose attribute is grounded in a clause, collect the
    value tokens of the same unit shape that are not negated and differ from
    the stored value. Exactly one such token -> a proposal (bind() decides).
    """
    out = []
    utt = ws(utterance)
    for cand in candidates:
        o_num, o_unit = value_unit(cand.value)
        attrs = attribute_words(cand.content, cand.memory_key, cand.value, scope_aliases)
        for clause in clauses(utt):
            if not (attrs & set(tokens(clause))):
                continue
            if o_num:
                found = []
                for m in _NUMBER_RE.finditer(_normalize_units(clause)):
                    tok = m.group(1) + o_unit
                    if value_positions(clause, tok) and tok.lower() != cand.value.lower() \
                            and not value_negated(clause, tok):
                        found.append(tok)
                found = sorted(set(found))
            else:
                found = []
            if len(found) != 1:
                continue
            new = found[0]
            relation = "temporary" if (_EPHEMERAL_RE.search(utt) and not _PERSIST_RE.search(utt)) else "correction"
            old = cand.value if value_positions(clause, cand.value) else ""
            out.append({"relation": relation, "target": cand.handle, "new_value": new,
                        "old_value": old, "evidence": clause, "source": "grounded"})
    return out
