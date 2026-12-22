"""Parse chat-style quantities so values compare by meaning, not spelling.

"주 5회", "5 times a week", "만보", "천만원", "6시 반" -> number + unit + period.
Units outside the table are kept as written: only two *known*, different units
are an objective conflict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_UNITS = {
    "초": "second seconds sec secs s", "분": "minute minutes min mins", "시간": "hour hours hr hrs h",
    "일": "day days", "주": "week weeks", "개월": "month months 달", "년": "year years",
    "ms": "millisecond milliseconds 밀리초", "회": "time times 번 차례", "%": "percent 퍼센트 프로",
    "원": "won krw", "달러": "dollar dollars usd 불", "kb": "킬로바이트", "mb": "메가 메가바이트",
    "gb": "gig gigs 기가 기가바이트", "tb": "테라 테라바이트", "km": "kilometer kilometers 킬로미터",
    "m": "meter meters 미터", "cm": "센치 센티 센티미터", "mm": "밀리미터", "인치": "inch inches",
    "kg": "kilo kilos 킬로 킬로그램 키로", "g": "gram grams 그램", "px": "pixel pixels 픽셀",
    "자": "char chars character characters 글자", "명": "people person persons 사람 kid kids", "권": "book books",
    "개": "item items", "보": "step steps 걸음", "평": "", "도": "degree degrees", "잔": "cup cups",
    "페이지": "page pages 쪽", "ml": "밀리리터", "l": "liter liters 리터", "kcal": "calories 칼로리",
}
_CANON = {a: u for u, al in _UNITS.items() for a in (u, *al.split())}
# Generic counters say nothing about dimension ("5 workers" vs "5개").
_GENERIC = {"개"}
_COUNTERS = {"개", "명", "권", "회", "자", "보", "페이지", "잔"}
_PERIODS = (
    ("day", r"매일|하루에?|일일|per day|a day|daily|every day|each day"),
    ("week", r"매주|일주일에?|주당|주간|주(?=\s*\d)|per week|a week|weekly|every week|each week"),
    ("month", r"매달|매월|한\s*달에?|월(?=\s*\d)|per month|a month|monthly|every month|each month"),
    ("year", r"매년|일\s*년에|연간|연(?=\s*\d)|per year|a year|yearly|annually|every year|each year"),
    ("minute", r"분당|per minute|a minute"),
    ("second", r"초당|per second|a second"),
    ("hour", r"시간당|per hour|an hour"),
)
_DIGIT = {c: i for i, c in enumerate("영일이삼사오육칠팔구")}
_SMALL = {"십": 10, "백": 100, "천": 1000}
_BIG = {"만": 10**4, "억": 10**8}
_NATIVE = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10,
           "열한": 11, "열두": 12, "스무": 20, "서른": 30}
_ENGLISH = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_TIME_RE = re.compile(
    r"(?:(오전|오후|아침|저녁|밤|새벽|낮)\s*)?(\d{1,2})\s*(?:시(?!간)\s*(?:(\d{1,2})\s*분|(반))?|:(\d{2}))\s*(am|pm)?|"
    r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.I)


@dataclass(frozen=True)
class Quantity:
    number: Decimal
    unit: str = ""      # canonical when known, else as written (lowercase)
    period: str = ""
    half: str = ""      # am/pm for clock times

    @property
    def is_clock(self) -> bool:
        return self.unit == "clock"


def period_of(text: str) -> str:
    for name, pat in _PERIODS:
        if re.search(rf"(?<![가-힣A-Za-z])(?:{pat})(?![A-Za-z])", text, re.I):
            return name
    return ""


def _korean_int(word: str):
    if not word or any(c not in _DIGIT and c not in _SMALL and c not in _BIG for c in word):
        return None
    total = section = digit = 0
    for c in word:
        if c in _DIGIT:
            digit = _DIGIT[c]
        elif c in _SMALL:
            section += (digit or 1) * _SMALL[c]
            digit = 0
        else:
            total += (section + digit or 1) * _BIG[c]
            section = digit = 0
    return total + section + digit


def _spoken(text: str) -> str:
    """Leading number words -> digits, only when followed by a unit."""
    low = text.lower()
    m = re.match(r"([a-z]+)\b", low)
    if m and m[1] in _ENGLISH:
        return str(_ENGLISH[m[1]]) + text[m.end():]
    for w in sorted(_NATIVE, key=len, reverse=True):
        m = re.match(re.escape(w) + r"\s*(?=(?:번|개|명|권|시|잔|달|사람|살|마리|대)(?![가-힣]))", text)
        if m:
            return str(_NATIVE[w]) + text[m.end():]
    m = re.match(r"([영일이삼사오육칠팔구십백천만억]+)\s*(?=(?:원|보|개|명|권|회|초|분|일|자|퍼센트|프로|%|평|도)$)", text)
    if m and _korean_int(m[1]):
        return str(_korean_int(m[1])) + text[m.end():]
    return text


def parse(value: str) -> Quantity | None:
    """The single quantity a value span denotes, or None if it is not numeric."""
    text = " ".join(str(value or "").split())
    period = period_of(text)
    m = _TIME_RE.fullmatch(text)
    if m:
        half, h, mi, ban, colon, ap, h2, mi2, ap2 = m.groups()
        hour = int(h or h2)
        minute = 30 if ban else int(mi or colon or mi2 or 0)
        half = {"am": "am", "pm": "pm", "오전": "am", "아침": "am", "새벽": "am"}.get(
            (half or ap or ap2 or "").lower(), "pm" if half else "")
        if hour > 24 or minute > 59:
            return None
        if hour > 12:
            hour, half = (hour - 12, "pm") if hour < 24 else (12, "am")
        return Quantity(Decimal(hour * 60 + minute), "clock", "", half)
    for _, pat in _PERIODS:
        text = re.sub(rf"(?<![가-힣A-Za-z])(?:{pat})(?![A-Za-z])", " ", text, flags=re.I)
    text = re.sub(r"^(?:약|대략|총|최대|about|around)\s+|\s+(?:now|permanently|from now on)$", "", text.strip(), flags=re.I)
    text = _spoken(text.strip())
    m = re.match(r"[$₩]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*", text)
    if not m:
        return None
    try:
        num = Decimal(m[1].replace(",", ""))
    except InvalidOperation:
        return None
    rest = text[m.end():].strip()
    unit = "달러" if text.startswith("$") else "원" if text.startswith("₩") else ""
    scale = re.match(r"((?:천|백|십)?[만억]|천)(?=\s*(?:원|달러|$|\d))\s*", rest)
    if scale:
        num *= _korean_int(scale[1])
        rest = rest[scale.end():]
        tail = re.match(r"(\d+)(천만|백만|만|천)?\s*(?=원|$)", rest)
        if tail:
            num += int(tail[1]) * (_korean_int(tail[2]) if tail[2] else 1)
            rest = rest[tail.end():]
        unit = unit or "원"
    elif re.match(r"k\b", rest, re.I) and len(m[1]) > 1:  # 40k, but not "5k" (a distance)
        num, rest = num * 1000, rest[1:].strip()
    rest = rest.strip().lower()
    if re.search(r"\d", rest) or len(rest) > 24:
        return None
    return Quantity(num, _CANON.get(rest, rest) or unit, period)


def _fmt(num: Decimal) -> str:
    return format(num.normalize(), "f")


def unit_text(stored: str) -> str:
    m = re.search(r"\d(?:[\d.,]*)\s*(.*)$", " ".join(str(stored or "").split()))
    return m[1] if m else ""


def reconcile(value: str, stored: str, context: str = "") -> str | None:
    """Render ``value`` in the stored value's format; None if they objectively
    cannot be the same kind of quantity. ``context`` is the stored sentence."""
    value, old = " ".join(str(value or "").split()), " ".join(str(stored or "").split())
    q, s = parse(value), parse(old)
    if s is None:
        # stored text value: accept text only
        return value if value and q is None else None
    if q is None:
        return None
    if s.is_clock:
        if q.unit not in ("clock", "") or (not q.unit and not 0 < q.number <= 24):
            return None
        minutes = q.number if q.is_clock else q.number * 60
        half = q.half
        if not q.is_clock and minutes > 12 * 60:
            minutes, half = minutes - 720, "pm"
        prefix = {"am": "오전 ", "pm": "오후 "}.get(half, "")
        if half and half == s.half and not re.match(r"오전|오후", old):
            prefix = ""
        h, mi = divmod(int(minutes), 60)
        if ":" in old:
            if int(old.split(":")[0]) > 12 and not q.half:
                h = h % 12 + 12  # stored on a 24h clock
            elif q.half:
                h = h % 12 + (12 if q.half == "pm" else 0)
            return f"{h}:{mi:02d}"
        return f"{prefix}{h}시" + (f" {mi}분" if mi else "")
    if q.is_clock:
        return None
    s_period = s.period or period_of(context)
    if q.period and s_period and q.period != s_period:
        return None
    known = set(_UNITS)
    if q.unit and s.unit and q.unit != s.unit and q.unit in known and s.unit in known:
        if not ({q.unit, s.unit} & _GENERIC and {q.unit, s.unit} <= _COUNTERS):
            return None
    num, unit = q.number, unit_text(old)
    if s.unit == "원":
        if not q.unit:
            # bare number: "50" next to 30만원 means 50만원, "500000" means won
            if "만" in unit and num < 10000:
                num *= 10000
            elif "만" not in unit and num < 1000 <= s.number:
                return None
        if "만" in unit and "천" not in unit and num % 10000 == 0:
            return _fmt(num / 10000) + "만원"
        return _fmt(num) + "원"
    if s.unit and not q.unit and unit:
        return _fmt(num) + unit
    if not s.unit and q.unit:
        return value
    return _fmt(num) + unit


def same(a: str, b: str) -> bool:
    """Same amount; a bare number matches any unit of the other side."""
    x, y = parse(a), parse(b)
    if x is None or y is None:
        return " ".join(str(a).split()).lower() == " ".join(str(b).split()).lower()
    rendered = reconcile(a, b)
    z = parse(rendered) if rendered else None
    return z is not None and z.number == y.number
