"""
Mneme - Core Memory Store
ChromaDB + Ollama 임베딩 기반 벡터 저장소
Decay × Salience × Entity × Graph 하이브리드 검색
"""
import logging
import os
import queue
import re
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import chromadb
import ollama

from .models import Memory, _utcnow
from .salience import SalienceEngine, is_session_noise
from .relation_provenance import (
    make_provenance, normalize_relation_entry, tag_relation,
    hop_provenance_multiplier, apply_relation_refinement,
)


class SessionNoiseRejected(ValueError):
    """어시스턴트 발화·세션 잡음으로 판정되어 저장이 거부됨 (R10).

    호출자는 이걸 잡아서 조용히 건너뛰면 된다 — 실패가 아니라 정상적인 거부다.
    """


logger = logging.getLogger(__name__)


ARCHIVE_THRESHOLD   = 0.15


DELETE_THRESHOLD    = 0.05
DUPLICATE_THRESHOLD = 0.92
RELATION_THRESHOLD  = 0.65
DEGREE_CAP          = 8


MAX_HOPS        = 1
MAX_HOP_EXPAND  = 5


REINFORCE_COOLDOWN_SECS = 300


EMBED_MODEL = "bge-m3"


W_VECTOR     = 0.45
W_LEXICAL    = 0.15
W_STRENGTH   = 0.15
W_SALIENCE   = 0.15
W_CONFIDENCE = 0.08
W_ENTITY     = 0.02


LEXICAL_NGRAM = 3
_NON_WORD_RE = re.compile(r"[^0-9A-Za-z가-힣]+")


CANDIDATE_MULTIPLIER = 5
CANDIDATE_MIN = 20


DEDUP_SIMILARITY = 0.80


SUPERSEDE_MIN_SIMILARITY = 0.72


EXPIRED_SCORE_PENALTY = 0.25


ACTIVE_LAYERS = ("episodic", "semantic")
SEARCHABLE_LAYERS = ("episodic", "semantic", "archive")
VALID_LAYERS = (*SEARCHABLE_LAYERS, "quarantine")
ALL_LAYERS = SEARCHABLE_LAYERS
KEYS_BACKFILLED_MARKER = ".mneme-keys-backfilled"


MAX_CONTENT_CHARS = 8_000
MAX_SEARCH_RESULTS = 50
ARCHIVE_SCORE_PENALTY = 0.70
OLLAMA_CLIENT_TIMEOUT_S = 15.0

_SAFE_KEY_RE = re.compile(r"[^a-z0-9_.-]+")
_ALLOCATION_PAIR_RE = re.compile(r"\b([A-Z]{2,6})\s*[:=]?\s*(\d+(?:\.\d+)?)\s*%?")
_PERCENT_ALLOCATION_PAIR_RE = re.compile(
    r"\b([A-Z]{2,6})\s*[:=]?\s*(\d+(?:\.\d+)?)\s*%"
)
_CURRENCY_ALLOCATION_PAIR_RE = re.compile(
    r"\b([A-Z]{2,6})\s*[:=]?\s*(\d+(?:\.\d+)?)\s*"
    r"((?:천|만|억)(?:\s*원)?|원)(?![A-Za-z0-9])"
)
_MONTHLY_AMOUNT_RE = re.compile(
    r"(?:월\s*적립(?:액)?|매달|매월|월(?=\s*[\d,.]))"
    r".{0,18}?([\d,.]+)\s*(억원|만원|원|억|만|천)",
    re.IGNORECASE,
)
_MONTHLY_CONTEXT_RE = re.compile(
    r"월\s*적립|매달|매월|월\s*[\d,.]+\s*(?:천|만|억)(?:\s*원)?",
    re.IGNORECASE,
)
_ALLOCATION_CONTEXT_RE = re.compile(
    r"배분|비중|포트폴리오|allocation|portfolio|C안",
    re.IGNORECASE,
)
_QUERY_EXCLUDED_TOPIC_RE = re.compile(
    r"(?:포트폴리오(?:\s*(?:얘기|배분|비중))?|월\s*적립(?:액|\s*배분)?|"
    r"적립\s*배분|배분|비중)\s*(?:은|는|이|가|을|를)?\s*"
    r"(?:말고|제외하고?|빼고?)",
    re.IGNORECASE,
)
_QUERY_NEGATED_TOPIC_RE = re.compile(
    r"(?:포트폴리오|월\s*적립|적립\s*배분|배분|비중).{0,16}?"
    r"(?:필요\s*없|원하지\s*않|묻지\s*않|얘기하지\s*않)",
    re.IGNORECASE,
)
_PHONE_VALUE_RE = re.compile(r"\b0\d{1,2}-\d{3,4}-\d{4}\b")
_QLD_ENTRY_TOPIC_RE = re.compile(
    r"\bQLD\b.{0,80}?(?:1\s*천\s*만\s*원|1000\s*만\s*원|천\s*만\s*원|기본\s*예탁금|예탁금)"
    r"|(?:1\s*천\s*만\s*원|1000\s*만\s*원|천\s*만\s*원|기본\s*예탁금|예탁금).{0,80}?\bQLD\b",
    re.IGNORECASE,
)
_QLD_ENTRY_ACTION_RE = re.compile(
    r"최초\s*매수|편입|매수|자격|기본\s*예탁금|예탁금|면제",
    re.IGNORECASE,
)
_QLD_TEMPORARY_TRANSFER_RE = re.compile(
    r"일시\s*이체|잠깐.{0,12}?(?:이체|옮기)|옮겼다가|옮기.{0,20}?(?:빼|상환)"
    r"|(?:체결|면제).{0,30}?(?:상환|전액\s*상환|빼)",
    re.IGNORECASE,
)
_QLD_NOT_NATURAL_THRESHOLD_RE = re.compile(
    r"자연적으로.{0,30}?(?:아니|않)|(?:될|달성할|충족할)\s*때까지.{0,20}?기다리지\s*않"
    r"|자연\s*달성.{0,20}?(?:필요\s*없|아니)",
    re.IGNORECASE,
)
_QLD_NATURAL_THRESHOLD_RE = re.compile(
    r"(?:계좌|자산).{0,35}?(?:1\s*천\s*만\s*원|1000\s*만\s*원|천\s*만\s*원)"
    r".{0,35}?(?:달성|충족|될\s*때까지|전에는|후)",
    re.IGNORECASE,
)


def _ngrams(text: str, n: int = LEXICAL_NGRAM) -> set[str]:
    """공백/기호 제거 후 char n-gram 집합. 한국어 조사·어미 변형에 강하다."""
    flat = _NON_WORD_RE.sub("", text).lower()
    if not flat:
        return set()
    if len(flat) <= n:
        return {flat}
    return {flat[i:i + n] for i in range(len(flat) - n + 1)}


def _lexical_containment(query_grams: set[str], doc: str) -> float:
    """쿼리 n-gram 중 문서에 등장하는 비율 (0~1).
    자카드가 아니라 containment를 쓰는 이유: 긴 문서에 길이 페널티를 주지 않기 위해서."""
    if not query_grams:
        return 0.0
    doc_grams = _ngrams(doc)
    if not doc_grams:
        return 0.0
    return len(query_grams & doc_grams) / len(query_grams)


_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_NUM_RE   = re.compile(r"\d[\d,._-]*\d|\d")
_MEASURED_VALUE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(%|일|개월|년|원|만원|억원|개|회|시)"
)

_NOISE_NUMS = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "0"}


def _value_tokens(text: str) -> set[str]:
    """문장에서 비교 가능한 '값' 토큰 집합을 추출.

    이메일은 그대로, 숫자는 구분자를 제거해 정규화한다.
    한 자리 숫자 등 잡음은 제외한다. 특히 '주'는 기간과 주식 수량이
    형태상 같으므로 측정 단위에서 제외해 "QLD 2주"와 "QLD 3주"를 keyless
    모순으로 경고하지 않는다.
    """
    vals: set[str] = set()
    for m in _EMAIL_RE.findall(text):
        vals.add(m.lower())


    for number, unit in _MEASURED_VALUE_RE.findall(text):
        vals.add(f"{number.replace(',', '')}{unit}")
    for m in _NUM_RE.findall(text):
        norm = re.sub(r"[,._-]", "", m)
        if len(norm) >= 2 and norm not in _NOISE_NUMS:
            vals.add(norm)
    return vals


RELATION_HOP_WEIGHTS = {
    "same_entity":   0.90,
    "causal":        0.85,
    "hierarchical":  0.80,
    "temporal":      0.75,
    "related_topic": 0.65,
    "contradicts":   0.40,
}
VALID_RELATION_TYPES = frozenset(RELATION_HOP_WEIGHTS)


def _normalize_relation(raw) -> dict:
    """Validate an untrusted LLM relation response."""
    import math
    value = raw if isinstance(raw, dict) else {}
    rel_type = value.get("type")
    if not isinstance(rel_type, str) or rel_type not in VALID_RELATION_TYPES:
        rel_type = "related_topic"
    try:
        weight = float(value.get("weight", 0.65))
    except (TypeError, ValueError):
        weight = 0.65
    if not math.isfinite(weight):
        weight = 0.65
    provenance = make_provenance(value.get("origin"), value.get("confidence"), value.get("version", 0))
    return normalize_relation_entry({"type": rel_type, "weight": max(0.0, min(1.0, weight)), **provenance})


_RELATION_SYSTEM = """Classify the relationship between two memory entries.
Choose ONE type: same_entity | causal | temporal | contradicts | hierarchical | related_topic
Respond ONLY with JSON: {"type": "<type>", "weight": <0.5-1.0>}"""


_RELATION_BATCH_SYSTEM = """Classify the relationship between memory A and each candidate B_i.
For each pair choose ONE type: same_entity | causal | temporal | contradicts | hierarchical | related_topic
Respond ONLY with a JSON array: [{"i": <index>, "type": "<type>", "weight": <0.5-1.0>}]"""


class MnemeStore:
    def __init__(
        self,
        db_path: str = "~/.mneme/db",
        *,
        hermes_home: str | None = None,
        remote_llm_enabled: bool = True,
        offline: bool = False,
        read_only: bool = False,
        embedder: Callable[[str], list[float]] | None = None,
        provenance_ranking_enabled: bool = False,
    ):
        self.db_path = str(Path(db_path).expanduser())
        self.read_only = bool(read_only)
        self.provenance_ranking_enabled = bool(provenance_ranking_enabled)
        if self.read_only:
            if not Path(self.db_path).is_dir():
                raise FileNotFoundError(f"Mneme DB directory not found: {self.db_path}")
        else:
            Path(self.db_path).mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.db_path, 0o700)
            except OSError:
                pass

        self._generation_path = Path(self.db_path) / ".mneme-generation"
        self._process_lock_path = Path(self.db_path) / ".mneme-write.lock"
        if not self.read_only:
            if not self._generation_path.exists():
                self._generation_path.write_text("0", encoding="ascii")
            for path in (self._generation_path, self._process_lock_path):
                path.touch(exist_ok=True)
                try:
                    path.chmod(0o600)
                except OSError:
                    pass
        self._known_generation = self._read_generation()

        self.client = chromadb.PersistentClient(path=self.db_path)
        if self.read_only:
            self.episodic = self.client.get_collection("episodic")
            self.semantic = self.client.get_collection("semantic")
            self.archive = self.client.get_collection("archive")
            self.quarantine = self.client.get_collection("quarantine")
        else:
            self.episodic = self.client.get_or_create_collection(
                "episodic", metadata={"hnsw:space": "cosine"}
            )
            self.semantic = self.client.get_or_create_collection(
                "semantic", metadata={"hnsw:space": "cosine"}
            )
            self.archive = self.client.get_or_create_collection(
                "archive", metadata={"hnsw:space": "cosine"}
            )
            self.quarantine = self.client.get_or_create_collection(
                "quarantine", metadata={"hnsw:space": "cosine"}
            )

        self._collections = {
            "episodic": self.episodic,
            "semantic": self.semantic,
            "archive":  self.archive,
            "quarantine": self.quarantine,
        }

        self._embed_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._embed_cache_max = 512
        self._embed_cache_lock = threading.Lock()
        self._injected_embedder = embedder
        self.salience_engine = SalienceEngine(
            hermes_home=hermes_home,
            remote_enabled=remote_llm_enabled and not offline,
        )




        self._locks: dict[str, threading.RLock] = {
            "episodic": threading.RLock(),
            "semantic": threading.RLock(),
            "archive":  threading.RLock(),
            "quarantine": threading.RLock(),
        }
        self._write_lock = self._locks["episodic"]
        self._process_lock_state = threading.local()


        self._refine_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mneme-refine")


        self._ollama_client = ollama.Client(timeout=OLLAMA_CLIENT_TIMEOUT_S)

        self._refine_sem = threading.Semaphore(64)



    def _ensure_writable(self) -> None:
        if self.read_only:
            raise RuntimeError("MnemeStore is read-only")

    def _read_generation(self) -> int:
        try:
            return int(self._generation_path.read_text(encoding="ascii").strip() or "0")
        except (OSError, ValueError):
            return 0

    def _bump_generation(self) -> None:
        self._ensure_writable()
        generation = self._read_generation() + 1
        temporary = self._generation_path.with_suffix(f".tmp-{os.getpid()}-{threading.get_ident()}")
        temporary.write_text(str(generation), encoding="ascii")
        os.replace(temporary, self._generation_path)
        try:
            self._generation_path.chmod(0o600)
        except OSError:
            pass
        self._known_generation = generation

    def _open_collections(self) -> None:
        self.client = chromadb.PersistentClient(path=self.db_path)
        if self.read_only:
            self.episodic = self.client.get_collection("episodic")
            self.semantic = self.client.get_collection("semantic")
            self.archive = self.client.get_collection("archive")
            self.quarantine = self.client.get_collection("quarantine")
        else:
            self.episodic = self.client.get_or_create_collection(
                "episodic", metadata={"hnsw:space": "cosine"}
            )
            self.semantic = self.client.get_or_create_collection(
                "semantic", metadata={"hnsw:space": "cosine"}
            )
            self.archive = self.client.get_or_create_collection(
                "archive", metadata={"hnsw:space": "cosine"}
            )
            self.quarantine = self.client.get_or_create_collection(
                "quarantine", metadata={"hnsw:space": "cosine"}
            )
        self._collections = {
            "episodic": self.episodic,
            "semantic": self.semantic,
            "archive": self.archive,
            "quarantine": self.quarantine,
        }
        sqlite_path = Path(self.db_path) / "chroma.sqlite3"
        if not self.read_only and sqlite_path.exists():
            try:
                sqlite_path.chmod(0o600)
            except OSError:
                pass

    def _refresh_if_changed(self) -> None:
        generation = self._read_generation()
        if generation == self._known_generation:
            return
        try:
            self.client.close()
        except Exception:
            logger.debug("Mneme client close before refresh failed", exc_info=True)
        self._open_collections()
        self._known_generation = generation
        logger.info("Mneme reloaded Chroma handles after external write generation %d", generation)

    @contextmanager
    def _process_write_guard(self):
        """Serialize read-modify-write sections across gateway/cron processes."""
        self._ensure_writable()
        depth = getattr(self._process_lock_state, "depth", 0)
        if depth:
            self._process_lock_state.depth = depth + 1
            try:
                yield
            finally:
                self._process_lock_state.depth -= 1
            return

        import fcntl
        with self._process_lock_path.open("a+", encoding="ascii") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            self._process_lock_state.depth = 1
            try:
                self._refresh_if_changed()
                yield
            finally:
                self._process_lock_state.depth = 0
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _normalize_memory_key(value: str) -> str:
        key = _SAFE_KEY_RE.sub(".", str(value or "").strip().lower())
        return re.sub(r"\.{2,}", ".", key).strip(".")[:160]

    @staticmethod
    def _portfolio_pair_sets(
        content: str,
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]], bool, bool]:
        """Separate allocation ratios from currency amounts before slot derivation."""
        pair_matches = list(_ALLOCATION_PAIR_RE.finditer(content))
        percentage_matches = list(_PERCENT_ALLOCATION_PAIR_RE.finditer(content))
        currency_matches = list(_CURRENCY_ALLOCATION_PAIR_RE.finditer(content))
        percentage_starts = {match.start() for match in percentage_matches}
        currency_starts = {match.start() for match in currency_matches}

        allocation_pairs = [
            (match.group(1), match.group(2))
            for match in pair_matches
            if match.start() not in currency_starts
        ]
        bare_numbers = [
            float(match.group(2))
            for match in pair_matches
            if match.start() not in percentage_starts
            and match.start() not in currency_starts
        ]
        has_bare_allocation = any(
            95.0 <= sum(bare_numbers[start:end]) <= 105.0
            for start in range(len(bare_numbers))
            for end in range(start + 2, len(bare_numbers) + 1)
        )
        has_allocation = (
            len(allocation_pairs) >= 2
            and bool(_ALLOCATION_CONTEXT_RE.search(content))
            and (len(percentage_matches) >= 2 or has_bare_allocation)
        )
        has_monthly_allocation = (
            len(currency_matches) >= 2
            and bool(_MONTHLY_CONTEXT_RE.search(content))
        )
        currency_pairs = [
            (match.group(1), match.group(2)) for match in currency_matches
        ]
        return allocation_pairs, currency_pairs, has_allocation, has_monthly_allocation

    @classmethod
    def _has_compound_portfolio_slots(cls, content: str) -> bool:
        _, _, has_allocation, has_monthly_allocation = cls._portfolio_pair_sets(content)
        return has_allocation and has_monthly_allocation

    @classmethod
    def _derive_fact_fields(cls, content: str) -> tuple[str, str, str, str]:
        """Deterministic fallback for high-value slots when LLM metadata is absent."""
        text = content.strip()
        low = text.lower()
        subject = "user" if re.search(r"사용자", text) else ""

        if _QLD_ENTRY_TOPIC_RE.search(text) and _QLD_ENTRY_ACTION_RE.search(text):
            if _QLD_TEMPORARY_TRANSFER_RE.search(text):
                policy_value = "temporary_eligibility_transfer"
            elif _QLD_NOT_NATURAL_THRESHOLD_RE.search(text):
                policy_value = "not_natural_account_threshold"
            elif _QLD_NATURAL_THRESHOLD_RE.search(text):
                policy_value = "natural_account_threshold"
            else:
                policy_value = cls._normalize_value("", text)
            return (
                "user.portfolio.qld_entry_policy",
                subject or "user",
                "portfolio.qld_entry_policy",
                policy_value,
            )

        allocation_pairs, currency_pairs, has_allocation, has_monthly_allocation = (
            cls._portfolio_pair_sets(text)
        )


        if has_allocation and has_monthly_allocation:
            return "", subject or "user", "", ""

        if has_monthly_allocation:
            value = "/".join(f"{ticker}{number}" for ticker, number in currency_pairs)
            return (
                "user.portfolio.monthly_allocation",
                subject or "user",
                "portfolio.monthly_allocation",
                value,
            )

        if has_allocation:
            value = "/".join(f"{ticker}{number}" for ticker, number in allocation_pairs)
            return "user.portfolio.allocation", subject or "user", "portfolio.allocation", value

        amount = _MONTHLY_AMOUNT_RE.search(text)
        if amount and re.search(r"적립|매수|투자", text):
            number, unit = amount.groups()
            return "user.portfolio.monthly_contribution", subject or "user", "monthly_contribution", f"{number}{unit}"

        phone = _PHONE_VALUE_RE.search(text)
        if phone and ("전화" in text or "팩스" in text):


            entity = subject if subject else None
            if entity is None:
                return "", "", "", phone.group(0)
            predicate = "contact.fax" if "팩스" in text else "contact.phone"
            return f"{entity}.{predicate}", entity, predicate, phone.group(0)

        emails = _EMAIL_RE.findall(text)
        if emails:

            entity = subject if subject else None
            if entity is None:
                return "", "", "", "|".join(sorted(e.lower() for e in emails))
            predicate = "deployment.email" if "배포" in text or "deploy" in low else "contact.email"
            return f"{entity}.{predicate}", entity, predicate, "|".join(sorted(e.lower() for e in emails))

        if re.search(r"한국어|영어", text) and re.search(r"답변|응답|대화|언어", text):
            value = "ko" if "한국어" in text else "en"
            return "user.response.language", subject or "user", "response.language", value

        return "", subject, "", ""

    @staticmethod
    def _derive_query_key(query: str) -> str:
        text = query.lower()
        if _QUERY_NEGATED_TOPIC_RE.search(text):
            return ""
        text = _QUERY_EXCLUDED_TOPIC_RE.sub(" ", text)
        if "팩스" in text:
            return ""
        if "전화" in text or "연락처" in text:
            return ""
        if (
            "qld" in text
            and re.search(r"1\s*천\s*만\s*원|1000\s*만\s*원|천\s*만\s*원|예탁금|자격|최초\s*매수", text)
        ):
            return "user.portfolio.qld_entry_policy"
        if re.search(r"월\s*적립|매달|매월", text) and re.search(r"배분|비중", text):
            return "user.portfolio.monthly_allocation"
        if (
            "적립액" in text
            or (
                re.search(r"월\s*적립|매달|매월", text)
                and re.search(r"적립|투자|금액|얼마", text)
            )
        ):
            return "user.portfolio.monthly_contribution"
        if re.search(r"포트폴리오|배분|allocation|portfolio|c안", text) or (
            "비중" in text
            and re.search(r"(?:내|나의|사용자|현재|c안).{0,30}비중|비중.{0,30}(?:내|나의|사용자|현재|c안)", text)
        ):
            return "user.portfolio.allocation"
        if re.search(r"답변|응답|대화|답", text) and re.search(r"언어|한국어|영어", text):
            return "user.response.language"
        return ""

    @staticmethod
    def _normalize_value(value: str, content: str) -> str:
        raw = str(value or content).strip().lower()
        return _NON_WORD_RE.sub("", raw)

    @staticmethod
    def _validate_content(content: str) -> str:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("content must not be empty")
        if len(cleaned) > MAX_CONTENT_CHARS:
            raise ValueError(f"content exceeds {MAX_CONTENT_CHARS} characters")
        return cleaned

    @staticmethod
    def _validate_layer(layer: str, *, searchable_only: bool = False) -> str:
        allowed = SEARCHABLE_LAYERS if searchable_only else VALID_LAYERS
        if layer not in allowed:
            raise ValueError(f"invalid layer {layer!r}; expected one of {allowed}")
        return layer

    def _embed(self, text: str) -> list[float]:
        """P2-11: 임베딩 LRU 캐시 적용 — 동일 텍스트 재임베딩 방지."""
        with self._embed_cache_lock:
            if text in self._embed_cache:
                self._embed_cache.move_to_end(text)
                return self._embed_cache[text]
        if self._injected_embedder is not None:
            emb = list(self._injected_embedder(text))
        else:
            resp = self._ollama_client.embed(model=EMBED_MODEL, input=text)
            emb = list(resp["embeddings"][0])
        with self._embed_cache_lock:
            self._embed_cache[text] = emb
            self._embed_cache.move_to_end(text)
            if len(self._embed_cache) > self._embed_cache_max:
                self._embed_cache.popitem(last=False)
        return emb

    def _get_collection(self, layer: str):
        self._validate_layer(layer)
        return self._collections[layer]

    def live_memory_ids(
        self, memory_ids: set[str] | list[str] | tuple[str, ...], *, as_of: datetime | None = None
    ) -> set[str]:
        """Return ids that still represent searchable facts in any recall layer."""
        ids = list(dict.fromkeys(str(value) for value in memory_ids if value))
        if not ids:
            return set()
        self._refresh_if_changed()
        live: set[str] = set()
        for layer in SEARCHABLE_LAYERS:
            result = self._get_collection(layer).get(
                ids=ids,
                include=["documents", "metadatas"],
            )
            documents = result.get("documents") or []
            metadatas = result.get("metadatas") or []
            for index, memory_id in enumerate(result.get("ids") or []):
                if index >= len(documents) or index >= len(metadatas):
                    continue
                document = documents[index]
                metadata = metadatas[index]
                if document is None or metadata is None:
                    continue
                memory = Memory.from_metadata(memory_id, str(document), dict(metadata))
                if memory.is_searchable_at(as_of):
                    live.add(memory_id)
        return live

    def _lock_for(self, layer: str) -> threading.RLock:
        """P2-8: 레이어별 write lock 반환."""
        self._validate_layer(layer)
        return self._locks[layer]

    def _layer_of(self, collection) -> str:
        for name in VALID_LAYERS:
            if self._get_collection(name) is collection:
                return name
        raise ValueError("unknown collection handle")



    def _classify_relation_rule(
        self, content_a: str, entities_a: dict, content_b: str, entities_b: dict
    ) -> dict | None:
        """규칙 기반 빠른 분류. None → LLM 위임."""
        a, b = content_a.lower(), content_b.lower()


        for etype in ("person", "project"):
            a_ents = {e.lower() for e in entities_a.get(etype, []) if e.strip()}
            b_ents = {e.lower() for e in entities_b.get(etype, []) if e.strip()}
            if a_ents & b_ents:
                return tag_relation({"type": "same_entity", "weight": 0.9}, "rule", "extracted")


        DONE = ("완료", "완성", "구현됨", "finished", "completed", "done", "implemented")
        PROG = ("미완료", "구현 중", "진행 중", "예정", "필요", "todo", "in progress", "working on")
        a_done, a_prog = any(w in a for w in DONE), any(w in a for w in PROG)
        b_done, b_prog = any(w in b for w in DONE), any(w in b for w in PROG)
        if (a_done and b_prog) or (a_prog and b_done):
            return tag_relation({"type": "temporal", "weight": 0.85}, "rule", "extracted")


        NEG = ("없어", "아니", "실패", "오류", "에러", "불가", " no ", " not ", "failed", "error")
        if any(w in a for w in NEG) != any(w in b for w in NEG):
            return tag_relation({"type": "contradicts", "weight": 0.7}, "rule", "extracted")


        DETAIL   = ("상세", "세부", "구체적", "detail", "specifically")
        OVERVIEW = ("전체", "요약", "개요", "overview", "summary")
        if any(w in a for w in DETAIL) or any(w in b for w in OVERVIEW):
            return tag_relation({"type": "hierarchical", "weight": 0.8}, "rule", "extracted")
        if any(w in b for w in DETAIL) or any(w in a for w in OVERVIEW):
            return tag_relation({"type": "hierarchical", "weight": 0.8}, "rule", "extracted")

        return None

    def _classify_relation_llm(self, content_a: str, content_b: str) -> dict:
        import json as _json
        try:
            resp = self._ollama_client.chat(
                model="llama3.2:3b",
                messages=[
                    {"role": "system", "content": _RELATION_SYSTEM},
                    {"role": "user", "content": f"A: {content_a[:200]}\nB: {content_b[:200]}"},
                ],
                options={"temperature": 0.1},
            )
            text = resp["message"]["content"].strip()

            depth, start = 0, -1
            for i, ch in enumerate(text):
                if ch == "{":
                    if depth == 0:
                        start = i
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and start != -1:
                        result = _json.loads(text[start:i + 1])
                        return tag_relation(_normalize_relation(result), "llm", "inferred")
        except Exception:
            pass
        return tag_relation({"type": "related_topic", "weight": 0.6}, "unknown", "ambiguous")

    def _refine_relation_async(
        self, mem_id: str, related_id: str, content_a: str, content_b: str, layer: str
    ) -> None:
        """H5: ThreadPool에 제출 (스레드 무제한 생성 방지)"""
        def _refine():
            rel = self._classify_relation_llm(content_a, content_b)
            if rel.get("origin") == "unknown":
                return
            with self._process_write_guard(), self._lock_for(layer):
                col = self._get_collection(layer)
                changed = False
                for target_id, this_id in [(mem_id, related_id), (related_id, mem_id)]:
                    res = col.get(ids=[target_id], include=["documents", "metadatas"])
                    if not res["ids"]:
                        continue
                    docs = res.get("documents") or []
                    metas = res.get("metadatas") or []
                    if not docs or not metas:
                        continue
                    m = Memory.from_metadata(target_id, str(docs[0]), dict(metas[0]))
                    apply_relation_refinement(m, this_id, rel)
                    col.update(ids=[target_id], metadatas=[m.to_metadata()])
                    changed = True
                    logger.debug("Mneme refined %s→%s: %s", target_id[:8], this_id[:8], rel["type"])
                if changed:
                    self._bump_generation()

        try:
            self._submit_refine(_refine)
        except RuntimeError:
            logger.debug("Mneme refine pool shutdown, skipping")

    def _classify_relations_batch_llm(self, content_a: str, docs_b: list[str]) -> dict[int, dict]:
        """P1-7: 여러 B 후보를 1회 LLM 호출로 분류. {index: {"type","weight"}} 반환."""
        import json as _json
        out: dict[int, dict] = {}
        if not docs_b:
            return out
        listing = "\n".join(f"B{i}: {d[:200]}" for i, d in enumerate(docs_b))
        try:
            resp = self._ollama_client.chat(
                model="llama3.2:3b",
                messages=[
                    {"role": "system", "content": _RELATION_BATCH_SYSTEM},
                    {"role": "user", "content": f"A: {content_a[:200]}\n{listing}"},
                ],
                options={"temperature": 0.1},
            )
            text = resp["message"]["content"].strip()
            m = re.search(r"\[.*\]", text, re.DOTALL)
            if m:
                for item in _json.loads(m.group()):
                    if not isinstance(item, dict):
                        continue
                    try:
                        i = int(item.get("i"))
                    except (TypeError, ValueError):
                        continue
                    out[i] = tag_relation(_normalize_relation(item), "llm", "inferred")
        except Exception:
            pass
        return out

    def _refine_relations_batch_async(
        self, new_id: str, new_content: str,
        pairs: list[tuple[str, str]], layer: str
    ) -> None:
        """P1-7: 불확실 관계들을 1회 LLM 호출로 분류 후 단일 락 블록에서 일괄 반영."""
        if not pairs:
            return

        def _run():
            classified = self._classify_relations_batch_llm(new_content, [d for _, d in pairs])
            updates: list[tuple[str, str, dict]] = []
            for idx, (mem_id, _doc) in enumerate(pairs):
                rel = classified.get(idx)
                if not rel:
                    continue
                updates.append((new_id, mem_id, rel))
            if not updates:
                return

            ids_needed: set[str] = set()
            for a, b, _ in updates:
                ids_needed.add(a)
                ids_needed.add(b)

            with self._process_write_guard(), self._lock_for(layer):
                col = self._get_collection(layer)
                got = col.get(ids=list(ids_needed), include=["documents", "metadatas"])
                g_ids   = got.get("ids") or []
                g_docs  = got.get("documents") or []
                g_metas = got.get("metadatas") or []
                mems: dict[str, Memory] = {}
                for k, gid in enumerate(g_ids):
                    if k < len(g_docs) and k < len(g_metas):
                        mems[gid] = Memory.from_metadata(gid, str(g_docs[k]), dict(g_metas[k]))

                dirty: set[str] = set()
                for a, b, rel in updates:
                    for target_id, this_id in ((a, b), (b, a)):
                        m = mems.get(target_id)
                        if m is None:
                            continue
                        if apply_relation_refinement(m, this_id, rel):
                            dirty.add(target_id)
                if dirty:
                    col.update(
                        ids=list(dirty),
                        metadatas=[mems[i].to_metadata() for i in dirty],
                    )
                    self._bump_generation()

        try:
            self._submit_refine(_run)
        except RuntimeError:
            logger.debug("Mneme refine pool shutdown, skipping batch")



    def _find_dup(
        self,
        embedding: list,
        collection,
        *,
        content: str = "",
        memory_key: str = "",
        value: str = "",
    ) -> "str | None":
        """Return a live duplicate, never a changed value or ghost record."""
        count = collection.count()
        if count == 0:
            return None
        existing = collection.query(
            query_embeddings=[embedding],
            n_results=min(5, count),
            include=["distances", "metadatas", "documents"],
        )
        ids = existing.get("ids") or [[]]
        distances = existing.get("distances") or [[]]
        metadatas = existing.get("metadatas") or [[]]
        documents = existing.get("documents") or [[]]
        for index, mem_id in enumerate(ids[0]):
            if index >= len(distances[0]) or 1 - distances[0][index] < DUPLICATE_THRESHOLD:
                continue
            if index >= len(metadatas[0]) or index >= len(documents[0]):
                continue
            meta = metadatas[0][index]
            document = documents[0][index]
            if meta is None or document is None:
                continue
            memory = Memory.from_metadata(mem_id, document, meta)
            if not memory.is_searchable_at():
                continue

            if memory_key:
                old_key = memory.memory_key
                old_value = memory.value
                if not old_key:
                    old_key, _, _, old_value = self._derive_fact_fields(memory.content)
                if old_key != memory_key:
                    continue
                if self._normalize_value(old_value, memory.content) != self._normalize_value(value, content):
                    continue
            elif self._conflicting_values(content, memory.content):
                continue
            return mem_id
        return None

    def _keys_backfilled(self) -> bool:
        return (Path(self.db_path) / KEYS_BACKFILLED_MARKER).exists()

    def _key_records(self, memory_key: str) -> list[tuple[str, Memory]]:
        if not memory_key:
            return []
        if not self._keys_backfilled():
            return self._key_records_scan(memory_key)

        records: list[tuple[str, Memory]] = []
        for layer in SEARCHABLE_LAYERS:
            result = self._get_collection(layer).get(
                where={"memory_key": {"$eq": memory_key}},
                include=["documents", "metadatas"],
            )
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            for index, mem_id in enumerate(result.get("ids") or []):
                if index >= len(docs) or index >= len(metas):
                    continue
                if docs[index] is None or metas[index] is None:
                    continue
                records.append(
                    (
                        layer,
                        Memory.from_metadata(mem_id, str(docs[index]), dict(metas[index])),
                    )
                )
        return records

    def _key_records_scan(self, memory_key: str) -> list[tuple[str, Memory]]:
        records: list[tuple[str, Memory]] = []
        if not memory_key:
            return records
        for layer in SEARCHABLE_LAYERS:
            collection = self._get_collection(layer)
            result = collection.get(include=["documents", "metadatas"])
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            for index, mem_id in enumerate(result.get("ids") or []):
                if index >= len(docs) or index >= len(metas):
                    continue
                if docs[index] is None or metas[index] is None:
                    continue
                memory = Memory.from_metadata(mem_id, docs[index], metas[index])
                effective_key = memory.memory_key
                if not effective_key:
                    effective_key, subject, predicate, value = self._derive_fact_fields(memory.content)
                    if effective_key:
                        memory.memory_key = effective_key
                        memory.subject = memory.subject or subject
                        memory.predicate = memory.predicate or predicate
                        memory.value = memory.value or value
                if effective_key == memory_key:
                    records.append((layer, memory))
        return records

    def _promote_duplicate_correction(self, mem_id: str, layer: str) -> Optional[Memory]:
        collection = self._get_collection(layer)
        with self._lock_for(layer):
            result = collection.get(ids=[mem_id], include=["documents", "metadatas"])
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            if not result.get("ids") or not docs or not metas or metas[0] is None:
                return None
            memory = Memory.from_metadata(mem_id, str(docs[0]), dict(metas[0]))
            memory.is_user_corrected = True
            memory.salience = 10.0
            memory.confidence = max(0.95, memory.confidence)
            memory.source = "user_stated"
            memory.reinforce(soft=False)
            collection.update(ids=[mem_id], metadatas=[memory.to_metadata()])
            return memory



    @staticmethod
    def _conflicting_values(a: str, b: str) -> bool:
        """두 문장이 '같은 주제인데 값이 다른가'를 결정론적으로 판정.

        ⚠️ LLM(llama3.2:3b)에 맡기지 않는다. R3/R8에서 확인했듯 3b 모델에게
        프롬프트 규칙은 제안일 뿐이고, 무효화는 false positive가 곧 데이터
        손실(정상 기억이 강등됨)이므로 규칙 기반이 안전하다.

        판정: 숫자/이메일/전화번호 같은 '값 토큰'을 추출해, 한쪽에만 있는 값이
        양쪽 모두 존재할 때 = 같은 슬롯에 다른 값 → 모순.
        """
        a_vals = _value_tokens(a)
        b_vals = _value_tokens(b)
        if not a_vals or not b_vals:
            return False

        if a_vals == b_vals:
            return False

        return not (a_vals & b_vals)

    def _supersede_conflicts(self, new_memory: Memory) -> list[str]:
        """Close older values for the exact structured fact slot across layers."""
        if not new_memory.memory_key:
            return []
        invalidated: list[str] = []
        new_value = self._normalize_value(new_memory.value, new_memory.content)
        for layer, old_memory in self._key_records(new_memory.memory_key):
            if old_memory.id == new_memory.id or old_memory.is_expired():
                continue
            old_value = self._normalize_value(old_memory.value, old_memory.content)
            if old_value == new_value:
                continue

            if old_memory.is_user_corrected and not new_memory.is_user_corrected:
                continue
            old_memory.invalidate(
                at=new_memory.effective_valid_at(), superseded_by=new_memory.id
            )
            collection = self._get_collection(layer)
            with self._lock_for(layer):
                collection.update(
                    ids=[old_memory.id], metadatas=[old_memory.to_metadata()]
                )
            invalidated.append(old_memory.id)
        if invalidated:
            logger.info(
                "Mneme: %d개 기억을 structured key %s로 무효화",
                len(invalidated), new_memory.memory_key,
            )
        return invalidated

    def find_mirrored(self, target: str, old_text: str) -> list[tuple[str, Memory]]:
        """Find searchable mirror-tagged records by exact substring, never similarity."""
        target = str(target or "").strip()
        needle = str(old_text or "").strip()
        if target not in {"user", "memory"} or not needle:
            return []
        found: list[tuple[str, Memory]] = []
        for layer in SEARCHABLE_LAYERS:
            result = self._get_collection(layer).get(
                where={"mirror_target": {"$eq": target}},
                include=["documents", "metadatas"],
            )
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            for index, mem_id in enumerate(result.get("ids") or []):
                if index >= len(docs) or index >= len(metas):
                    continue
                document = docs[index]
                metadata = metas[index]
                if document is None or metadata is None or needle not in str(document):
                    continue
                memory = Memory.from_metadata(mem_id, str(document), dict(metadata))
                if memory.is_searchable_at():
                    found.append((layer, memory))
        return found

    def invalidate_by_id(
        self,
        mem_id: str,
        layer: str,
        *,
        superseded_by: str = "",
    ) -> bool:
        """Bi-temporally invalidate one exact id while preserving its content."""
        self._validate_layer(layer)
        with self._process_write_guard(), self._lock_for(layer):
            collection = self._get_collection(layer)
            result = collection.get(ids=[mem_id], include=["documents", "metadatas"])
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            if not result.get("ids") or not docs or not metas:
                return False
            if docs[0] is None or metas[0] is None:
                return False
            memory = Memory.from_metadata(mem_id, str(docs[0]), dict(metas[0]))
            memory.invalidate(superseded_by=superseded_by)
            collection.update(ids=[mem_id], metadatas=[memory.to_metadata()])
            self._bump_generation()
            return True

    def tag_mirror(
        self,
        mem_id: str,
        layer: str,
        target: str,
        mirror_hash: str,
    ) -> bool:
        """Attach mirror identity to an exact record returned by save()."""
        self._validate_layer(layer)
        target = str(target or "").strip()
        if target not in {"user", "memory"}:
            return False
        clean_hash = re.sub(r"[^0-9a-f]", "", str(mirror_hash).lower())[:16]
        if len(clean_hash) != 16:
            return False
        with self._process_write_guard(), self._lock_for(layer):
            collection = self._get_collection(layer)
            result = collection.get(ids=[mem_id], include=["documents", "metadatas"])
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            if not result.get("ids") or not docs or not metas:
                return False
            if docs[0] is None or metas[0] is None:
                return False
            memory = Memory.from_metadata(mem_id, str(docs[0]), dict(metas[0]))
            memory.mirror_target = target
            memory.mirror_hash = clean_hash
            memory.updated_at = _utcnow()
            collection.update(ids=[mem_id], metadatas=[memory.to_metadata()])
            self._bump_generation()
            return True

    def _flag_value_conflicts(
        self,
        new_memory: Memory,
        embedding: list,
        collection,
    ) -> list[str]:
        """Flag keyless numeric/value conflicts without invalidating either fact."""
        if new_memory.memory_key or collection.count() <= 1:
            return []

        nearby = collection.query(
            query_embeddings=[embedding],
            n_results=min(10, collection.count()),
            include=["distances", "documents", "metadatas"],
        )
        ids = (nearby.get("ids") or [[]])[0]
        distances = (nearby.get("distances") or [[]])[0]
        documents = (nearby.get("documents") or [[]])[0]
        metadatas = (nearby.get("metadatas") or [[]])[0]
        candidates: list[str] = []
        for index, old_id in enumerate(ids):
            if old_id == new_memory.id or index >= len(distances):
                continue
            if 1 - distances[index] < SUPERSEDE_MIN_SIMILARITY:
                continue
            if index >= len(documents) or index >= len(metadatas):
                continue
            document = documents[index]
            metadata = metadatas[index]
            if document is None or metadata is None:
                continue
            old = Memory.from_metadata(old_id, str(document), dict(metadata))
            if old.memory_key or not old.is_searchable_at():
                continue
            if self._conflicting_values(new_memory.content, old.content):
                candidates.append(old_id)

        if not candidates:
            return []

        layer = self._layer_of(collection)
        with self._lock_for(layer):
            result = collection.get(
                ids=[new_memory.id, *candidates],
                include=["documents", "metadatas"],
            )
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            memories: dict[str, Memory] = {}
            for index, mem_id in enumerate(result.get("ids") or []):
                if index < len(docs) and index < len(metas):
                    if docs[index] is not None and metas[index] is not None:
                        memories[mem_id] = Memory.from_metadata(
                            mem_id, str(docs[index]), dict(metas[index])
                        )
            current = memories.get(new_memory.id)
            if current is None:
                return []

            flagged: list[str] = []
            for old_id in candidates:
                old = memories.get(old_id)
                if old is None or not old.is_searchable_at() or old.memory_key:
                    continue
                current.add_relation(old_id, "contradicts", 0.7, origin="rule", confidence="extracted")
                old.add_relation(current.id, "contradicts", 0.7, origin="rule", confidence="extracted")
                flagged.append(old_id)

            if not flagged:
                return []

            for memory in memories.values():
                while len(memory.relations) > DEGREE_CAP:
                    evictable = [
                        relation
                        for relation in memory.relations
                        if relation.get("type") != "contradicts"
                    ]
                    if not evictable:
                        break
                    evicted = min(evictable, key=lambda relation: relation.get("weight", 0.0))
                    memory.relations.remove(evicted)
                    evicted_id = str(evicted.get("id") or "")
                    if evicted_id:
                        self._remove_reverse(evicted_id, memory.id, collection)

            dirty_ids = [new_memory.id, *flagged]
            collection.update(
                ids=dirty_ids,
                metadatas=[memories[mem_id].to_metadata() for mem_id in dirty_ids],
            )
            new_memory.relations = list(current.relations)
        return flagged


    def _remove_reverse(self, from_id: str, to_id: str, collection) -> None:
        """from_id 기억에서 to_id를 가리키는 역방향 포인터 제거. _write_lock 보유 상태에서 호출."""
        got = collection.get(ids=[from_id], include=["metadatas", "documents"])
        if not got["ids"]:
            return
        docs  = got.get("documents") or []
        metas = got.get("metadatas") or []
        if not docs or not metas:
            return
        mem = Memory.from_metadata(from_id, str(docs[0]), dict(metas[0]))
        before = len(mem.relations)
        mem.relations = [r for r in mem.relations if r.get("id") != to_id]
        if len(mem.relations) != before:
            collection.update(ids=[from_id], metadatas=[mem.to_metadata()])

    def _link_related(
        self, new_id: str, new_content: str, new_entities: dict,
        embedding: list, collection
    ) -> list[dict]:
        """유사 기억과 관계 연결. 규칙→즉시, 불확실→비동기 LLM.
        Bug 3: 신규+역방향을 단일 락 블록에서 원자적으로 저장. 기존 기억 DEGREE_CAP 적용."""
        count = collection.count()
        if count <= 1:
            return []

        results = collection.query(
            query_embeddings=[embedding],
            n_results=min(15, count),
            include=["distances", "metadatas", "documents"],
        )
        if not results["ids"] or not results["ids"][0]:
            return []

        layer = self._layer_of(collection)


        linked: list[dict] = []

        pending: list[tuple] = []

        for i, mem_id in enumerate(results["ids"][0]):
            if mem_id == new_id:
                continue
            if len(linked) >= DEGREE_CAP:
                break
            similarity = max(0.0, 1 - results["distances"][0][i])
            if not (RELATION_THRESHOLD <= similarity < DUPLICATE_THRESHOLD):
                continue

            existing_doc  = results["documents"][0][i]
            existing_meta = results["metadatas"][0][i]
            if existing_doc is None or existing_meta is None:
                continue
            existing_mem  = Memory.from_metadata(mem_id, existing_doc, existing_meta)

            rel = self._classify_relation_rule(
                new_content, new_entities, existing_doc, existing_mem.entities
            )
            uncertain = rel is None
            if uncertain:
                rel = tag_relation({"type": "related_topic", "weight": 0.7}, "unknown", "ambiguous")
            rel = _normalize_relation(rel)

            rel["id"] = mem_id
            linked.append(rel)
            pending.append((mem_id, dict(rel), uncertain, existing_doc))

        if not linked:
            return []



        with self._lock_for(layer):
            pending_ids = [mem_id for mem_id, _, _, _ in pending]
            got = collection.get(ids=[new_id] + pending_ids, include=["metadatas", "documents"])
            g_ids   = got.get("ids") or []
            g_docs  = got.get("documents") or []
            g_metas = got.get("metadatas") or []
            fresh: dict[str, tuple[str, dict]] = {}
            for k, gid in enumerate(g_ids):
                if k < len(g_docs) and k < len(g_metas):
                    fresh[gid] = (str(g_docs[k]), dict(g_metas[k]))


            if new_id not in fresh:
                return []

            upd_ids: list[str] = []
            upd_metas: list[dict] = []

            ndoc, nmeta = fresh[new_id]
            new_mem = Memory.from_metadata(new_id, ndoc, nmeta)
            for rel in linked:
                new_mem.add_relation(
                    rel["id"], rel["type"], rel["weight"],
                    **make_provenance(rel["origin"], rel["confidence"], rel["version"]),
                )
            upd_ids.append(new_id)
            upd_metas.append(new_mem.to_metadata())


            for mem_id, rel, _, _ in pending:
                if mem_id not in fresh:
                    continue
                edoc, emeta = fresh[mem_id]
                ex_mem = Memory.from_metadata(mem_id, edoc, emeta)
                ex_mem.add_relation(
                    new_id, rel["type"], rel["weight"],
                    **make_provenance(rel["origin"], rel["confidence"], rel["version"]),
                )


                while len(ex_mem.relations) > DEGREE_CAP:
                    candidates = [r for r in ex_mem.relations if r.get("id") != new_id]
                    if not candidates:
                        break
                    evicted = min(candidates, key=lambda r: r.get("weight", 0.0))
                    ex_mem.relations.remove(evicted)
                    evicted_id = evicted.get("id")
                    if evicted_id:
                        self._remove_reverse(evicted_id, mem_id, collection)

                upd_ids.append(mem_id)
                upd_metas.append(ex_mem.to_metadata())

            if upd_ids:
                collection.update(ids=upd_ids, metadatas=upd_metas)


        uncertain_pairs = [
            (mem_id, existing_doc)
            for mem_id, _, uncertain, existing_doc in pending if uncertain
        ]
        if uncertain_pairs:
            self._refine_relations_batch_async(new_id, new_content, uncertain_pairs, layer)

        return linked



    def _save_quarantined(
        self,
        content: str,
        *,
        reason: str,
        embedding: list | None = None,
        origin_session_id: str = "",
    ) -> Memory:
        embedding = embedding if embedding is not None else self._embed(content)
        memory = Memory(
            id=str(uuid.uuid4()),
            content=content,
            layer="quarantine",
            status="quarantined",
            quarantine_reason=reason[:300],
            salience=0.0,
            confidence=0.0,
            source="extracted",
            origin_session_id=origin_session_id,
        )
        with self._process_write_guard(), self._lock_for("quarantine"):
            self.quarantine.add(
                ids=[memory.id],
                embeddings=[embedding],
                documents=[content],
                metadatas=[memory.to_metadata()],
            )
            self._bump_generation()
        return memory

    def correct_turn(self, key, turn, *, verify=None):
        """Apply one strict, keyed correction. Optional verifier can veto it."""
        from .relations import Candidate, bind, grounded_proposals, substitute_value
        aliases = {'dev': ('dev', 'development', '개발'), 'local': ('local', '로컬'),
                   'prod': ('prod', 'production', '운영'), 'staging': ('staging', '스테이징')}
        def scoped(scope, text):
            return any(re.search(r'(?<![a-z])' + a + r'(?![a-z])', text.lower()) for a in aliases[scope])
        opts = dict(scope_aliases=aliases, scope_in_evidence=scoped)
        def current():
            return [m for _, m in self._key_records(key) if m.is_searchable_at() and not m.is_expired()]
        rows = current()
        if len(rows) != 1 or not rows[0].value:
            return None
        old = rows[0]
        c = Candidate(old.id, old.layer, key, old.value, old.content, handle='m0')
        proposals = grounded_proposals(turn, [c], **opts)
        if len(proposals) != 1 or proposals[0]['relation'] != 'correction':
            return None
        proposal = proposals[0]
        if not bind(turn, proposal, c, **opts).ok:
            return None
        value = proposal['new_value']
        content = substitute_value(old.content, old.value, value)
        if not content or (verify is not None and verify(turn, key, value) is not True):
            return None
        with self._process_write_guard():
            self._refresh_if_changed()
            if [(m.id, m.content, m.value) for m in current()] != [(old.id, old.content, old.value)]:
                return None
            return self.save(content, memory_key=key, value=value, is_correction=True, deduplicate=False)

    def save(
        self,
        content: str,
        is_correction: bool = False,
        layer: str = "episodic",
        embedding: list | None = None,
        *,
        memory_key: str = "",
        subject: str = "",
        predicate: str = "",
        value: str = "",
        valid_at: datetime | None = None,
        expires_at: datetime | None = None,
        origin_session_id: str = "",
        min_salience: float | None = None,
        quarantine_on_reject: bool = False,
        mirror_target: str = "",
        mirror_hash: str = "",
        deduplicate: bool = True,
    ) -> Memory:
        """Store a validated fact without conflating similarity with identity."""
        self._ensure_writable()
        content = self._validate_content(content)
        self._validate_layer(layer)
        if layer == "quarantine":
            return self._save_quarantined(
                content,
                reason="explicit quarantine",
                embedding=embedding,
                origin_session_id=origin_session_id,
            )






        if not is_correction and is_session_noise(content):
            logger.debug("Mneme: 세션 잡음 저장 차단 — %s", content[:80])
            if quarantine_on_reject:
                return self._save_quarantined(
                    content,
                    reason="deterministic content guard",
                    embedding=embedding,
                    origin_session_id=origin_session_id,
                )
            raise SessionNoiseRejected(content)

        embedding = embedding if embedding is not None else self._embed(content)
        scores = self.salience_engine.evaluate(content, is_correction=is_correction)
        derived_key, derived_subject, derived_predicate, derived_value = self._derive_fact_fields(content)
        explicit_memory_key = self._normalize_memory_key(memory_key)
        suppress_auto_slot = (
            self._has_compound_portfolio_slots(content) and not explicit_memory_key
        )



        if suppress_auto_slot:


            memory_key = ""
            subject = str(subject or derived_subject)[:160]
            predicate = str(predicate or "")[:160]
            value = str(value or "")[:500]
        else:
            memory_key = self._normalize_memory_key(
                explicit_memory_key or derived_key or scores.get("memory_key", "")
            )
        if not suppress_auto_slot and derived_key and memory_key == self._normalize_memory_key(derived_key):
            subject = str(subject or derived_subject or scores.get("subject", ""))[:160]
            predicate = str(predicate or derived_predicate or scores.get("predicate", ""))[:160]
            value = str(value or derived_value or scores.get("value", ""))[:500]
        elif not suppress_auto_slot:
            subject = str(subject or scores.get("subject", "") or derived_subject)[:160]
            predicate = str(predicate or scores.get("predicate", "") or derived_predicate)[:160]
            value = str(value or scores.get("value", "") or derived_value)[:500]

        if (
            not is_correction
            and min_salience is not None
            and scores["salience"] < float(min_salience)
        ):
            if quarantine_on_reject:
                return self._save_quarantined(
                    content,
                    reason=f"salience {scores['salience']:.2f} below {float(min_salience):.2f}",
                    embedding=embedding,
                    origin_session_id=origin_session_id,
                )
            raise SessionNoiseRejected(content)

        mem = Memory(
            id=str(uuid.uuid4()),
            content=content,
            layer=layer,
            status="archived" if layer == "archive" else "active",
            salience=scores["salience"],
            confidence=scores["confidence"],
            is_user_corrected=scores["is_user_corrected"],
            tags=scores["tags"],
            source=scores["source"],
            entities=scores.get("entities", {}),
            memory_key=memory_key,
            subject=subject,
            predicate=predicate,
            value=value,
            valid_at=valid_at,
            expires_at=expires_at,
            origin_session_id=origin_session_id,
            mirror_target=(mirror_target if mirror_target in {"user", "memory"} else ""),
            mirror_hash=(
                re.sub(r"[^0-9a-f]", "", str(mirror_hash).lower())[:16]
                if mirror_target in {"user", "memory"}
                else ""
            ),
        )

        with self._process_write_guard():

            self._refresh_if_changed()
            collection = self._get_collection(layer)


            if memory_key and not is_correction:
                normalized_new = self._normalize_value(value, content)
                corrected_conflict = any(
                    old.is_user_corrected
                    and not old.is_expired()
                    and self._normalize_value(old.value, old.content) != normalized_new
                    for _, old in self._key_records(memory_key)
                )
                if corrected_conflict:
                    if quarantine_on_reject:
                        return self._save_quarantined(
                            content,
                            reason=f"conflicts with corrected slot {memory_key}",
                            embedding=embedding,
                            origin_session_id=origin_session_id,
                        )
                    raise SessionNoiseRejected(content)



            if memory_key and deduplicate:
                normalized_new = self._normalize_value(value, content)
                for existing_layer, old in self._key_records(memory_key):
                    if old.is_searchable_at() and self._normalize_value(old.value, old.content) == normalized_new:
                        if is_correction:
                            promoted = self._promote_duplicate_correction(old.id, existing_layer)
                            if promoted is not None:
                                self._bump_generation()
                                return promoted
                        reinforced = self._reinforce_locked(
                            old.id, self._get_collection(existing_layer)
                        )
                        if reinforced is not None:
                            self._bump_generation()
                            return reinforced

            dup_id = (
                self._find_dup(
                    embedding,
                    collection,
                    content=content,
                    memory_key=memory_key,
                    value=value,
                )
                if deduplicate
                else None
            )
            if dup_id is not None:
                if is_correction:
                    reinforced = self._promote_duplicate_correction(dup_id, layer)
                else:
                    reinforced = self._reinforce_locked(dup_id, collection)
                if reinforced is not None:
                    self._bump_generation()
                    return reinforced

            with self._lock_for(layer):
                collection.add(
                    ids=[mem.id], embeddings=[embedding],
                    documents=[content], metadatas=[mem.to_metadata()]
                )



            try:
                linked = self._link_related(
                    mem.id, mem.content, mem.entities, embedding, collection
                )
                if linked:
                    mem.relations = linked
            except Exception:
                logger.warning("Mneme relation linking failed after save", exc_info=True)
            try:
                self._flag_value_conflicts(mem, embedding, collection)
            except Exception:
                logger.warning("Mneme conflict flagging failed after save", exc_info=True)
            try:
                self._supersede_conflicts(mem)
            except Exception:
                logger.warning("Mneme supersede failed after save", exc_info=True)
            self._bump_generation()

        return mem



    def search(
        self, query: str, n_results: int = 5, layer: str = "all",
        entity_filter: dict | None = None, as_of: "datetime | None" = None,
    ) -> list[tuple[Memory, float]]:
        """
        하이브리드 검색: 벡터 + decay(salience floor) + 엔티티 보너스 + graph hop

        R3: layer="all"(기본) 이면 episodic + semantic 을 함께 검색해 통합 랭킹한다.
            이전 기본값("episodic")은 consolidation이 만든 semantic 패턴을
            툴 경로에서 영구히 접근 불가로 만들었다.
        최종 점수 = vector_sim×W_VECTOR + retrieval_strength×W_STRENGTH
                    + (salience/10)×W_SALIENCE + confidence×W_CONFIDENCE
                    + entity_bonus×W_ENTITY

        as_of: point-in-time 질의. 지정하면 그 시점에 현실에서 참이었던 기억만
               반환한다(무효화된 기억도 그 시점 기준으로 유효하면 포함).
               None(기본)이면 현재 유효한 기억을 우선하고 무효화된 것은 강등.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        query = query.strip()
        if not query:
            return []
        if len(query) > MAX_CONTENT_CHARS:
            raise ValueError(f"query exceeds {MAX_CONTENT_CHARS} characters")
        try:
            n_results = int(n_results)
        except (TypeError, ValueError) as exc:
            raise ValueError("n_results must be an integer") from exc
        n_results = max(1, min(n_results, MAX_SEARCH_RESULTS))




        self._refresh_if_changed()
        if layer in ("all", None, ""):
            layers = list(ALL_LAYERS)
        else:
            self._validate_layer(layer, searchable_only=True)
            layers = [layer]

        embedding = self._embed(query)
        query_grams = _ngrams(query)
        query_key = self._derive_query_key(query)

        merged: list[tuple[Memory, float, str]] = []
        for lyr in layers:
            try:
                merged.extend(
                    self._search_layer(
                        embedding, query_grams, lyr, n_results, entity_filter, as_of,
                        query_key=query_key,
                    )
                )
            except Exception as e:
                logger.warning("Mneme search failed on layer %s: %s", lyr, e)




        if query_key:
            selected_layers = set(layers)
            for keyed_layer, memory in self._key_records(query_key):
                if keyed_layer not in selected_layers or not memory.is_searchable_at(as_of):
                    continue
                exact_score = 1.0
                if keyed_layer == "archive":
                    exact_score *= ARCHIVE_SCORE_PENALTY
                merged.append((memory, exact_score, keyed_layer))




        deduped: list[tuple[Memory, float, str]] = []
        seen_keys: set[str] = set()
        seen_grams: list[set[str]] = []
        for mem, score, lyr in sorted(merged, key=lambda x: x[1], reverse=True):
            key = (
                f"{mem.memory_key}:{self._normalize_value(mem.value, mem.content)}"
                if mem.memory_key else _NON_WORD_RE.sub("", mem.content).lower()
            )
            if key in seen_keys:
                continue
            grams = _ngrams(mem.content)
            if grams and any(
                len(grams & prev) / max(1, min(len(grams), len(prev))) >= DEDUP_SIMILARITY
                for prev in seen_grams
            ):
                continue
            seen_keys.add(key)
            seen_grams.append(grams)
            deduped.append((mem, score, lyr))
            if len(deduped) >= n_results:
                break



        return [(mem, score) for mem, score, _lyr in deduped]

    def _search_layer(
        self, embedding: list, query_grams: set[str], layer: str, n_results: int,
        entity_filter: dict | None, as_of: "datetime | None" = None,
        *, query_key: str = "",
    ) -> list[tuple[Memory, float, str]]:
        """단일 레이어 검색 — 벡터+렉시컬 하이브리드 + graph hop. (Memory, score, layer) 반환."""

        collection = self._get_collection(layer)

        count = collection.count()
        if count == 0:
            return []

        results = collection.query(
            query_embeddings=[embedding],
            n_results=min(max(n_results * CANDIDATE_MULTIPLIER, CANDIDATE_MIN), count),
            include=["distances", "metadatas", "documents"]
        )
        if not results["ids"] or not results["ids"][0]:
            return []

        scored: list[tuple[Memory, float]] = []
        seen_ids: set[str] = set()

        for i, mem_id in enumerate(results["ids"][0]):
            doc  = results["documents"][0][i]
            meta = results["metadatas"][0][i]


            if meta is None:
                continue
            mem  = Memory.from_metadata(mem_id, doc or "", meta)
            if not mem.is_searchable_at(as_of):
                continue
            vector_sim = max(0.0, 1 - results["distances"][0][i])


            lexical = _lexical_containment(query_grams, mem.content)

            current_strength = mem.compute_retrieval_strength()

            entity_bonus = 0.0
            if entity_filter:
                for etype, values in entity_filter.items():
                    mem_ents = mem.entities.get(etype, [])
                    if not isinstance(mem_ents, list) or not isinstance(values, list):
                        continue
                    mem_ents_lc = {e.lower() for e in mem_ents if isinstance(e, str)}
                    if any(isinstance(v, str) and v.lower() in mem_ents_lc for v in values):
                        entity_bonus = min(1.0, entity_bonus + 0.5)

            key_bonus = 0.20 if query_key and mem.memory_key == query_key else 0.0

            final_score = (
                vector_sim       * W_VECTOR +
                lexical          * W_LEXICAL +
                current_strength * W_STRENGTH +
                (mem.salience / 10.0) * W_SALIENCE +
                mem.confidence   * W_CONFIDENCE +
                entity_bonus     * W_ENTITY +
                key_bonus
            )



            if as_of is None and mem.is_expired():
                final_score *= EXPIRED_SCORE_PENALTY
            if layer == "archive":
                final_score *= ARCHIVE_SCORE_PENALTY
            scored.append((mem, final_score))
            seen_ids.add(mem_id)




        prefetch_ids: list[str] = []
        _pf_seen: set[str] = set()
        for mem, _ in scored:
            for rel in mem.relations:
                rid = rel.get("id", "")
                if rid and not rel.get("archived") and rid not in seen_ids and rid not in _pf_seen:
                    _pf_seen.add(rid)
                    prefetch_ids.append(rid)

        hop_data: dict[str, tuple[str, dict]] = {}
        if prefetch_ids:
            rr = collection.get(ids=prefetch_ids, include=["metadatas", "documents"])
            r_ids   = rr.get("ids") or []
            r_docs  = rr.get("documents") or []
            r_metas = rr.get("metadatas") or []
            for j, rid in enumerate(r_ids):
                if j < len(r_docs) and j < len(r_metas):
                    if r_metas[j] is None:
                        continue
                    hop_data[rid] = (str(r_docs[j]), dict(r_metas[j]))

        hop_candidates: list[tuple[Memory, float]] = []
        for mem, score in scored:
            hop_count = 0
            for rel in mem.relations:
                if hop_count >= MAX_HOP_EXPAND:
                    break
                related_id = rel.get("id", "")
                if not related_id or rel.get("archived") or related_id in seen_ids:
                    continue
                rel_type   = rel.get("type", "related_topic")
                rel_weight = rel.get("weight", 0.7)
                hop_penalty = RELATION_HOP_WEIGHTS.get(rel_type, 0.65)



                is_contradicts = (rel_type == "contradicts")

                try:
                    fetched = hop_data.get(related_id)
                    if fetched is None:
                        continue
                    rdoc, rmeta = fetched
                    rel_mem = Memory.from_metadata(related_id, rdoc, rmeta)

                    if not rel_mem.is_searchable_at(as_of):
                        continue


                    if is_contradicts:
                        rel_created = rel_mem.created_at
                        if rel_created.tzinfo is None:
                            rel_created = rel_created.replace(tzinfo=timezone.utc)
                        mem_created = mem.created_at
                        if mem_created.tzinfo is None:
                            mem_created = mem_created.replace(tzinfo=timezone.utc)
                        if rel_created <= mem_created:
                            continue
                        hop_penalty *= 0.5

                    rel_score = (
                        score * hop_penalty * rel_weight * W_VECTOR +
                        _lexical_containment(query_grams, rel_mem.content) * W_LEXICAL +
                        rel_mem.compute_retrieval_strength() * W_STRENGTH +
                        (rel_mem.salience / 10.0) * W_SALIENCE +
                        rel_mem.confidence * W_CONFIDENCE
                    )
                    if self.provenance_ranking_enabled:
                        rel_score *= hop_provenance_multiplier(rel, enabled=True)
                    if as_of is None and rel_mem.is_expired():
                        rel_score *= EXPIRED_SCORE_PENALTY
                    if layer == "archive":
                        rel_score *= ARCHIVE_SCORE_PENALTY
                    hop_candidates.append((rel_mem, rel_score))
                    seen_ids.add(related_id)
                    hop_count += 1
                except Exception:
                    continue

        scored.extend(hop_candidates)
        scored.sort(key=lambda x: x[1], reverse=True)

        return [(mem, score, layer) for mem, score in scored[:max(n_results * 2, 10)]]



    def _reinforce(self, mem_id: str, layer: str) -> Optional[Memory]:
        """기억 강화 (공개 경로): 락 획득 후 _reinforce_locked에 위임."""
        with self._process_write_guard():
            collection = self._get_collection(layer)
            with self._lock_for(layer):
                memory = self._reinforce_locked(mem_id, collection)
            if memory is not None:
                self._bump_generation()
            return memory

    def _reinforce_locked(self, mem_id: str, collection) -> Optional[Memory]:
        """_reinforce와 동일하나 호출자가 이미 _write_lock 보유 시 재진입용 (RLock 이므로 안전)."""
        res = collection.get(ids=[mem_id], include=["metadatas", "documents"])
        if not res["ids"]:
            return None
        docs  = res.get("documents") or []
        metas = res.get("metadatas") or []
        if not docs or not metas:
            return None
        mem = Memory.from_metadata(mem_id, str(docs[0]), dict(metas[0]))


        now = _utcnow()
        last = mem.last_reinforced
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        if (now - last).total_seconds() < REINFORCE_COOLDOWN_SECS:
            return mem

        mem.reinforce()
        collection.update(ids=[mem_id], metadatas=[mem.to_metadata()])
        return mem

    def _submit_refine(self, fn) -> None:
        """P2-10: refine pool 제출 — 큐가 가득 찬 경우 drop (메모리 누수 방지)."""
        if not self._refine_sem.acquire(blocking=False):
            logger.debug("refine queue full (%d cap), dropping task", 64)
            return
        def _wrapped():
            try:
                fn()
            finally:
                self._refine_sem.release()
        self._refine_pool.submit(_wrapped)

    def _reinforce_async(self, mem_ids: list[str], layer: str) -> None:
        """P0-2: 읽기 경로에서 reinforce 분리 — ThreadPool에서 배치 처리.
        R4: 검색 노출 강화는 soft — strength 1.0 고정 금지 (부익부 루프 차단)."""
        ids = [i for i in mem_ids if i]
        if not ids:
            return

        def _run():
            with self._process_write_guard():
                collection = self._get_collection(layer)
                with self._lock_for(layer):
                    updated = self._reinforce_many_locked(ids, collection, soft=True)
                if updated:
                    self._bump_generation()

        self._submit_refine(_run)

    def mark_used(self, memories: list[Memory]) -> int:
        """Reinforce only memories a consumer actually used.

        An explicitly used archive record is promoted back to episodic. Merely
        appearing in a search candidate list never calls this method.
        """
        used = 0
        with self._process_write_guard():
            for memory in memories:
                if not isinstance(memory, Memory):
                    continue
                layer = memory.layer
                if layer == "archive":
                    got = self.archive.get(
                        ids=[memory.id], include=["documents", "metadatas", "embeddings"]
                    )
                    docs = got.get("documents") or []
                    metas = got.get("metadatas") or []
                    embeddings = got.get("embeddings")
                    if not got.get("ids") or not docs or not metas or embeddings is None:
                        continue
                    promoted = Memory.from_metadata(memory.id, str(docs[0]), dict(metas[0]))
                    promoted.layer = "episodic"
                    promoted.status = "active"
                    promoted.reinforce(soft=True)
                    with self._lock_for("episodic"), self._lock_for("archive"):
                        self.episodic.add(
                            ids=[promoted.id],
                            documents=[promoted.content],
                            metadatas=[promoted.to_metadata()],
                            embeddings=[embeddings[0]],
                        )
                        self.archive.delete(ids=[promoted.id])
                    used += 1
                    continue
                if layer not in ACTIVE_LAYERS:
                    continue
                collection = self._get_collection(layer)
                with self._lock_for(layer):
                    used += self._reinforce_many_locked([memory.id], collection, soft=True)
            if used:
                self._bump_generation()
        return used

    def _reinforce_many_locked(self, mem_ids: list[str], collection, soft: bool = False) -> int:
        """배치 reinforce: 1 get + 1 update. 쿨다운 통과 항목만 갱신."""
        res = collection.get(ids=mem_ids, include=["metadatas", "documents"])
        ids = res.get("ids") or []
        if not ids:
            return 0
        docs  = res.get("documents") or []
        metas = res.get("metadatas") or []
        now = _utcnow()
        upd_ids: list[str] = []
        upd_metas: list[dict] = []
        for i, mid in enumerate(ids):
            if i >= len(docs) or i >= len(metas):
                continue
            mem = Memory.from_metadata(mid, str(docs[i]), dict(metas[i]))
            last = mem.last_reinforced
            if last.tzinfo is None:
                last = last.replace(tzinfo=timezone.utc)
            if (now - last).total_seconds() < REINFORCE_COOLDOWN_SECS:
                continue
            mem.reinforce(soft=soft)
            upd_ids.append(mid)
            upd_metas.append(mem.to_metadata())
        if upd_ids:
            collection.update(ids=upd_ids, metadatas=upd_metas)
        return len(upd_ids)



    def delete(self, mem_id: str, layer: str = "episodic") -> bool:
        """Explicit physical purge with backlink cleanup across every layer."""
        self._validate_layer(layer)
        with self._process_write_guard():
            collection = self._get_collection(layer)
            target = collection.get(ids=[mem_id])
            if not target.get("ids"):
                return False
            for other_layer in VALID_LAYERS:
                other_collection = self._get_collection(other_layer)
                all_res = other_collection.get(include=["documents", "metadatas"])
                docs = all_res.get("documents") or []
                metas = all_res.get("metadatas") or []
                update_ids: list[str] = []
                update_metas: list[dict] = []
                for index, other_id in enumerate(all_res.get("ids") or []):
                    if other_id == mem_id or index >= len(docs) or index >= len(metas):
                        continue
                    if docs[index] is None or metas[index] is None:
                        continue
                    other_mem = Memory.from_metadata(
                        other_id, str(docs[index]), dict(metas[index])
                    )
                    if other_mem.remove_relation(mem_id):
                        update_ids.append(other_id)
                        update_metas.append(other_mem.to_metadata())
                if update_ids:
                    with self._lock_for(other_layer):
                        other_collection.update(ids=update_ids, metadatas=update_metas)
            try:
                with self._lock_for(layer):
                    collection.delete(ids=[mem_id])
                self._bump_generation()
                return True
            except Exception as e:
                logger.warning("Mneme delete failed %s: %s", mem_id[:8], e)
                return False

    def tombstone(self, mem_id: str, layer: str = "episodic", *, reason: str = "") -> bool:
        """Hide a memory without destroying its audit history."""
        self._validate_layer(layer)
        with self._process_write_guard(), self._lock_for(layer):
            collection = self._get_collection(layer)
            result = collection.get(ids=[mem_id], include=["documents", "metadatas"])
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            if not result.get("ids") or not docs or not metas:
                return False
            memory = Memory.from_metadata(mem_id, str(docs[0]), dict(metas[0]))
            memory.status = "tombstoned"
            memory.quarantine_reason = reason[:300]
            memory.updated_at = _utcnow()
            collection.update(ids=[mem_id], metadatas=[memory.to_metadata()])
            self._bump_generation()
            return True



    def run_decay(self) -> dict:
        """Update strength and archive weak memories; never auto-delete history."""
        stats: dict = {"updated": 0, "archived": 0, "deleted": 0}
        changed = False
        with self._process_write_guard():
            for layer in ACTIVE_LAYERS:
                collection = self._get_collection(layer)
                if collection.count() == 0:
                    continue

                results = collection.get(include=["metadatas", "documents", "embeddings"])
                docs_all = results.get("documents") or []
                metas_all = results.get("metadatas") or []
                embeddings_all = results.get("embeddings")

                for index, mem_id in enumerate(results.get("ids") or []):
                    if index >= len(docs_all) or index >= len(metas_all):
                        continue
                    if docs_all[index] is None or metas_all[index] is None:
                        continue

                    fresh = collection.get(ids=[mem_id], include=["metadatas"])
                    metas_all[index] = fresh["metadatas"][0]
                    mem = Memory.from_metadata(
                        mem_id, str(docs_all[index]), dict(metas_all[index])
                    )
                    strength = mem.compute_retrieval_strength()

                    if strength < ARCHIVE_THRESHOLD:
                        embedding = (
                            embeddings_all[index]
                            if embeddings_all is not None and index < len(embeddings_all)
                            else self._embed(mem.content)
                        )


                        for other_layer in SEARCHABLE_LAYERS:
                            other_collection = self._get_collection(other_layer)
                            related = other_collection.get(include=["documents", "metadatas"])
                            update_ids: list[str] = []
                            update_metas: list[dict] = []
                            r_docs = related.get("documents") or []
                            r_metas = related.get("metadatas") or []
                            for rel_index, other_id in enumerate(related.get("ids") or []):
                                if rel_index >= len(r_docs) or rel_index >= len(r_metas):
                                    continue
                                if r_docs[rel_index] is None or r_metas[rel_index] is None:
                                    continue
                                other = Memory.from_metadata(
                                    other_id, str(r_docs[rel_index]), dict(r_metas[rel_index])
                                )
                                if any(
                                    r.get("id") == mem_id and not r.get("archived")
                                    for r in other.relations
                                ) and other.remove_relation(mem_id):
                                    update_ids.append(other_id)
                                    update_metas.append(other.to_metadata())
                            if update_ids:
                                with self._lock_for(other_layer):
                                    other_collection.update(ids=update_ids, metadatas=update_metas)

                        mem.layer = "archive"
                        mem.status = "archived"
                        mem.strength = strength
                        mem.relations = [dict(relation, archived=True) for relation in mem.relations]
                        archived_meta = dict(metas_all[index])
                        archived_meta.update(mem.to_metadata())
                        with self._lock_for(layer), self._lock_for("archive"):
                            self.archive.upsert(
                                ids=[mem_id],
                                embeddings=[embedding],
                                documents=[mem.content],
                                metadatas=[archived_meta],
                            )
                            collection.delete(ids=[mem_id])
                        stats["archived"] += 1
                        changed = True
                    else:
                        mem.strength = strength
                        with self._lock_for(layer):
                            collection.update(ids=[mem_id], metadatas=[mem.to_metadata()])
                        stats["updated"] += 1
                        changed = True
            if changed:
                self._bump_generation()
        return stats

    def stats(self) -> dict:
        conflicts = 0
        for layer in ACTIVE_LAYERS:



            result = self._get_collection(layer).get(
                include=["documents", "metadatas"]
            )
            documents = result.get("documents") or []
            metadatas = result.get("metadatas") or []
            for index, mem_id in enumerate(result.get("ids") or []):
                if index >= len(documents) or index >= len(metadatas):
                    continue
                if documents[index] is None or metadatas[index] is None:
                    continue
                memory = Memory.from_metadata(
                    mem_id, str(documents[index]), dict(metadatas[index])
                )
                if any(
                    relation.get("type") == "contradicts"
                    for relation in memory.relations
                ):
                    conflicts += 1
        return {
            "episodic": self.episodic.count(),
            "semantic":  self.semantic.count(),
            "archive":   self.archive.count(),
            "quarantine": self.quarantine.count(),
            "conflicts": conflicts,
        }

    def shutdown(self) -> None:
        """H5: ThreadPool graceful shutdown"""
        self._refine_pool.shutdown(wait=False, cancel_futures=True)
        try:
            self.client.close()
        except Exception:
            logger.debug("Mneme client close failed", exc_info=True)
