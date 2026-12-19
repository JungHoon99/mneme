"""
Mneme - 뇌 구조 기반 AI 메모리 시스템
데이터 모델 정의
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional
import json
import math
from .relation_provenance import make_provenance, merge_provenance, normalize_relations


STABILITY_MAX = 10.0


SALIENCE_FLOOR_TIERS: tuple[tuple[float, float], ...] = (
    (9.0, 0.65),
    (8.0, 0.50),
    (7.0, 0.35),
)
CORRECTED_FLOOR = 0.80

VALID_MEMORY_STATUSES = frozenset({"active", "archived", "quarantined", "tombstoned"})


SOFT_REINFORCE_BASE = 0.45
SOFT_REINFORCE_PER_SALIENCE = 0.055


def _utcnow() -> datetime:
    """항상 UTC-aware datetime 반환 (M5)"""
    return datetime.now(timezone.utc)


@dataclass
class Memory:
    id: str
    content: str
    layer: str = "episodic"


    strength: float = 1.0
    stability: float = 1.0
    last_accessed: datetime = field(default_factory=_utcnow)
    access_count: int = 0

    last_reinforced: datetime = field(default_factory=_utcnow)


    salience: float = 5.0
    is_user_corrected: bool = False
    emotion_weight: float = 1.0


    confidence: float = 1.0
    source: str = "extracted"



    tags: list = field(default_factory=list)
    entities: dict = field(default_factory=dict)
    relations: list = field(default_factory=list)




    memory_key: str = ""
    subject: str = ""
    predicate: str = ""
    value: str = ""
    mirror_target: str = ""
    mirror_hash: str = ""



    status: str = "active"
    quarantine_reason: str = ""
    expires_at: Optional[datetime] = None
    origin_session_id: str = ""

    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)








    valid_at: Optional[datetime] = None
    invalid_at: Optional[datetime] = None
    expired_at: Optional[datetime] = None
    superseded_by: str = ""

    @property
    def related_ids(self) -> list[str]:
        """relations에서 파생되는 읽기 전용 id 목록 (M2: 단일 소스화)"""
        return [r["id"] for r in self.relations if r.get("id") and not r.get("archived")]

    def effective_valid_at(self) -> datetime:
        """유효 시작 시점 — valid_at이 없으면 created_at으로 대체."""
        dt = self.valid_at or self.created_at
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt

    def is_expired(self) -> bool:
        """시스템에서 무효화된 기억인가 (검색 랭킹에서 강등 대상)."""
        return self.expired_at is not None

    def is_searchable_at(self, when: Optional[datetime] = None) -> bool:
        """Whether this record may participate in recall at ``when``."""
        if self.status in {"quarantined", "tombstoned"}:
            return False
        when = when or _utcnow()
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if self.expires_at is not None:
            expires = self.expires_at
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if when >= expires:
                return False
        return self.is_valid_at(when)

    def is_valid_at(self, when: Optional[datetime] = None) -> bool:
        """지정 시점(기본 현재)에 이 기억이 현실에서 참이었는가.

        point-in-time 질의의 기반. invalid_at이 찍혀도 그 이전 시점 조회에는
        여전히 참으로 응답한다 — 이것이 삭제가 아니라 구간 마킹인 이유다.
        """
        when = when or _utcnow()
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if when < self.effective_valid_at():
            return False
        if self.invalid_at is not None:
            inv = self.invalid_at
            if inv.tzinfo is None:
                inv = inv.replace(tzinfo=timezone.utc)
            if when >= inv:
                return False
        return True

    def invalidate(self, at: Optional[datetime] = None, superseded_by: str = "") -> None:
        """사실이 더 이상 참이 아님을 기록. 내용은 그대로 보존한다.

        Graphiti의 resolve_edge_contradictions와 같은 방식:
        invalid_at = 새 사실이 유효해진 시점, expired_at = 시스템이 처리한 시각.
        """
        now = _utcnow()
        self.invalid_at = at or now
        self.expired_at = now
        if superseded_by:
            self.superseded_by = superseded_by
        self.updated_at = now

    def _stability_scale(self) -> float:
        """망각 곡선의 S(시간 상수) — salience/access/correction 보정 포함."""
        salience_multiplier = 1.0 + (self.salience / 10.0) * 2.0
        access_bonus = 1.0 + math.log1p(self.access_count) * 0.5
        correction_bonus = 3.0 if self.is_user_corrected else 1.0
        return max(1e-6, self.stability * salience_multiplier * access_bonus * correction_bonus)

    def compute_current_strength(self) -> float:
        """
        Ebbinghaus 망각 곡선 기반 현재 기억 강도 계산
        R(t) = e^(-t / (S × 24))
        S = stability × salience_multiplier × access_bonus × correction_bonus
        """
        now = _utcnow()

        last = self.last_accessed
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        t_hours = max(0.0, (now - last).total_seconds() / 3600)

        S = self._stability_scale()
        return max(0.0, min(1.0, math.exp(-t_hours / (S * 24))))

    def retention_floor(self) -> float:
        """R1: salience로 보장되는 strength 하한. 중요한 기억이 미열람으로 묻히는 것 방지."""
        if self.is_user_corrected:
            return CORRECTED_FLOOR
        for threshold, floor in SALIENCE_FLOOR_TIERS:
            if self.salience >= threshold:
                return floor
        return 0.0

    def compute_retrieval_strength(self) -> float:
        """R1: 검색 랭킹에 쓰는 strength — 자연 감쇠값과 salience 하한 중 큰 값."""
        return max(self.compute_current_strength(), self.retention_floor())

    def soft_reinforce_ceiling(self) -> float:
        """R4: 검색 노출로 도달 가능한 strength 상한 (salience 비례)."""
        if self.is_user_corrected:
            return 1.0
        return max(0.0, min(1.0, SOFT_REINFORCE_BASE + SOFT_REINFORCE_PER_SALIENCE * self.salience))

    def reinforce(self, soft: bool = False) -> None:
        """
        기억 강화 — 간격 반복 효과. stability 포화 함수로 무한 증가 방지 (H1)

        soft=True (R4): 검색 노출로 인한 약한 강화. strength를 1.0으로 올리지 않고
        salience 비례 ceiling까지만 회복시킨다. last_accessed를 ceiling에 해당하는
        과거 시점으로 설정해 망각 곡선과 일관성을 유지한다.
        """


        strength_before = self.compute_current_strength()

        self.access_count += 1

        gain = 0.3 * (1.0 - self.stability / STABILITY_MAX)
        self.stability = min(STABILITY_MAX, self.stability + max(0.01, gain))

        now = _utcnow()
        self.last_reinforced = now
        if soft:

            target = max(strength_before, self.soft_reinforce_ceiling())
            if target >= 1.0:
                self.last_accessed = now
                self.strength = 1.0
            else:

                offset_hours = -math.log(max(target, 1e-9)) * self._stability_scale() * 24
                self.last_accessed = now - timedelta(hours=offset_hours)
                self.strength = target
        else:
            self.last_accessed = now
            self.strength = 1.0
        self.updated_at = now

    def add_relation(
        self, other_id: str, rel_type: str, weight: float, *,
        origin: str = "unknown", confidence: str = "ambiguous", version: int = 1,
    ) -> bool:
        """Update type/weight while protecting the strongest existing evidence."""
        provenance = make_provenance(origin, confidence, version)
        for r in self.relations:
            if r.get("id") == other_id:
                r.update(merge_provenance(r, provenance))
                r.pop("archived", None)
                r["type"] = rel_type
                r["weight"] = weight
                self.updated_at = _utcnow()
                return False
        self.relations.append({"id": other_id, "type": rel_type, "weight": weight, **provenance})
        self.updated_at = _utcnow()
        return True

    def remove_relation(self, other_id: str) -> bool:
        """특정 id와의 관계 제거. dangling ref 정리용 (C4)"""
        before = len(self.relations)
        self.relations = [r for r in self.relations if r.get("id") != other_id]
        if len(self.relations) < before:
            self.updated_at = _utcnow()
            return True
        return False

    def to_metadata(self) -> dict:
        """ChromaDB 저장용 메타데이터 — tags/relations은 JSON 직렬화 (M4)

        ⚠️ ChromaDB는 metadata 값에 None을 허용하지 않는다. bi-temporal 필드는
        미설정을 빈 문자열로 표현하고, from_metadata에서 다시 None으로 되돌린다.
        """
        return {
            "layer": self.layer,
            "strength": self.strength,
            "stability": self.stability,
            "last_accessed": self.last_accessed.isoformat(),
            "last_reinforced": self.last_reinforced.isoformat(),
            "access_count": self.access_count,
            "salience": max(0.0, min(10.0, self.salience)),
            "is_user_corrected": int(self.is_user_corrected),
            "emotion_weight": self.emotion_weight,
            "confidence": max(0.0, min(1.0, self.confidence)),
            "source": self.source,
            "tags": json.dumps(self.tags, ensure_ascii=False),
            "entities": json.dumps(self.entities, ensure_ascii=False),
            "relations": json.dumps(self.relations, ensure_ascii=False),
            "has_conflict": int(
                any(relation.get("type") == "contradicts" for relation in self.relations)
            ),
            "memory_key": self.memory_key,
            "subject": self.subject,
            "predicate": self.predicate,
            "value": self.value,
            "mirror_target": self.mirror_target,
            "mirror_hash": self.mirror_hash,
            "status": self.status if self.status in VALID_MEMORY_STATUSES else "active",
            "quarantine_reason": self.quarantine_reason,
            "expires_at": self.expires_at.isoformat() if self.expires_at else "",
            "origin_session_id": self.origin_session_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),

            "valid_at": self.valid_at.isoformat() if self.valid_at else "",
            "invalid_at": self.invalid_at.isoformat() if self.invalid_at else "",
            "expired_at": self.expired_at.isoformat() if self.expired_at else "",
            "superseded_by": self.superseded_by or "",
        }


    @classmethod
    def from_metadata(cls, id: str, content: str, meta: dict) -> "Memory":
        """ChromaDB 메타데이터에서 복원 — 범위 클램프 + 안전 파싱 (C1 수정)"""

        def _safe_float(val, default: float, lo: float = -1e9, hi: float = 1e9) -> float:
            try:
                return max(lo, min(hi, float(val)))
            except (TypeError, ValueError):
                return default

        def _safe_int(val, default: int) -> int:
            try:
                return int(float(val))
            except (TypeError, ValueError):
                return default

        def _safe_json(val, default):
            if not val:
                return default
            try:
                return json.loads(val)
            except (TypeError, ValueError, json.JSONDecodeError):
                return default

        def _safe_dt(val: str) -> datetime:
            try:
                dt = datetime.fromisoformat(val)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except (TypeError, ValueError):
                return _utcnow()

        def _opt_dt(val) -> Optional[datetime]:
            """bi-temporal 필드 역직렬화 — "" 또는 파싱 실패는 None (미설정)."""
            if not val:
                return None
            try:
                dt = datetime.fromisoformat(str(val))
                return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
            except (TypeError, ValueError):
                return None


        raw_tags = meta.get("tags", "[]")
        try:
            tags = json.loads(raw_tags) if raw_tags else []
            if not isinstance(tags, list):
                tags = []
        except (ValueError, TypeError):

            tags = [t for t in raw_tags.split(",") if t] if raw_tags else []


        _last_acc = _safe_dt(meta.get("last_accessed", ""))
        _last_reinf_raw = meta.get("last_reinforced")
        _last_reinf = _safe_dt(_last_reinf_raw) if _last_reinf_raw else _last_acc

        return cls(
            id=id,
            content=content,
            layer=meta.get("layer", "episodic"),
            strength=_safe_float(meta.get("strength"), 1.0, 0.0, 1.0),
            stability=_safe_float(meta.get("stability"), 1.0, 0.0, STABILITY_MAX),
            last_accessed=_last_acc,
            last_reinforced=_last_reinf,
            access_count=_safe_int(meta.get("access_count"), 0),
            salience=_safe_float(meta.get("salience"), 5.0, 0.0, 10.0),
            is_user_corrected=bool(_safe_int(meta.get("is_user_corrected"), 0)),
            emotion_weight=_safe_float(meta.get("emotion_weight"), 1.0),
            confidence=_safe_float(meta.get("confidence"), 1.0, 0.0, 1.0),
            source=meta.get("source", "extracted"),
            tags=tags,
            entities=_safe_json(meta.get("entities"), {}),
            relations=normalize_relations(_safe_json(meta.get("relations"), [])),
            memory_key=str(meta.get("memory_key") or ""),
            subject=str(meta.get("subject") or ""),
            predicate=str(meta.get("predicate") or ""),
            value=str(meta.get("value") or ""),
            mirror_target=str(meta.get("mirror_target") or ""),
            mirror_hash=str(meta.get("mirror_hash") or ""),
            status=(
                str(meta.get("status") or ("archived" if meta.get("layer") == "archive" else "active"))
                if str(meta.get("status") or ("archived" if meta.get("layer") == "archive" else "active"))
                in VALID_MEMORY_STATUSES else "active"
            ),
            quarantine_reason=str(meta.get("quarantine_reason") or ""),
            expires_at=_opt_dt(meta.get("expires_at")),
            origin_session_id=str(meta.get("origin_session_id") or ""),
            created_at=_safe_dt(meta.get("created_at", "")),
            updated_at=_safe_dt(meta.get("updated_at", "")),


            valid_at=_opt_dt(meta.get("valid_at")),
            invalid_at=_opt_dt(meta.get("invalid_at")),
            expired_at=_opt_dt(meta.get("expired_at")),
            superseded_by=str(meta.get("superseded_by") or ""),
        )
