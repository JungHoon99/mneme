"""Mneme salience evaluation and deterministic memory-noise guards."""
import json
import logging
import re


logger = logging.getLogger(__name__)


_SALIENCE_SYSTEM = """You are evaluating the importance of an AI memory entry. Respond with JSON only.

Respond with ONLY this JSON object (no other text):
{"salience": <0-10 float>, "confidence": <0.0-1.0 float>, "is_user_corrected": false, "tags": ["tag1", "tag2"], "source": "extracted", "entities": {"person": [], "project": [], "technology": [], "concept": []}, "memory_key": "stable.subject.predicate", "subject": "subject", "predicate": "predicate", "value": "current value"}

Decide salience by asking: "Will this still be TRUE and USEFUL in 6 months?"

Score 9-10 — permanent identity or hard contact/spec data:
  birth year, school, email, phone number, official address,
  a stated long-term rule the user set for the assistant.
Score 7-8 — durable decisions and configurations:
  target allocations, monthly contribution amounts, tech stack,
  recurring habits with a fixed schedule, project conventions.
Score 4-6 — background traits with no specific value attached.
Score 1-3 — SINGLE PAST EVENTS. Anything the user did once.
  Marker words: 오늘/어제/방금/아까 (today/yesterday/just now),
  ate, watched, opened, clicked, ran, tested, committed, restarted.
  These are session logs, not memory. Score them 1-2.
Score 0 — transient values that expire within a day:
  today's weather, current price, current queue length.

CRITICAL: a one-time action is NEVER above 3, even if it names a
real product, ticker, or tool. "The user ran the tests" = 1.
A number in the text does NOT make it important — ask whether the
number is a *setting* (durable, 7-8) or a *reading* (transient, 0-2).

- is_user_corrected: always false here (set externally)
- confidence 1.0: user stated directly; 0.7: strongly implied; 0.5: inferred
- entities: extract proper nouns only, empty list if none found
- memory_key identifies a stable fact slot, never its current value. Examples:
  user.portfolio.allocation, user.response.language, project.contact.email.
  Leave it empty when a stable slot cannot be identified."""

_SALIENCE_USER_PREFIX = "Memory content to evaluate:\n"

_EXTRACT_SYSTEM = """You extract durable facts about the user from a conversation.
Return ONLY a JSON array of zero to five Korean declarative sentences.

Use the User message as the factual source. The Assistant message is context only:
never turn the assistant's claims, actions, promises, diagnostics, or completion reports
into facts about the user.

Extract only durable decisions, agreements, numeric settings, constraints, deadlines,
recurring rules, or stable profile facts. Return [] when none exist; never fill the array
just to produce an answer.

Rules:
- Use only names and numbers that appear in the conversation.
- Do not extract vague interest/preference/"currently using" observations, one-time actions, project progress, or session worklogs.
- Do not extract unsupported negative observations. When the User explicitly corrects an old fact, extract the replacement current rule even if the correction negates the old rule; prefer a positive standalone formulation when possible.
- Every fact must name its subject in the first clause: 사용자, or the project,
  setting, or decision it is about (e.g. Mneme, 포트폴리오, 월 적립액).
  Never start with a pronoun or with the assistant. End as a complete Korean plain-form sentence.
- Every fact must stand alone: do not use context-dependent phrases such as "이 규칙", "그것", or "해당 내용".
- Merge closely related wording about one stable slot, but emit separate facts for independent slots such as target allocation, monthly allocation, and QLD entry eligibility.
- No markdown and no explanation outside the JSON array.

The following is fake format-only data. Never copy it:
["사용자는 반려묘 사료를 저알러지 제품으로 바꿨다", "사용자는 주말 러닝 거리를 7km로 정했다"]"""

_EXTRACT_USER_PREFIX = "Conversation to analyze:\n"
_CONTEXT_DEPENDENT_FACT_RE = re.compile(
    r"^사용자[는가]\s*(?:이|그|해당)\s*(?:규칙|내용|설정|요청|사항|것)(?:을|를|은|는|이|가|도|에|으로|처럼|$)"
)
_ALLOWED_SUBJECT_RE = re.compile(
    r"^\s*(?:사용자|Mneme|"
    r"(?:투자\s*)?포트폴리오|월\s*적립(?:액)?|(?:적립\s*)?배분)"
)
_DECISION_PREDICATE_RE = re.compile(
    r"확정|결정|변경|설정|유지|금지|제한|상한|하한|규칙|기준|원칙|배분|적립|이어야|여야\s*한다|해야\s*한다"
)
_REJECTED_SUBJECT_RE = re.compile(
    r"^\s*(?:(?:이|그|해당|저)\s*(?:규칙|내용|설정|요청|사항|것|값|방식)"
    r"|제가|저는|우리는|어시스턴트|Assistant|시스템|모델|Claude|GPT)"
)
_NON_DURABLE_SESSION_STATEMENT_RE = re.compile(

    r"(?:시장|경제|현재)\s*상황.{0,12}?따라\s*(?:달라|바뀌|변경|조정)"

    r"|^\s*(?:Mneme)(?:\s+[^\s은는이가]+){0,4}.{0,30}?"
    r"(?:게이트웨이.{0,12}?재시작(?:이|할)?\s*필요|"
    r"테스트.{0,16}?\d+\s*개.{0,12}?(?:통과|실패))"

    r"|(?:오늘|어제|방금|이번\s*세션).{0,30}?"
    r"(?:테스트|검증|배포|구현|게이트웨이).{0,20}?"
    r"(?:실행|완료|통과|실패|재시작)",
    re.IGNORECASE,
)


def _is_non_durable_session_statement(text: str) -> bool:
    """Reject session receipts while preserving stable project configuration."""
    return bool(_NON_DURABLE_SESSION_STATEMENT_RE.search(text.strip()))


def is_extractable_fact(fact: str) -> bool:
    """Apply the deterministic trust boundary for model-extracted facts."""
    text = str(fact or "").strip()
    if (
        not text
        or _REJECTED_SUBJECT_RE.search(text)
        or _CONTEXT_DEPENDENT_FACT_RE.search(text)
        or _is_non_durable_session_statement(text)
    ):
        return False
    if not _PREDICATE_END_RE.search(text):
        return False
    if _ALLOWED_SUBJECT_RE.search(text):
        return True
    head = text[:20]
    return bool(
        _TOPIC_MARKER_RE.search(head)
        and _DECISION_PREDICATE_RE.search(text)
    )


GENERIC_SALIENCE_CAP = 3.0
GENERIC_MIN_LEN = 45

_GENERIC_PATTERNS = [
    re.compile(p) for p in (
        r"^사용자[는가].{0,30}관심\s*(이|있|을)",
        r"^사용자[는가].{0,30}(선호|좋아)한다$",
        r"^사용자[는가].{0,30}(사용|진행)\s*(중이다|한다)$",
        r"^사용자[는가].{0,30}할\s*수\s*있다$",
        r"^사용자가?\s*X에\s*대해",
        r"^사용자[는가].{0,20}특정\s*주제",
        r"^User (is interested in|wants to know|is looking for|prefers)",
        r"^사용자[는가].{0,30}(추가\s*매수했|물었)다$",


        r"^사용자[는가].{0,60}(사용|이용)하고\s*있다$",
        r"^사용자[는가].{0,60}(을|를)\s*(사용|이용|진행)한다$",
    )
]


_LIST_SEP_RE = re.compile(r"[·,、/]")


def _is_generic(content: str) -> bool:
    """내용 없는 일반 관찰문 여부. 길고 구체적인 문장은 제외."""
    text = content.strip()

    effective_len = len(_LIST_SEP_RE.sub("", text))
    if effective_len >= GENERIC_MIN_LEN and not any(
        p.search(text) for p in _GENERIC_PATTERNS
    ):
        return False
    if effective_len >= GENERIC_MIN_LEN:

        if len(re.findall(r"\d", text)) >= 3:
            return False
        return True

    if len(re.findall(r"\d", text)) >= 3:
        return False
    return any(p.search(text) for p in _GENERIC_PATTERNS)


_COLLOQUIAL_END_RE = re.compile(
    r"(?:있었어|없었어|했었어|됐어|랐어|났어|왔어|갔어|였어|"
    r"실패했어|성공했어|고장났어|"
    r"거야|잖아|구나|더라)\s*[.!?]*$"
)


_FORMAL_POLITE_END_RE = re.compile(
    r"(?:습니다|읍니다|입니다|됩니다|합니다|립니다|십니다|"
    r"납니다|봅니다|칩니다|집니다|깁니다|낍니다)\s*[.!?]*$"
)


_TLD_SUFFIXES = r"com|net|org|io|dev|kr|co|ai|me|app|gov|edu"


_TECH_PROPER_NOUNS = (
    r"MySQL|PostgreSQL|SQLite|Redis|Kafka|Elasticsearch|MongoDB|Django|Flask|FastAPI"
    r"|React|Vue|Next|Node|Python|Java|Kotlin|Swift|Rust|Golang|Docker|Kubernetes"
    r"|Nginx|Celery|Airflow|Spark|Hadoop|GraphQL|Terraform|Ansible|Jenkins|Vercel"
    r"|ChromaDB|Ollama|Anthropic|OpenAI|Notion|Slack|Discord|GitHub|GitLab"
)
_CODE_TOKEN_RE = re.compile(
    r"\w+\(\)"
    r"|[A-Za-z]+/[A-Za-z]+(?:가|는|이|을)"

    rf"|(?<![.@\w])(?!(?:{_TLD_SUFFIXES}|{_TECH_PROPER_NOUNS})(?:했다|했어|이다|였다))"
    r"[A-Za-z]{3,}(?:했다|했어|이다|였다)"
)


_INTERNAL_TERMS = (
    "고아 레코드", "ghost 레코드", "hnsw", "chromadb", "episodic 컬렉션",
    "semantic 컬렉션", "메타데이터가 삭제", "벡터 인덱스", "재임베딩",
    "임베딩 모델", "mneme_search", "salience 값", "검색 전체가 실패",
    "기억을 꺼내는 기능", "회수 품질",


    "launchctl", "kickstart", "systemctl", "mneme_core", "gateway_delayed",
    "게이트웨이 프로세스", "게이트웨이를 재시작", "게이트웨이가 재시작",
    "pid는", "pid가", "프로세스의 pid", "저장 가드", "세션 잡음",
    "필터가 전혀", "새 결함", "false positive", "회귀 테스트",
)


_STAR_COUNT_RE = re.compile(r"\(\s*\d+(?:\.\d+)?\s*k\s*\)", re.IGNORECASE)


_R11_FRAGMENT_MAX_LEN = 25
_KOREAN_CHAR_RE = re.compile(r"[가-힣]")
_STRUCTURED_RE = re.compile(r"[:：]")

_PREDICATE_END_RE = re.compile(
    r"(?:다|요|어|여|네|지|까|나|군|걸|데|"
    r"음|함|임|됨|짐|감|옴|김|"
    r"줘|봐|와|해)\s*[.!?]*$"
)


def _is_fragment(content: str) -> bool:
    """서술어가 잘려나간 짧은 명사구 조각 여부 (R11)."""
    text = content.strip()
    if not text:
        return False

    if not _KOREAN_CHAR_RE.search(text):
        return False

    if _STRUCTURED_RE.search(text):
        return False

    if len(_LIST_SEP_RE.sub("", text)) > _R11_FRAGMENT_MAX_LEN:
        return False
    return not _PREDICATE_END_RE.search(text)


_GOAL_AS_STATE_RE = re.compile(r"까지\s*\S{0,6}(?:보유|가지고|모았|달성|모아)")


def _distorts_goal_as_state(text: str) -> bool:
    """목표치를 현재 보유량으로 뒤바꾼 왜곡 여부 (R13)."""
    return bool(_GOAL_AS_STATE_RE.search(text))


_TRANSIENT_VALUE_RE = re.compile(
    r"(?:현재|지금|오늘|방금|어제)\s*[:\s]*[$₩]?\s*[\d,]+(?:\.\d+)?\s*%?"
)

_DELTA_ARROW_RE = re.compile(r"[\d,.]+\s*%?\s*(?:→|->|⇒)\s*(?:현재|[$₩]?[\d,.])")


_MARKET_INSTRUMENT = (
    r"VIX|코스피|코스닥|나스닥|다우|S&P|브렌트|Brent|WTI|국채|"
    r"\d+년물|금리|유가|환율|원/달러|스프레드|지수|금값"
)
_TRANSIENT_INSTRUMENT_RE = re.compile(
    rf"(?:현재|지금|오늘|방금|어제).{{0,12}}?(?:{_MARKET_INSTRUMENT})"
    rf".{{0,10}}?[$₩]?[\d,]+(?:\.\d+)?",
    re.IGNORECASE,
)


_EPHEMERAL_DOMAIN_RE = re.compile(
    r"(?:기온|최고\s*\d+도|최저\s*\d+도|\d+\s*도(?:까지|이고|입니다|다)|강수(?:확률)?|"
    r"비\s*예보|눈\s*예보|미세먼지|자외선|습도|풍속|"
    r"대기\s*시간|순위\s*\d+위|조회수|"
    r"(?:현재|지금|오늘).{0,12}(?:잔여\s*수량|재고).{0,12}\d)"
)


def _is_transient_market_value(text: str) -> bool:
    """시점 종속 수치(오늘의 가격·금리·날씨)가 영속 사실로 저장되려는지 여부 (R14)."""
    return bool(
        _TRANSIENT_VALUE_RE.search(text)
        or _DELTA_ARROW_RE.search(text)
        or _TRANSIENT_INSTRUMENT_RE.search(text)
        or _EPHEMERAL_DOMAIN_RE.search(text)
    )


_MARKET_SUBJECT = (
    r"반도체|코스피|코스닥|나스닥|다우|S&P|증시|주식\s*시장|원화|달러|엔화|위안|"
    r"환율|금리|국채|유가|원유|물가|인플레|지수"
)
_MARKET_COMMENTARY_RE = re.compile(
    rf"^\s*(?:(?:{_MARKET_SUBJECT})\s*(?:는|은|가|이)\s|"
    rf"한국은.{{0,30}}(?:{_MARKET_SUBJECT}))"
)
_USER_MENTION_RE = re.compile(r"사용자|내\s|나의")


def _is_market_commentary(text: str) -> bool:
    """사용자와 무관한 시장/뉴스 논평 여부 (R15)."""
    if _USER_MENTION_RE.search(text):
        return False
    return bool(_MARKET_COMMENTARY_RE.search(text))


_PORTFOLIO_SNAPSHOT_RE = re.compile(
    r"\d+(?:\.\d+)?\s*주(?:에|를|와|,|\s|$)"
    r"|(?:총\s*)?평가\s*(?:액|금액)\s*(?:은|는|이|가|:)?\s*"
    r"[$₩]?[\d,]+(?:\.\d+)?"
    r"|총\s*[\d,]+(?:\.\d+)?\s*(?:만원|억원|원)"
    r"|당일\s*[−\-+]?\s*\d+(?:\.\d+)?\s*%"
)


def _is_holding_snapshot(text: str) -> bool:
    """보유 수량·평가액 스냅샷이 영속 사실로 저장되려는지 여부 (R16)."""
    if _RECURRENCE_RE.search(text):
        return False
    return bool(_PORTFOLIO_SNAPSHOT_RE.search(text))


_SESSION_WORKLOG_RE = re.compile(
    r"정상\s*종료"


    r"|(?:작업|세션)(?:을|를)?\s*(?:완료|종료|마무리)(?!\s*(?:를|을|의|에|와|과|한|된|율|도))"
    r"|(?:구현|배포|검증|등록|설정|이관|마이그레이션|리팩터링|테스트)\s*(?:끝냈|끝내)"


    r"|[가-힣A-Za-z0-9]\s*완료(?!\s*(?:상태|상황|현황|율|도|를|을|의|에|와|과|한|된|해야|하기|하는))"
)


def _is_session_worklog(text: str) -> bool:
    """세션 작업 완료 보고가 사용자 사실로 저장되려는지 여부 (R17)."""
    if re.search(r"(?:19|20)\d{2}년.{0,20}(?:학사|석사|박사|학위|과정|교육|수료)", text):
        return False
    return bool(_SESSION_WORKLOG_RE.search(text))


_METRIC_TERM = (
    r"CAGR|배당률|수익률|성장률|배당\s*성장|변동성|샤프|베타|PER|PBR|보수율|스프레드"
)
_METRIC_AS_HOLDING_RE = re.compile(
    rf"(?:{_METRIC_TERM}).{{0,20}}?(?:보유하고\s*있|가지고\s*있|보유한다|가진다)"
)


def _distorts_metric_as_holding(text: str) -> bool:
    """지표를 보유 자산으로 뒤바꾼 왜곡 여부 (R18)."""
    return bool(_METRIC_AS_HOLDING_RE.search(text))


_PROJECT_STATUS_RE = re.compile(
    r"(?:현재|지금)?\s*(?:완료|미완료|진행)\s*(?:상태|상황|현황)"
    r"|미완료\s*작업"
    r"|최신\s*커밋\s*[:：]"
    r"|(?:작업|구현|개발)\s*(?:우선순위|로드맵|남은\s*것)"
)


def _is_project_status_snapshot(text: str) -> bool:
    """프로젝트 진행 상태 스냅샷이 영속 사실로 저장되려는지 여부 (R19)."""
    return bool(_PROJECT_STATUS_RE.search(text))


_PLACEHOLDER_RE = re.compile(
    r"\bX(?:에|를|은|는|가|와|의)\s"
    r"|['\"]X['\"]"
    r"|특정\s*(?:주제|항목|대상|것)"
    r"|자주\s*(?:사용|이용)하는\s*(?:도구|것|방법|기능)"
    r"|어떤\s*것(?:에|을|이|은)"
    r"|무언가"
    r"|물었다면"
    r"|(?:으로|로)\s*추론한다"
)


def _is_placeholder_or_meta(text: str) -> bool:
    """지시 대상이 없는 플레이스홀더·추출 규칙 문장 여부 (R20)."""
    return bool(_PLACEHOLDER_RE.search(text))


_THIRD_PERSON_SUBJ = r"사용자(?:는|가|의|에게)?|이\s*사용자|User(?:는|가|의)?"
_USER_IMPERATIVE_RE = re.compile(
    rf"(?:{_THIRD_PERSON_SUBJ}).{{0,90}}?"
    r"(?:해\s*줘|보여\s*줘|알려\s*줘|만들어\s*줘|가져와\s*줘|찾아\s*줘|"
    r"하게\s*해|해라|해봐|해\s*줄래)\s*[.!?]*$"
)


def _is_copied_user_utterance(text: str) -> bool:
    """사용자 발화 원문을 그대로 베꼈는지 여부 (R21)."""
    return bool(_USER_IMPERATIVE_RE.search(text))


_RELATIVE_TIME_RE = re.compile(
    r"약?\s*\d+(?:\.\d+)?\s*(?:개월|달|년|주|일)\s*(?:후|뒤)"
    r"|(?:내년|작년|올해|이번\s*달|다음\s*달|이번\s*주|다음\s*주|모레|내일)"
)


def _has_relative_time_anchor(text: str) -> bool:
    """저장 시점 기준 상대 시간 표현이 박혀 있는지 여부 (R22)."""
    return bool(_RELATIVE_TIME_RE.search(text))


_EN_SESSION_VERB = (
    r"wants?\s+to|needs?\s+(?:to|help)|is\s+(?:asking|trying|working|unsure|still|experiencing)"
    r"|asks?\s+(?:for|about)|has\s+(?:pushed|made|already|completed|started|worked|received"
    r"|a\s+local|interest)|had\s+|received\s+|made\s+a\s+mistake|is\s+working\s+on"
)
_EN_USER_LOG_RE = re.compile(rf"^\s*(?:the\s+)?user\s+(?:{_EN_SESSION_VERB})", re.IGNORECASE)


def _is_english_session_log(text: str) -> bool:
    """영문 'User <세션동사>' 행동 로그 여부 (R23)."""
    return bool(_EN_USER_LOG_RE.search(text))


_EN_TECH_SUBJECT = (
    r"[A-Z][\w.\-]*(?:\.py|\.ts|\.tsx|\.js|\.json|\.yaml)"
    r"|Opus\s*[\d.]+|Sonnet\s*[\d.]+|GPT[-\s]?[\d.]+|Claude\s+\w+"

    r"|(?:The\s+)?(?:[\w.\-]+\s+){0,3}"
    r"(?:feature|function|module|bug|error|test|guard|filter|hop|daemon|engine|store)"
)
_EN_TECH_STATEMENT_RE = re.compile(
    rf"^\s*(?:{_EN_TECH_SUBJECT})\b.{{0,80}}?"
    r"\b(?:has|have|may|might|can|could|causes?|fails?|breaks?|bugs?|errors?)\b",
)


def _is_english_tech_statement(text: str) -> bool:
    """영문 코드베이스·모델 진단 서술 여부 (R24)."""
    if re.search(r"\buser\b|사용자", text, re.IGNORECASE):
        return False
    return bool(_EN_TECH_STATEMENT_RE.search(text))


_INTERROGATIVE_RE = re.compile(r"[?？]\s*$")
_EXCLAMATORY_END_RE = re.compile(
    r"(?:어요|아요|네요|군요|였어요|았어요|왔어요|했어요|이에요|예요)\s*[!]+\s*$"
)


def _is_question_or_exclamation(text: str) -> bool:
    """질문문·감탄문이 사실로 저장되려는지 여부 (R25)."""
    return bool(_INTERROGATIVE_RE.search(text) or _EXCLAMATORY_END_RE.search(text))


_SPECULATION_RE = re.compile(
    r"(?:것|게)\s*같(?:음|다|아|습니다)"
    r"|듯\s*(?:하다|합니다|함)"
    r"|(?:아마|어쩌면|혹시)\s"
    r"|(?:할|될|일)\s*수(?:도)?\s*있(?:음|겠)"
)


def _is_speculation(text: str) -> bool:
    """추측·의견 표현이 확정 사실로 저장되려는지 여부 (R26)."""
    return bool(_SPECULATION_RE.search(text))


_RECURRENCE_RE = re.compile(
    r"매(?:일|달|주|월|시간|번)|항상|늘\s|보통|습관|정기적|주기적|자주|반복|늘상|평소"
)
_ONE_OFF_ACTION_RE = re.compile(
    r"(?:에 ?대해|에 관해)?\s*(?:물었|질문했|문의했)"
    r"|(?:라고|다고)\s*(?:말한다|말했|언급한다|언급했)"
    r"|(?:을|를|에서|에)\s*\S{0,12}?(?:뽑았|올렸|확인했|받아왔|보냈|눌렀|열었|닫았)"
    r"|(?:확인|검토|점검)하고\s*싶(?:다|어)"
)


def _is_one_off_action(text: str) -> bool:
    """일회성 과거 행동·질의 로그 여부 (R27)."""
    if _RECURRENCE_RE.search(text):
        return False
    return bool(_ONE_OFF_ACTION_RE.search(text))


_TRIVIAL_COMPETENCE_RE = re.compile(
    r"(?:을|를|에\s*대해|에\s*관해)\s*이해(?:한다|하고\s*있다|합니다)"
    r"|(?:에\s*대한|에\s*관한|기반이?에?\s*대한)\s*지식이\s*있"
    r"|(?:을|를)\s*알고\s*있다$"
)


def _is_trivial_competence(text: str) -> bool:
    """자명한 역량 서술 여부 (R28)."""
    return bool(_TRIVIAL_COMPETENCE_RE.search(text))


_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0900-\u097F"
    r"\u0400-\u04FF"
    r"\u0600-\u06FF"
    r"\u0E00-\u0E7F]"
)
_BROKEN_VOICE_RE = re.compile(r"(?:가|이)\s*\S{0,8}?(?:담당된다|진행된다|사용된다)$")


def _is_broken_sentence(text: str) -> bool:
    """문장이 깨져 뜻을 복원할 수 없는지 여부 (R29)."""
    return bool(_FOREIGN_SCRIPT_RE.search(text) or _BROKEN_VOICE_RE.search(text))


_IN_PROGRESS_RE = re.compile(
    r"(?:구현|개발|작업|진행|수정|제작|준비|검토|테스트|배포|이관)\s*중(?:이다|입니다|이야|임)\s*[.!?]*$"
)


def _is_in_progress_state(text: str) -> bool:
    """'~중이다' 진행 상태 서술 여부 (R30)."""
    return bool(_IN_PROGRESS_RE.search(text))


_BARE_INTEREST_RE = re.compile(
    r"^\s*(?:이\s*)?(?:사용자)(?:는|가|은|이)?\s*"
    r"(?P<obj>.{1,40}?)"
    r"(?:에|에\s*대해|을|를)?\s*"
    r"(?:관심\s*(?:이\s*)?(?:있다|있습니다|있음)|관심을\s*(?:갖는다|가진다))"
    r"\s*[.!?]*$"
)

_MODEL_NAME = r"Opus|Sonnet|Haiku|GPT|Claude|Gemini|Llama|Fable|Sol|o\d"


_BARE_PREFERENCE_RE = re.compile(
    r"^\s*(?:이\s*)?(?:사용자)(?:는|가|은|이)?\s*"
    r"(?:[\w.\-]+\s*){1,4}(?:버전|모델)?(?:을|를|가)?\s*"
    r"(?:선호한다|선호합니다)\s*[.!?]*$"

    r"|^\s*(?:the\s+)?user\s+prefers?\s+"
    r"(?!.*\b(?:over|than|instead)\b)"
    rf"(?:{_MODEL_NAME})[\s\-]?[\d.]*(?:\s+for\s+[\w\s]+)?\s*[.!?]*$",
    re.IGNORECASE,
)


_MODEL_VERSION_RE = re.compile(
    rf"(?:{_MODEL_NAME})[\s\-]?\d+(?:\.\d+)*(?:\s*\w+)?",
    re.IGNORECASE,
)
_SUBSTANCE_RE = re.compile(
    r"\d|퍼센트|%|상한|하한|비중|조건|이후|이전|대신|보다|우선|금지|확정|이유|근거"



    r"|간결|자세|한국어|영어|말투|형식|톤|요약|불릿|표\b"
    r"|사진|이미지|첨부|파일|링크|음성|텍스트|스크린샷|마크다운|알림|푸시|메시지"
)


def _has_substance(text: str) -> bool:
    """모델 버전 숫자를 제외한 실질 정보가 있는지."""
    return bool(_SUBSTANCE_RE.search(_MODEL_VERSION_RE.sub("", text)))


def _is_bare_interest(text: str) -> bool:
    """술어가 '관심/선호'뿐이고 정보량이 0인 문장 여부 (R31)."""
    t = text.strip()
    if _has_substance(t):
        return False
    return bool(_BARE_INTEREST_RE.search(t) or _BARE_PREFERENCE_RE.search(t))


_INDEX_NUMBER_RE = re.compile(
    r"(?:나스닥|Nasdaq|S&P|코스피|KOSPI|다우|Dow|러셀|Russell|MSCI)\s*\d+", re.IGNORECASE
)
_INTEREST_TAIL_RE = re.compile(
    r"(?:에|에\s*대해|에\s*관해)\s*관심(?:\s*이)?\s*(?:있다|있음|있습니다)\s*[.!?]*$"
)


def _is_interest_tail(text: str) -> bool:
    """주어 유무와 무관하게 '~에 관심 있다'로 끝나는 문장 여부 (R32)."""
    t = text.strip()
    if not _INTEREST_TAIL_RE.search(t):
        return False

    stripped = _LIST_SEP_RE.sub("", _INDEX_NUMBER_RE.sub("", _MODEL_VERSION_RE.sub("", t)))
    return not _SUBSTANCE_RE.search(stripped)


_MODAL_POSSIBILITY_RE = re.compile(r"(?:할|될|볼|쓸|낼)\s*수\s*있(?:다|음|습니다)\s*[.!?]*$")


_OBLIGATION_RE = re.compile(
    r"필요가\s*(?:있다|있음|있습니다)\s*[.!?]*$"
    r"|[가-힣]\s*(?:야|아야|어야|여야)\s*(?:한다|합니다|함|된다)\s*[.!?]*$"
)
_CONDITION_RE = re.compile(r"려면|하려면|(?:이|가|을|를)?\s*경우|일\s*때|이면|하면|면\s")


_SPEC_REQUIREMENT_RE = re.compile(
    r"(?:들어가|포함되|포함돼|있|이|되|돼|같)\s*(?:야|아야|어야|여야)\s*(?:한다|합니다|함|된다)"
)
_DURABLE_OBLIGATION_RE = re.compile(
    r"^(?:사용자).{0,80}(?:답변|응답|한국어|영어|적립|배분|"
    r"항상|매일|매주|매달|매월).{0,40}(?:야|아야|어야|여야)\s*(?:한다|합니다|함|된다)"
)

_FUTURE_OBLIGATION_RE = re.compile(
    r"(?:야|아야|어야|여야)\s*할\s*(?:것|거)?\s*(?:이다|입니다|이에요|임)\s*[.!?]*$"
)


def _is_modal_or_obligation(text: str) -> bool:
    """가능성·당위 서술 여부 (R33)."""
    t = text.strip()
    if _CONDITION_RE.search(t):
        return False
    if _SPEC_REQUIREMENT_RE.search(t):
        return False
    if _DURABLE_OBLIGATION_RE.search(t):
        return False
    if _OBLIGATION_RE.search(t):



        _LIFECYCLE_CONTEXT_RE = re.compile(
            r"(?:학사|석사|박사|졸업|수료|인증|제출|납부|납세"
            r"|배포|테스트|확인|완료|점검|검증|승인|릴리즈|release)"
        )
        if _LIFECYCLE_CONTEXT_RE.search(t):
            return False
        if _CONDITION_RE.search(t):
            return False
        if _SPEC_REQUIREMENT_RE.search(t):
            return False
        if _DURABLE_OBLIGATION_RE.search(t):
            return False
        return True

    if _FUTURE_OBLIGATION_RE.search(t):
        if not _CONDITION_RE.search(t) and not _SPEC_REQUIREMENT_RE.search(t) and not _DURABLE_OBLIGATION_RE.search(t):
            return True
    return bool(_MODAL_POSSIBILITY_RE.search(t))


_EN_COMM_PREF = r"concise|brief|short|detailed|verbose|korean|english|tone|format|markdown"
_EN_SESSION_PREF_RE = re.compile(
    r"^\s*(?:the\s+)?user\s+"
    r"(?:has\s+(?:a\s+)?(?:preference\s+for|experience\s+with)|wants\s+(?!to\b))"
    r".{0,80}$",
    re.IGNORECASE,
)


def _is_english_session_preference(text: str) -> bool:
    """영문 세션 선호·경험 서술 여부 (R34)."""
    if re.search(_EN_COMM_PREF, text, re.IGNORECASE):
        return False
    return bool(_EN_SESSION_PREF_RE.search(text))


_SUBJECT_CONFUSION_RE = re.compile(
    r"^\s*(?:이\s*)?(?:사용자)(?:는|은|가|이)\s"
    r".{0,60}?"
    r"[가-힣A-Za-z0-9_]+(?:이|가)\s*"
    r"(?:실행된다|실행됩니다|동작한다|작동한다|발송된다|전송된다|생성된다|처리된다)"
    r"\s*[.!?]*$"
)


def _is_subject_confusion(text: str) -> bool:
    """주체가 뒤바뀐 이중주격 문장 여부 (R35)."""
    return bool(_SUBJECT_CONFUSION_RE.search(text))


_TOPIC_MARKER_RE = re.compile(r"[가-힣A-Za-z0-9_)\]\"']\s*(?:은|는|이|가)\s")
_TIME_LED_RE = re.compile(r"^\s*(?:매일|매주|매달|매시|아침|오전|오후|저녁|밤|\d{1,2}시)")


def _is_subjectless(text: str) -> bool:
    """주어가 소실돼 귀속 대상을 알 수 없는 문장 여부 (R36)."""
    t = text.strip()
    if not _TIME_LED_RE.match(t):
        return False

    rest = _TIME_LED_RE.sub("", t, count=1)
    if re.search(r"(?:사용자)", rest):
        return False
    return bool(_TOPIC_MARKER_RE.search(rest))


_POLITE_NORMALIZE = (
    ("하겠습니다", "한다"), ("겠습니다", "다"),
    ("했습니다", "했다"), ("입니다", "이다"), ("습니다", "다"),
    ("됩니다", "된다"), ("합니다", "한다"), ("립니다", "린다"),
    ("십니다", "신다"), ("갑니다", "간다"), ("옵니다", "온다"),
    ("예요", "다"), ("이에요", "이다"), ("어요", "다"), ("아요", "다"),
)


def normalize_polite_ending(text: str) -> str:
    """문장 끝 존댓말을 평서문으로 교정한다 (R38-b). 내용은 건드리지 않는다."""
    t = (text or "").strip()
    if not t:
        return t
    trail = ""
    while t and t[-1] in ".!?…":
        trail = t[-1] + trail
        t = t[:-1]
    for suf, rep in _POLITE_NORMALIZE:
        if t.endswith(suf):
            return t[: -len(suf)] + rep + trail
    return t + trail


_SENTINEL_EXAMPLES = (
    "반려묘 사료",
    "저알러지 제품",
    "주말 러닝 거리",
    "7km로 정했다",
)


def _is_sentinel_example(text: str) -> bool:
    """프롬프트의 가짜 예시를 그대로 복사했는지 여부 (R38-c)."""
    return any(s in text for s in _SENTINEL_EXAMPLES)


def is_session_noise(content: str) -> bool:
    text = content.strip()
    if not text:
        return True

    if _is_sentinel_example(text):
        return True
    if _COLLOQUIAL_END_RE.search(text):
        return True

    if _FORMAL_POLITE_END_RE.search(text):
        return True
    if _CODE_TOKEN_RE.search(text):
        return True

    if _STAR_COUNT_RE.search(text):
        return True

    if _is_fragment(text):
        return True

    if _distorts_goal_as_state(text):
        return True

    if _is_transient_market_value(text):
        return True

    if _is_market_commentary(text):
        return True

    if _is_holding_snapshot(text):
        return True

    if _is_session_worklog(text):
        return True

    if _is_non_durable_session_statement(text):
        return True

    if _distorts_metric_as_holding(text):
        return True

    if _is_project_status_snapshot(text):
        return True

    if _is_placeholder_or_meta(text):
        return True

    if _is_copied_user_utterance(text):
        return True

    if _has_relative_time_anchor(text):
        return True

    if _is_english_session_log(text):
        return True

    if _is_english_tech_statement(text):
        return True

    if _is_question_or_exclamation(text):
        return True

    if _is_speculation(text):
        return True

    if _is_one_off_action(text):
        return True

    if _is_trivial_competence(text):
        return True

    if _is_broken_sentence(text):
        return True

    if _is_in_progress_state(text):
        return True

    if _is_bare_interest(text):
        return True

    if _is_interest_tail(text):
        return True

    if _is_modal_or_obligation(text):
        return True

    if _is_english_session_preference(text):
        return True

    if _is_subject_confusion(text):
        return True

    if _is_subjectless(text):
        return True
    low = text.lower()
    return any(term in low for term in _INTERNAL_TERMS)


class SalienceEngine:
    """Salience evaluator and fact extractor.

    Remote inference is opt-in: it runs only when ``remote_enabled`` is true
    AND an API key is configured (``api_key`` arg or ``MNEME_LLM_API_KEY``).
    Otherwise every call uses the deterministic local fallback (fully offline).
    Any OpenAI-compatible Responses API endpoint is supported.
    """

    _timeout = 20.0
    _base_url = "https://api.openai.com/v1"
    _model = "gpt-4o-mini"
    _reasoning_effort = "low"

    _EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
    _BEARER_RE = re.compile(r"(?i)(?<=bearer\s)[A-Za-z0-9._~+\-/=]{12,}")
    _SECRET_ASSIGNMENT_RE = re.compile(

        r"(?i)(?:api[_\s-]?key|token|password|secret(?:_\w+)?)\s*[=:]\s*[^\s,;]{8,}"
    )

    _TOKEN_PREFIX_RE = re.compile(
        r"(?:"
        r"sk-[A-Za-z0-9_\-]{16,}"
        r"|gh[pousr]_[A-Za-z0-9]{36,}"
        r"|xox[baprs]-[A-Za-z0-9\-]{16,}"
        r"|AKIA[A-Z0-9]{16}"
        r")"
    )
    _VALID_SOURCES = frozenset({"extracted", "user_stated", "inferred", "local_fallback"})
    _ENTITY_TYPES = ("person", "project", "technology", "concept")

    def __init__(
        self,
        model: str | None = None,
        reasoning_effort: str = _reasoning_effort,
        *,
        hermes_home: str | None = None,
        remote_enabled: bool = True,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        import os
        self.model = model or os.environ.get("MNEME_LLM_MODEL") or self._model
        self.reasoning_effort = reasoning_effort
        # Kept for backward API compatibility; unused.
        self.hermes_home = hermes_home
        self._api_key = api_key or os.environ.get("MNEME_LLM_API_KEY") or None
        self._base_url = (base_url or os.environ.get("MNEME_LLM_BASE_URL") or self._base_url).rstrip("/")
        offline = os.environ.get("MNEME_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
        self.remote_enabled = bool(remote_enabled) and not offline and bool(self._api_key)

    @classmethod
    def redact_for_remote(cls, text: str) -> tuple[str, dict[str, str]]:
        """Replace credentials and PII before remote inference.

        Placeholders are reversible locally so extracted facts retain the
        original value without exposing it to the remote model.
        """
        replacements: dict[str, str] = {}
        redacted = str(text)
        for pattern in (cls._BEARER_RE, cls._SECRET_ASSIGNMENT_RE, cls._TOKEN_PREFIX_RE, cls._EMAIL_RE):
            def _replace(match: re.Match) -> str:
                marker = f"[MNEME_REDACTED_{len(replacements)}]"
                replacements[marker] = match.group(0)
                return marker
            redacted = pattern.sub(_replace, redacted)
        return redacted, replacements

    @staticmethod
    def restore_redactions(text: str, replacements: dict[str, str]) -> str:
        restored = str(text)
        for marker, value in replacements.items():
            restored = restored.replace(marker, value)
        return restored

    def _get_token(self) -> str:
        if not self._api_key:
            raise RuntimeError("no API key configured (set MNEME_LLM_API_KEY)")
        return self._api_key

    def _build_headers(self, token: str) -> dict:
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "mneme-memory",
        }

    def responses_text(self, *, instructions: str, input_text: str) -> str:
        """Call an OpenAI-compatible Responses API (SSE) and assemble the output text."""
        import urllib.request

        if not self.remote_enabled:
            raise RuntimeError("remote salience inference is disabled")

        token = self._get_token()
        payload = json.dumps({
            "model": self.model,
            "instructions": instructions,
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": input_text}],
                },
            ],
            "reasoning": {"effort": self.reasoning_effort},
            "store": False,
            "stream": True,
        }).encode()
        req = urllib.request.Request(
            f"{self._base_url}/responses",
            data=payload,
            headers=self._build_headers(token),
            method="POST",
        )
        deltas: list[str] = []
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                event_data = line[5:].lstrip()
                if event_data == "[DONE]":
                    continue
                try:
                    event = json.loads(event_data)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "response.output_text.delta":
                    deltas.append(str(event.get("delta", "")))
                elif event.get("type") in {"error", "response.failed"}:
                    raise RuntimeError(f"Responses API failed: {event}")
        text = "".join(deltas).strip()
        if not text:
            raise RuntimeError("Responses API returned no output text")
        return text

    def extract_facts(
        self,
        user_content: str,
        assistant_content: str,
        *,
        max_facts: int = 3,
    ) -> list[str]:
        """Extract durable user facts from one conversation turn via the remote model."""
        if not self.remote_enabled:
            return []
        combined = f"User: {user_content}\nAssistant: {assistant_content}"[:1500]
        safe_combined, replacements = self.redact_for_remote(combined)
        text = self.responses_text(
            instructions=_EXTRACT_SYSTEM,
            input_text=_EXTRACT_USER_PREFIX + safe_combined,
        )
        text = self.restore_redactions(text, replacements)

        parsed = None
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            decoder = json.JSONDecoder()
            for i, char in enumerate(text):
                if char != "[":
                    continue
                try:
                    candidate, _ = decoder.raw_decode(text[i:])
                except (json.JSONDecodeError, ValueError):
                    continue
                if isinstance(candidate, list):
                    parsed = candidate
                    break

        if not isinstance(parsed, list):
            raise ValueError("Remote fact extraction did not return a JSON array")
        limit = max(0, min(int(max_facts), 5))
        facts: list[str] = []
        for item in parsed:
            if not isinstance(item, str):
                continue
            fact = item.strip()


            if not is_extractable_fact(fact):
                continue
            facts.append(fact)
            if len(facts) >= limit:
                break
        return facts

    def evaluate(self, content: str, is_correction: bool = False) -> dict:
        """Evaluate memory salience via the remote model, or the local fallback."""
        if not self.remote_enabled:
            return self._fallback(is_correction, content)
        try:
            safe_content, replacements = self.redact_for_remote(content[:500])
            text = self.responses_text(
                instructions=_SALIENCE_SYSTEM,
                input_text=_SALIENCE_USER_PREFIX + safe_content,
            )
            text = self.restore_redactions(text, replacements)


            result = self._parse_json_safe(text)
            normalized = self._normalize_result(result, is_correction=is_correction)
            salience = normalized["salience"]
            confidence = normalized["confidence"]

            if not is_correction and _is_generic(content):
                salience = min(salience, GENERIC_SALIENCE_CAP)
                confidence = min(confidence, 0.6)

            normalized["salience"] = salience
            normalized["confidence"] = confidence
            return normalized

        except Exception as exc:
            logger.warning("Salience API evaluation failed; using fallback: %s", exc)
            return self._fallback(is_correction, content)

    @classmethod
    def _normalize_result(cls, raw, *, is_correction: bool) -> dict:
        import math

        result = raw if isinstance(raw, dict) else {}

        def bounded_float(value, default: float, low: float, high: float) -> float:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return default
            if not math.isfinite(number):
                return default
            return max(low, min(high, number))

        salience = bounded_float(result.get("salience"), 5.0, 0.0, 10.0)
        confidence = bounded_float(result.get("confidence"), 0.8, 0.0, 1.0)
        if is_correction:
            salience = 10.0
            confidence = max(confidence, 0.95)

        tags: list[str] = []
        for item in result.get("tags", []) if isinstance(result.get("tags"), list) else []:
            if isinstance(item, str) and item.strip() and item.strip() not in tags:
                tags.append(item.strip()[:64])
            if len(tags) >= 12:
                break

        entities: dict[str, list[str]] = {}
        raw_entities = result.get("entities")
        if isinstance(raw_entities, dict):
            for kind in cls._ENTITY_TYPES:
                values = raw_entities.get(kind)
                if not isinstance(values, list):
                    continue
                clean = []
                for value in values:
                    if isinstance(value, str) and value.strip() and value.strip() not in clean:
                        clean.append(value.strip()[:100])
                    if len(clean) >= 12:
                        break
                if clean:
                    entities[kind] = clean

        source = result.get("source")
        if not isinstance(source, str) or source not in cls._VALID_SOURCES:
            source = "user_stated" if is_correction else "extracted"

        raw_key = result.get("memory_key")
        memory_key = ""
        if isinstance(raw_key, str):
            memory_key = re.sub(r"[^a-z0-9_.-]+", ".", raw_key.strip().lower())
            memory_key = re.sub(r"\.{2,}", ".", memory_key).strip(".")[:160]

        def clean_text(name: str, limit: int = 500) -> str:
            value = result.get(name)
            return value.strip()[:limit] if isinstance(value, str) else ""

        return {
            "salience": salience,
            "confidence": confidence,

            "is_user_corrected": bool(is_correction),
            "tags": tags,
            "source": source,
            "entities": entities,
            "memory_key": memory_key,
            "subject": clean_text("subject", 160),
            "predicate": clean_text("predicate", 160),
            "value": clean_text("value"),
        }

    def _parse_json_safe(self, text: str) -> dict:
        """중첩 JSON 안전 파싱 — 여러 전략 순차 시도"""
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            pass

        depth = 0
        start = -1
        for i, ch in enumerate(text):
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start != -1:
                    try:
                        return json.loads(text[start:i + 1])
                    except (json.JSONDecodeError, ValueError):
                        break

        m = re.search(r"\{[^{}]*\}", text)
        if m:
            try:
                return json.loads(m.group())
            except (json.JSONDecodeError, ValueError):
                pass

        return {}

    def _fallback(self, is_correction: bool, content: str = "") -> dict:
        salience = 10.0 if is_correction else 5.0
        confidence = 0.95 if is_correction else 0.7
        if not is_correction and content and _is_generic(content):
            salience = min(salience, GENERIC_SALIENCE_CAP)
            confidence = min(confidence, 0.6)
        return {
            "salience": salience,
            "confidence": confidence,
            "is_user_corrected": is_correction,
            "tags": [],
            "source": "user_stated" if is_correction else "local_fallback",
            "entities": {},
            "memory_key": "",
            "subject": "",
            "predicate": "",
            "value": "",
        }
