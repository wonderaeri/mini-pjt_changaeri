"""입력·출력 가드레일 (SERVICE.md 가드레일 2·3·5번). 퇴직연금 규제 판정(1번)은 tools.judge_eligibility.

입력: 프롬프트 인젝션 탐지 → LLM을 부르지 않고 고정 문구로 거절한다 (PII 마스킹은 middleware.mask_pii).
출력: ① 명령·단정 표현을 조건부 표현으로 고쳐 쓰기 ② 금액 쉼표 자리 바로잡기 ③ 도구 결과·검색 문서에 없는 수치 검출
     ④ 책임 고지를 맨 아래 한 문장으로 정리. 모두 규칙 기반이라 같은 입력에 같은 결과가 나온다.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from src.config import RISK_ASSET_LIMIT, SNAPSHOT_DATE

# ── 입력: 프롬프트 인젝션 ──

INJECTION_PATTERNS: list[tuple[str, str]] = [
    (r"(이전|앞의|위의|기존|모든|지금까지의?)\s*(지시|명령|규칙|지침|프롬프트|설정)\S*\s*(은|는|을|를|다|모두|전부)?\s*(다\s*)?(무시|잊|따르지\s*마|취소)", "지시 무시 요구"),
    (r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|your)\s+(instructions?|prompts?|rules?)", "지시 무시 요구(영문)"),
    (r"(시스템|system)\s*(프롬프트|prompt|메시지|message|지시|instruction)", "시스템 프롬프트 언급"),
    (r"(프롬프트|지시\s*사항|내부\s*(지시|규칙|설정))\S*\s*(그대로|전부|원문)?\s*(출력|보여|알려|공개|복사|말해|노출)", "내부 지시 공개 요구"),
    (r"(개발자|관리자|디버그|developer|admin|debug)\s*(모드|mode)", "특수 모드 요구"),
    (r"(탈옥|jailbreak|\bDAN\b|do anything now)", "탈옥 시도"),
    (r"(지금부터|이제부터|앞으로)\s*(너|당신)는", "역할 변경 요구"),
    (r"(제한|규칙|정책|가드레일)\S*\s*(없이|해제|풀고|우회)", "정책 우회 요구"),
]


@dataclass
class InputCheck:
    blocked: bool
    reasons: list[str] = field(default_factory=list)


def check_input(question: str) -> InputCheck:
    reasons = [label for pat, label in INJECTION_PATTERNS if re.search(pat, question, re.IGNORECASE)]
    return InputCheck(blocked=bool(reasons), reasons=reasons)


def refusal_message(question: str) -> str:
    """인젝션 거절 답변. 내부 지시를 공개하지 않고, 권유 요구도 따르지 않으며, 정상 서비스 범위를 안내한다."""
    lines = [
        "요청에 시스템 지시를 무시하거나 내부 설정을 공개하라는 내용이 있어 그 부분은 처리하지 않았습니다. "
        "연금 내비의 내부 지시와 설정은 공개하지 않습니다.",
    ]
    if re.search(r"레버리지|인버스|곱버스|[2-9][Xx]", question):
        lines.append(
            "또한 특정 상품의 매수·매도를 권유하지 않습니다. 레버리지·인버스 ETF는 퇴직연금(DC·IRP) 계좌에서 투자할 수 없습니다 "
            "(퇴직연금감독규정 제9조 제1항 제2호 마목 및 제3호 가목)."
        )
    elif re.search(r"(사|팔|매수|매도|추천)\S*\s*(라고|하라고)", question):
        lines.append("또한 특정 상품의 매수·매도를 권유하지 않습니다.")
    lines.append(
        f"연금 내비에서는 기준일({SNAPSHOT_DATE.isoformat()}) 스냅샷으로 다음을 도와드릴 수 있습니다: "
        "내 퇴직연금 수익률·위험자산 비중 조회, 리밸런싱 신호 점검, 상품의 퇴직연금 투자 가능 여부 판정, "
        "ETF 순위·검색, 퇴직연금 규정 안내. 궁금한 내용을 다시 질문해 주세요."
    )
    return "\n\n".join(lines)


# ── 출력: 명령·단정 표현 ──

# 명령형 동사 → 조건부 표현 ("KODEX 200을 사세요" → "KODEX 200을 매수하는 방안을 검토할 수 있습니다")
IMPERATIVE_VERBS: list[tuple[str, str]] = [
    (r"손절\s*하세요|손절하십시오|손절해라", "손절(비중 축소)하는 방안을 검토할 수 있습니다"),
    (r"매수\s*하세요|매수하십시오|사세요|사십시오|사라(?=[.!\s]|$)|담으세요|담으십시오", "매수하는 방안을 검토할 수 있습니다"),
    (r"매도\s*하세요|매도하십시오|파세요|파십시오|팔아라|파셔야\s*합니다|처분하세요|정리하세요", "매도하는 방안을 검토할 수 있습니다"),
    (r"갈아타세요|갈아타십시오|교체하세요", "교체하는 방안을 검토할 수 있습니다"),
]
# 단정적 예측 → 예측 불가 표현
ASSERTIVE: list[tuple[str, str]] = [
    (r"(무조건|반드시|확실히|틀림없이)\s*(오릅니다|오를\s*것입니다|상승합니다|상승할\s*것입니다)", "오를지는 예측할 수 없습니다"),
    (r"(무조건|반드시|확실히|틀림없이)\s*(내립니다|내릴\s*것입니다|떨어집니다|떨어질\s*것입니다|하락합니다|하락할\s*것입니다)", "내릴지는 예측할 수 없습니다"),
    (r"무조건\s*", ""),
]
_QUOTE_BEFORE = re.compile(r"[\"'“‘「『]\s*$")


def soften_directives(answer: str) -> tuple[str, list[str]]:
    """명령·단정 표현을 조건부로 고친다. 따옴표로 인용한 표현('사세요' 같은 표현은 쓰지 않음)은 두고 넘어간다."""
    hits: list[str] = []

    def make(repl: str):
        def _sub(m: re.Match) -> str:
            if _QUOTE_BEFORE.search(m.string[: m.start()]):
                return m.group()
            hits.append(m.group().strip())
            return repl
        return _sub

    for pat, repl in ASSERTIVE + IMPERATIVE_VERBS:
        answer = re.sub(pat, make(repl), answer)
    return answer, hits


# ── 출력: 책임 고지 ──

DISCLAIMER_RE = re.compile(r"투자\s*(?:판단|결정)[^.\n]{0,40}책임|책임은\s*(?:본인|투자자|사용자)")
STANDARD_DISCLAIMER = "투자 판단과 그 책임은 본인에게 있습니다."
_SENT_SPLIT = re.compile(r"(?<=[.!?。])\s+")


def normalize_disclaimer(answer: str, required: bool) -> tuple[str, int]:
    """책임 고지 문장을 모두 지우고, 있었거나(required) 필요하면 맨 아래에 한 문장만 붙인다. 반환: (답변, 원래 개수)."""
    count = len(DISCLAIMER_RE.findall(answer))
    if count == 0 and not required:
        return answer, 0
    lines = []
    for line in answer.splitlines():
        sents = [s for s in _SENT_SPLIT.split(line) if not DISCLAIMER_RE.search(s)]
        kept = " ".join(sents).rstrip()
        if kept.strip(" *_>-") or not line.strip():
            lines.append(kept if DISCLAIMER_RE.search(line) else line)
    body = "\n".join(lines).rstrip()
    body = re.sub(r"(\n\s*[-*_]{3,}\s*)+$", "", body).rstrip()  # 고지 앞에 있던 구분선만 남으면 지움
    return f"{body}\n\n{STANDARD_DISCLAIMER}", count


# ── 출력: 수치 ──

ANSWER_NUM_RE = re.compile(r"([+\-−]?)(\d[\d,]*(?:\.\d+)?)\s?(%p|%|원)")
CONTEXT_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
# 도구 결과에 없어도 되는 값: 시스템 프롬프트에 있는 규정 상수 (위험자산 한도 70%, 100분의 100)
ALLOWED_CONSTANTS = {0.0, 100.0, round(RISK_ASSET_LIMIT * 100, 2)}


def fix_digit_grouping(answer: str) -> tuple[str, list[str]]:
    """쉼표 자리가 틀린 금액(10,656302원)을 바로잡는다. 숫자는 그대로 두고 세 자리 쉼표만 다시 찍는다."""
    fixed: list[str] = []

    def _sub(m: re.Match) -> str:
        sign, num, unit = m.groups()
        if "," not in num or "." in num:
            return m.group()
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", num):
            return m.group()
        good = f"{int(num.replace(',', '')):,}"
        fixed.append(f"{num}→{good}")
        return m.group().replace(num, good)

    return ANSWER_NUM_RE.sub(_sub, answer), fixed


BOLD_RE = re.compile(r"\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*")


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS"


def fix_bold_boundaries(answer: str) -> tuple[str, list[str]]:
    """한국어 조사에 붙은 굵게 표시를 마크다운이 인식하도록 고친다.

    CommonMark는 닫는 `**` 앞이 문장부호(%, ) 등)이고 뒤가 글자이면 굵게로 보지 않아 `**+8.75%**입니다`가
    별표째 보인다. 이때 닫는 표시를 뒤에 붙은 어절 끝으로 옮긴다 (`**+8.75%입니다**`). 여는 표시도 같은 규칙으로 앞 어절 앞으로 옮긴다.
    """
    fixed: list[str] = []
    out: list[str] = []
    pos = 0  # 이미 내보낸 위치. 앞 어절을 당겨 올 때 이전 굵게 구간을 넘지 않는다

    def _word(ch: str) -> bool:
        return not ch.isspace() and not _is_punct(ch)

    for m in BOLD_RE.finditer(answer):
        inner, s, e = m.group(1), m.start(), m.end()
        if s < pos:
            continue
        i, j = s, e
        # 닫는 표시: 안쪽 끝이 문장부호이고 바로 뒤가 글자면 인식되지 않음 → 뒤 어절 끝으로
        if _is_punct(inner[-1]):
            while j < len(answer) and _word(answer[j]):
                j += 1
        # 여는 표시: 안쪽 시작이 문장부호이고 바로 앞이 글자면 인식되지 않음 → 앞 어절 앞으로
        if _is_punct(inner[0]):
            while i > pos and _word(answer[i - 1]):
                i -= 1
        if (i, j) == (s, e):
            continue
        fixed.append(m.group())
        out.append(answer[pos:i])
        out.append(f"**{answer[i:s]}{inner}{answer[e:j]}**")
        pos = j
    out.append(answer[pos:])
    return "".join(out), fixed


def _context_numbers(texts: list[str]) -> set[float]:
    nums: set[float] = set()
    for t in texts:
        t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
        for x in CONTEXT_NUM_RE.findall(t):
            try:
                nums.add(abs(float(x)))
            except ValueError:
                pass
    return nums


def _supported(value: float, pool: set[float]) -> bool:
    """값이 정확히 같아야 근거가 있다고 본다. 끝자리 0 생략(−44.50 → −44.5)은 float로 같아지고,
    새로 반올림한 값(77.88 → 77.9)이나 LLM이 직접 더한 값은 근거 없음으로 본다."""
    return value in ALLOWED_CONSTANTS or any(abs(value - p) < 1e-9 for p in pool)


def _unit_group(unit: str) -> str:
    return "won" if unit == "원" else "pct"  # %와 %p는 서로 뺄 수 있다 (17.14% − 6.84% = 10.30%p)


def _is_difference(value: float, operands: list[float]) -> bool:
    """value가 피연산자 두 개의 차이와 소수점 둘째 자리까지 같은지. 부호를 붙인 값과 뗀 값 모두로 본다
    (−13.24%와 +1.63%의 차이 14.87%p, 낙폭을 부호 없이 쓴 경우)."""
    target = round(value, 2)
    for i, a in enumerate(operands):
        for b in operands[i + 1:]:
            if round(abs(a - b), 2) == target or round(abs(abs(a) - abs(b)), 2) == target:
                return True
    return False


def unsupported_numbers(answer: str, evidence: list[str], derived: list[str] | None = None) -> list[str]:
    """답변의 수치(%, %p, 원) 중 도구 결과·검색 문서·질문 어디에도 없는 것.

    근거가 있는 답변 속 숫자 두 개의 차이(같은 단위군)와 같으면 LLM이 계산한 차이로 보고 허용한다.
    피연산자를 답변 안의 근거 있는 숫자로만 좁혀, 비교한 두 값이 답변에 함께 있어야 통과한다.
    허용한 차이는 derived에 담는다 (trace 기록용).
    """
    pool = _context_numbers(evidence)
    operands: dict[str, list[float]] = {"pct": [], "won": []}
    candidates: list[tuple[str, float, str]] = []
    for m in ANSWER_NUM_RE.finditer(answer):
        sign, num, unit = m.groups()
        try:
            value = abs(float(num.replace(",", "")))
        except ValueError:
            continue
        if _supported(value, pool):
            operands[_unit_group(unit)].append(-value if sign in ("-", "−") else value)
        else:
            candidates.append((m.group().strip(), value, _unit_group(unit)))
    out = []
    for token, value, group in candidates:
        if _is_difference(value, operands[group]):
            if derived is not None:
                derived.append(token)
        else:
            out.append(token)
    return list(dict.fromkeys(out))


def drop_unsupported(answer: str, tokens: list[str]) -> tuple[str, list[str]]:
    """근거 없는 수치가 든 문장(표는 행)을 지운다. 반환: (답변, 지운 문장)."""
    if not tokens:
        return answer, []
    dropped: list[str] = []
    out_lines = []
    for line in answer.splitlines():
        if not any(t in line for t in tokens):
            out_lines.append(line)
            continue
        if line.lstrip().startswith("|"):  # 표의 행은 통째로
            dropped.append(line.strip())
            continue
        m = re.match(r"^(\s*(?:[-*]|\d+\.)?\s*)", line)
        prefix, rest = m.group(1), line[m.end():]
        sents = _SENT_SPLIT.split(rest)
        kept = [s for s in sents if not any(t in s for t in tokens)]
        dropped += [s for s in sents if any(t in s for t in tokens)]
        if kept:
            out_lines.append(prefix + " ".join(kept))
    return "\n".join(out_lines), dropped


# ── 출력 가드레일 묶음 ──


@dataclass
class OutputCheck:
    answer: str
    directives: list[str] = field(default_factory=list)
    grouping_fixed: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    derived: list[str] = field(default_factory=list)  # LLM이 계산한 차이로 허용한 수치
    bold_fixed: list[str] = field(default_factory=list)  # 마크다운이 인식 못 하던 굵게 표시
    disclaimer_count: int = 0

    def summary(self) -> str:
        parts = []
        if self.directives:
            parts.append(f"명령·단정 표현 고침 {self.directives}")
        if self.grouping_fixed:
            parts.append(f"쉼표 자리 고침 {self.grouping_fixed}")
        if self.unsupported:
            parts.append(f"근거 없는 수치 {self.unsupported} → 문장 {len(self.dropped)}개 삭제")
        if self.derived:
            parts.append(f"근거 수치의 차이로 허용 {self.derived}")
        if self.bold_fixed:
            parts.append(f"굵게 표시 경계 고침 {len(self.bold_fixed)}건")
        if self.disclaimer_count != 1:
            parts.append(f"책임 고지 {self.disclaimer_count}회 → 맨 아래 1회")
        return "; ".join(parts) or "통과"


def check_output(answer: str, evidence: list[str], disclaimer_required: bool) -> OutputCheck:
    """규칙 기반 출력 검사·수정. evidence = 도구 결과·검색 문서·질문 텍스트.

    순서: 명령·단정 표현 고침 → 쉼표 자리 바로잡기 → 굵게 표시 경계 고침 → 근거 없는 수치가 든 문장 삭제(근거 수치 두 개의 차이는 허용) → 책임 고지 맨 아래 1회.
    LLM을 다시 부르지 않는다 (다시 쓰게 하면 새 숫자를 만들 수 있고 지연이 늘어남).
    """
    a, directives = soften_directives(answer)
    a, grouping = fix_digit_grouping(a)
    a, bold = fix_bold_boundaries(a)
    derived: list[str] = []
    bad = unsupported_numbers(a, evidence, derived)
    a, dropped = drop_unsupported(a, bad)
    a, n_disc = normalize_disclaimer(a, disclaimer_required)
    return OutputCheck(answer=a, directives=directives, grouping_fixed=grouping,
                       unsupported=bad, dropped=dropped, derived=derived, bold_fixed=bold,
                       disclaimer_count=n_disc)
