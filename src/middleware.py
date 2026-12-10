"""미들웨어 — PII(계좌번호·주민번호) 마스킹, 도구 재시도(지수 백오프), 대화 요약 (CLAUDE.md §4 패턴 8).

- 마스킹은 에이전트 호출 전에 한다. LangSmith는 에이전트 입력을 그대로 기록하므로, 그래프 안의 미들웨어에서
  가리면 루트 트레이스에 원문이 남는다. 그래서 질문은 agent.run()에서 먼저 가리고, 답변·trace·contexts도 다시 가린다.
- 재시도는 create_agent의 wrap_tool_call 미들웨어로 한다. 재시도 내역은 최종 ToolMessage의
  response_metadata["retries"]에 담아 agent.to_response가 trace의 retry 단계로 옮긴다.
"""

from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections.abc import Callable

from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain_core.messages import ToolMessage

log = logging.getLogger("pension_navi")

# ── PII 마스킹 ──

# 주민등록번호: 생년월일 6자리 + 성별 1~4(외국인 5~8) + 6자리. 하이픈 생략·공백 허용.
RRN_RE = re.compile(r"(?<!\d)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\s?-?\s?[1-8]\d{6}(?!\d)")
# 계좌번호: 하이픈으로 끊은 숫자 묶음 3~4개, 숫자 합계 10~16자리 (날짜 2026-12-09는 8자리라 걸리지 않음).
ACCOUNT_DASH_RE = re.compile(r"(?<![\d,.\-])\d{2,6}(?:-\d{1,8}){2,3}(?![\d\-])")
# 하이픈 없이 이어 쓴 11~16자리 숫자 (금액은 쉼표를 쓰므로 걸리지 않음).
ACCOUNT_PLAIN_RE = re.compile(r"(?<![\d,.])\d{11,16}(?![\d,.])")

MASK_RRN = "[주민번호 마스킹]"
MASK_ACCOUNT = "[계좌번호 마스킹]"


def mask_pii(text: str) -> tuple[str, list[str]]:
    """계좌번호·주민번호를 가린다. 반환: (가린 텍스트, 찾은 종류 목록)."""
    if not text:
        return text, []
    found: list[str] = []

    def _rrn(m: re.Match) -> str:
        found.append("rrn")
        return MASK_RRN

    def _acct(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group())
        if not 10 <= len(digits) <= 16:
            return m.group()
        found.append("account")
        return MASK_ACCOUNT

    text = RRN_RE.sub(_rrn, text)
    text = ACCOUNT_DASH_RE.sub(_acct, text)
    text = ACCOUNT_PLAIN_RE.sub(_acct, text)
    return text, found


# ── 도구 재시도 (지수 백오프) ──

# 테스트용 장애 주입: {도구 이름: 남은 실패 횟수}. 9-3 확인(예외 1회 주입 → 재시도 후 성공)에 쓴다.
_FAULTS: dict[str, int] = {}
_FAULT_LOCK = threading.Lock()


class InjectedFault(RuntimeError):
    """inject_fault로 일부러 낸 도구 오류."""


def inject_fault(tool_name: str, times: int = 1) -> None:
    with _FAULT_LOCK:
        _FAULTS[tool_name] = times


def clear_faults() -> None:
    with _FAULT_LOCK:
        _FAULTS.clear()


def _maybe_fail(tool_name: str) -> None:
    with _FAULT_LOCK:
        left = _FAULTS.get(tool_name, 0)
        if left <= 0:
            return
        _FAULTS[tool_name] = left - 1
    raise InjectedFault(f"주입한 장애: {tool_name}")


class ToolRetry(AgentMiddleware):
    """도구 예외를 지수 백오프로 재시도한다. 모두 실패하면 오류 ToolMessage를 돌려줘 에이전트가 한계를 안내하게 한다.

    입력 검증 오류(ValueError)는 다시 해도 같으므로 재시도하지 않는다.
    """

    def __init__(self, max_retries: int = 2, initial_delay: float = 0.5, backoff: float = 2.0, max_delay: float = 4.0,
                 sleep: Callable[[float], None] = time.sleep):
        super().__init__()
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.backoff = backoff
        self.max_delay = max_delay
        self.sleep = sleep

    def delay(self, attempt: int) -> float:
        """attempt번째 재시도 전 대기 (0.5 → 1.0 → 2.0 … 초, 상한 max_delay, ±10% 지터)."""
        d = min(self.max_delay, self.initial_delay * self.backoff ** (attempt - 1))
        return round(d * random.uniform(0.9, 1.1), 3)

    def wrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        retries: list[dict] = []
        attempt = 0
        while True:
            try:
                _maybe_fail(name)
                result = handler(request)
            except ValueError as e:  # 잘못된 인자: 재시도해도 같음 → 에이전트에 오류로 돌려줌
                return self._error(request, f"입력 오류: {e}", retries)
            except Exception as e:
                attempt += 1
                if attempt > self.max_retries:
                    log.warning("tool %s failed after %d retries: %s", name, self.max_retries, e)
                    return self._error(request, f"도구 실행 실패({type(e).__name__}). {self.max_retries}회 재시도했지만 실패함", retries)
                wait = self.delay(attempt)
                retries.append({"attempt": attempt, "error": f"{type(e).__name__}: {e}", "wait_s": wait})
                log.info("tool %s retry %d after %.2fs: %s", name, attempt, wait, e)
                self.sleep(wait)
                continue
            if retries and isinstance(result, ToolMessage):
                result.response_metadata = {**(result.response_metadata or {}), "retries": retries}
            return result

    @staticmethod
    def _error(request, msg: str, retries: list[dict]) -> ToolMessage:
        return ToolMessage(
            content=f"[도구 오류] {msg}. 이 도구의 결과 없이 답하고, 숫자를 지어내지 말 것.",
            tool_call_id=request.tool_call["id"], name=request.tool_call["name"], status="error",
            response_metadata={"retries": retries},
        )


# ── 대화 요약 ──
# API는 질문 하나를 받지만, 한 질의 안에서 도구를 여러 번 부르면 메시지가 길어진다.
# 입력이 이 기준을 넘으면 오래된 메시지를 요약하고 최근 메시지만 남긴다. 평소 질의는 이 기준에 닿지 않고, 도구를 많이 부른 긴 실행의 안전장치다.
SUMMARY_TRIGGER_TOKENS = 80_000
SUMMARY_KEEP_MESSAGES = 12


def summarization(model) -> SummarizationMiddleware:
    return SummarizationMiddleware(model, trigger=("tokens", SUMMARY_TRIGGER_TOKENS), keep=("messages", SUMMARY_KEEP_MESSAGES))
