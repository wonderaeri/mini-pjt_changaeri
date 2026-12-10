"""장기 메모리 (패턴 10 일부): 사용자별 목표 위험자산 비중을 LangGraph Store에 저장한다.
대화 메모리(멀티턴): 헤더 `X-Thread-Id`가 있으면 같은 스레드의 이전 대화를 checkpointer로 이어 본다.

- 사용자 식별은 HTTP 헤더 `X-User-Id`로 받는다. 요청 본문 `{"question"}`(과제 API 규약)은 바꾸지 않는다.
- user_id가 없으면 메모리를 쓰지 않는다. 평가 스크립트는 user_id를 보내지 않으므로 케이스끼리 목표 비중이 새지 않는다
  (예: P03의 60%가 E03 "리밸런싱 필요한지 봐줘"의 되묻기를 없애는 일).
- 저장·조회는 도구 코드가 한다. LLM은 메모리에 직접 쓰지 않는다 (지어낸 값이 저장되지 않게).
- 저장 대상: 0~70% 범위의 목표 위험자산 비중만. 70% 초과(exceeds_limit)는 저장하지 않는다.
- InMemoryStore라 서버를 재시작하면 지워진다 (README 한계에 기록).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from src.config import RISK_ASSET_LIMIT

USER_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
PROFILE_KEY = "profile"


@dataclass
class UserContext:
    """에이전트 실행 컨텍스트 (create_agent의 context_schema). 도구는 ToolRuntime.context로 읽는다."""
    user_id: str | None = None


STORE: BaseStore = InMemoryStore()
# 대화 기록 (단기 메모리). thread_id별로 메시지를 쌓는다. 서버 재시작 시 지워짐. 마스킹된 질문만 들어간다.
CHECKPOINTER = InMemorySaver()


def valid_user_id(user_id: str | None) -> str | None:
    """헤더 값(X-User-Id, X-Thread-Id)을 검사한다. 비었거나 형식이 맞지 않으면 None (메모리 미사용)."""
    if not user_id:
        return None
    user_id = user_id.strip()
    return user_id if USER_ID_RE.match(user_id) else None


def _ns(user_id: str) -> tuple[str, ...]:
    return ("users", user_id)


def load_target(store: BaseStore, user_id: str) -> float | None:
    item = store.get(_ns(user_id), PROFILE_KEY)
    return (item.value or {}).get("target_risk_ratio") if item else None


def save_target(store: BaseStore, user_id: str, target: float) -> None:
    item = store.get(_ns(user_id), PROFILE_KEY)
    profile = dict(item.value) if item else {}
    profile["target_risk_ratio"] = target
    store.put(_ns(user_id), PROFILE_KEY, profile)


def resolve_target(target: float | None, user_id: str | None, store: BaseStore | None) -> tuple[float | None, dict]:
    """질문의 목표 비중과 저장된 목표를 합친다. 반환: (계산에 쓸 목표, memory 정보).

    - 질문에 목표가 있음 → 그 값을 쓴다. 0~70%면 저장(saved=True), 70% 초과면 저장하지 않음.
    - 질문에 목표가 없음 → 저장된 값이 있으면 그 값(source="memory"), 없으면 None(되묻기).
    - user_id나 store가 없으면 메모리를 쓰지 않는다(source="question"|"none", enabled=False).
    """
    enabled = bool(user_id) and store is not None
    info = {"enabled": enabled, "source": "question" if target is not None else "none", "saved": False}
    if not enabled:
        return target, info
    if target is not None:
        if 0 <= target <= RISK_ASSET_LIMIT:
            save_target(store, user_id, target)
            info["saved"] = True
        return target, info
    stored = load_target(store, user_id)
    if stored is not None:
        info["source"] = "memory"
        info["note"] = (f"질문에 목표가 없어 이전에 사용자가 알려 준 목표 위험자산 비중 {round(stored * 100, 2)}%를 사용함. "
                        "답변에서 '이전에 알려 주신 목표 기준'임을 밝히고, 바꾸려면 새 목표를 말하면 된다고 안내할 것.")
        return stored, info
    return None, info
