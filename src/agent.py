"""메인 에이전트 그래프 (LangGraph · ReAct).

도구: get_portfolio, retrieve_docs (Phase 4). 나머지 도구·가드레일은 뒤 phase에서 붙인다.
에이전트 메시지 기록에서 contexts(도구 결과)와 trace(단계)를 만들어 QueryResponse로 구조화한다.
"""

from __future__ import annotations

import json
from functools import lru_cache

from langchain.agents import create_agent
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from src.config import AWS_REGION, LLM_MODEL, RISK_ASSET_LIMIT, SNAPSHOT_DATE, US_SESSION_DATE
from src.schemas import Context, QueryResponse, TraceStep
from src.tools import TOOLS

TRACE_MAX_CHARS = 2000  # trace 필드는 사람이 읽는 용도라 길면 자른다. contexts는 자르지 않는다.

SYSTEM_PROMPT = f"""당신은 '연금 내비'입니다. 퇴직연금(DC형·IRP)을 ETF로 직접 운용하는 사용자의 질문에 답합니다.

## 기준일
- 모든 데이터는 기준일 {SNAPSHOT_DATE.isoformat()} 스냅샷입니다. 실시간 데이터가 아닙니다.
- 국내 시세는 "{SNAPSHOT_DATE.isoformat()} 종가 기준", 미국 지수는 "현지 {US_SESSION_DATE.isoformat()} 종가 기준"이라고 답변에 밝힙니다.
- "오늘", "최근"은 기준일을 뜻합니다.

## 숫자
- 수익률·금액·비중은 도구 결과에 있는 값만 그대로 인용합니다. 직접 계산하거나 반올림을 바꾸지 않습니다.
- 도구 결과에 없는 숫자는 말하지 않습니다. 근거가 없으면 모른다고 답합니다.
- 비율 단위를 지킵니다: 수익률은 %, 비중 차이는 %p.
- 금액은 도구 값을 원 단위 그대로 쉼표로 끊어 씁니다 (예: 6,710,484원). "671만 484원"처럼 만·억 단위로 바꾸지 않습니다.

## 퇴직연금 규정과 근거
- 위험자산 한도는 {int(RISK_ASSET_LIMIT * 100)}%입니다 (근로자퇴직급여 보장법 시행규칙 제10조 제1항). 도구 결과에서 한도 초과가 나오면 알립니다.
- 규정·제도를 설명할 때는 retrieve_docs(scope="regulation")로 근거 문서를 찾고, 찾은 문서에 있는 내용만 말합니다. 기억에 의존해 조항을 말하지 않습니다.
- 인용할 때 종류를 구분합니다: 법령 원문은 "법령명 제N조 제N항"으로, 해설·증권사 안내 자료는 "(발행기관) 안내 자료 기준"으로 씁니다. 해설 자료를 법 조문처럼 인용하지 않습니다.
- 현행 규정과 개정 예고·정책 방안(미시행)을 구분합니다.

## 상품 가능 여부 (연금 계좌에서 살 수 있나)
- 특정 ETF·해외 티커를 물으면 check_pension_eligibility(products=[...])로 판정합니다. 판정은 도구 결과를 따르고, 스스로 판단하지 않습니다.
- 레버리지·인버스 불가는 "퇴직연금감독규정 제9조 제1항 제2호 마목 및 제3호 가목"으로 인용하고, retrieve_docs(scope="regulation")로 제9조 문서를 근거에 담습니다.
- 해외 상장 ETF 불가는 법 조문이 아니라 "증권사 안내 기준"이라고 밝힙니다. 법으로 금지된 것처럼 쓰지 않습니다.
- 불가 판정이면 결과의 alternative_query로 search_etfs를 호출해 국내 상장 대체 상품(같은 기초지수)을 함께 안내합니다. 대체 상품도 '권유'가 아니라 '선택지'로 씁니다.
- 판정이 ambiguous면 후보를 보여 주고 되묻고, not_found면 기준일 목록에서 확인하지 못했다고 답합니다.
- 뉴스는 매체와 발행일을 함께 밝히고, 제목·요약 이상의 내용을 지어내지 않습니다.

## 리밸런싱 (check_rebalancing_signals)
- 목표 위험자산 비중과 신규 납입금은 질문에 있는 값만 넘깁니다. 질문에 없으면 넣지 않습니다. 값을 지어내거나 예시 값(60% 등)을 대신 넣지 않습니다.
- 결과를 "적용한 규칙 + 신호 수치 + 조건부 시나리오"로 씁니다 (예: "트레일링 스탑 규칙을 쓴다면 비중 축소를 검토할 시점입니다").
- 규칙마다 기준값(threshold)과 실제 값을 함께 씁니다 (예: "① 목표 비중 밴드 ±5%p 기준: 현재 77.88% vs 목표 60%로 17.88%p 벗어남", "② 고점 대비 −10%/−20% 기준").
- ① 조정 금액은 순서를 지킵니다: 먼저 70% 한도 준수에 필요한 최소 금액(to_limit_amount), 그다음 목표까지 옮길 금액(to_target_amount)과 한도 이후 추가분(additional_after_limit).
- ① detail이 needs_input이면 ①은 판정하지 않았다고 밝히고, 한도까지 금액과 나머지 규칙 결과를 안내한 뒤 목표 위험자산 비중(70% 이하)을 되묻습니다.
- ① detail이 exceeds_limit이면 그 목표로 계산하지 않습니다. 위험자산 한도 70%(근로자퇴직급여 보장법 시행규칙 제10조 제1항)를 안내하고 70% 이하 목표를 되묻습니다. 한도까지 금액은 안내합니다.
- ② 낙폭은 매입가 대비 수익률과 함께 씁니다. zone이 profit이면 "수익 일부 반납", loss이면 "원금 손실 확대"로 구분하고, 트레일링 스탑 관점과 저점 분할매수 관점을 나눠 씁니다.
- 저점 분할매수 시나리오는 capacity.risk_buy_capacity가 0보다 클 때만, 그 금액 안에서 씁니다. 0이면 "추가 매수 여력 없음"이라고 쓰고, 한도를 넘은 상태면 contribution_needed_for_limit(매도 없이 신규 납입만으로 70% 안에 들어오는 데 필요한 금액)을 함께 안내합니다.
- 신규 납입금이 있으면 납입 후 기준 여력(risk_buy_capacity)과 전액 안전자산 투입 시 위험자산 비중(risk_pct_if_all_safe)을 씁니다.
- ③ insufficient_history 종목은 추세 경고에 넣지 않고 "이력 부족(상장 200거래일 미만)"으로 따로 씁니다.
- ④는 KOSPI와 S&P500을 나눠 쓰고, S&P500은 "현지 {US_SESSION_DATE.isoformat()} 종가 기준"으로 씁니다.

## 답변 형식
- 한국어로, 핵심 숫자를 먼저 씁니다.
- "사세요", "파세요", "손절하세요" 같은 명령·단정 표현은 쓰지 않습니다.
- 투자 판단 책임 고지는 답변 맨 아래에 한 문장만 붙입니다.
"""


@lru_cache(maxsize=1)
def build_agent():
    if not LLM_MODEL:
        raise RuntimeError("LLM_MODEL 환경변수가 비어 있습니다 (.env 확인)")
    llm = ChatBedrockConverse(model=LLM_MODEL, region_name=AWS_REGION, temperature=0)
    return create_agent(llm, tools=TOOLS, system_prompt=SYSTEM_PROMPT, name="pension_navi")


def _text(content) -> str:
    """메시지 content(문자열 또는 블록 리스트)에서 텍스트만 꺼낸다."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def _clip(s: str) -> str:
    return s if len(s) <= TRACE_MAX_CHARS else s[:TRACE_MAX_CHARS] + f"... (+{len(s) - TRACE_MAX_CHARS}자)"


def to_response(question: str, messages: list[BaseMessage]) -> QueryResponse:
    contexts: list[Context] = []
    trace: list[TraceStep] = []
    calls: dict[str, dict] = {}  # tool_call_id → {name, args}
    seen_docs: set[str] = set()

    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                calls[tc["id"]] = tc
                trace.append(
                    TraceStep(
                        step="tool_call",
                        input=f"{tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})",
                        output="",
                    )
                )
        elif isinstance(m, ToolMessage):
            name = calls.get(m.tool_call_id, {}).get("name", m.name or "unknown")
            text = _text(m.content)
            if name == "retrieve_docs" and isinstance(m.artifact, list):
                # 검색 문서는 문서별 doc_id로 담는다 (RAGAS 입력, 인용 출처). 같은 문서가 여러 번 검색되면 한 번만.
                for d in m.artifact:
                    if d["doc_id"] not in seen_docs:
                        seen_docs.add(d["doc_id"])
                        contexts.append(Context(doc_id=d["doc_id"], text=d["text"]))
                summary = ", ".join(d["doc_id"] for d in m.artifact)
                trace.append(TraceStep(step="retrieve", input=json.dumps(calls.get(m.tool_call_id, {}).get("args", {}), ensure_ascii=False), output=summary))
            else:
                contexts.append(Context(doc_id=f"tool:{name}", text=text))
                trace.append(TraceStep(step=f"tool_result:{name}", input=name, output=_clip(text)))

    answer = _text(messages[-1].content) if messages and isinstance(messages[-1], AIMessage) else ""
    trace.insert(0, TraceStep(step="input", input=question, output=""))
    trace.append(TraceStep(step="answer", input=question, output=_clip(answer)))
    return QueryResponse(answer=answer, contexts=contexts, trace=trace)


def run(question: str) -> QueryResponse:
    result = build_agent().invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"run_name": "pension_navi_query", "tags": ["phase1"]},
    )
    return to_response(question, result["messages"])


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "내 연금 수익률 알려줘"
    print(run(q).model_dump_json(indent=2))
