"""FastAPI 서버: POST /query (CLAUDE.md §3).

실행: uvicorn src.server:app --port 8000
LangSmith 트레이스는 .env의 LANGSMITH_TRACING=true, LANGSMITH_API_KEY가 있으면 자동으로 켜진다.
"""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI, Header, HTTPException
from fastapi.concurrency import run_in_threadpool

from src import config  # noqa: F401  (.env 로딩을 LangChain import보다 먼저)
from src.agent import run
from src.schemas import QueryRequest, QueryResponse

log = logging.getLogger("pension_navi")

app = FastAPI(title="내 퇴직금! 괜찮아?", description="퇴직연금 Agentic RAG 어시스턴트", version="0.1.0")


@app.on_event("startup")
def _warmup() -> None:
    """검색 인덱스와 리랭커(약 2.3GB)를 미리 올려 첫 질의 지연을 없앤다."""
    from src.retriever import warmup

    try:
        warmup()
    except Exception:  # 인덱스가 없어도 서버는 뜨게 한다 (retrieve_docs 호출 때 오류)
        log.exception("warmup failed — scripts/build_index.py를 먼저 실행했는지 확인")

    # 시세 스냅샷·지표 표와 에이전트 그래프도 미리 만든다 (도구 첫 호출 지연 방지).
    from src.agent import build_agent
    from src.tools import _close_matrix, load_etf_list, load_etf_docs_meta, load_index_prices

    _close_matrix(), load_etf_list(), load_index_prices(), load_etf_docs_meta()
    build_agent()
    build_agent(threaded=True)


@app.get("/health")
def health() -> dict:
    tracing = os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))
    from src.mcp_client import STATUS as mcp
    return {"status": "ok", "snapshot_date": config.SNAPSHOT_DATE.isoformat(), "langsmith": tracing,
            "mcp": {"enabled": mcp["enabled"], "tools": mcp["tools"], "error": mcp["error"]}}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest, x_user_id: str | None = Header(default=None),
                x_thread_id: str | None = Header(default=None)) -> QueryResponse:
    """본문은 과제 규약 그대로 {"question"}. X-User-Id 헤더를 보내면 목표 위험자산 비중을 기억한다 (장기 메모리).
    X-Thread-Id 헤더를 보내면 같은 스레드의 이전 대화를 이어 본다 (멀티턴)."""
    try:
        return await run_in_threadpool(run, req.question, x_user_id, x_thread_id)
    except Exception as e:  # 에이전트 내부 오류는 500으로 감싸고 로그만 남긴다
        log.exception("query failed")
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: 처리 중 오류가 발생했습니다") from e
