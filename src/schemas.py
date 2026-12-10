"""API 스펙 (CLAUDE.md §3, 과제 표준 규약 — 변경 금지)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="사용자 질의")


class Context(BaseModel):
    """RAGAS 평가 입력. 검색 문서는 파일 doc_id, 도구 결과는 `tool:{도구명}`."""

    doc_id: str
    text: str


class TraceStep(BaseModel):
    step: str
    input: str
    output: str


class QueryResponse(BaseModel):
    answer: str = Field(..., description="근거 기반 응답")
    contexts: list[Context]
    trace: list[TraceStep]
