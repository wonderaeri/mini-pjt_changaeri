"""도메인 도구.

- 숫자 계산은 여기서 pandas로 한다. LLM은 결과를 해석만 한다 (CLAUDE.md §6 코드).
- 각 도구는 순수 함수(`*_data`)와 에이전트용 @tool 래퍼로 나눈다. 순수 함수는 에이전트 없이 단독으로 테스트한다.
- 시세는 모두 SNAPSHOT_DATE까지 자른다. datetime.today()를 쓰지 않는다.
"""

from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
from langchain_core.tools import tool

from src.config import (
    MARKET_DIR,
    PORTFOLIO_CSV,
    RISK_ASSET_LIMIT,
    SAFE_ASSET_KEYWORDS,
    SNAPSHOT_DATE,
)

SNAPSHOT_TS = pd.Timestamp(SNAPSHOT_DATE)


# ── 공통 로더 (get_portfolio, check_rebalancing_signals 공용) ──


@lru_cache(maxsize=1)
def load_etf_prices() -> pd.DataFrame:
    """ETF 일별 시세 (long format: date, ticker, open, high, low, close, volume). SNAPSHOT_DATE까지."""
    df = pd.read_parquet(MARKET_DIR / "etf_ohlcv.parquet")
    df["ticker"] = df["ticker"].astype(str)
    return df[df["date"] <= SNAPSHOT_TS].sort_values(["ticker", "date"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_etf_list() -> pd.DataFrame:
    """기준일 KRX 상장 ETF 목록 (ticker, name, category, ...)."""
    df = pd.read_parquet(MARKET_DIR / "etf_list.parquet")
    df["ticker"] = df["ticker"].astype(str)
    return df


def load_portfolio() -> pd.DataFrame:
    """샘플 포트폴리오 CSV (account_type, ticker, name, quantity, avg_price, buy_date)."""
    return pd.read_csv(PORTFOLIO_CSV, dtype={"ticker": str})


def classify_asset(name: str) -> str:
    """ETF 이름으로 위험/안전자산을 판정한다. 'safe' | 'risk'."""
    return "safe" if any(k in name for k in SAFE_ASSET_KEYWORDS) else "risk"


def last_close(ticker: str) -> tuple[float, pd.Timestamp] | None:
    """SNAPSHOT_DATE 이하 마지막 종가와 그 날짜."""
    px = load_etf_prices()
    rows = px[px["ticker"] == ticker]
    if rows.empty:
        return None
    last = rows.iloc[-1]
    return float(last["close"]), last["date"]


# ── get_portfolio ──


def get_portfolio_data() -> dict:
    """보유 종목별·전체 평가금액, 평가손익, 수익률, 위험/안전 비중.

    비율은 % 단위, 소수점 둘째 자리로 반올림한다. 금액은 원 단위 정수.
    """
    pf = load_portfolio()
    holdings = []
    for row in pf.itertuples(index=False):
        lc = last_close(row.ticker)
        if lc is None:
            raise ValueError(f"시세 없음: {row.ticker} {row.name}")
        close, price_date = lc
        cost = row.quantity * row.avg_price
        value = row.quantity * close
        holdings.append(
            {
                "ticker": row.ticker,
                "name": row.name,
                "asset_class": classify_asset(row.name),
                "quantity": int(row.quantity),
                "avg_price": int(row.avg_price),
                "close": int(close),
                "price_date": price_date.date().isoformat(),
                "cost": int(cost),
                "value": int(value),
                "pnl": int(value - cost),
                "return_pct": round((value / cost - 1) * 100, 2),
            }
        )

    df = pd.DataFrame(holdings)
    total_cost = int(df["cost"].sum())
    total_value = int(df["value"].sum())
    risk_value = int(df.loc[df["asset_class"] == "risk", "value"].sum())
    df["weight_pct"] = (df["value"] / total_value * 100).round(2)

    risk_pct = round(risk_value / total_value * 100, 2)
    return {
        "as_of": SNAPSHOT_DATE.isoformat(),
        "basis": f"{SNAPSHOT_DATE.isoformat()} 종가 기준",
        "account_type": str(pf["account_type"].iloc[0]),
        "holdings": df.to_dict(orient="records"),
        "total": {
            "cost": total_cost,
            "value": total_value,
            "pnl": total_value - total_cost,
            "return_pct": round((total_value / total_cost - 1) * 100, 2),
        },
        "allocation": {
            "risk_value": risk_value,
            "safe_value": total_value - risk_value,
            "risk_pct": risk_pct,
            "safe_pct": round(100 - risk_pct, 2),
            "risk_limit_pct": round(RISK_ASSET_LIMIT * 100, 2),
            "exceeds_limit": risk_value / total_value > RISK_ASSET_LIMIT,
        },
    }


@tool
def get_portfolio() -> str:
    """내 퇴직연금(IRP) 계좌의 보유 ETF와 수익률을 조회한다.

    종목별 수량·매입가·기준일 종가·평가금액·평가손익·수익률(%)·비중(%)과
    전체 평가손익·수익률, 위험자산/안전자산 비중과 70% 한도 초과 여부를 돌려준다.
    "내 연금 수익률", "보유 종목", "평가손익", "위험자산 비중"을 물을 때 쓴다.
    숫자는 모두 이 도구가 계산한 값을 그대로 인용한다.
    """
    return json.dumps(get_portfolio_data(), ensure_ascii=False)


# ── retrieve_docs ──

DOC_TYPE_LABEL = {
    "regulation": "법령 원문",
    "commentary": "해설·안내 자료 (법령 아님)",
    "etf": "ETF 상품 정보",
    "news": "뉴스 (제목·요약만)",
}


def retrieve_docs_data(query: str, scope: str = "all", k: int = 5) -> dict:
    from src.retriever import search

    r = search(query, k=k, scope=scope)
    docs = [
        {
            "doc_id": x["doc_id"],
            "종류": DOC_TYPE_LABEL.get(x["metadata"]["doc_type"], x["metadata"]["doc_type"]),
            "기준일": x["metadata"].get("as_of_date", ""),
            "출처": x["metadata"].get("source", ""),
            "text": x["text"],
        }
        for x in r["results"]
    ]
    return {"query": query, "scope": scope, "expanded_query": r["expanded_query"], "docs": docs, "timing_s": r["timing_s"]}


@tool(response_format="content_and_artifact")
def retrieve_docs(query: str, scope: str = "all") -> tuple[str, list[dict]]:
    """퇴직연금 규정·해설, ETF 상품 정보, 기준일 뉴스를 검색한다 (BM25 + 벡터 하이브리드, 리랭킹).

    scope로 범위를 고른다:
    - "regulation": 법령 원문(근로자퇴직급여 보장법·시행령·시행규칙, 퇴직연금감독규정)과 금융위·고용노동부 해설, 증권사 안내.
      위험자산 70% 한도, 레버리지·인버스·해외 상장 ETF 가능 여부, 안전자산 분류, 제도 개정 같은 '규정 근거'가 필요할 때.
    - "etf": ETF 상품 정보(기초지수, 총보수, 퇴직연금 투자 가능 여부·위험/안전자산 분류).
    - "news": 기준일(2026-12-09) 무렵 뉴스 제목·요약. 시장 동향, 보유 종목·기초지수 관련 소식.
    - "all": 위 전체.
    결과의 doc_id를 근거로 인용한다. '법령 원문'과 '해설·안내 자료'를 구분해서 인용한다.
    """
    data = retrieve_docs_data(query, scope=scope)
    return json.dumps({k: v for k, v in data.items() if k != "timing_s"}, ensure_ascii=False), data["docs"]


TOOLS = [get_portfolio, retrieve_docs]
