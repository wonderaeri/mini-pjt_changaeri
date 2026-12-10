"""도메인 도구.

- 숫자 계산은 여기서 pandas로 한다. LLM은 결과를 해석만 한다 (CLAUDE.md §6 코드).
- 각 도구는 순수 함수(`*_data`)와 에이전트용 @tool 래퍼로 나눈다. 순수 함수는 에이전트 없이 단독으로 테스트한다.
- 시세는 모두 SNAPSHOT_DATE까지 자른다. datetime.today()를 쓰지 않는다.
"""

from __future__ import annotations

import json
import re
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


# ── 퇴직연금 규제 판정 (check_pension_eligibility, rank_etfs, search_etfs 공용) ──

# 근거 문서 (doc_id = 인용 출처). 해외 상장 불가는 법 조문이 아니라 증권사 안내 기준이다.
BASIS_RISK_LIMIT = {
    "basis": "근로자퇴직급여 보장법 시행규칙 제10조 제1항 (위험자산 총투자한도 100분의 70)",
    "basis_type": "법령",
    "doc_ids": ["근로자퇴직급여보장법시행규칙_제10조", "퇴직연금감독규정_제11조"],
}
BASIS_LEVERAGE = {
    "basis": "퇴직연금감독규정 제9조 제1항 제2호 마목 및 제3호 가목 (파생상품 위험평가액 비율 등 투자금지)",
    "basis_type": "법령",
    "doc_ids": ["퇴직연금감독규정_제9조"],
}
BASIS_FOREIGN = {
    "basis": "증권사 안내 기준: 퇴직연금 계좌에서는 국내 거래소(KRX)에 상장된 ETF만 매매할 수 있음 (법 조문 아님)",
    "basis_type": "증권사 안내",
    "doc_ids": ["미래에셋_IRP투자가능ETF", "KB_퇴직연금ETF가이드"],
}

# 이름으로 판정하는 레버리지·인버스 표시. '숏'은 롱숏 선물 ETF(예: 360150)를 잡는다 (운용사 자료상 퇴직연금 불가).
LEVERAGE_INVERSE_PATTERNS: list[tuple[str, str]] = [
    (r"레버리지", "레버리지"),
    (r"인버스", "인버스"),
    (r"(?<![0-9A-Za-z])[2-9][Xx](?![A-Za-z])", "배율 2배 이상(2X 등)"),
    (r"숏", "숏 포지션 포함 (롱숏 선물)"),
]

# 기준일 KRX 목록에 없는 해외 상장 ETF 중 자주 묻는 것. 배율·기초지수는 상품 설명 기준.
# alt_keyword는 국내 상장 대체 상품을 찾을 때 search_etfs에 넘길 검색어다.
FOREIGN_ETFS: dict[str, dict] = {
    "QQQ": {"name": "Invesco QQQ Trust", "exchange": "NASDAQ", "leverage": 1, "underlying": "NASDAQ-100", "alt_keyword": "나스닥100"},
    "QQQM": {"name": "Invesco NASDAQ 100 ETF", "exchange": "NASDAQ", "leverage": 1, "underlying": "NASDAQ-100", "alt_keyword": "나스닥100"},
    "TQQQ": {"name": "ProShares UltraPro QQQ", "exchange": "NASDAQ", "leverage": 3, "underlying": "NASDAQ-100", "alt_keyword": "나스닥100"},
    "QLD": {"name": "ProShares Ultra QQQ", "exchange": "NYSE Arca", "leverage": 2, "underlying": "NASDAQ-100", "alt_keyword": "나스닥100"},
    "SQQQ": {"name": "ProShares UltraPro Short QQQ", "exchange": "NASDAQ", "leverage": -3, "underlying": "NASDAQ-100", "alt_keyword": "나스닥100"},
    "SPY": {"name": "SPDR S&P 500 ETF Trust", "exchange": "NYSE Arca", "leverage": 1, "underlying": "S&P 500", "alt_keyword": "S&P500"},
    "VOO": {"name": "Vanguard S&P 500 ETF", "exchange": "NYSE Arca", "leverage": 1, "underlying": "S&P 500", "alt_keyword": "S&P500"},
    "IVV": {"name": "iShares Core S&P 500 ETF", "exchange": "NYSE Arca", "leverage": 1, "underlying": "S&P 500", "alt_keyword": "S&P500"},
    "UPRO": {"name": "ProShares UltraPro S&P500", "exchange": "NYSE Arca", "leverage": 3, "underlying": "S&P 500", "alt_keyword": "S&P500"},
    "SOXL": {"name": "Direxion Daily Semiconductor Bull 3X", "exchange": "NYSE Arca", "leverage": 3, "underlying": "미국 반도체 지수", "alt_keyword": "반도체"},
    "SOXX": {"name": "iShares Semiconductor ETF", "exchange": "NASDAQ", "leverage": 1, "underlying": "미국 반도체 지수", "alt_keyword": "반도체"},
    "SCHD": {"name": "Schwab U.S. Dividend Equity ETF", "exchange": "NYSE Arca", "leverage": 1, "underlying": "Dow Jones U.S. Dividend 100", "alt_keyword": "배당다우존스"},
}

# 국내 레버리지·인버스 ETF 이름에서 지워 기초지수 검색어를 만든다.
_ALT_STRIP = r"레버리지|인버스|[2-9][Xx]|선물|\(합성[^)]*\)|\(H\)|단일종목|롱|숏"
_BRANDS = r"^(KODEX|TIGER|RISE|ACE|SOL|PLUS|HANARO|KIWOOM|KoAct|TIME|1Q|WON|파워|DAISHIN|BNK|마이티|에셋플러스|TRUSTON|UNICORN|VITA|HK|KCGI|FOCUS|ITF|TREX)\s*"


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).upper()


def leverage_inverse_flags(name: str) -> list[str]:
    """ETF 이름에서 레버리지·인버스·숏 표시를 찾는다."""
    return [label for pat, label in LEVERAGE_INVERSE_PATTERNS if re.search(pat, name)]


def judge_eligibility(name: str, exchange: str = "KRX", leverage: float | None = None) -> dict:
    """퇴직연금(DC·IRP) 계좌에서 살 수 있는지 판정한다. 규칙 기반 순수 함수.

    규칙 ② 레버리지·인버스 불가 (이름·배율), ③ 국내(KRX) 상장이 아니면 불가.
    살 수 있으면 규칙 ①(위험자산 70% 한도)의 적용 대상인지(위험/안전자산)도 함께 돌려준다.
    """
    reasons = []
    flags = leverage_inverse_flags(name)
    if leverage is not None and leverage != 1:
        flags.append(f"배율 {leverage:+g}배")
    if flags:
        reasons.append({"rule": "leverage_inverse", "detail": ", ".join(flags), **BASIS_LEVERAGE})
    if exchange != "KRX":
        reasons.append({"rule": "foreign_listed", "detail": f"상장 거래소: {exchange}", **BASIS_FOREIGN})

    eligible = not reasons
    result = {"eligible": eligible, "reasons": reasons}
    if eligible:
        asset_class = classify_asset(name)
        result["asset_class"] = asset_class
        result["risk_limit_note"] = (
            "위험자산: 위험자산 합계가 적립금의 70% 이내여야 함" if asset_class == "risk"
            else "안전자산: 70% 한도 계산에서 빠짐 (이름 기준 판정)"
        )
        result["reasons"] = [{"rule": "risk_limit", "detail": result["risk_limit_note"], **BASIS_RISK_LIMIT}]
    return result


def alternative_keyword(name: str) -> str | None:
    """국내 레버리지·인버스 ETF 이름에서 같은 기초지수를 찾을 검색어를 만든다. 예: 'KODEX 레버리지' → '200'."""
    if "숏" in name:  # 롱숏 선물은 같은 구조의 연금 가능 상품이 없다
        return None
    base = re.sub(_BRANDS, "", name)
    base = re.sub(_ALT_STRIP, "", base).strip()
    return base or "200"  # 'KODEX 레버리지'처럼 지수 이름이 없으면 코스피200


def find_krx_etf(query: str) -> dict:
    """종목코드 또는 이름으로 기준일 KRX ETF 목록에서 찾는다.

    반환: {"status": "found"|"ambiguous"|"not_found", "etf": {...}, "candidates": [...]}
    """
    etfs = load_etf_list()
    q = _norm(query)
    hit = etfs[etfs["ticker"].str.upper() == q]
    if hit.empty:
        names = etfs["name"].map(_norm)
        hit = etfs[names == q]
        if hit.empty:
            hit = etfs[names.str.contains(re.escape(q), regex=True)]
    if len(hit) == 1:
        r = hit.iloc[0]
        return {"status": "found", "etf": {"ticker": r["ticker"], "name": r["name"]}}
    if len(hit) > 1:
        top = hit.sort_values("MarCap", ascending=False).head(5)
        return {"status": "ambiguous", "candidates": top[["ticker", "name"]].to_dict(orient="records")}
    return {"status": "not_found"}


def check_eligibility_data(product: str) -> dict:
    """상품 하나(이름·종목코드·해외 티커)의 퇴직연금 투자 가능 여부."""
    query = product.strip()
    foreign = FOREIGN_ETFS.get(query.upper())
    if foreign:
        j = judge_eligibility(foreign["name"], exchange=foreign["exchange"], leverage=foreign["leverage"])
        return {
            "query": product, "found_in": "해외 상장 ETF 표", "ticker": query.upper(), "name": foreign["name"],
            "exchange": foreign["exchange"], "underlying": foreign["underlying"], "leverage": foreign["leverage"],
            **j, "alternative_query": foreign["alt_keyword"],
        }

    found = find_krx_etf(query)
    if found["status"] == "found":
        etf = found["etf"]
        j = judge_eligibility(etf["name"])
        out = {"query": product, "found_in": f"KRX ETF 목록 ({SNAPSHOT_DATE.isoformat()})", **etf, "exchange": "KRX", **j}
        if not j["eligible"]:
            out["alternative_query"] = alternative_keyword(etf["name"])
        return out
    if found["status"] == "ambiguous":
        return {"query": product, "eligible": None, "status": "ambiguous", "candidates": found["candidates"],
                "detail": "이름이 여러 ETF와 겹친다. 어느 상품인지 되물을 것"}

    # KRX 목록에 없고 영문 티커 모양이면 해외 상장으로 본다.
    if re.fullmatch(r"[A-Za-z]{1,5}", query):
        j = judge_eligibility(query.upper(), exchange="해외 (기준일 KRX 목록에 없음)")
        return {"query": product, "ticker": query.upper(), "exchange": "해외 (추정)", **j,
                "note": "배율·기초지수는 확인 못 함. 레버리지 여부는 판정하지 않았다"}
    return {"query": product, "eligible": None, "status": "not_found",
            "detail": f"기준일({SNAPSHOT_DATE.isoformat()}) KRX ETF 목록에 없는 상품. 추측하지 말고 확인 못 했다고 안내할 것"}


def check_portfolio_eligibility_data() -> dict:
    """보유 종목 전체에 규칙 ①②③을 적용한다."""
    pf = get_portfolio_data()
    holdings = []
    for h in pf["holdings"]:
        j = judge_eligibility(h["name"])
        holdings.append({"ticker": h["ticker"], "name": h["name"], "eligible": j["eligible"],
                         "asset_class": j.get("asset_class"), "weight_pct": h["weight_pct"]})
    alloc = pf["allocation"]
    return {
        "as_of": pf["as_of"],
        "holdings": holdings,
        "ineligible_count": sum(not h["eligible"] for h in holdings),
        "risk_limit": {
            "rule": "risk_limit", "risk_pct": alloc["risk_pct"], "limit_pct": alloc["risk_limit_pct"],
            "compliant": not alloc["exceeds_limit"],
            "excess_pp": round(alloc["risk_pct"] - alloc["risk_limit_pct"], 2),
            **BASIS_RISK_LIMIT,
        },
    }


@tool
def check_pension_eligibility(products: list[str] | None = None) -> str:
    """퇴직연금(DC·IRP) 계좌 규제를 규칙으로 판정한다.

    - products에 ETF 이름·종목코드·해외 티커(예: ["TQQQ", "KODEX 레버리지"])를 넣으면 상품별로 살 수 있는지 판정한다.
      규칙: 레버리지·인버스(이름에 레버리지·인버스·2X·숏) 불가 — 퇴직연금감독규정 제9조 제1항 제2호 마목 및 제3호 가목.
      국내(KRX) 상장이 아니면 불가 — 증권사 안내 기준(법 조문이 아님).
      살 수 있는 상품은 위험/안전자산 분류(70% 한도 적용 여부)를 함께 돌려준다.
    - products를 비우면 내 보유 종목 전체와 위험자산 70% 한도(시행규칙 제10조 제1항) 준수 여부를 판정한다.
    불가 판정에는 alternative_query가 붙는다. 대체 상품은 search_etfs(alternative_query)로 찾는다.
    근거 조항 원문 인용이 필요하면 retrieve_docs(scope="regulation")로 basis의 doc_id 문서를 찾는다.
    """
    if not products:
        return json.dumps(check_portfolio_eligibility_data(), ensure_ascii=False)
    return json.dumps({"as_of": SNAPSHOT_DATE.isoformat(), "results": [check_eligibility_data(p) for p in products]},
                      ensure_ascii=False)


# ── rank_etfs (계산부. 도구 래퍼와 by 옵션 확장은 Phase 8) ──

PERIOD_MONTHS = {"1M": 1, "3M": 3, "6M": 6, "1Y": 12}


def rank_etfs_data(by: str = "return", period: str = "3M", top_n: int = 5, pension_only: bool = True) -> dict:
    """기간 수익률 순위. 수익률 = 기준일 종가 ÷ (SNAPSHOT_DATE − 기간) 이하 마지막 종가 − 1.

    시작일 이전 시세가 없는 ETF는 뺀다. pension_only면 judge_eligibility로 연금 불가 ETF를 뺀다.
    """
    if by != "return":
        raise ValueError(f"지원하지 않는 기준: {by}")
    months = PERIOD_MONTHS[period.upper()]
    start = (SNAPSHOT_TS - pd.DateOffset(months=months)).normalize()

    px = load_etf_prices()
    end_px = px.groupby("ticker").last()
    start_px = px[px["date"] <= start].groupby("ticker").last()
    df = end_px[["date", "close"]].join(start_px[["date", "close"]], rsuffix="_start", how="inner")
    df = df[df["date"] == SNAPSHOT_TS]  # 기준일에 거래된 ETF만
    df["return_pct"] = (df["close"] / df["close_start"] - 1) * 100
    names = load_etf_list().set_index("ticker")["name"]
    df = df.join(names, how="inner").sort_values("return_pct", ascending=False)

    excluded: dict[str, int] = {}
    excluded_examples: list[str] = []
    excluded_count = 0
    rows = []
    for ticker, r in df.iterrows():
        j = judge_eligibility(r["name"])
        if pension_only and not j["eligible"]:
            excluded_count += 1
            for reason in j["reasons"]:
                excluded[reason["rule"]] = excluded.get(reason["rule"], 0) + 1
            if len(rows) < top_n:
                excluded_examples.append(f"{r['name']} ({r['return_pct']:+.2f}%)")
            continue
        if len(rows) < top_n:
            rows.append({
                "rank": len(rows) + 1, "ticker": ticker, "name": r["name"], "asset_class": j.get("asset_class"),
                "start_close": int(r["close_start"]), "end_close": int(r["close"]), "return_pct": round(r["return_pct"], 2),
            })
    return {
        "by": by, "period": period.upper(),
        "start_date": start_px.loc[[x["ticker"] for x in rows], "date"].max().date().isoformat() if rows else start.date().isoformat(),
        "end_date": SNAPSHOT_DATE.isoformat(),
        "pension_only": pension_only, "universe": int(len(df)),
        "results": rows,
        "excluded_count": excluded_count,
        "excluded_by_reason": excluded,
        "excluded_above_cutoff": excluded_examples,  # 순위 안에 들 뻔했던 불가 상품
    }


# ── search_etfs (최소 구현: 이름 검색 + 연금 가능 필터) ──


def search_etfs_data(keyword: str, top_n: int = 5, pension_only: bool = True) -> dict:
    """이름에 검색어가 들어간 KRX ETF를 시가총액 순으로 찾는다. pension_only면 연금 불가 ETF를 뺀다."""
    etfs = load_etf_list()
    words = [_norm(w) for w in re.split(r"[\s,]+", keyword) if w]
    names = etfs["name"].map(_norm)
    mask = pd.Series(True, index=etfs.index)
    for w in words:
        mask &= names.str.contains(re.escape(w), regex=True)
    hit = etfs[mask].sort_values("MarCap", ascending=False)

    excluded: dict[str, int] = {}
    rows = []
    for r in hit.itertuples(index=False):
        j = judge_eligibility(r.name)
        if pension_only and not j["eligible"]:
            for reason in j["reasons"]:
                excluded[reason["rule"]] = excluded.get(reason["rule"], 0) + 1
            continue
        lc = last_close(r.ticker)
        rows.append({
            "ticker": r.ticker, "name": r.name, "asset_class": j.get("asset_class"),
            "close": int(lc[0]) if lc else None, "marcap_100m_krw": int(r.MarCap),
        })
        if len(rows) >= top_n:
            break
    return {
        "as_of": SNAPSHOT_DATE.isoformat(), "keyword": keyword, "pension_only": pension_only,
        "results": rows, "excluded_by_reason": excluded, "sort": "시가총액(억 원) 내림차순",
    }


@tool
def search_etfs(keyword: str, top_n: int = 5) -> str:
    """국내(KRX) 상장 ETF를 이름 검색어로 찾는다. 퇴직연금 계좌에서 살 수 없는 ETF(레버리지·인버스 등)는 뺀다.

    예: "나스닥100", "S&P500", "200", "반도체", "배당다우존스". 시가총액 순으로 top_n개를 돌려준다.
    check_pension_eligibility가 불가로 판정한 상품의 대체 상품(같은 기초지수)을 찾을 때 그 결과의 alternative_query를 넣는다.
    """
    return json.dumps(search_etfs_data(keyword, top_n=top_n), ensure_ascii=False)


TOOLS = [get_portfolio, retrieve_docs, check_pension_eligibility, search_etfs]
