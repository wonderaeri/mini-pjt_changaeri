"""퇴직연금 규제 판정(check_pension_eligibility)과 이를 공유하는 rank_etfs·search_etfs 단위 테스트.

에이전트 없이 순수 함수만 호출한다. 시세·ETF 목록은 기준일(2026-12-09) 스냅샷.
"""

import json

import pytest

from src.tools import (
    alternative_keyword,
    check_eligibility_data,
    check_pension_eligibility,
    check_portfolio_eligibility_data,
    judge_eligibility,
    load_etf_list,
    rank_etfs_data,
    search_etfs_data,
)


def rules(result: dict) -> set[str]:
    return {r["rule"] for r in result["reasons"]}


# ── 순수 판정 함수 ──


def test_domestic_plain_etf_is_eligible():
    r = judge_eligibility("KODEX 200")
    assert r["eligible"] is True
    assert r["asset_class"] == "risk"
    assert rules(r) == {"risk_limit"}  # 위험자산이라 70% 한도 적용 대상


def test_safe_asset_eligible_and_marked_safe():
    r = judge_eligibility("KODEX 머니마켓액티브")
    assert r["eligible"] is True
    assert r["asset_class"] == "safe"


@pytest.mark.parametrize(
    "name",
    ["KODEX 레버리지", "KODEX 인버스", "KODEX 200선물인버스2X", "TIGER 미국나스닥100레버리지(합성)"],
)
def test_leverage_inverse_ineligible_with_regulation_basis(name):
    r = judge_eligibility(name)
    assert r["eligible"] is False
    reason = r["reasons"][0]
    assert reason["rule"] == "leverage_inverse"
    assert reason["basis_type"] == "법령"
    assert "제9조 제1항 제2호 마목 및 제3호 가목" in reason["basis"]
    assert "퇴직연금감독규정_제9조" in reason["doc_ids"]


def test_long_short_futures_ineligible():
    """360150 롱숏 선물: 운용사 자료상 퇴직연금 불가 (이름의 '숏'으로 판정)."""
    r = judge_eligibility("KODEX 코스닥150롱코스피200숏선물")
    assert r["eligible"] is False
    assert rules(r) == {"leverage_inverse"}


def test_foreign_listed_ineligible_with_broker_basis():
    r = judge_eligibility("Invesco QQQ Trust", exchange="NASDAQ", leverage=1)
    assert r["eligible"] is False
    reason = r["reasons"][0]
    assert reason["rule"] == "foreign_listed"
    assert reason["basis_type"] == "증권사 안내"
    assert "법 조문 아님" in reason["basis"]


def test_only_leverage_inverse_short_names_are_ineligible_in_krx_list():
    """KRX 목록 전체에서 불가 판정은 레버리지·인버스·2X·숏 이름에만 걸린다 (오탐 없음)."""
    names = load_etf_list()["name"]
    bad = [n for n in names if not judge_eligibility(n)["eligible"]]
    assert bad
    assert all(any(k in n for k in ("레버리지", "인버스", "2X", "숏")) for n in bad)


# ── 상품 조회 + 판정 ──


def test_tqqq_ineligible_for_both_reasons():
    r = check_eligibility_data("TQQQ")
    assert r["eligible"] is False
    assert rules(r) == {"leverage_inverse", "foreign_listed"}
    assert r["alternative_query"] == "나스닥100"


def test_qqq_ineligible_foreign_only():
    r = check_eligibility_data("QQQ")
    assert rules(r) == {"foreign_listed"}


def test_kodex_leverage_by_name_and_ticker():
    for q in ("KODEX 레버리지", "122630"):
        r = check_eligibility_data(q)
        assert r["ticker"] == "122630"
        assert r["eligible"] is False
        assert rules(r) == {"leverage_inverse"}
        assert r["alternative_query"] == "200"


def test_unknown_product_not_guessed():
    r = check_eligibility_data("없는상품ETF")
    assert r["eligible"] is None
    assert r["status"] == "not_found"


def test_ambiguous_name_asks_back():
    r = check_eligibility_data("나스닥100")
    assert r["status"] == "ambiguous"
    assert r["candidates"]


def test_alternative_keyword():
    assert alternative_keyword("KODEX 레버리지") == "200"
    assert alternative_keyword("KODEX 코스닥150레버리지") == "코스닥150"
    assert alternative_keyword("KODEX 코스닥150롱코스피200숏선물") is None


# ── 포트폴리오 전체 (규칙 ①) ──


def test_portfolio_all_holdings_eligible_but_over_limit():
    r = check_portfolio_eligibility_data()
    assert r["ineligible_count"] == 0
    lim = r["risk_limit"]
    assert lim["risk_pct"] == 77.88
    assert lim["compliant"] is False
    assert lim["excess_pp"] == 7.88
    assert "시행규칙 제10조 제1항" in lim["basis"]


def test_tool_wrapper_json():
    out = json.loads(check_pension_eligibility.invoke({"products": ["TQQQ", "KODEX 200"]}))
    assert [x["eligible"] for x in out["results"]] == [False, True]
    out = json.loads(check_pension_eligibility.invoke({}))
    assert "risk_limit" in out


# ── 판정 함수를 공유하는 rank_etfs·search_etfs ──


def test_search_etfs_alternatives():
    r = search_etfs_data("나스닥100")
    names = [x["name"] for x in r["results"]]
    assert "TIGER 미국나스닥100" in names
    assert not any("레버리지" in n or "인버스" in n for n in names)
    r = search_etfs_data("200", top_n=1)
    assert r["results"][0]["name"] == "KODEX 200"


def test_rank_etfs_matches_p07():
    """P07 정답: 3개월 수익률 상위 5개 (연금 불가 제외, 360150 제외)."""
    r = rank_etfs_data(by="return", period="3M", top_n=5)
    assert (r["start_date"], r["end_date"]) == ("2026-09-09", "2026-12-09")
    got = [(x["name"], x["return_pct"]) for x in r["results"]]
    assert got == [
        ("TIGER 글로벌AI사이버보안", 38.42),
        ("TIGER 국고채30년스트립액티브", 24.88),
        ("RISE KIS국고채30년Enhanced", 18.02),
        ("ACE 일라이릴리밸류체인", 14.75),
        ("KIWOOM 국고채30년액티브", 14.04),
    ]
    assert any("코스닥150롱코스피200숏선물" in x for x in r["excluded_above_cutoff"])
    assert r["excluded_count"] > 0
