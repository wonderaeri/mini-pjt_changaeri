"""rank_etfs·screen_stocks 단위 테스트 (TASKS.md 8-1). 기간은 모두 SNAPSHOT_DATE 기준."""

import json

import pytest

from src.tools import rank_etfs, rank_etfs_data, screen_stocks, screen_stocks_data


def test_rank_period_is_snapshot_based():
    """'최근 3개월' = 2026-09-09 ~ 2026-12-09 (datetime.today() 아님)."""
    r = rank_etfs_data(by="return", period="3M", top_n=5)
    assert (r["start_date"], r["end_date"]) == ("2026-09-09", "2026-12-09")


def test_rank_by_volume_excludes_ineligible():
    r = rank_etfs_data(by="volume", period="1M", top_n=5)
    names = [x["name"] for x in r["results"]]
    assert len(names) == 5
    assert not any(k in n for n in names for k in ("레버리지", "인버스"))
    assert r["excluded_count"] > 0 and "leverage_inverse" in r["excluded_by_reason"]
    vols = [x["avg_volume"] for x in r["results"]]
    assert vols == sorted(vols, reverse=True)


def test_rank_pension_only_off_includes_inverse():
    r = rank_etfs_data(by="return", period="3M", top_n=3, pension_only=False)
    assert any("인버스2X" in x["name"] for x in r["results"])


def test_rank_invalid_args():
    with pytest.raises(ValueError):
        rank_etfs_data(by="per")
    with pytest.raises(ValueError):
        rank_etfs_data(period="2W")


def test_rank_tool_wrapper_json():
    out = json.loads(rank_etfs.invoke({"by": "return", "period": "3M", "top_n": 5}))
    assert out["results"][0]["name"] == "TIGER 글로벌AI사이버보안"


def test_screen_cross_above_ma200_returns_results():
    """8-1 확인: 200일선 돌파 스크리닝이 결과를 돌려준다."""
    s = screen_stocks_data("cross_above_ma200", window=5)
    assert s["window_end"] == "2026-12-09"
    assert s["matched"] > 0 and s["results"]
    for x in s["results"]:
        assert x["ma200_gap_pct"] > 0  # 기준일에 200일선 위
        assert "2026-12-03" <= x["signal_date"] <= "2026-12-09"
        assert not any(k in x["name"] for k in ("레버리지", "인버스"))


def test_screen_portfolio_below_matches_rule_trend():
    """보유 종목 200일선 아래 11종 = 리밸런싱 ③과 같은 정의 (P08)."""
    s = screen_stocks_data("below_ma200", universe="portfolio", top_n=20)
    assert s["screened"] == 15 and s["matched"] == 11 and s["insufficient_history"] == 2


def test_screen_new_high_needs_full_history():
    s = screen_stocks_data("new_52w_high", top_n=50)
    assert all(x["history_days"] >= 252 for x in s["results"])


def test_screen_tool_wrapper_json():
    out = json.loads(screen_stocks.invoke({"condition": "cross_above_ma200"}))
    assert out["condition"] == "cross_above_ma200"


def test_screen_invalid_condition():
    with pytest.raises(ValueError):
        screen_stocks_data("golden_cross")


# ── 11-1 (round1 P06·P07) ──


def test_rank_excluded_notice_names_long_short():
    from src.tools import rank_etfs_data

    r = rank_etfs_data(by="return", period="3M", top_n=5)
    assert r["excluded_by_kind"] == {"레버리지·인버스": 102, "롱숏 선물": 2}
    assert any("KODEX 코스닥150롱코스피200숏선물" in s and "롱숏 선물" in s for s in r["excluded_notice"])
    assert not any("인버스2X" in s for s in r["excluded_notice"])  # 레버리지·인버스는 이름을 쓰지 않음


def test_search_etfs_held_and_doc():
    from src.tools import search_etfs_data

    rows = {x["name"]: x for x in search_etfs_data("나스닥100")["results"]}
    assert rows["KODEX 미국나스닥100"]["held"] is True and rows["TIGER 미국나스닥100"]["held"] is False
    assert "NASDAQ" in rows["KODEX 미국나스닥100"]["doc"]["기초지수"]
    no_doc = [x for x in rows.values() if isinstance(x["doc"], str)]
    assert no_doc and all(x["doc"] == "미확인" for x in no_doc)


def test_portfolio_limit_basis():
    from src.tools import get_portfolio_data

    a = get_portfolio_data()["allocation"]
    assert "시행규칙 제10조 제1항" in a["risk_limit_basis"] and "제11조 제1항" in a["safe_asset_basis"]
    assert a["excess_pp"] == 7.88


def test_search_etfs_role_safe_assets():
    """역할 검색: 안전자산 역할은 안전자산만, 비교 지표·선정 기준이 붙는다."""
    from src.tools import ETF_ROLES, search_etfs_data

    for role in ("현금성", "국고채", "채권혼합", "TDF"):
        d = search_etfs_data(role=role, top_n=3)
        assert d["results"] and all(r["asset_class"] == "safe" for r in d["results"])
        assert role in d["selection_basis"] and "순자산" in d["selection_basis"]
        r = d["results"][0]
        for k in ("index_name", "net_assets_100m_krw", "premium_pct", "volatility_1y_pct", "drawdown_52w_pct",
                  "avg_amount_20d_100m_krw", "total_fee", "same_index_held"):
            assert k in r
    assert set(ETF_ROLES) >= {"현금성", "국고채", "채권혼합", "TDF", "미국대표지수", "국내대표지수"}


def test_search_etfs_role_same_index_held():
    """미국대표지수: 보유 중인 KODEX 미국S&P500과 같은 지수인 TIGER 미국S&P500에 같은 지수 보유가 표시된다."""
    from src.tools import search_etfs_data

    rows = {r["name"]: r for r in search_etfs_data(role="미국대표지수", top_n=5)["results"]}
    assert all(r["asset_class"] == "risk" for r in rows.values())
    assert "KODEX 미국S&P500" in rows["TIGER 미국S&P500"]["same_index_held"]
    assert rows["KODEX 미국S&P500"]["held"] is True


def test_search_etfs_bad_role():
    import pytest

    from src.tools import search_etfs_data

    with pytest.raises(ValueError):
        search_etfs_data(role="코인")
    with pytest.raises(ValueError):
        search_etfs_data()
