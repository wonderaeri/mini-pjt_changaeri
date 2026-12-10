"""get_portfolio 단위 테스트. 정답은 SERVICE.md에 고정된 기준일(2026-12-09) 수치."""

from src.config import SNAPSHOT_DATE
from src.tools import classify_asset, get_portfolio_data, load_etf_prices, load_portfolio


def test_loader_reads_all_holdings():
    assert len(load_portfolio()) == 15


def test_prices_cut_at_snapshot_date():
    assert load_etf_prices()["date"].max().date() <= SNAPSHOT_DATE


def test_every_holding_priced_on_snapshot_date():
    data = get_portfolio_data()
    assert {h["price_date"] for h in data["holdings"]} == {"2026-12-09"}


def test_risk_ratio_matches_service_md():
    alloc = get_portfolio_data()["allocation"]
    assert alloc["risk_pct"] == 77.88
    assert alloc["exceeds_limit"] is True


def test_rise200_return():
    h = {x["ticker"]: x for x in get_portfolio_data()["holdings"]}
    assert h["148020"]["return_pct"] == 95.70


def test_safe_assets():
    safe = {h["ticker"] for h in get_portfolio_data()["holdings"] if h["asset_class"] == "safe"}
    assert safe == {"488770", "455890", "284430"}


def test_classify_asset():
    assert classify_asset("KODEX 머니마켓액티브") == "safe"
    assert classify_asset("KODEX 200미국채혼합50") == "safe"
    assert classify_asset("SOL 국제금") == "risk"
    assert classify_asset("RISE 미국테크100데일리고정커버드콜") == "risk"


def test_totals_consistent():
    data = get_portfolio_data()
    assert sum(h["value"] for h in data["holdings"]) == data["total"]["value"]
    assert data["total"]["pnl"] == data["total"]["value"] - data["total"]["cost"]
