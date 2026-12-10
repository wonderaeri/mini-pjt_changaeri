"""리밸런싱 규칙 ②~⑤와 시세 지표 단위 테스트 (규칙별로 따로).

합성 시계열로 지표 계산식을 먼저 검증하고, 샘플 포트폴리오·기준일(2026-12-09) 스냅샷으로 규칙 결과를 검증한다.
"""

import numpy as np
import pandas as pd
import pytest

from src.tools import (
    compute_indicators,
    get_portfolio_data,
    load_index_prices,
    rule_concentration,
    rule_drawdown,
    rule_overheat,
    rule_trend,
)


@pytest.fixture(scope="module")
def holdings():
    return get_portfolio_data()["holdings"]


def series(values) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2025-01-01", periods=len(values)), dtype=float)


# ── 6-1. 지표 계산 (합성 시계열) ──


def test_ma200_and_gap():
    s = series(np.arange(1, 251))  # 1..250
    ind = compute_indicators(s)
    assert ind["ma200"] == pytest.approx(np.arange(51, 251).mean())  # 마지막 200개 평균 = 150.5
    assert ind["ma200_gap"] == pytest.approx(250 / 150.5 - 1)


def test_insufficient_history_under_200_days():
    ind = compute_indicators(series(np.arange(1, 200)))  # 199거래일
    assert ind["ma200"] is None and ind["ma200_gap"] is None


def test_52w_high_uses_last_252_days_only():
    vals = [1000.0] + [100.0] * 251 + [90.0]  # 253거래일: 첫날 고점은 52주 창 밖
    ind = compute_indicators(series(vals))
    assert ind["high_52w"] == 100.0
    assert ind["drawdown"] == pytest.approx(-0.10)


def test_rsi_extremes_and_known_value():
    assert compute_indicators(series(np.arange(1, 40)))["rsi14"] == 100.0  # 계속 오르면 100
    assert compute_indicators(series(np.arange(40, 1, -1)))["rsi14"] == pytest.approx(0.0)  # 계속 내리면 0
    # 오르내림이 같은 크기로 번갈아 나오면 50 근처
    alt = series([100 + (i % 2) for i in range(60)])
    assert 40 < compute_indicators(alt)["rsi14"] < 60


# ── 6-1. 샘플 포트폴리오: 이력 부족 정확히 2종 ──


def test_sample_insufficient_history_is_two(holdings):
    r = rule_trend(holdings)
    assert sorted(r["groups"]["insufficient_history"]) == ["RISE 현대차고정피지컬AI", "SOL AI반도체TOP2플러스"]


# ── 6-2. 규칙 ② 고점 대비 낙폭 ──


def test_rule2_rise200_strong_warning_with_profit(holdings):
    r = rule_drawdown(holdings)
    assert r["triggered"] is True
    rise = next(x for x in r["detail"] if x["name"] == "RISE 200")
    assert rise["drawdown_pct"] == -44.5
    assert rise["level"] == "strong"
    assert rise["return_pct"] == 95.7
    assert rise["zone"] == "profit"


def test_rule2_levels_follow_thresholds(holdings):
    r = rule_drawdown(holdings)
    for x in r["detail"]:
        if x["drawdown_pct"] <= -20:
            assert x["level"] == "strong"
        elif x["drawdown_pct"] <= -10:
            assert x["level"] == "warn"
        else:
            assert x["level"] == "none"
    assert r["value"]["strong"] + r["value"]["warn"] == sum(x["level"] != "none" for x in r["detail"])


def test_rule2_money_market_not_flagged(holdings):
    r = rule_drawdown(holdings)
    mmf = [x for x in r["detail"] if "머니마켓" in x["name"]]
    assert len(mmf) == 2 and all(x["level"] == "none" for x in mmf)


# ── 6-2. 규칙 ③ 추세 필터 ──


def test_rule3_three_statuses(holdings):
    r = rule_trend(holdings)
    assert r["triggered"] is True
    assert r["value"] == {"below_ma200": 11, "above_ma200": 2, "insufficient_history": 2}
    assert sorted(r["groups"]["above_ma200"]) == ["KODEX 머니마켓액티브", "RISE 머니마켓액티브"]
    for name in ("KODEX 미국S&P500", "KODEX 미국나스닥100", "RISE 200"):
        assert name in r["groups"]["below_ma200"]


def test_rule3_insufficient_not_in_warning(holdings):
    r = rule_trend(holdings)
    below = set(r["groups"]["below_ma200"])
    assert not below & {"SOL AI반도체TOP2플러스", "RISE 현대차고정피지컬AI"}


# ── 6-3. 규칙 ④ 과열 지표 ──


def test_rule4_indices_cut_at_local_end_dates():
    px = load_index_prices()
    last = px.groupby("index")["date"].max().dt.date.astype(str).to_dict()
    assert last == {"KOSPI": "2026-12-09", "S&P500": "2026-12-08"}


def test_rule4_both_markets_off():
    r = rule_overheat()
    assert r["triggered"] is False
    m = {x["index"]: x for x in r["detail"]}
    assert set(m) == {"KOSPI", "S&P500"}
    assert m["KOSPI"]["drawdown_pct"] == -42.17 and m["KOSPI"]["high_52w_date"] == "2026-06-22"
    assert m["S&P500"]["drawdown_pct"] == -7.19 and m["S&P500"]["basis"] == "현지 2026-12-08 종가 기준"
    for x in m.values():
        assert x["ma200_gap_pct"] <= 15 and x["rsi14"] <= 70


# ── 6-3. 규칙 ⑤ 집중도·중복 ──


def test_rule5_no_single_over_40(holdings):
    r = rule_concentration(holdings)
    assert r["value"]["over_limit"] == []
    assert r["value"]["max_weight_pct"] < 40


def test_rule5_kospi200_duplicate(holdings):
    r = rule_concentration(holdings)
    assert r["triggered"] is True
    groups = {g["underlying"]: g for g in r["detail"]}
    k = groups["KOSPI200"]
    assert {e["name"] for e in k["etfs"]} == {"RISE 200", "RISE 200위클리커버드콜", "KODEX 200미국채혼합50"}
    assert "NASDAQ-100" in groups
    # 기초지수가 없거나 확인 못 한 상품(머니마켓, 0190C0)은 중복 판정에서 빠진다
    assert "해당 없음" not in groups and "확인 못 함" not in groups
