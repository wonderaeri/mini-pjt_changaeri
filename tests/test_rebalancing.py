"""리밸런싱 규칙 ①~⑤와 시세 지표 단위 테스트 (규칙별로 따로).

합성 시계열로 지표 계산식을 먼저 검증하고, 샘플 포트폴리오·기준일(2026-12-09) 스냅샷으로 규칙 결과를 검증한다.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.tools import (
    check_rebalancing_signals,
    check_rebalancing_signals_data,
    compute_indicators,
    contribution_block,
    get_portfolio_data,
    load_index_prices,
    normalize_ratio,
    rule_concentration,
    rule_drawdown,
    rule_overheat,
    rule_target_band,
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


# ── 7-1. 규칙 ① 목표 비중 밴드와 2단계 금액 ──
# 손계산: 위험자산 46,410,080원, 총평가액 59,589,630원
#   한도까지 = 46,410,080 − 0.70 × 59,589,630 = 4,697,339
#   목표 60%까지 = 46,410,080 − 0.60 × 59,589,630 = 10,656,302 (한도 이후 추가 5,958,963)

RISK, TOTAL = 46_410_080, 59_589_630


def test_sample_totals_match_hand_calc():
    pf = check_rebalancing_signals_data()["portfolio"]
    assert (pf["risk_value"], pf["total_value"], pf["risk_pct"]) == (RISK, TOTAL, 77.88)


def test_rule1_target_60_two_amounts():
    r = rule_target_band(RISK, TOTAL, 0.60)
    assert r["triggered"] is True and r["detail"] == "ok"
    assert r["value"]["deviation_pp"] == 17.88
    a = r["amounts"]
    assert a["to_limit_amount"] == 4_697_339
    assert a["to_target_amount"] == 10_656_302
    assert a["additional_after_limit"] == 5_958_963
    assert a["to_target_direction"] == "위험자산 → 안전자산"


def test_rule1_none_needs_input_but_limit_amount():
    r = rule_target_band(RISK, TOTAL, None)
    assert r["triggered"] is None and r["detail"] == "needs_input"
    assert r["amounts"] == {"to_limit_amount": 4_697_339, "to_limit_direction": "위험자산 → 안전자산"}


def test_rule1_over_70_exceeds_limit_not_calculated():
    r = rule_target_band(RISK, TOTAL, 0.80)
    assert r["triggered"] is None and r["detail"] == "exceeds_limit"
    assert "to_target_amount" not in r["amounts"]
    assert r["amounts"]["to_limit_amount"] == 4_697_339
    assert "시행규칙 제10조 제1항" in r["basis"]


def test_rule1_within_band_not_triggered_and_reverse_direction():
    # 위험 52%, 목표 55% → 차이 −3%p (밴드 안), 안전 → 위험 방향
    r = rule_target_band(52, 100, 0.55)
    assert r["triggered"] is False
    assert r["amounts"]["to_limit_amount"] == 0
    assert r["amounts"]["to_target_direction"] == "안전자산 → 위험자산"
    assert "additional_after_limit" not in r["amounts"]


def test_normalize_ratio_accepts_percent_number():
    assert normalize_ratio(60) == 0.60
    assert normalize_ratio(0.6) == 0.6
    assert normalize_ratio(None) is None


# ── 7-2. 신규 납입과 매수 여력 ──


def test_capacity_zero_without_contribution_over_limit():
    c = contribution_block(RISK, TOTAL, None, None)
    assert c["risk_buy_capacity"] == 0 and c["no_capacity"] is True
    assert c["contribution_needed_for_limit"] == 6_710_484  # 46,410,080 / 0.70 − 59,589,630
    assert c["contribution_needed_for_limit_pct_of_total"] == pytest.approx(11.3, abs=0.05)


def test_contribution_3m_with_target_60():
    c = contribution_block(RISK, TOTAL, 0.60, 3_000_000)
    assert c["cap_pct"] == 60.0
    assert c["risk_buy_capacity"] == 0  # min(300만, 0.6 × 62,589,630 − 46,410,080 < 0) → 0
    assert c["risk_pct_if_all_safe"] == 74.15  # 46,410,080 / 62,589,630
    assert c["contribution_shortfall_for_limit"] == 3_710_484


def test_capacity_positive_case_hand_calc():
    # 위험 50, 총 100, 목표 60%: 여력 = 0.6×100 − 50 = 10
    assert contribution_block(50, 100, 0.60, None)["risk_buy_capacity"] == 10
    # 신규 20: min(20, 0.6×120 − 50 = 22) = 20 / 신규 40: min(40, 0.6×140 − 50 = 34) = 34
    assert contribution_block(50, 100, 0.60, 20)["risk_buy_capacity"] == 20
    assert contribution_block(50, 100, 0.60, 40)["risk_buy_capacity"] == 34
    # 목표가 없으면 상한 70%
    c = contribution_block(50, 100, None, None)
    assert c["cap_pct"] == 70.0 and c["risk_buy_capacity"] == 20
    assert "contribution_needed_for_limit" not in c  # 한도 이내


# ── 7-3. 도구 조립과 반환 스키마 ──


def test_tool_returns_five_rules_json():
    d = json.loads(check_rebalancing_signals.invoke({"target_risk_ratio": 0.6}))
    assert len(d["rules"]) == 5
    for r in d["rules"]:
        assert {"rule", "triggered", "value", "threshold", "detail"} <= set(r)
    assert [r["rule"][0] for r in d["rules"]] == ["①", "②", "③", "④", "⑤"]
    assert d["triggered_rules"] == ["① 목표 비중 밴드", "② 고점 대비 낙폭", "③ 추세 필터 (200일선)", "⑤ 집중도·중복"]
    assert d["as_of"] == "2026-12-09"


def test_tool_without_inputs_runs_other_rules():
    d = check_rebalancing_signals_data()
    assert d["rules"][0]["detail"] == "needs_input"
    assert all(r["triggered"] is not None for r in d["rules"][1:])
    json.dumps(d, ensure_ascii=False)
