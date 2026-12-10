"""환경변수 로딩, 스냅샷 기준일(SNAPSHOT_DATE) 단일 관리.

- 상대 기간("최근 3개월" 등)은 datetime.today()가 아니라 SNAPSHOT_DATE 기준으로 계산한다 (CLAUDE.md §6).
- 리밸런싱 기준값은 이 파일 한 곳에서만 관리한다. 과제 기간에는 바꾸지 않는다.
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# ── 스냅샷 ──
SNAPSHOT_DATE: date = date(2026, 12, 9)
# 미국 시장은 한국 기준일 새벽에 끝난 장(현지 날짜 = 기준일 − 1일)까지를 쓴다.
# "지난 밤 미국 시장" = 현지 SNAPSHOT_DATE − 1일 장 (예: 기준일 12-09 → 현지 12-08 장, 한국 시간 12-09 06:00 마감)
US_SESSION_DATE: date = SNAPSHOT_DATE - timedelta(days=1)
PRICE_LOOKBACK_DAYS = 500  # 달력일. 250거래일 이상 + 200일선·52주 고점 계산 여유

# ── 경로 ──
DATA_DIR = ROOT / "data"
MARKET_DIR = DATA_DIR / "market"
DOCS_DIR = DATA_DIR / "docs"
PORTFOLIO_CSV = DATA_DIR / "portfolio.csv"
CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR") or ROOT / "chroma_db")  # .env에 빈 값이면 기본 경로

# ── 규제 판정 ──
RISK_ASSET_LIMIT = 0.70  # 시행규칙 제10조 제1항
# 70% 한도 계산에서 빠지는 안전자산 판정 키워드 (ETF 이름 기준).
# 근거: 시행령 제25조(원리금보장), 감독규정 제11조 제1항(채권형·채권혼합형 5호, 적격 TDF 9호 등).
# 그 밖의 ETF(주식형·원자재·커버드콜 등)는 위험자산으로 본다.
SAFE_ASSET_KEYWORDS: tuple[str, ...] = (
    "머니마켓", "MMF", "채권혼합", "채혼합", "TDF", "단기채", "국고채", "국채", "회사채", "채권", "CD금리", "KOFR",
)

# ── 리밸런싱 기준값 (CLAUDE.md §6 확정값) ──
REBALANCE_BAND_PP = 5  # ① 목표 비중 밴드 ±5%p
DRAWDOWN_WARN = -0.10  # ② 고점 대비 낙폭 경고
DRAWDOWN_STRONG = -0.20  # ② 고점 대비 낙폭 강한 경고
TREND_MA_WINDOW = 200  # ③ 추세 필터 (200일선)
DRAWDOWN_WINDOW = 252  # ② 52주 ≈ 252거래일
OVERHEAT_MA_GAP = 0.15  # ④ 이격도 +15%
OVERHEAT_RSI = 70  # ④ RSI(14) 70
RSI_WINDOW = 14
CONCENTRATION_MAX = 0.40  # ⑤ 단일 종목·기초지수 집중도 40%

# ④ 과열 지표 기준 지수 (FinanceDataReader 심볼). 지수별로 따로 판정한다.
OVERHEAT_INDICES: dict[str, str] = {
    "KOSPI": "KS11",
    "S&P500": "US500",
}
# 지수별 시세 마지막 날짜 (현지 날짜). 미국 지수는 US_SESSION_DATE까지만 쓴다.
OVERHEAT_INDEX_END: dict[str, date] = {
    "KOSPI": SNAPSHOT_DATE,
    "S&P500": US_SESSION_DATE,
}

# ── 모델 (구현 단계에서 결정, CLAUDE.md §9) ──
AWS_REGION = os.getenv("AWS_REGION") or "us-east-1"
LLM_MODEL = os.getenv("LLM_MODEL", "")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")
RERANKER_MODEL = os.getenv("RERANKER_MODEL") or "BAAI/bge-reranker-v2-m3"  # .env에 빈 값이면 기본 모델
