"""시세 스냅샷 수집 (FinanceDataReader) → data/market/. Day 8에 1회 실행.

평가·데모는 이 스냅샷만 쓴다. 실시간 API 호출은 이 스크립트에서만 한다 (CLAUDE.md §6).
국내 ETF·KOSPI는 SNAPSHOT_DATE 종가까지, 미국 지수(S&P500)는 한국 기준일 새벽에 끝난
현지 SNAPSHOT_DATE − 1일 장까지 저장한다 (config.OVERHEAT_INDEX_END).

출력:
- data/market/etf_list.parquet    : 기준일 KRX 상장 ETF 목록 (코드, 이름, 분류 등)
- data/market/etf_ohlcv.parquet   : ETF 일별 시세 (long format: date, ticker, open, high, low, close, volume)
- data/market/index_ohlcv.parquet : 과열 판정 지수 (KOSPI, S&P500) 일별 시세
- data/market/snapshot_meta.json  : 기준일, 수집 시각, 기간, 종목 수, 실패 목록

사용:
    python scripts/collect_prices.py              # 전체 ETF
    python scripts/collect_prices.py --limit 20   # 동작 확인용
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import FinanceDataReader as fdr
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    MARKET_DIR,
    OVERHEAT_INDEX_END,
    OVERHEAT_INDICES,
    PRICE_LOOKBACK_DAYS,
    SNAPSHOT_DATE,
)

START = SNAPSHOT_DATE - timedelta(days=PRICE_LOOKBACK_DAYS)
END = SNAPSHOT_DATE
COLS = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}


def fetch_one(symbol: str, retries: int = 3, end=END) -> pd.DataFrame | None:
    for attempt in range(retries):
        try:
            df = fdr.DataReader(symbol, START.isoformat(), end.isoformat())
            if df is None or df.empty:
                return None
            df = df.rename(columns=COLS)[list(COLS.values())]
            df.index = pd.to_datetime(df.index).normalize()
            df.index.name = "date"
            return df[df.index <= pd.Timestamp(end)]
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def collect_etfs(limit: int | None, workers: int) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    listing = fdr.StockListing("ETF/KR")
    listing = listing.rename(columns={"Symbol": "ticker", "Name": "name", "Category": "category"})
    listing["ticker"] = listing["ticker"].astype(str).str.zfill(6)
    if limit:
        listing = listing.head(limit)

    frames, failed = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_one, t): t for t in listing["ticker"]}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            df = fut.result()
            if df is None:
                failed.append(t)
            else:
                frames.append(df.assign(ticker=t).reset_index())
            if i % 100 == 0:
                print(f"  ETF {i}/{len(futures)}")

    ohlcv = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return listing, ohlcv, failed


def collect_indices() -> tuple[pd.DataFrame, list[str]]:
    frames, failed = [], []
    for name, symbol in OVERHEAT_INDICES.items():
        df = fetch_one(symbol, end=OVERHEAT_INDEX_END[name])
        if df is None:
            failed.append(name)
        else:
            frames.append(df.assign(index=name, symbol=symbol).reset_index())
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    MARKET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"기준일 {SNAPSHOT_DATE}, 기간 {START} ~ {END}")

    listing, etf_ohlcv, etf_failed = collect_etfs(args.limit, args.workers)
    index_ohlcv, idx_failed = collect_indices()

    listing.to_parquet(MARKET_DIR / "etf_list.parquet", index=False)
    etf_ohlcv.to_parquet(MARKET_DIR / "etf_ohlcv.parquet", index=False)
    index_ohlcv.to_parquet(MARKET_DIR / "index_ohlcv.parquet", index=False)

    last_dates = etf_ohlcv.groupby("ticker")["date"].max() if not etf_ohlcv.empty else pd.Series(dtype="datetime64[ns]")
    meta = {
        "snapshot_date": SNAPSHOT_DATE.isoformat(),
        "collected_at": datetime.now().isoformat(timespec="seconds"),
        "source": "FinanceDataReader (ETF/KR listing, DataReader)",
        "period": [START.isoformat(), END.isoformat()],
        "etf_count": int(listing.shape[0]),
        "etf_with_prices": int(etf_ohlcv["ticker"].nunique()) if not etf_ohlcv.empty else 0,
        "etf_failed": etf_failed,
        "etf_not_on_snapshot_date": sorted(last_dates[last_dates < pd.Timestamp(END)].index.tolist()),
        "indices": list(OVERHEAT_INDICES),
        "index_end_local": {k: v.isoformat() for k, v in OVERHEAT_INDEX_END.items()},
        "index_last_date": (
            {k: str(g["date"].max().date()) for k, g in index_ohlcv.groupby("index")} if not index_ohlcv.empty else {}
        ),
        "index_failed": idx_failed,
        "trading_days": int(etf_ohlcv["date"].nunique()) if not etf_ohlcv.empty else 0,
    }
    (MARKET_DIR / "snapshot_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if not isinstance(v, list) or len(v) < 10}, ensure_ascii=False, indent=2))
    print(f"실패 ETF {len(etf_failed)}개, 기준일 시세 없는 ETF {len(meta['etf_not_on_snapshot_date'])}개")


if __name__ == "__main__":
    main()
