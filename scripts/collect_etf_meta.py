"""ETF 기본 정보 스냅샷 수집 (공공데이터포털 · 금융위원회_증권상품시세정보 V2 · getETFPriceInfo_V2).

기준일(SNAPSHOT_DATE) 하루치만 받아 data/market/etf_meta.parquet으로 저장한다. 실시간 API는 이 스크립트에서만 부른다 (CLAUDE.md §6).
받는 항목: 기초지수명, 순자산총액, NAV, 종가, 거래대금 등. 총보수·상장일·복제 방법은 이 API에 없다.

실행: python scripts/collect_etf_meta.py   (.env의 DATA_GO_KR_API_KEY 필요. Encoding·Decoding 키 모두 가능)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MARKET_DIR, SNAPSHOT_DATE  # noqa: E402  (.env 로딩 포함)

URL = "https://apis.data.go.kr/1160100/GetSecuritiesProductInfoService_V2/getETFPriceInfo_V2"
ROWS = 1000
OUT = MARKET_DIR / "etf_meta.parquet"

COLUMNS = {  # API 필드 → 저장 컬럼
    "srtnCd": "ticker", "isinCd": "isin", "itmsNm": "name", "clpr": "close", "nav": "nav",
    "trqu": "volume", "trPrc": "amount", "mrktTotAmt": "marcap", "nPptTotAmt": "net_assets",
    "stLstgCnt": "listed_shares", "bssIdxIdxNm": "index_name", "bssIdxClpr": "index_close",
}
NUMERIC = ["close", "nav", "volume", "amount", "marcap", "net_assets", "listed_shares", "index_close"]


def api_key() -> str:
    key = os.getenv("DATA_GO_KR_API_KEY") or ""
    if not key:
        raise SystemExit("DATA_GO_KR_API_KEY가 .env에 없습니다")
    return unquote(key) if "%" in key else key  # Encoding 키를 넣었어도 requests가 다시 인코딩하도록 되돌린다


def fetch_page(key: str, page: int, retries: int = 3) -> dict:
    params = {"serviceKey": key, "resultType": "json", "numOfRows": ROWS, "pageNo": page,
              "basDt": SNAPSHOT_DATE.strftime("%Y%m%d")}
    for attempt in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=30)
            r.raise_for_status()
            body = r.json()["response"]
            if body["header"]["resultCode"] != "00":
                raise RuntimeError(body["header"]["resultMsg"])
            return body["body"]
        except (requests.RequestException, ValueError, KeyError, RuntimeError) as e:
            if attempt == retries - 1:
                status = getattr(getattr(e, "response", None), "status_code", None)
                body = getattr(getattr(e, "response", None), "text", "") or ""
                msg = (str(e) + " " + body[:300]).replace(key, "***")  # 오류 메시지에 키가 남지 않게
                msg = re.sub(r"serviceKey=[^&\s]+", "serviceKey=***", msg)
                raise SystemExit(f"수집 실패 (page {page}, HTTP {status}): {type(e).__name__}: {msg[:400]}")
            time.sleep(2 ** attempt)
    raise AssertionError


def main() -> None:
    key = api_key()
    first = fetch_page(key, 1)
    total = int(first["totalCount"])
    items = list(first["items"]["item"]) if total else []
    for page in range(2, (total + ROWS - 1) // ROWS + 1):
        items += fetch_page(key, page)["items"]["item"]
    if not items:
        raise SystemExit(f"{SNAPSHOT_DATE} 데이터가 없습니다")

    df = pd.DataFrame(items).rename(columns=COLUMNS)[list(COLUMNS.values())]
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["premium_pct"] = ((df["close"] / df["nav"] - 1) * 100).round(2)  # 괴리율: 종가 vs NAV
    df["synthetic"] = df["name"].str.contains(r"\(합성", regex=True)      # 운용사 공식 표기 기준
    df["as_of"] = SNAPSHOT_DATE.isoformat()
    df = df.drop_duplicates("ticker").sort_values("net_assets", ascending=False).reset_index(drop=True)

    MARKET_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    meta_path = MARKET_DIR / "snapshot_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["etf_meta"] = {"source": "공공데이터포털 금융위원회_증권상품시세정보 V2 getETFPriceInfo_V2",
                        "basDt": SNAPSHOT_DATE.isoformat(), "rows": len(df),
                        "collected_at": pd.Timestamp.now().isoformat(timespec="seconds")}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {OUT} ({len(df)}건, 기준일 {SNAPSHOT_DATE}), 기초지수명 있음 {df['index_name'].notna().sum()}건")


if __name__ == "__main__":
    main()
