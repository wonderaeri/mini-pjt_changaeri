"""뉴스 RSS 스냅샷 수집 → data/docs/news/{SNAPSHOT_DATE}/. Day 8에 1회 실행.

평가·데모는 이 스냅샷만 쓴다. 실시간 RSS 호출은 이 스크립트에서만 한다 (CLAUDE.md §6).

수집원 (모두 공개 RSS. 기사 본문은 긁지 않고 RSS가 주는 제목·요약·링크만 저장):
- Google 뉴스 RSS 검색: `after:` / `before:` 연산자로 기준일 무렵 기사를 받을 수 있다.
  언론사 RSS는 최신 기사 수십 건만 보여 주므로, 하루만 지나도 기준일 기사가 밀려난다.
- 언론사 RSS (연합뉴스·매일경제 증권/경제): 수집 시점에 남아 있는 기간 안 기사만 쓴다.

수집 기간 (KST): SNAPSHOT_DATE − 1일 00:00 ~ SNAPSHOT_DATE + 1일 09:00
- 미국 장은 한국 시간 새벽에 끝난다. "지난 밤 미국 시장"은 현지 SNAPSHOT_DATE − 1일 장
  (config.US_SESSION_DATE)이고, 그 마감 기사는 기준일 새벽~오전에 나온다.
- 기사마다 발행일시(KST)를 front-matter에 남겨, "지난 밤" 같은 상대 시점은 검색 단계에서 거른다.

출력:
- data/docs/news/{SNAPSHOT_DATE}/{YYYYMMDD_HHMM}_{매체}_{해시}.md  : 기사 1건 = 파일 1개
- data/docs/news/_raw_{SNAPSHOT_DATE}.jsonl                       : 수집 원본 (인덱싱 제외)
- data/docs/news/_meta_{SNAPSHOT_DATE}.json                       : 수집 시각·쿼리·건수

사용:
    python scripts/collect_news.py              # RSS 수집 (네트워크) → 원본·기사 파일
    python scripts/collect_news.py --from-raw   # 네트워크 없이 _raw 원본에서 기사 파일만 다시 만듦
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import feedparser

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DOCS_DIR, SNAPSHOT_DATE  # noqa: E402

KST = timezone(timedelta(hours=9))
WINDOW_START = datetime.combine(SNAPSHOT_DATE - timedelta(days=1), datetime.min.time(), KST)
WINDOW_END = datetime.combine(SNAPSHOT_DATE + timedelta(days=1), datetime.min.time(), KST) + timedelta(hours=9)
AGENT = "Mozilla/5.0 (compatible; news-snapshot/1.0)"

NEWS_DIR = DOCS_DIR / "news"
OUT_DIR = NEWS_DIR / SNAPSHOT_DATE.isoformat()

# Google 뉴스 검색어: 시장 전반 + 샘플 포트폴리오 보유 종목의 기초지수·테마 + 퇴직연금 제도
GNEWS_QUERIES: dict[str, str] = {
    "미국증시": "뉴욕증시",
    "미국증시2": "미국 증시 S&P500",
    "나스닥": "나스닥 지수",
    "국내증시": "코스피 마감",
    "코스피200": "코스피200",
    "반도체": "반도체주 삼성전자 SK하이닉스",
    "AI전력": "전력설비 HD현대일렉트릭 효성중공업",
    "피지컬AI": "피지컬AI 현대차",
    "금": "국제 금값",
    "환율": "원달러 환율",
    "미국채": "미국 국채 금리",
    "배당": "미국 배당주 ETF",
    "커버드콜": "커버드콜 ETF",
    "ETF": "ETF 순매수",
    "퇴직연금": "퇴직연금",
    "IRP": "IRP 연금 ETF",
}

PUBLISHER_FEEDS: dict[str, str] = {
    "연합뉴스_마켓": "https://www.yna.co.kr/rss/market.xml",
    "연합뉴스_경제": "https://www.yna.co.kr/rss/economy.xml",
    "연합뉴스_국제": "https://www.yna.co.kr/rss/international.xml",
    "매일경제_증권": "https://www.mk.co.kr/rss/50200011/",
    "매일경제_경제": "https://www.mk.co.kr/rss/30100041/",
}


def gnews_url(q: str) -> str:
    after = (SNAPSHOT_DATE - timedelta(days=2)).isoformat()
    before = (SNAPSHOT_DATE + timedelta(days=2)).isoformat()
    query = quote(f"{q} after:{after} before:{before}")
    return f"https://news.google.com/rss/search?q={query}&hl=ko&gl=KR&ceid=KR:ko"


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def parse_time(entry) -> datetime | None:
    st = entry.get("published_parsed") or entry.get("updated_parsed")
    if not st:
        return None
    return datetime(*st[:6], tzinfo=timezone.utc).astimezone(KST)


def split_source(title: str, entry) -> tuple[str, str]:
    """Google 뉴스 제목은 '제목 - 매체' 형식이다."""
    src = (entry.get("source") or {}).get("title", "")
    if src and title.endswith(f" - {src}"):
        return title[: -len(src) - 3].strip(), src
    return title, src


def fetch(url: str, retries: int = 3):
    for attempt in range(retries):
        f = feedparser.parse(url, agent=AGENT)
        if f.get("status") == 200 and f.entries:
            return f.entries
        time.sleep(1.5 * (attempt + 1))
    return []


def norm_title(t: str) -> str:
    return re.sub(r"[\W_]+", "", t).lower()


def collect() -> list[dict]:
    items: dict[str, dict] = {}

    def add(entry, feed_kind: str, feed_name: str, query: str | None) -> None:
        published = parse_time(entry)
        if not published or not (WINDOW_START <= published <= WINDOW_END):
            return
        title, source = split_source(clean(entry.get("title", "")), entry)
        if not title:
            return
        if feed_kind == "publisher":
            source = feed_name.split("_")[0]
            summary = clean(entry.get("summary", ""))
        else:
            summary = ""  # Google 뉴스 요약은 관련 기사 제목 나열이라 쓰지 않음
        key = norm_title(title)
        if key in items:
            it = items[key]
            if query and query not in it["queries"]:
                it["queries"].append(query)
            if summary and not it["summary"]:
                it["summary"] = summary
            return
        items[key] = {
            "title": title,
            "source": source or "확인 못 함",
            "published_kst": published.isoformat(timespec="minutes"),
            "link": entry.get("link", ""),
            "summary": summary,
            "feed": feed_name,
            "queries": [query] if query else [],
        }

    for name, q in GNEWS_QUERIES.items():
        entries = fetch(gnews_url(q))
        print(f"[gnews] {name:8s} {len(entries):3d}건")
        for e in entries:
            add(e, "gnews", "google_news", name)
        time.sleep(1.0)

    for name, url in PUBLISHER_FEEDS.items():
        entries = fetch(url)
        print(f"[rss]   {name:10s} {len(entries):3d}건")
        for e in entries:
            add(e, "publisher", name, None)
        time.sleep(1.0)

    return sorted(items.values(), key=lambda x: x["published_kst"])


def to_markdown(it: dict) -> str:
    fm = {
        "type": "news",
        "제목": it["title"],
        "매체": it["source"],
        "발행일시": it["published_kst"],
        "기준일": SNAPSHOT_DATE.isoformat(),
        "출처": it["link"],
        "수집경로": it["feed"],
        "검색주제": ";".join(it["queries"]),
    }
    head = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in fm.items())
    body = f"# {it['title']}\n\n- 매체: {it['source']}\n- 발행: {it['published_kst']} (KST)\n"
    if it["summary"]:
        body += f"\n{it['summary']}\n"
    return f"---\n{head}\n---\n\n{body}"


def filename(it: dict) -> str:
    ts = datetime.fromisoformat(it["published_kst"]).strftime("%Y%m%d_%H%M")
    src = re.sub(r"[^\w가-힣]+", "", it["source"])[:12] or "unknown"
    h = hashlib.sha1(it["title"].encode("utf-8")).hexdigest()[:8]
    return f"{ts}_{src}_{h}.md"


SNAPSHOT_END_KST = datetime.combine(SNAPSHOT_DATE + timedelta(days=1), datetime.min.time(), KST)


def write_articles(items: list[dict]) -> list[dict]:
    """기사 1건 = 파일 1개. 기준일(KST) 이후 발행 기사는 쓰지 않는다 (스냅샷 고정)."""
    kept = [it for it in items if datetime.fromisoformat(it["published_kst"]) < SNAPSHOT_END_KST]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.md"):
        old.unlink()
    names = set()
    for it in kept:
        name = filename(it)
        if name in names:  # 같은 분·매체·제목 해시 충돌 방지
            raise RuntimeError(f"파일명 중복: {name}")
        names.add(name)
        (OUT_DIR / name).write_text(to_markdown(it), encoding="utf-8")
    print(f"기사 파일: {len(kept)}건 저장, 기준일 이후 제외 {len(items) - len(kept)}건 → {OUT_DIR}")
    return kept


def main() -> None:
    if "--from-raw" in sys.argv:
        raw = NEWS_DIR / f"_raw_{SNAPSHOT_DATE.isoformat()}.jsonl"
        items = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"원본: {len(items)}건 ({raw.name})")
        write_articles(items)
        return

    items = collect()
    items = write_articles(items)

    raw = NEWS_DIR / f"_raw_{SNAPSHOT_DATE.isoformat()}.jsonl"
    raw.write_text("\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n", encoding="utf-8")

    by_day: dict[str, int] = {}
    for it in items:
        d = it["published_kst"][:10]
        by_day[d] = by_day.get(d, 0) + 1
    meta = {
        "snapshot_date": SNAPSHOT_DATE.isoformat(),
        "collected_at": datetime.now(KST).isoformat(timespec="seconds"),
        "window_kst": [WINDOW_START.isoformat(), WINDOW_END.isoformat()],
        "gnews_queries": GNEWS_QUERIES,
        "publisher_feeds": PUBLISHER_FEEDS,
        "count": len(items),
        "count_by_day_kst": by_day,
        "note": "RSS 제목·요약·링크만 저장. 기사 본문은 수집하지 않음.",
    }
    (NEWS_DIR / f"_meta_{SNAPSHOT_DATE.isoformat()}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n저장: {len(items)}건 → {OUT_DIR}")
    print("발행일별:", by_day)


if __name__ == "__main__":
    main()
