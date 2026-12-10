"""문서 청킹 → Chroma 벡터 인덱스 + BM25 토큰 생성.

대상: data/docs/{regulations, etf, news/{기준일}}/*.md. 파일명이 `_`로 시작하는 파일은 제외한다 (CLAUDE.md §6).
- doc_id = 파일명(확장자 제외). 인용 출처가 된다. 청크 id = `{doc_id}#{순번}`.
- 메타데이터: doc_type(regulation|commentary|etf|news), as_of_date, source, title. 원문 front-matter는 건드리지 않는다.
- 청킹: 규정·해설은 조문/문단 경계로 자르고 각 청크 앞에 문서 머리말(법령명·조문)을 붙인다. ETF·뉴스는 문서 1개 = 청크 1개.
- 결정적: 같은 입력이면 같은 청크 수·같은 id가 나온다. 컬렉션은 매번 새로 만든다.

출력: chroma_db/ (벡터), data/index/chunks.jsonl, data/index/bm25_tokens.pkl, data/index/embedding_cache.pkl

사용:
    python scripts/build_index.py
    python scripts/build_index.py --no-embed   # 청킹·BM25만 (임베딩 호출 없이 확인용)
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DOCS_DIR, SNAPSHOT_DATE  # noqa: E402
from src.retriever import (  # noqa: E402
    BM25_PATH,
    CHUNKS_PATH,
    INDEX_DIR,
    chroma_collection,
    embed_texts,
    tokenize,
)

MAX_CHARS = 450  # 규정·해설 청크 최대 길이 (머리말 제외). 리랭커 입력 256토큰(한국어 약 400자) 안에 핵심 문장이 들어오게
SOURCES = [
    ("regulations", DOCS_DIR / "regulations"),
    ("etf", DOCS_DIR / "etf"),
    ("news", DOCS_DIR / "news" / SNAPSHOT_DATE.isoformat()),
]


def parse_front_matter(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---"):
        return {}, raw
    _, head, body = raw.split("---", 2)
    meta = {}
    for line in head.strip().splitlines():
        if ": " not in line:
            continue
        k, v = line.split(": ", 1)
        v = v.strip()
        if v.startswith('"') and v.endswith('"'):
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                v = v.strip('"')
        meta[k.strip()] = v
    return meta, body.strip()


def doc_info(folder: str, fm: dict, stem: str) -> dict:
    if folder == "news":
        return {
            "doc_type": "news",
            "as_of_date": str(fm.get("발행일시", ""))[:10],
            "source": fm.get("출처", ""),
            "title": f"[뉴스] {fm.get('제목', stem)} ({fm.get('매체', '')}, {fm.get('발행일시', '')})",
        }
    if folder == "etf":
        return {
            "doc_type": "etf",
            "as_of_date": fm.get("확인일", ""),
            "source": fm.get("출처", ""),
            "title": f"[ETF] {fm.get('상품명', stem)} ({fm.get('종목코드', '')})",
        }
    if fm.get("type") == "commentary":
        return {
            "doc_type": "commentary",
            "as_of_date": fm.get("발행일", ""),
            "source": fm.get("출처", ""),
            "title": f"[해설] {fm.get('문서명', stem)} ({fm.get('발행기관', '')}, {fm.get('발행일', '')})",
        }
    title = f"[법령] {fm.get('법령명', '')} {fm.get('조문번호', '')}"
    if fm.get("조문제목"):
        title += f" ({fm['조문제목']})"
    return {
        "doc_type": "regulation",
        "as_of_date": fm.get("시행일", ""),
        "source": fm.get("출처", ""),
        "title": f"{title} 시행 {fm.get('시행일', '')}".strip(),
    }


def split_long(body: str) -> list[str]:
    """문단(빈 줄) 경계로 MAX_CHARS 이하로 묶는다. 한 문단이 너무 길면 줄 단위로 자른다."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    units: list[str] = []
    for p in paras:
        if len(p) <= MAX_CHARS:
            units.append(p)
            continue
        buf = ""
        for line in p.splitlines():
            if buf and len(buf) + len(line) + 1 > MAX_CHARS:
                units.append(buf)
                buf = ""
            buf = f"{buf}\n{line}" if buf else line
        if buf:
            units.append(buf)
    chunks, buf = [], ""
    for u in units:
        if buf and len(buf) + len(u) + 2 > MAX_CHARS:
            chunks.append(buf)
            buf = ""
        buf = f"{buf}\n\n{u}" if buf else u
    if buf:
        chunks.append(buf)
    return chunks


def collect_chunks() -> list[dict]:
    chunks: list[dict] = []
    for folder, path in SOURCES:
        if not path.exists():
            print(f"[skip] {path} 없음")
            continue
        for f in sorted(path.glob("*.md")):
            if f.name.startswith("_"):
                continue
            fm, body = parse_front_matter(f.read_text(encoding="utf-8"))
            info = doc_info(folder, fm, f.stem)
            parts = [body] if info["doc_type"] in ("etf", "news") else split_long(body)
            for i, part in enumerate(parts):
                chunks.append(
                    {
                        "id": f"{f.stem}#{i}",
                        "doc_id": f.stem,
                        "text": f"{info['title']}\n\n{part}",
                        "metadata": {**info, "doc_id": f.stem, "chunk": i, "n_chunks": len(parts)},
                    }
                )
    return chunks


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    chunks = collect_chunks()
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "청크 id 중복"

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")
    tokens = [tokenize(c["text"]) for c in chunks]
    BM25_PATH.write_bytes(pickle.dumps({"ids": ids, "tokens": tokens}))

    by_type = Counter(c["metadata"]["doc_type"] for c in chunks)
    docs_by_type = Counter(c["metadata"]["doc_type"] for c in chunks if c["metadata"]["chunk"] == 0)
    print(f"청크 {len(chunks)}개 (문서 {sum(docs_by_type.values())}건)")
    for t in sorted(by_type):
        print(f"  {t:<11} 문서 {docs_by_type[t]:>5}  청크 {by_type[t]:>5}")
    print(f"  최대 청크 길이 {max(len(c['text']) for c in chunks)}자")

    if args.no_embed:
        print("임베딩 생략 (--no-embed)")
        return

    vecs = embed_texts([c["text"] for c in chunks])
    col = chroma_collection(reset=True)
    B = 500
    for i in range(0, len(chunks), B):
        part = chunks[i : i + B]
        col.add(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            metadatas=[c["metadata"] for c in part],
            embeddings=vecs[i : i + B],
        )
    print(f"Chroma 컬렉션 {col.count()}개 저장, 차원 {len(vecs[0])}, {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
