"""RAG 파이프라인 — BM25 + 벡터 하이브리드 검색, 리랭킹, 쿼리 확장 (CLAUDE.md §4 패턴 3).

인덱스 빌드(scripts/build_index.py)와 검색이 같이 쓰는 부분(토크나이저, 임베딩, 경로)과
하이브리드 검색·리랭킹·쿼리 확장·결과 캐시를 둔다.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from src.config import AWS_REGION, CHROMA_PERSIST_DIR, DATA_DIR, EMBEDDING_MODEL

INDEX_DIR = DATA_DIR / "index"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"  # 청크 원문 + 메타데이터 (BM25 결과 표시용)
BM25_PATH = INDEX_DIR / "bm25_tokens.pkl"  # 청크별 토큰 (BM25Okapi는 로드할 때 다시 만든다)
EMB_CACHE_PATH = INDEX_DIR / "embedding_cache.pkl"  # sha1(모델+텍스트) → 벡터. 재빌드 비용 절감
COLLECTION = "pension_docs"

# BM25에 쓰는 형태소 품사: 명사·외국어·숫자·한자·어근·동사/형용사 어간
_KEEP_TAGS = ("NNG", "NNP", "NNB", "NR", "SL", "SN", "SH", "XR", "VV", "VA")


@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


def tokenize(text: str) -> list[str]:
    """한국어 BM25 토큰. 영문은 소문자로 맞춘다."""
    return [t.form.lower() for t in _kiwi().tokenize(text) if t.tag.startswith(_KEEP_TAGS)]


# ── 임베딩 (Bedrock Titan v2) ──


@lru_cache(maxsize=1)
def _embedder():
    from langchain_aws import BedrockEmbeddings

    if not EMBEDDING_MODEL:
        raise RuntimeError("EMBEDDING_MODEL 환경변수가 비어 있습니다 (.env 확인)")
    return BedrockEmbeddings(model_id=EMBEDDING_MODEL, region_name=AWS_REGION, normalize=True)


def _key(text: str) -> str:
    return hashlib.sha1(f"{EMBEDDING_MODEL}\n{text}".encode("utf-8")).hexdigest()


def embed_query(text: str) -> list[float]:
    return _embedder().embed_query(text)


def embed_texts(texts: list[str], workers: int = 8) -> list[list[float]]:
    """여러 텍스트 임베딩. 캐시에 있으면 재사용하고, 없는 것만 병렬로 호출한다."""
    cache: dict[str, list[float]] = {}
    if EMB_CACHE_PATH.exists():
        cache = pickle.loads(EMB_CACHE_PATH.read_bytes())
    keys = [_key(t) for t in texts]
    todo = [(k, t) for k, t in zip(keys, texts) if k not in cache]
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            vecs = list(ex.map(lambda kt: embed_query(kt[1]), todo))
        for (k, _), v in zip(todo, vecs):
            cache[k] = v
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        EMB_CACHE_PATH.write_bytes(pickle.dumps(cache))
    return [cache[k] for k in keys]


# 에이전트가 retrieve_docs를 병렬로 부르면 여러 스레드가 동시에 초기화한다.
# Chroma PersistentClient를 동시에 만들면 "Could not connect to tenant" 오류가 나므로 잠금 아래 한 번만 만든다.
_INIT_LOCK = threading.RLock()
_client = None


def _chroma_client():
    global _client
    with _INIT_LOCK:
        if _client is None:
            import chromadb

            _client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        return _client


def chroma_collection(reset: bool = False):
    client = _chroma_client()
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ── 검색 범위 ──
# regulation: 법령 원문 + 해설·증권사 안내 (근거 조항 인용용). news는 1,170건이라 범위를 나누지 않으면 규정을 밀어낸다.
SCOPES: dict[str, tuple[str, ...]] = {
    "regulation": ("regulation", "commentary"),
    "etf": ("etf",),
    "news": ("news",),
    "all": ("regulation", "commentary", "etf", "news"),
}

# ── 쿼리 확장 (동의어 사전) ──
# 질의에 키가 있으면 값들을 덧붙인다. BM25·벡터 검색에만 쓰고, 리랭커에는 원래 질의를 준다.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "나스닥": ("나스닥100", "NASDAQ-100", "NASDAQ 100"),
    "s&p": ("S&P500", "S&P 500"),
    "에스앤피": ("S&P500",),
    "코스피200": ("KOSPI200", "코스피 200"),
    "코스피": ("KOSPI",),
    "레버리지": ("1배를 초과", "음의 배율", "위험평가액", "파생형"),
    "인버스": ("음의 배율", "1배를 초과", "위험평가액"),
    "곱버스": ("인버스", "음의 배율"),
    "해외 etf": ("해외 상장", "국내 거래소 상장"),
    "해외 상장": ("국내 거래소 상장", "해외 ETF"),
    "위험자산": ("100분의 70", "위험자산 총투자한도", "적립금 운용방법", "투자위험을 낮춘 운용방법"),
    "한도": ("100분의 70", "투자한도", "투자위험을 낮춘 운용방법"),
    # 감독규정 제11조는 '안전자산·채권혼합형·TDF'라는 말 대신 아래 법령 용어를 쓴다
    "안전자산": ("원리금보장", "투자위험을 낮춘 운용방법", "주식의 투자한도 100분의 50 미만", "투자목표시점"),
    "채권혼합": ("주식의 투자한도 100분의 50 미만", "투자위험을 낮춘 운용방법"),
    "irp": ("개인형퇴직연금", "IRP"),
    "dc": ("확정기여형", "DC"),
    "tdf": ("적격 TDF", "타겟데이트펀드", "투자목표시점", "자산배분"),
    "mmf": ("머니마켓", "단기자금"),
    "머니마켓": ("MMF", "단기자금"),
    "금값": ("국제 금", "금 현물"),
    "개정": ("개정안", "입법예고", "완화", "기능강화"),
    "바뀐다": ("개정", "완화", "기능강화 방안"),
}

# ── 연결 조문 확장 ──
# 한 조문이 다른 조문을 전제로 할 때, 앞 조문이 검색되면 뒤 조문의 해당 항을 함께 붙인다.
# 시행규칙 제10조(위험자산 70% 한도)는 '투자위험을 낮춘 운용방법'(감독규정 제11조 ①항)을 한도에서 뺀다.
# 제11조는 '안전자산·채권혼합형·TDF'라는 말을 쓰지 않아 한도 질의로는 검색되지 않는다 (round1 P05).
RELATED_DOCS: dict[str, list[tuple[str, tuple[int, ...]]]] = {
    "근로자퇴직급여보장법시행규칙_제10조": [("퇴직연금감독규정_제11조", (0, 1, 2, 3))],  # ①항 제1~10호
}

RRF_K = 60
CANDIDATES = 30  # BM25·벡터 각각 가져오는 후보 수
RERANK_TOP = 8  # 리랭커에 넣는 후보 수. CPU에서 8개 × 256토큰 ≈ 6초 (12개 × 512토큰은 약 20초, 상위 순위는 같음)
RERANK_MAX_LEN = 256  # 청크 앞부분(문서 머리말 포함)만 본다


def expand_query(query: str) -> str:
    q = query.lower()
    extra: list[str] = []
    for key, words in SYNONYMS.items():
        if key in q:
            extra += [w for w in words if w.lower() not in q and w not in extra]
    return f"{query} {' '.join(extra)}" if extra else query


@lru_cache(maxsize=1)
def _bm25():
    from rank_bm25 import BM25Okapi

    data = pickle.loads(BM25_PATH.read_bytes())
    chunks = {c["id"]: c for c in load_chunks()}
    return BM25Okapi(data["tokens"]), data["ids"], chunks


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    from src.config import RERANKER_MODEL

    return CrossEncoder(RERANKER_MODEL, max_length=RERANK_MAX_LEN, device="cpu")


def warmup() -> None:
    """서버 시작 때 인덱스·리랭커를 미리 올린다 (첫 질의 지연 방지)."""
    with _INIT_LOCK:
        _bm25()
        _reranker()
        tokenize("준비")
        chroma_collection()


def _bm25_search(query: str, types: tuple[str, ...], n: int) -> list[str]:
    with _INIT_LOCK:
        bm25, ids, chunks = _bm25()
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    out = []
    for i in order:
        if scores[i] <= 0:
            break
        if chunks[ids[i]]["metadata"]["doc_type"] in types:
            out.append(ids[i])
            if len(out) >= n:
                break
    return out


def _vector_search(query: str, types: tuple[str, ...], n: int) -> list[str]:
    where = {"doc_type": {"$in": list(types)}} if len(types) > 1 else {"doc_type": types[0]}
    r = chroma_collection().query(query_embeddings=[embed_query(query)], n_results=n, where=where)
    return r["ids"][0]


def _related(results: list[dict], types: tuple[str, ...]) -> list[dict]:
    """검색 결과에 연결 조문이 빠져 있으면 해당 항의 청크를 이어 붙여 덧붙인다 (k개를 넘을 수 있음)."""
    _, _, chunks = _bm25()
    have = {r["doc_id"] for r in results}
    extra = []
    for r in results:
        for doc_id, idxs in RELATED_DOCS.get(r["doc_id"], []):
            parts = [chunks.get(f"{doc_id}#{i}") for i in idxs]
            parts = [p for p in parts if p]
            if doc_id in have or not parts or parts[0]["metadata"]["doc_type"] not in types:
                continue
            have.add(doc_id)
            # 청크마다 붙은 문서 머리말([법령] ... 시행일)은 첫 청크 것만 남긴다
            head = parts[0]["text"].split("\n", 1)[0]
            body = "\n".join(p["text"].split("\n", 1)[-1] if i else p["text"] for i, p in enumerate(parts))
            extra.append({"id": f"{doc_id}#{idxs[0]}-{idxs[-1]}", "doc_id": doc_id, "text": body if body.startswith(head) else f"{head}\n{body}",
                          "metadata": {**parts[0]["metadata"], "related_to": r["doc_id"]}, "score": None})
    return extra


def rrf(*rankings: list[str], k: int = RRF_K) -> list[tuple[str, float]]:
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score.items(), key=lambda x: x[1], reverse=True)


# 리랭커를 건너뛰는 범위. 규정·해설은 47청크뿐이라 하이브리드(RRF)만으로 정답 조문이 top-3에 들고,
# 리랭커는 쉬운 말로 쓴 해설을 법령 원문보다 위로 올려 제9조를 top-3 밖으로 밀어내기도 했다 (Phase 8 측정).
NO_RERANK_SCOPES = {"regulation"}

# 스냅샷이 고정이라 같은 검색어에는 늘 같은 결과가 나온다 → 결과를 캐시해도 재현성이 깨지지 않는다.
_CACHE: dict[tuple, dict] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 512


def search(query: str, k: int = 5, scope: str = "all", rerank: bool | None = None) -> dict:
    """하이브리드 검색 (BM25 + 벡터 → RRF) → 리랭킹 → 상위 k개 청크.

    rerank=None이면 범위로 정한다 (regulation은 건너뜀, 나머지는 리랭킹).
    반환: {"query", "expanded_query", "scope", "rerank", "results": [{id, doc_id, text, metadata, score}], "timing_s", "cached"}
    같은 문서의 청크가 여러 개 올라오면 점수가 높은 청크 하나만 남긴다 (contexts 중복 방지).
    """
    import copy

    if rerank is None:
        rerank = scope not in NO_RERANK_SCOPES
    key = (query.strip(), k, scope, rerank)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        out = copy.deepcopy(hit)
        out["cached"] = True
        out["timing_s"] = {"hybrid": 0.0, "total": 0.0}
        return out
    out = _search(query, k, scope, rerank)
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = copy.deepcopy(out)
    return out


def _search(query: str, k: int, scope: str, rerank: bool) -> dict:
    import time

    types = SCOPES.get(scope, SCOPES["all"])
    t0 = time.time()
    expanded = expand_query(query)
    fused = rrf(_bm25_search(expanded, types, CANDIDATES), _vector_search(expanded, types, CANDIDATES))
    t_hybrid = time.time() - t0

    _, _, chunks = _bm25()
    cands = [chunks[cid] for cid, _ in fused[: RERANK_TOP if rerank else max(k * 3, k)]]
    if rerank and cands:
        with _INIT_LOCK:
            model = _reranker()
        scores = model.predict([(query, c["text"]) for c in cands], batch_size=len(cands))
        ranked = sorted(zip(cands, (float(s) for s in scores)), key=lambda x: x[1], reverse=True)
    else:
        fused_score = dict(fused)
        ranked = [(c, fused_score[c["id"]]) for c in cands]

    results, seen = [], set()
    for c, s in ranked:
        if c["doc_id"] in seen:
            continue
        seen.add(c["doc_id"])
        results.append({"id": c["id"], "doc_id": c["doc_id"], "text": c["text"], "metadata": c["metadata"], "score": round(s, 4)})
        if len(results) >= k:
            break
    results += _related(results, types)
    return {
        "query": query,
        "expanded_query": expanded,
        "scope": scope,
        "rerank": rerank,
        "results": results,
        "timing_s": {"hybrid": round(t_hybrid, 2), "total": round(time.time() - t0, 2)},
        "cached": False,
    }
