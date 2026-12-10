"""RAG 파이프라인 — BM25 + 벡터 하이브리드 검색, 리랭킹, 쿼리 확장 (CLAUDE.md §4 패턴 3).

Phase 3: 인덱스 빌드와 검색이 같이 쓰는 부분(토크나이저, 임베딩, 경로)만 둔다.
하이브리드 검색·리랭킹·쿼리 확장은 Phase 4에서 붙인다.
"""

from __future__ import annotations

import hashlib
import json
import pickle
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


def chroma_collection(reset: bool = False):
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
