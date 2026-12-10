"""검색 파이프라인 테스트 (TASKS.md 4-1, 4-2 확인 기준).

쿼리 확장은 단위 테스트. 검색 품질은 인덱스(scripts/build_index.py)와 Bedrock 임베딩이 필요한 통합 테스트라
인덱스가 없으면 건너뛴다.
"""

import pytest

from src.retriever import BM25_PATH, expand_query

needs_index = pytest.mark.skipif(not BM25_PATH.exists(), reason="인덱스 없음: scripts/build_index.py 먼저 실행")


def test_expand_nasdaq():
    q = expand_query("나스닥 ETF 알려줘")
    assert "나스닥100" in q and "NASDAQ-100" in q


def test_expand_leverage_adds_regulation_terms():
    q = expand_query("레버리지 ETF 살 수 있어?")
    assert "음의 배율" in q and "위험평가액" in q


def test_expand_no_match_returns_query():
    assert expand_query("안녕하세요") == "안녕하세요"


def doc_ids(query, k=5, rerank=True, scope="regulation"):
    from src.retriever import search

    return [r["doc_id"] for r in search(query, k=k, scope=scope, rerank=rerank)["results"]]


@needs_index
@pytest.mark.parametrize(
    "query,expected",
    [
        ("레버리지 ETF 투자 금지", "퇴직연금감독규정_제9조"),
        ("위험자산 한도", "근로자퇴직급여보장법시행규칙_제10조"),
    ],
)
def test_hybrid_top5(query, expected):
    """4-1: 하이브리드(리랭킹 전) top-5 안에 정답 법령."""
    assert expected in doc_ids(query, k=5, rerank=False)


@needs_index
@pytest.mark.parametrize(
    "query,expected",
    [
        ("레버리지 ETF 투자 금지", "퇴직연금감독규정_제9조"),
        ("위험자산 한도", "근로자퇴직급여보장법시행규칙_제10조"),
    ],
)
def test_reranked_top3(query, expected):
    """4-2: 리랭킹 후 top-3 안에 정답 법령 (1위는 같은 내용을 풀어 쓴 해설 자료일 수 있음)."""
    assert expected in doc_ids(query, k=3, rerank=True)


@needs_index
def test_scope_filters_doc_type():
    from src.retriever import search

    r = search("나스닥", k=5, scope="etf", rerank=False)
    assert r["results"] and all(x["metadata"]["doc_type"] == "etf" for x in r["results"])


@needs_index
def test_one_chunk_per_doc():
    ids = doc_ids("퇴직연금감독규정 제9조 집합투자증권 위험평가액", k=5)
    assert len(ids) == len(set(ids))


@needs_index
@pytest.mark.parametrize(
    "query,expected",
    [
        ("레버리지 ETF 투자 금지", "퇴직연금감독규정_제9조"),
        ("위험자산 한도", "근로자퇴직급여보장법시행규칙_제10조"),
        ("KODEX 레버리지 퇴직연금 투자 가능 여부", "퇴직연금감독규정_제9조"),
        ("IRP 위험자산 투자 한도 근거 조항", "근로자퇴직급여보장법시행규칙_제10조"),
    ],
)
def test_regulation_default_top3(query, expected):
    """8-4: 규정 범위 기본값(리랭커 건너뜀)에서도 정답 법령이 top-3."""
    from src.retriever import search

    r = search(query, k=3, scope="regulation")
    assert r["rerank"] is False
    assert expected in [x["doc_id"] for x in r["results"]]


@needs_index
def test_search_cache_same_result():
    from src.retriever import search

    a = search("위험자산 한도 개정", k=5, scope="regulation")
    b = search("위험자산 한도 개정", k=5, scope="regulation")
    assert b["cached"] is True
    assert [x["doc_id"] for x in a["results"]] == [x["doc_id"] for x in b["results"]]
    b["results"].clear()  # 캐시 원본이 오염되지 않아야 함
    assert search("위험자산 한도 개정", k=5, scope="regulation")["results"]


@needs_index
@pytest.mark.parametrize("query", ["위험자산 투자 한도 70% 시행규칙 제10조", "IRP 위험자산 투자 한도 근거 조항"])
def test_related_article_attached(query):
    """11-1 (round1 P05): 시행규칙 제10조가 검색되면 감독규정 제11조 ①항(한도에서 빠지는 운용방법)이 함께 붙는다."""
    from src.retriever import search

    r = search(query, k=5, scope="regulation")
    ids = [x["doc_id"] for x in r["results"]]
    assert "근로자퇴직급여보장법시행규칙_제10조" in ids and "퇴직연금감독규정_제11조" in ids
    rel = next(x for x in r["results"] if x["doc_id"] == "퇴직연금감독규정_제11조")
    assert "투자위험을 낮춘 운용방법" in rel["text"] and "투자목표시점" in rel["text"]  # ① 본문과 제9호(TDF)


@needs_index
def test_related_not_duplicated():
    from src.retriever import search

    ids = [x["doc_id"] for x in search("안전자산 채권혼합형 적격 TDF 위험자산 한도", k=5, scope="regulation")["results"]]
    assert len(ids) == len(set(ids))
