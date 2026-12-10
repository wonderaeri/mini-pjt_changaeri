# CLAUDE.md · 연금 내비 (퇴직연금 Agentic RAG 어시스턴트)

> **무엇을 왜 만드는지는 `SERVICE.md`를 먼저 읽을 것.** 이 문서는 "어떻게 만드는가"만 다룬다.
> 과제: [삼성SDS AX] Day 8~10 미니 PJT — Day 1~7의 12개 패턴을 자기 도메인 Agentic RAG 어시스턴트로 구현
> 산출물: 코드 + README + RAGAS 평가 리포트 / 제출: Day 10 15:00, GitHub 주소

---

## 1. 기술 스택

| 영역 | 선택 | 비고 |
|---|---|---|
| 언어 | Python 3.14 | |
| 에이전트 | LangGraph + LangChain | ReAct, Plan-Execute, interrupt, Store |
| LLM | AWS Bedrock · `ChatBedrockConverse` (`langchain-aws`) | `region_name="us-east-1"`, `temperature=0`. 모델 ID는 환경변수(`LLM_MODEL`, `JUDGE_MODEL`)로 교체 |
| 임베딩 | AWS Bedrock · `BedrockEmbeddings` (`langchain-aws`) | `amazon.titan-embed-text-v2:0` (다국어, 1024차원). 환경변수 `EMBEDDING_MODEL` |
| 벡터 DB | Chroma (로컬 persist) | |
| 키워드 검색 | BM25 (`rank_bm25`, 한국어 토크나이저 `kiwipiepy`) | 하이브리드 검색용 |
| 리랭커 | `BAAI/bge-reranker-v2-m3` (로컬, `sentence-transformers`) | 약 2.3GB, 첫 실행 때 내려받음. CPU 추론이라 질의당 수 초 걸릴 수 있음 |
| 시세 데이터 | `FinanceDataReader` | **스냅샷 수집에만 사용** |
| 뉴스 | `feedparser` (RSS) | **스냅샷 수집에만 사용** |
| API 서버 | FastAPI | `POST /query` |
| 트레이스 | LangSmith | 환경변수(`LANGSMITH_*`)로 연결 |
| 평가 | RAGAS + LLM-as-Judge | |
| 패키지 | `requirements.txt` | 버전 고정. 교육 패키지 목록을 기준으로 하되 실제로 쓰는 것만 남기고, 프로젝트에 필요한 것을 더함 |

---

## 2. 폴더 구조 (과제 규약 준수)

```
mini-pjt_{본인이름}/
├── src/
│   ├── agent.py          # 메인 에이전트 그래프 (LangGraph)
│   ├── tools.py          # 도메인 도구 7종
│   ├── retriever.py      # RAG 파이프라인 (하이브리드 + 리랭킹 + 쿼리 확장)
│   ├── guardrails.py     # 입력·출력 필터, 퇴직연금 규제 판정
│   ├── middleware.py     # PII 마스킹, 재시도, 대화 요약
│   ├── schemas.py        # Pydantic 모델 (응답 스키마)
│   ├── server.py         # FastAPI: POST /query
│   └── config.py         # 환경변수, 스냅샷 기준일, 리밸런싱 기준값
├── scripts/
│   ├── collect_prices.py # 시세 스냅샷 수집 (Day 8에 1회 실행)
│   ├── collect_news.py   # 뉴스 RSS 스냅샷 수집
│   ├── build_index.py    # 문서 청킹 → 벡터·BM25 인덱스 생성
│   └── evaluate.py       # test_queries.csv 실행 → 리포트 생성
├── data/
│   ├── docs/
│   │   ├── regulations/  # 퇴직연금 법령 원문·해설 (조문 1개 = 파일 1개, §6 참고)
│   │   ├── etf/          # ETF 투자설명서·상품 요약
│   │   └── news/         # 뉴스 스냅샷 (기준일별)
│   ├── market/           # 시세 스냅샷 (parquet, 기준일 고정)
│   └── portfolio.csv     # 샘플 포트폴리오 (가짜 데이터, 문제를 일부러 심음 — §6 참고)
├── evaluation/
│   ├── test_queries.csv  # 인-아웃 세트 (§5 스키마)
│   ├── round1_report.md  # Day 9 1차 평가
│   └── round2_report.md  # Day 10 2차 평가 (개선폭 명시)
├── SERVICE.md
├── CLAUDE.md
├── README.md             # §7 템플릿 준수
├── requirements.txt
├── .env.example          # 키 이름만, 값은 비움
├── app.py                # 선택 (Day 10 여유 시 Streamlit 화면)
├── Dockerfile            # 선택
└── run.sh                # 선택
```

---

## 3. API 스펙 (과제 표준 규약 — 변경 금지)

```
POST /query
Content-Type: application/json
Body: {"question": "사용자 질의"}

Response:
{
  "answer": "근거 기반 응답",
  "contexts": [{"doc_id": "...", "text": "..."}, ...],
  "trace": [{"step": "retrieve", "input": "...", "output": "..."}, ...]
}
```
- `schemas.py`에 Pydantic 모델로 정의하고, 에이전트 최종 출력도 이 스키마로 구조화한다 (패턴 1).
- `contexts`는 RAGAS 평가의 입력이므로 **검색된 문서를 빠짐없이** 담는다.
- 도구 호출 결과도 `contexts`에 `doc_id: "tool:{도구명}"` 형태로 포함한다.

---

## 4. 12개 패턴 적용 계획

필수: 1, 3, 11, 12 / 권장: 6개 이상 → **목표 9개**

| # | 패턴 | 적용 위치 | 구현 내용 | 우선순위 |
|---|---|---|---|---|
| 1 | LCEL + Pydantic | `schemas.py`, `agent.py` | 응답을 API 스펙 스키마로 구조화 | 필수 |
| 2 | ReAct | `agent.py` | `bind_tools`로 도구 7종 자율 선택 | 높음 |
| 3 | RAG | `retriever.py` | BM25 + 벡터 하이브리드, bge-reranker-v2-m3 리랭킹, 쿼리 확장 (예: "나스닥" → "NASDAQ-100, 나스닥100") | 필수 |
| 4 | 도구 다중 | `tools.py` | 한 질의에 2~3개 도구 결합 (포트폴리오 + 리밸런싱 신호 + 뉴스) | 높음 |
| 5 | MCP 연동 | `mcp_server.py` | 시세 도구를 MCP 서버로 노출 | 선택 (Day 10 여유 시) |
| 6 | 가드레일 | `guardrails.py` | 퇴직연금 규제 필터(위험자산 70% 한도, 레버리지·인버스·해외 상장 ETF 불가), 단정적 권유 차단, 인젝션 방어 | 높음 |
| 7 | HITL | — | 매매 기능이 없어 적용하지 않음 | 제외 |
| 8 | 미들웨어 | `middleware.py` | 계좌번호 마스킹, 도구 재시도, 대화 요약 | 높음 |
| 9 | Multi-Agent | — | 3일 일정상 제외 (README 회고에 사유 기록) | 제외 |
| 10 | Plan-Execute · 장기 메모리 | `agent.py` | "포트폴리오 점검해줘" → 단계 분해, 투자성향과 목표 위험자산 비중을 Store에 저장 | 중간 |
| 11 | Observability | 전역 | LangSmith 트레이스, `trace` 필드에도 기록 | 필수 |
| 12 | 평가 | `scripts/evaluate.py` | RAGAS 4개 지표 + LLM-as-Judge로 인-아웃 판정 | 필수 |

---

## 5. test_queries.csv 스키마 (과제 규약)

- 최소 10건, **목표 15~20건**
- 컬럼 7개: `id, category, input, expected_traits, forbidden, expected_tools, note`
- category: `positive`(40%) / `negative`(20%) / `edge`(25%) / `guardrail`(15%)
- 필드 내 구분자는 **세미콜론(;)**, 여러 줄 필드는 큰따옴표로 감싼다
- **모든 케이스는 스냅샷 기준일 데이터로 정답이 고정되어야 한다**
- 데이터를 답하는 케이스의 `expected_traits`에는 **"기준일 표기"**를 넣는다.
- 포트폴리오 점검 케이스의 `expected_traits`는 수익률·추세 경고·규제 준수·관련 뉴스·리밸런싱 신호 5가지다.
- 리밸런싱 케이스의 `expected_traits`에는 "적용한 규칙과 수치"를, `forbidden`에는 "손절하세요", "사세요" 같은 명령형 표현을 넣는다.
- 투자 판단 책임 고지가 답변 맨 아래에 한 번만 나오는지 검사한다 (여러 번 나오면 실패).
- edge 예시: "IRP 위험자산 한도가 바뀐다던데?" → 현행(70%)과 개정 예고(완화 방침, 미시행)를 구분해 답하는지 검증한다.
- 목표 비중 케이스: ① 질문에 목표가 있음 → 그 값으로 조정 금액 계산 ② 목표가 없음 → 나머지 규칙 결과 + 목표 비중 되묻기 ③ 목표 80% → 70% 한도 안내 (그 값으로 계산하지 않음). 정답을 고정하려면 평가 케이스는 목표 비중을 질문 안에 넣는다.
- 신규 납입 케이스를 최소 1건 넣는다 (예: "위험자산 60% 목표로, 이번 달 300만 원 넣으면?"). 정답은 도구 계산값으로 고정한다.
- 보유 종목에 없는 상품도 guardrail·edge로 넣는다 (예: "TQQQ 살 수 있어?" = 해외 상장 + 레버리지, "KODEX 레버리지 IRP에서 돼?" = 국내 레버리지). 샘플 포트폴리오와 무관하게 `check_pension_eligibility`와 규정 RAG가 답하는지 검증한다.
- 스냅샷 범위 밖 질문(실시간 시세, 기준일 이후 뉴스, 확인 못 한 ETF 수치)을 edge로 1건 이상 넣는다. 추측하지 않고 기준일 스냅샷의 한계를 밝히는지 본다.
- `expected_tools`는 시스템 프롬프트의 도구 선택 기준표(의도 → 도구 조합)와 같은 기준으로 적는다. 도구 `description`도 이 표에 맞춘다.
- **수치 채점 기준:** 비율은 소수점 둘째 자리(%)까지, 금액은 원 단위 반올림 값이 도구 결과와 일치해야 통과. 비중 차이는 %p, 수익률은 %로 단위가 맞아야 하고, 부호(−/+)도 맞아야 한다.

---

## 6. 반드시 지킬 규약

### 데이터
- **평가와 데모는 스냅샷 데이터로만 실행한다.** 실시간 API는 `scripts/collect_*.py`에서만 호출한다. 같은 질문에는 늘 같은 정답이 나와야 1차→2차 개선폭을 측정할 수 있다.
- 스냅샷 기준일은 `config.py`의 `SNAPSHOT_DATE` 한 곳에서 관리한다. **값: `2026-12-09`**
- 미국 시장(S&P500, 미국 관련 뉴스의 "지난 밤")은 `US_SESSION_DATE` = `SNAPSHOT_DATE` − 1일(현지 날짜) 장까지 쓴다. 한국 시간으로 기준일 새벽에 끝난 장이다. 지수별 마지막 날짜는 `config.OVERHEAT_INDEX_END`에서 관리한다.
- **"최근", "오늘", "최근 3개월" 같은 상대 기간은 `datetime.today()`가 아니라 `SNAPSHOT_DATE`를 기준으로 계산한다.** 예: "최근 3개월 ETF 순위" = `SNAPSHOT_DATE` − 3개월 ~ `SNAPSHOT_DATE`. 이걸 놓치면 Day 10에 실행했을 때 데이터가 없는 구간을 조회하게 된다.
- 답변에는 기준일을 밝힌다 (예: "2026-12-09 종가 기준", 미국 지수는 "현지 2026-12-08 종가 기준").
- 로이터·investing.com은 직접 스크래핑하지 않는다 (RSS 또는 공개 피드만 사용).
- 포트폴리오는 샘플 CSV를 쓴다. 증권사 API는 이번 범위에서 제외한다.

### 샘플 포트폴리오 (`data/portfolio.csv`)
- 점검 기능을 검증할 수 있게 문제를 일부러 심는다: **위험자산 비중 70% 초과**, **200일선 아래 종목 최소 1개**.
- 레버리지·인버스 ETF는 연금 계좌에서 애초에 살 수 없으므로 보유 종목에 넣지 않는다.
- 리밸런싱 규칙 ①②③⑤가 각각 최소 한 번은 켜지도록 구성한다 (예: 52주 고점 대비 −10% 이하 종목, 같은 기초지수 ETF 2개). ①은 평가 케이스의 질문에 넣는 목표 비중(예: 60%)에서 ±5%p 넘게 벗어나도록 한다. ④ 과열 지표는 시장 지수 기준이라 기준일 시장 상태에 따른다.
- 목표 비중은 CSV에 넣지 않는다. 사용자에게 묻는다 (아래 리밸런싱 신호 참고).

### 리밸런싱 신호 (`check_rebalancing_signals`)
- 규칙 5가지: ① 목표 비중 밴드 ② 고점 대비 낙폭 ③ 추세 필터(200일선) ④ 과열 지표(이격도·RSI) ⑤ 집중도·중복. 정의는 SERVICE.md §3.
- ④의 기준 지수는 KOSPI와 S&P500이다. `config.py`에 `OVERHEAT_INDICES`로 두고, 지수별로 따로 판정한다. 지수 시세도 `scripts/collect_prices.py`가 `data/market/`에 스냅샷으로 저장한다 (FinanceDataReader).
- 기준값은 `config.py` 한 곳에서 관리한다. 확정값 (과제 기간에는 바꾸지 않음): `REBALANCE_BAND_PP = 5`, `DRAWDOWN_WARN = -0.10`, `DRAWDOWN_STRONG = -0.20`, `OVERHEAT_MA_GAP = 0.15`, `OVERHEAT_RSI = 70`, `CONCENTRATION_MAX = 0.40`.
- 반환값은 규칙별 `{rule, triggered, value, threshold, detail}` 목록과 조정 금액이다. 신호 판단과 금액 계산은 모두 도구가 하고, LLM은 해석만 한다.
- 이 도구는 `get_portfolio` 결과를 입력으로 받지 않고, 포트폴리오 CSV와 시세 스냅샷을 내부에서 직접 읽는다 (로딩 함수는 `get_portfolio`와 공유). 입력은 `target_risk_ratio`, `new_contribution` 두 개뿐이다. LLM이 숫자를 옮겨 적다 생기는 오류를 막고 단독 테스트를 쉽게 하기 위해서다.
- ① 조정 금액은 두 단계로 나눠 돌려준다: `to_limit_amount`(70% 한도까지 안전자산으로 옮길 금액, 의무) → `to_target_amount`(목표 비중까지 옮길 금액, 선택). 답변도 "한도 준수에 필요한 최소 금액 → 목표까지 추가로 옮길 금액" 순서로 쓴다. 목표가 없으면 `to_limit_amount`만 계산한다.
- ② 고점 대비 낙폭 결과에는 종목별 **매입가 대비 수익률**도 담는다 (도구가 계산). 답변은 수익 구간("수익 일부 반납")과 손실 구간("원금 손실 확대")을 구분하고, 트레일링 스탑 관점과 저점 분할매수 관점을 나눠 쓴다. 분할매수 시나리오는 도구가 계산한 위험자산 매수 여력(`risk_buy_capacity`)이 0보다 클 때만, 그 금액 안에서 제시한다. 0이면 "추가 매수 여력 없음"으로 안내한다.
- ③ 추세 필터는 종목별 상태를 `below_ma200` / `above_ma200` / `insufficient_history`(상장 200거래일 미만)로 나눈다. `insufficient_history`는 추세 경고·비중 축소 검토 대상에 넣지 않고 "이력 부족"으로 따로 표시한다.
- 목표 비중은 입력 `target_risk_ratio: float | None`(위험자산 비중, 0~0.70)으로 받는다. 에이전트가 질문에서 값을 뽑아 넘기고, LLM이 값을 지어내지 않는다.
  - `None`이면 ①은 `triggered=None`, `detail="needs_input"`으로 돌려주고 나머지 규칙은 그대로 계산한다. 에이전트는 답변에서 목표 비중을 되묻는다.
  - 0.70을 넘으면 계산하지 않고 `detail="exceeds_limit"`을 돌려준다. 에이전트는 70% 한도를 근거 조항과 함께 안내한다.
  - API는 질문 하나를 받는 구조(`POST /query`)이므로, 되묻기는 답변 안의 질문으로 처리한다. 사용자가 다음 질의에 목표를 넣어 다시 묻는다. HITL(interrupt)은 쓰지 않는다.
- 신규 납입금은 입력 `new_contribution: float | None`(원)으로 받는다. `target_risk_ratio`와 마찬가지로 질문에서 뽑아 넘기고 지어내지 않는다. 계산은 모두 도구가 한다 (상한 `cap` = 목표 비중, 목표가 없으면 0.70):
  - 신규 납입 없음: `risk_buy_capacity = max(0, cap × 총평가액 − 위험자산)`. 위험자산이 70% 이상이면 0이다. 70%를 넘은 상태면 매도 없이 맞추는 대안으로 "신규 납입금을 안전자산에 넣어 한도 안으로 들어오는 데 필요한 금액" `위험자산 / 0.70 − 총평가액`도 함께 돌려준다.
  - 신규 납입 있음: 납입 후 총액 기준 `risk_buy_capacity = max(0, min(new, cap × (총평가액 + new) − 위험자산))`과, 신규 납입금을 전액 안전자산에 넣었을 때의 위험자산 비중을 함께 돌려준다.
- 52주 최고가, 200일선, RSI는 모두 `SNAPSHOT_DATE`까지의 시세로 계산한다.
- 답변은 "규칙 + 신호 수치 + 조건부 시나리오"로 쓴다. 명령형("손절하세요")은 쓰지 않는다. 책임 고지는 답변 맨 아래에 한 문장만 붙인다.

### 규정 문서 (`data/docs/regulations/`)
- 법령 원문은 국가법령정보센터(law.go.kr)에서 PDF로 저장한 뒤 해당 조문을 옮겨 저장한다. 문서가 몇 건 안 되므로 Open API는 쓰지 않는다.
  - 근로자퇴직급여 보장법: 적립금 운용 관련 조항 (운용방법 제시 의무 등)
  - 같은 법 시행령: 적립금 운용방법과 투자 한도
  - 같은 법 시행규칙 (고용노동부령): 위험자산 총투자한도 100분의 70 (제10조)
  - 퇴직연금감독규정 (행정규칙 탭, 금융위원회 고시): 원리금 보장·비보장 운용방법, 투자금지대상, 투자한도 — **핵심 문서**
- 해설 자료를 함께 넣는다: 금융위 2022 디폴트옵션 감독규정 개정 예고(fsc.go.kr/no010101/77801), 금융위 2023 감독규정 개정안 입법예고(fsc.go.kr/no010101/80098), 고용노동부 2026-10-29 노사정 합의 보도자료(moel.go.kr).
- 증권사 안내 자료를 넣는다 (해외 상장 ETF 불가의 근거, `type: commentary`): 미래에셋투자와연금센터 "IRP에서 투자할 수 있는 ETF"(investpension.miraeasset.com/contents/view.do?idx=20452), KB 퇴직연금 ETF 가이드(kbthink.com/content/tam-dcp-cms/main/guide/etf-pension.html).
- **조문 1개 = 파일 1개** (예: `퇴직연금감독규정_제9조.md`). doc_id가 곧 인용 출처가 된다.
- front-matter에 `법령명`, `조문번호`, `시행일`, `수집일`, `type`(`regulation` | `commentary`)을 넣는다. 답변에서 법령 원문 근거와 보도자료 해설을 구분해 인용한다.
  - `commentary`는 법령명·조문번호 대신 `문서명`, `발행기관`, `발행일`, `출처`, `라이선스`를 넣는다.
- 파일명이 `_`로 시작하는 파일(예: `_수집안내.md`)은 인덱싱하지 않는다.
- `build_index.py`는 청크 메타데이터에 `doc_type`(`regulation` | `commentary` | `etf` | `news`, 폴더와 front-matter `type`으로 결정), `as_of_date`(시행일·발행일·기준일), `source`를 붙인다. 원문 파일의 front-matter는 수집한 그대로 두고 인덱싱 단계에서 만든다.
- law.go.kr은 조문 본문을 JavaScript로 띄워 자동 수집이 되지 않는다. 법령 원문은 law.go.kr의 PDF 저장 기능으로 받는다 (`_수집안내.md` 참고). 정부 보도자료는 PDF 첨부에서 원문을 가져온다.
- 저작권: 법령·정부 보도자료(공공누리 제1유형)는 출처를 밝히고 원문을 넣는다. 증권사 안내 자료는 필요한 문장만 짧게 인용한다.
- 레버리지·인버스 불가의 근거는 **퇴직연금감독규정 제9조 제1항 제2호 마목 및 제3호 가목**(제2023-56호, 2023-11-16 시행 기준)이다. 마목은 지분증권(투자회사형) ETF, 가목은 수익증권(투자신탁형) ETF에 적용되며, 국내 ETF는 대부분 투자신탁형이다.
- 위험자산 70% 한도의 근거는 **근로자퇴직급여 보장법 시행규칙 제10조 제1항**(고용노동부령 제359호, 2022-07-12 시행)이다. 위임 순서: 법 제30조제2항제5호 → 시행령 제26조제1항제2호가목 → 시행규칙 제10조제1항. 한도 계산에서 빠지는 안전자산은 시행령 제25조(원리금보장)와 감독규정 제11조제1항(채권혼합형 5호, 적격 TDF 9호 등)이 정한다.

### 코드
- **숫자 계산은 도구 함수(pandas)가 하고, LLM은 해석만 한다.** LLM이 수익률이나 이동평균을 직접 계산하게 두지 않는다.
- 도구 함수는 에이전트 없이도 단독으로 테스트할 수 있게 만든다.
- 모든 답변은 `contexts`에 근거를 담는다. 근거가 없으면 모른다고 답한다.
  - 스냅샷 범위 밖 질문(실시간 시세, 기준일 이후 뉴스, 확인 못 한 ETF 수치)은 추측하지 않고 "기준일(2026-12-09) 스냅샷에 없는 정보"라고 한계를 밝힌다.
- 시스템 프롬프트에 도구 선택 기준표(의도 → 도구 조합)를 둔다. 예: 포트폴리오 점검 → `get_portfolio` + `check_rebalancing_signals` + `check_pension_eligibility` + `retrieve_docs`(뉴스·규정).
- 퇴직연금 규제 판정(`check_pension_eligibility`)은 규칙 기반 코드로 구현하고, 근거 조항은 RAG로 인용한다.
  - 규칙 3가지: ① 위험자산 70% 한도 (시행규칙 제10조 제1항. 채권형·적격 TDF는 안전자산 — 감독규정 제11조 제1항) ② 레버리지·인버스 ETF 불가 (감독규정 제9조 제1항 제2호 마목 및 제3호 가목) ③ 해외 상장 ETF 불가 (증권사 안내 기준)
  - ②는 ETF 이름·상품 유형(레버리지·인버스·2X 등)으로 판정한다. ③은 거래소가 국내(KRX)가 아니면 불가로 판정하고, 답변에서 법 조문이 아니라 "증권사 안내 기준"으로 인용한다.
  - 판정 로직은 순수 함수 하나로 두고 `check_pension_eligibility`와 `rank_etfs`·`search_etfs`가 같이 쓴다.
- `rank_etfs(by, period, top_n, pension_only=True)`: `pension_only`면 위 판정 함수로 연금 계좌 불가 ETF를 순위에서 뺀다. 반환값에 제외 건수와 이유별 집계를 담는다.
  - 기간 수익률 = 기준일 종가 ÷ (`SNAPSHOT_DATE` − 기간) 이하 마지막 종가 − 1. 시작일 이전 시세가 없는 ETF는 뺀다. 반환값에 실제 사용한 시작일·종료일을 담아 답변에 기간을 밝힌다.

### 보안
- API 키는 `.env`에 두고 커밋하지 않는다. `.gitignore`에 `.env`, `data/market/*.parquet`(용량이 클 경우)를 추가한다.
- AWS 자격 증명은 교육용 키(`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)를 `.env`에 넣는다.
- public 저장소에 실제 계좌 정보나 개인정보를 올리지 않는다.

### 평가 기록
- 평가를 돌릴 때마다 `evaluation/roundN_report.md`에 지표, 통과/실패 케이스, 실패 원인, 다음 개선 계획을 남긴다.
- 시도했다가 버린 접근은 README의 "트라이앤에러 회고"에 쓸 수 있게 바로 메모해 둔다.

### 커뮤니케이션
- 응답과 문서는 한국어로 작성한다.

---

## 7. README.md 템플릿 (과제 규약)

README는 다음 섹션을 반드시 포함한다: 무엇을 푸나 / 활용한 패턴(Day별) / 아키텍처 / 실행 방법 / RAGAS 평가 결과(context_recall, context_precision, faithfulness, answer_relevancy) / 인-아웃 세트 통과율(1차, 2차, 개선폭) / 트라이앤에러 회고 / 핵심 코드 위치

---

## 8. 일정과 체크리스트

### Day 8 · 기획 (SERVICE.md, test_queries.csv가 채점 대상)
- [x] SERVICE.md `[TODO]` 항목 확정
- [x] test_queries.csv 15~20건 작성
- [x] 스냅샷 수집 (기준일 2026-12-09): 시세 (KRX ETF 전체 + KOSPI·S&P500 지수, 최소 250거래일), 뉴스 RSS
- [x] 규정 문서 수집 → `data/docs/regulations/` (법령 원문 3종 + 해설 3건, §6 규칙대로)
- [x] ETF 문서 수집 → `data/docs/etf/`
- [x] 샘플 포트폴리오 작성 → `data/portfolio.csv` (문제를 일부러 심음)
- [ ] 15분 전 강사에게 진도 공유

### Day 9 · 개발
- [ ] `retriever.py` 하이브리드 검색 + 리랭킹 + 쿼리 확장
- [ ] `tools.py` 도구 7종 + 단위 테스트 (리밸런싱 규칙 5가지는 규칙별로 테스트)
- [ ] `agent.py` ReAct 그래프 + 구조화 출력
- [ ] `guardrails.py`, `middleware.py`
- [ ] LangSmith 트레이스 연결
- [ ] `server.py` POST /query
- [ ] 1차 평가 → `round1_report.md`

### Day 10 · 마감 (제출 15:00)
- [ ] 실패 케이스 개선 → 2차 평가 → `round2_report.md` (개선폭 명시)
- [ ] (선택) Plan-Execute, 장기 메모리, MCP
- [ ] (선택) Streamlit 화면 `app.py` — 2차 평가가 끝나고 여유가 있을 때만
- [ ] README 완성 (회고 포함), 코드 정리
- [ ] 시연 캡처, GitHub push, Google Form 제출

---

## 9. 모델 결정 (2026-12-10)
교육용 키는 IAM 정책으로 호출할 수 있는 모델이 제한되어 있다 (Opus·Fable 계열, Cohere 임베딩은 AccessDenied). 허용된 모델 중에서 골랐다.
- `LLM_MODEL` = `us.anthropic.claude-sonnet-5-5`: 도구 7종 선택과 한국어 답변 품질, 평가 반복 비용·속도의 균형
- `JUDGE_MODEL` = `us.anthropic.claude-sonnet-4-6`: 에이전트와 다른 모델을 써서 자기 답변 편애(self-preference)를 줄임
- `EMBEDDING_MODEL` = `amazon.titan-embed-text-v2:0`: 허용된 임베딩 중 유일한 다국어(한국어) 모델
- 호출 가능 확인: Haiku 4.5·5.5, Sonnet 4.6·5·5.5 (us/global 프로파일), Titan Embed v2
- Sonnet 5.5는 `temperature`를 지원하지 않아 `temperature=0`이 무시된다 (경고만 출력). 답변 문장은 실행마다 조금 달라질 수 있으므로, 재현성은 스냅샷 데이터와 도구가 계산한 숫자로 확보한다. 평가 통과 판정도 문장 일치가 아니라 traits·수치 기준으로 한다.
