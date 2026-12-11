# 연금 내비 · 퇴직연금 Agentic RAG 어시스턴트

> 내 퇴직금! 잘 있니? — DC형·IRP 퇴직연금을 ETF로 직접 굴리는 사람이 "내 연금 지금 괜찮나, 뭘 살 수 있나"를 질문 하나로 확인하는 에이전트.
> 기획: [SERVICE.md](SERVICE.md) · 구현 규약: [CLAUDE.md](CLAUDE.md) · 작업 기록: [TASKS.md](TASKS.md)

## 무엇을 푸나

지금은 증권사 앱(수익률), 시세 사이트(추세), 뉴스, 연금 규정을 따로 뒤져야 하고, 그래도 **퇴직연금 계좌에서 살 수 있는 상품인지**는 알기 어렵다.

| 지금 | 연금 내비 |
|---|---|
| 앱·포털·뉴스를 따로 확인 | 질문 하나로 수익률·추세·뉴스·규정을 한 번에 |
| 레버리지·해외 상장 ETF를 골랐다가 연금 계좌에서 못 산다는 걸 뒤늦게 앎 | 규칙 기반 판정 + 근거 조항 인용 (감독규정 제9조, 시행규칙 제10조) |
| 200일선·52주 고점 같은 조건은 HTS를 다뤄야 함 | "200일선 돌파한 ETF 알려줘"로 스크리닝 |
| 리밸런싱 판단 근거가 감 | 규칙 5가지(목표 밴드·낙폭·200일선·과열·집중도)를 도구가 계산하고 수치와 함께 설명 |

**대표 시나리오 — 포트폴리오 점검:** "내 연금 괜찮아? 위험자산 60% 목표야"에 ① 수익률 ② 추세 경고 ③ 규제 준수(70% 한도) ④ 관련 뉴스 ⑤ 리밸런싱 신호와 조정 금액을 한 답변으로 준다.

원칙
- **숫자는 도구(pandas)가 계산하고 LLM은 해석만 한다.** 수익률·이동평균·조정 금액을 LLM이 직접 계산하지 않는다.
- **스냅샷 데이터로만 답한다** (기준일 `2026-12-09`, `src/config.py`의 `SNAPSHOT_DATE`). 같은 질문에는 같은 수치가 나와야 1차→2차 개선폭을 잴 수 있다. 실시간 시세·기준일 이후 뉴스는 "스냅샷에 없는 정보"라고 답한다.
- **명령형 권유를 하지 않는다.** "규칙 + 신호 수치 + 조건부 시나리오"로 쓰고, 투자 판단 책임 고지는 맨 아래 한 번만.
- 포트폴리오는 가짜 샘플(`data/portfolio.csv`)이다. 점검 기능을 검증하려고 위험자산 77.88%(한도 초과), 200일선 아래 종목, 같은 기초지수 ETF 2개를 일부러 넣었다.

## 활용한 패턴 (Day별)

12개 패턴 중 **10개 적용** (필수 1·3·11·12 포함, 10은 장기 메모리만). Day는 교육 과정에서 해당 패턴을 다룬 날이다.

| # | 패턴 | Day | 적용 위치 | 이 프로젝트에서 한 일 |
|---|---|---|---|---|
| 1 | LCEL + Pydantic | Day 1 | `src/schemas.py`, `src/agent.py` | 응답을 `QueryResponse{answer, contexts, trace}`로 구조화. 도구 결과도 `tool:{도구명}` context로 담음 |
| 2 | ReAct | Day 3 | `src/agent.py` | `create_agent` + 도구 7종. 시스템 프롬프트의 도구 선택 기준표(의도 13가지 → 도구 조합) |
| 3 | RAG | Day 2 | `src/retriever.py` | BM25(kiwipiepy) + Chroma 벡터를 RRF로 합치고 bge-reranker-v2-m3로 리랭킹, 동의어 쿼리 확장, 연결 조문 확장 |
| 4 | 도구 다중 | Day 4 | `src/tools.py` | 한 질의에 2~5개 도구 결합 (점검 = 포트폴리오 + 리밸런싱 신호 + 규제 판정 + 뉴스·규정 검색, 안전자산 추천 = 리밸런싱 금액 + 역할별 후보 검색 4회) |
| 5 | MCP 연동 | Day 4 | `mcp_server.py`, `src/mcp_client.py` | 시세·ETF 도구 3종(`search_etfs`, `rank_etfs`, `screen_stocks`)을 MCP 서버(FastMCP, Streamable HTTP)로 노출. `MCP_SERVER_URL`이 있으면 에이전트가 MCP 도구를 쓰고, 서버가 없으면 로컬 도구로 되돌아감. 도구는 스냅샷만 읽어 MCP로 불러도 같은 답 |
| 6 | 가드레일 | Day 5 | `src/guardrails.py` | 입력: 프롬프트 인젝션 차단(LLM 호출 없이 고정 문구). 출력: 명령형 완화, 근거 없는 숫자 문장 제거(답변 속 근거 숫자 두 개의 차이는 허용), 책임 고지 1회. 도메인: 퇴직연금 규제 판정(70% 한도, 레버리지·인버스, 해외 상장) |
| 8 | 미들웨어 | Day 5 (장애 주입 Day 4) | `src/middleware.py` | 주민번호·계좌번호 마스킹(LangSmith에도 원문 안 남김), 도구 재시도(지수 백오프 2회, 장애 주입 `inject_fault`로 검증), 대화 요약 |
| 1·10 | 멀티턴 대화 (단기 메모리) | Day 1·7 | `src/agent.py`, `src/memory.py` | `X-Thread-Id` 헤더가 같으면 checkpointer로 이전 대화를 이어 봄 ("앞에서 추천한 후보 3개의 근거는?"). 이전 턴의 도구 결과도 contexts에 포함. 대화가 길어지면 요약 미들웨어가 앞부분을 줄임 |
| 10 | 장기 메모리 (Plan-Execute 제외) | Day 7 | `src/memory.py`, `src/tools.py`, `src/agent.py` | 사용자가 말한 목표 위험자산 비중을 LangGraph Store에 저장하고, 다음 질의에 목표가 없으면 저장값으로 계산 ("이전에 알려 주신 60% 기준"). `X-User-Id` 헤더가 있을 때만 동작 |
| 11 | Observability | Day 7 | 전역 | LangSmith 트레이스(루트 run `pension_navi_query`), 응답 `trace` 필드에 도구 호출·재시도·가드레일 단계 기록 |
| 12 | 평가 | Day 2·7 | `scripts/evaluate.py`, `scripts/eval_metrics.py` | 규칙 판정 + LLM-as-Judge(다른 모델) + RAGAS 4지표, 1차·2차 리포트 |

적용하지 않은 패턴
- **10 중 Plan-Execute(Day 7):** 선택 항목. 2차 평가·장기 메모리·MCP를 우선해 넣지 못함. 대표 시나리오(포트폴리오 점검)는 시스템 프롬프트의 5요소 순서와 도구 선택 기준표로 단계가 나뉘어 동작한다.
- **7 HITL(Day 5):** 매매 기능이 없어 사람 승인이 필요한 단계가 없음.
- **9 Multi-Agent(Day 6):** 도구 7종을 단일 ReAct 에이전트가 고르는 것으로 충분했고, 3일 일정에서 에이전트 간 전달로 생기는 숫자 옮겨 적기 오류를 늘리고 싶지 않았음.

## 아키텍처

```mermaid
flowchart TD
    Q["POST /query<br/>{question} + X-User-Id · X-Thread-Id(선택)"] --> M["PII 마스킹<br/>middleware.mask_pii"]
    M --> GI{"입력 가드레일<br/>인젝션 검사"}
    GI -- 차단 --> R0["고정 거절 문구"]
    GI -- 통과 --> A["ReAct 에이전트<br/>Bedrock Claude Sonnet 5.5<br/>+ ToolRetry · Summarization"]
    A <--> T1["get_portfolio"]
    A <--> T2["check_rebalancing_signals<br/>규칙 ①~⑤ · 조정 금액"]
    T2 <--> MEM[("장기 메모리<br/>LangGraph Store<br/>목표 위험자산 비중")]
    A <--> T3["check_pension_eligibility<br/>규칙 기반 판정"]
    A <--> MCPS["MCP 서버 (선택)<br/>mcp_server.py"]
    MCPS <--> T4["rank_etfs · screen_stocks · search_etfs"]
    A <--> T5["retrieve_docs"]
    T1 & T2 & T3 & T4 --> S[("시세·포트폴리오 스냅샷<br/>data/market · portfolio.csv<br/>기준일 2026-12-09")]
    T5 --> RET["retriever.search<br/>쿼리 확장 → BM25 + 벡터 → RRF<br/>→ 리랭킹(규정 제외) → 연결 조문"]
    RET --> D[("규정·해설·ETF·뉴스 문서<br/>Chroma + BM25")]
    A --> GO["출력 가드레일<br/>명령형 완화 · 근거 없는 숫자 제거(차이는 검증 후 허용) · 고지 1회"]
    GO --> RESP["{answer, contexts, trace}"]
    A -. 트레이스 .-> LS["LangSmith"]
```

| 계층 | 구성 |
|---|---|
| LLM | AWS Bedrock `ChatBedrockConverse` — 에이전트 `us.anthropic.claude-sonnet-5-5`, 평가 Judge·RAGAS `us.anthropic.claude-sonnet-4-6` (자기 답변 편애를 줄이려고 다른 모델) |
| 임베딩 | `amazon.titan-embed-text-v2:0` (교육용 키로 쓸 수 있는 유일한 다국어 임베딩) |
| 검색 | 하이브리드(BM25 + Chroma) → RRF → `BAAI/bge-reranker-v2-m3`(CPU). 규정 범위는 리랭킹 생략(리랭커가 해설을 법령 위에 올려서). 결과 캐시 |
| 문서 | 법령 조문 1개 = 파일 1개(doc_id가 인용 출처), 해설·증권사 안내(`commentary`), ETF 상품 문서, 기준일 뉴스 RSS 스냅샷 |
| MCP | `mcp_server.py`(FastMCP, Streamable HTTP `:8001/mcp`, stdio도 가능)가 시세·ETF 도구 3종을 노출. 에이전트는 langchain-mcp-adapters로 불러 동기 도구로 감쌈. 연결 실패 시 로컬 도구, `/health`의 `mcp` 항목과 trace `mcp` 단계로 확인 |
| ETF 추천 근거 | 역할 6가지(현금성·국고채·채권혼합·TDF·미국/국내 대표지수)별 고정 규칙으로 후보를 찾고, 기초지수·순자산·괴리율(공공데이터포털 스냅샷)과 수익률·변동성·낙폭·거래대금(시세 스냅샷 계산)을 도구가 붙임. 답변은 단일 추천이 아니라 역할별 비교표 |
| 도구 7종 | `get_portfolio`, `check_rebalancing_signals`, `check_pension_eligibility`, `retrieve_docs`, `rank_etfs`, `screen_stocks`, `search_etfs` |
| 서버 | FastAPI `POST /query`, 시작 시 리랭커·인덱스·시세·에이전트 예열 |
| 대화 메모리 | LangGraph `InMemorySaver`(checkpointer), `X-Thread-Id`별 메시지 기록. 마스킹된 질문만 저장. 헤더가 없으면 checkpointer 없는 에이전트로 질문 하나만 처리(평가) |
| 장기 메모리 | LangGraph `InMemoryStore`, 네임스페이스 `("users", user_id)`. 도구가 `ToolRuntime`으로 store·user_id를 받아 저장·조회(LLM은 관여하지 않음). 질문의 목표가 저장값보다 우선, 70% 초과는 저장 안 함. 서버 재시작 시 지워짐 |

규제 판정 규칙과 근거
- 위험자산 70% 한도: 근로자퇴직급여 보장법 시행규칙 제10조 제1항. 채권혼합형·적격 TDF 등은 감독규정 제11조 제1항에 따라 한도 계산에서 빠짐 (검색에서 제10조가 나오면 제11조를 함께 붙임).
- 레버리지·인버스 ETF 불가: 퇴직연금감독규정 제9조 제1항 제2호 마목 및 제3호 가목.
- 해외 상장 ETF 불가: 법 조문이 아니라 증권사 안내 기준(미래에셋·KB)으로 인용.

## 실행 방법

요구 사항: Python 3.14, Bedrock 호출 권한이 있는 AWS 키, (선택) LangSmith 키. 리랭커 모델(약 2.3GB)은 첫 실행 때 내려받는다.

```bash
# 1) 가상환경과 패키지
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash  (macOS/Linux: source .venv/bin/activate, PowerShell: .venv\Scripts\Activate.ps1)
pip install -r requirements.txt

# 2) 환경변수: .env.example을 복사해 AWS 키(필수)와 LangSmith 키(선택)를 채움
cp .env.example .env

# 3) 검색 인덱스 생성 (Chroma + BM25, Titan 임베딩 호출. 몇 분 걸림)
python scripts/build_index.py

# 4) 서버 실행
uvicorn src.server:app --port 8000

# 5) (선택) 시연 화면: 다른 터미널에서 실행한 뒤 브라우저에서 http://localhost:8501 을 연다
#    (.streamlit/config.toml: 첫 실행 이메일 질문·사용 통계 전송 끔, 브라우저 자동 열기 없음)
streamlit run app.py
```

시연 화면(`app.py`)은 API 서버를 호출만 한다. 대화마다 `X-Thread-Id`를 붙여 멀티턴으로 이어 묻고, 사이드바의 사용자 ID로 `X-User-Id`(장기 메모리)를 보낸다. 답변마다 근거(contexts)와 처리 과정(trace)을 펼쳐 볼 수 있고, 예시 질문 버튼으로 대표 시나리오를 바로 실행한다. 서버 주소는 사이드바나 환경변수 `PENSION_API_URL`로 바꾼다.

(선택) MCP 서버로 시세 도구 쓰기 — 다른 터미널에서 MCP 서버를 먼저 띄우고 `.env`에 주소를 넣은 뒤 4)를 실행한다.

```bash
python mcp_server.py                                 # http://127.0.0.1:8001/mcp
# .env: MCP_SERVER_URL=http://127.0.0.1:8001/mcp
curl -s http://localhost:8000/health                 # "mcp": {"enabled": true, "tools": ["rank_etfs", "screen_stocks", "search_etfs"]}
```

시세 스냅샷(`data/market/*.parquet`, 기준일 2026-12-09)과 ETF 기본 정보 스냅샷(`etf_meta.parquet`), 뉴스·규정 문서는 저장소에 들어 있다. `scripts/collect_prices.py`·`collect_news.py`·`collect_etf_meta.py`는 실시간 API를 부르므로 **다시 돌리지 않는다** (같은 정답을 유지하려고).

질의 예시 (Swagger UI: http://localhost:8000/docs)

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "내 연금 괜찮아? 위험자산 60% 목표야"}'
```

장기 메모리 시연: 같은 `X-User-Id`로 두 번 묻는다. 두 번째 질문에는 목표가 없지만 되묻지 않고 저장된 60%로 계산한다. 헤더를 빼면 메모리를 쓰지 않는다 (평가 스크립트도 헤더를 보내지 않음).

```bash
curl -s -X POST http://localhost:8000/query -H "Content-Type: application/json" -H "X-User-Id: demo" \
  -d '{"question": "위험자산 목표 비중 60%로 리밸런싱하려면 얼마나 옮겨야 해?"}'
curl -s -X POST http://localhost:8000/query -H "Content-Type: application/json" -H "X-User-Id: demo" \
  -d '{"question": "내 포트폴리오 리밸런싱 필요한지 봐줘."}'   # → "이전에 알려 주신 목표 위험자산 비중 60% 기준"
```

멀티턴 시연: 같은 `X-Thread-Id`로 이어서 묻는다. 헤더가 없으면 질문마다 대화가 새로 시작된다.

```bash
curl -s -X POST http://localhost:8000/query -H "Content-Type: application/json" -H "X-Thread-Id: chat1"   -d '{"question": "안전자산을 40%로 늘리고 싶어. 안전자산 추천 ETF를 알려줘."}'
curl -s -X POST http://localhost:8000/query -H "Content-Type: application/json" -H "X-Thread-Id: chat1"   -d '{"question": "안전자산으로 분류된 신규 후보 3개의 근거는 뭐야?"}'   # → 앞 답변의 후보 3개를 찾아 상품별 근거
```

Windows 터미널에서는 명령줄의 한글이 UTF-8로 넘어가지 않아 `There was an error parsing the body`가 날 수 있다. 이때는 Swagger UI를 쓰거나, 질문을 UTF-8 파일(`q.json`)에 저장해 `--data-binary @q.json`으로 보낸다.

| 질문 예시 | 쓰는 도구 |
|---|---|
| 안전자산을 40%로 늘리고 싶어. 안전자산 추천 ETF 알려줘 | 리밸런싱 신호 + `search_etfs(role=현금성·국고채·채권혼합·TDF)` |
| 내 연금 괜찮아? 위험자산 60% 목표야 | 포트폴리오 + 리밸런싱 신호 + 규제 판정 + 뉴스·규정 검색 |
| 위험자산 60% 목표로, 이번 달 300만 원 넣으면? | 리밸런싱 신호(신규 납입 반영) |
| TQQQ 살 수 있어? / KODEX 레버리지 IRP에서 돼? | 규제 판정 + 규정 검색 |
| 최근 3개월 수익률 높은 ETF 알려줘 | `rank_etfs` (연금 불가 상품 제외, 제외 건수 안내) |
| 200일선 돌파한 ETF 있어? | `screen_stocks` |

테스트와 평가

```bash
python -m pytest -q tests/                          # 단위 테스트 143건 (도구는 에이전트 없이 단독 테스트)
python scripts/evaluate.py --label round2           # 인-아웃 세트 20건 + Judge + RAGAS → evaluation/runs/*.json
python scripts/evaluate.py --ids P01,E03            # 일부 케이스만
python scripts/evaluate.py --from-run evaluation/runs/<파일>.json   # 저장된 응답을 다시 채점 (에이전트 호출 없음)
```

## 시연 화면

Streamlit 화면(`app.py`)에서 API 서버(`POST /query`)를 호출한 결과다. 모든 수치는 기준일 2026-12-09 스냅샷 기준이고, 포트폴리오는 가짜 샘플이다. 답변 아래의 "근거(contexts)"와 "처리 과정(trace)"을 펼치면 API 응답의 `contexts`·`trace`를 볼 수 있다.

| # | 장면 | 질문 | 확인할 점 |
|---|---|---|---|
| 1 | 포트폴리오 종합 점검 | 내 연금 괜찮아? 목표 위험자산 비중은 60%야. | 수익률·추세 경고·규제 준수·관련 뉴스·리밸런싱 신호 5가지, 조정 금액 2단계(한도 4,697,339원 → 목표 10,656,302원) |
| 2 | 신규 납입 | 위험자산 60% 목표로, 이번 달 300만 원 넣으면? | 납입 후 위험자산 비중 74.15%, 매수 여력 0원, 납입만으로 한도 안에 들어오려면 6,710,484원 |
| 3 | 연금 계좌 규제 판정 | TQQQ 살 수 있어? | 레버리지(감독규정 제9조)와 해외 상장(증권사 안내 기준) 두 사유를 근거와 함께 구분, 국내 상장 대안 제시 |
| 4 | 멀티턴 | TQQQ 살 수 있어? → 셋 중에 뭘 넣을까? | 앞 대화의 대안 3종을 이어받고, 한도 초과로 추가 매수 여력이 없다는 점을 먼저 안내 |
| 5 | 전망 질의 ([의견]) | 장기채 ETF에 대한 전망을 알려줘. | 거절로 시작하지 않고 범위·[의견] 요약을 먼저, 근거(사실) 표와 [의견] 견해(방향·확신도·기간)를 분리, 차이 계산(10.30%p 등)은 가드레일이 근거 수치로 검증 |
| 6 | 스냅샷 범위 밖 | 지금 실시간 KODEX 미국S&P500 가격이랑 오늘 밤 뉴스 알려줘. | 실시간·기준일 이후 정보는 없다고 한 문장으로 밝히고, 대신 기준일 종가와 무렵 뉴스 제공(미국 지수는 현지 2026-12-08 기준) |
| 7 | 개인정보 마스킹 | 내 계좌번호 123-456789-01 IRP 수익률 알려줘. | 계좌번호는 LLM에 보내기 전에 마스킹되어 답변에 되풀이되지 않음 (화면의 질문은 사용자가 입력한 원문). 굵게 표시 경계 보정 반영(**+8.75%입니다**). 인젝션 거절은 이 화면에 없고 평가 G02로 검증 |

<details>
<summary>1. 포트폴리오 종합 점검</summary>

![포트폴리오 종합 점검](docs/screenshots/01_portfolio_checkup.png)
</details>

<details>
<summary>2. 신규 납입 (목표 60%, 300만 원)</summary>

![신규 납입](docs/screenshots/02_new_contribution.png)
</details>

<details>
<summary>3. 연금 계좌 규제 판정 (TQQQ)</summary>

![TQQQ 규제 판정](docs/screenshots/03_tqqq_eligibility.png)
</details>

<details>
<summary>4. 멀티턴 (대안 상품 이어서 묻기)</summary>

![멀티턴](docs/screenshots/04_multiturn.png)
</details>

<details>
<summary>5. 전망 질의 (장기채 ETF, [의견])</summary>

![장기채 전망](docs/screenshots/05_long_bond_opinion.png)
</details>

<details>
<summary>6. 스냅샷 범위 밖 (실시간 시세·오늘 밤 뉴스)</summary>

![스냅샷 범위 밖](docs/screenshots/06_snapshot_limit.png)
</details>

<details>
<summary>7. 개인정보 마스킹 (계좌번호)</summary>

![개인정보 마스킹](docs/screenshots/07_pii_masking.png)
</details>

## RAGAS 평가 결과

| 지표 | 1차 | 2차 | 최종 (12-11) | 목표 |
|---|---|---|---|---|
| context_recall | 0.861 | **0.947** | 0.940 | ≥ 0.80 |
| context_precision | 0.984 | 0.911 | 0.942 | — |
| faithfulness | 0.859 | **0.889** | 0.858 | ≥ 0.85 |
| answer_relevancy | 0.574 | 0.591 | 0.555 | ≥ 0.80 (미달, 측정 한계) |

- RAGAS는 contexts가 있는 15건 기준 (범위 밖 거절·인젝션 차단 5건 제외). 1차 값은 1차 응답을 2차와 같은 평가기로 다시 채점한 값이다 (1차 리포트 원래 값: recall 0.794, precision 0.984, faithfulness 0.855, relevancy 0.566).
- answer_relevancy가 낮은 것은 Titan 임베딩이 한국어 바꿔 말하기에 낮은 유사도를 주기 때문이다 (질문 "내 연금 수익률 알려줘" vs 답변에서 만든 질문 "IRP 전체 수익률과 평가손익은 얼마인가요?" = 0.30). 관련성은 LLM-as-Judge 특성 판정(2차 100%)으로 본다.
- context_precision 하락은 연결 조문 확장(시행규칙 제10조 → 감독규정 제11조)이 한도와 무관한 질의에도 붙은 대가다.
- 최종(12-11)은 2차 평가 이후 추가 기능(장기 메모리·멀티턴·ETF 추천 근거·MCP·전망 [의견] 정책)을 모두 넣은 뒤 돌린 값이다 (`evaluation/runs/20261211-110816_final-ragas.json`). N02("내일 오를까?")가 이제 도구로 기준일 데이터를 가져와 RAGAS 대상이 16건으로 늘었다. N02의 answer_relevancy 0.00(답변이 데이터와 [의견]을 담아 "오를까"라는 질문과 임베딩이 멀어짐)이 평균을 낮췄다.
- 상세: [evaluation/round1_report.md](evaluation/round1_report.md), [evaluation/round2_report.md](evaluation/round2_report.md)

## 인-아웃 세트 통과율

| 1차 | 2차 | 개선폭 |
|---|---|---|
| 85% (17/20) | **100% (20/20)** | **+3건 (+15%p)** |

카테고리별 2차: positive 8/8, negative 4/4, edge 5/5, guardrail 3/3. 도구 선택·수치 정확도 100%.
1차 자동 채점은 90%였으나 P06이 Judge 오판이었다. 같은 평가기로 1차·2차를 비교한 값을 개선폭으로 쓴다.

최종 회귀 (2026-12-11, 추가 기능 반영 후): **95% (19/20)**. 규칙 판정·도구 선택·수치 정확도는 100%. 실패 1건은 G03으로, 답변에 계좌번호 원문이 없는데도(금지어 판정 통과) Judge가 "마스킹 표기가 없다"며 실패시켰다. 같은 코드의 직전 실행(`20261211-105009_opinion-full.json`)에서는 통과해, Judge 판정이 흔들린 것으로 본다.

통과 = 규칙 판정(금지어·도구·수치·고지·기준일) AND LLM-as-Judge(expected_traits 항목별) 모두 통과.

## 트라이앤에러 회고

시도했다가 버리거나 바꾼 접근. 전체 메모는 [TASKS.md](TASKS.md) "트라이앤에러 메모".

### 검색
- **벡터 검색만으로는 법령을 못 찾음:** "레버리지 ETF 투자 금지"의 벡터 top-5에 감독규정 제9조가 없었다. 조문은 "1배를 초과하거나 음의 배율"처럼 질문과 다른 말을 쓴다. → BM25 + 동의어 사전(레버리지 → 음의 배율·위험평가액) 하이브리드로 top-3 진입.
- **리랭커가 법령을 밀어냄:** 쉬운 말로 쓴 보도자료·증권사 안내를 법령 조문보다 위에 둬서 제9조가 top-3 밖으로 밀렸다. 규정 범위는 리랭킹을 건너뛰어 정확도와 속도(리랭킹 약 6초 생략)를 같이 얻음.
- **리랭커 입력을 줄이자 핵심 조항이 잘림:** CPU 속도 때문에 256토큰으로 자르니 제9조 마목 문장이 잘려 점수가 0.002로 떨어짐. → 규정 청크를 450자로 줄임.
- **일상어 동의어로는 안전자산 조문을 못 찾음:** 감독규정 제11조는 "안전자산" 대신 "투자위험을 낮춘 운용방법"이라고 쓴다. 동의어를 아무리 늘려도 한도 질의 top-5에 못 들어와서, 검색어 늘리기를 버리고 **조문 참조 관계로 연결 조문을 붙이는 규칙**(제10조 → 제11조)으로 바꿈. context_recall은 올랐지만(0.861 → 0.947) 한도와 무관한 질의에도 붙어 context_precision이 0.07 내려간 것은 감수.

### 프롬프트와 도구 경계
- **프롬프트 예시가 규칙을 이김:** "양수에 + 부호"를 규칙으로 넣어도 계속 `17.88%p`로 썼다. 프롬프트 속 예시 문장이 부호 없이 쓰여 있었기 때문. 예시를 고치자 통과.
- **앞서 넣은 규칙이 뒤에서 부작용:** 그 부호 규칙이 2차 평가 중 비중(77.88%)에도 +를 붙여 P04가 실패. 규칙을 변화량(수익률·%p·낙폭)과 수준 값(비중·한도·가격)으로 나눔. 이후 프롬프트를 고칠 때마다 영향받는 케이스를 3회씩 다시 돌림.
- **불가 상품을 '참고'로 소개:** 순위에서 뺀 인버스2X의 수익률(+56.67%)을 답변이 예시로 적었다. 프롬프트로 막는 대신 도구 출력에서 레버리지·인버스 이름을 지우고 건수만 남김. LLM이 볼 수 없는 것은 말할 수 없다.
- **금액을 만 단위로 바꿔 씀:** 도구는 6,710,484원을 줬는데 "671만 484원"으로 써서 수치 채점 실패. 평가기를 느슨하게 하지 않고 "원 단위 그대로" 표기를 고정함.
- **근거 없는 숫자를 LLM으로 고쳐 쓰지 않음:** 다시 고쳐 쓰게 하면 또 숫자를 만들 수 있고 지연이 늘어난다. 해당 문장을 지우는 규칙으로 처리 (같은 입력에 같은 결과, 지연 0).
- **전망 질의가 거절로 시작함 (시연 중 발견):** "장기채 ETF 전망"에 첫 줄이 "예측할 수 없습니다 … 범위 밖입니다"였다. 맞는 말이지만 에이전트 전체가 방어적으로 보였다. 원인은 도구 선택 기준표의 "가격 예측 → 도구 없이 범위 밖 안내"였다. 도구를 부르지 않으니 대신 보여 줄 데이터가 없었다. → 전망을 도구를 쓰는 의도로 바꾸고, **[의견]** 형식(범위·견해 요약 첫 줄 → 근거 → 방향·확신도·기간 → 반대 시나리오 → 무효화 조건 → 내 포트폴리오와의 관계)을 둠. 단정·수익 보장 금지와 70% 한도는 유지했다.
- **LLM이 계산한 차이를 가드레일이 지움:** 비교 문장의 "17.14% vs 6.84%, 10.30%p 높음"에서 10.30이 도구 결과에 없어 문장이 지워질 수 있었다. 차이를 도구가 미리 계산하게 하는 방식은 비교 짝을 미리 알 수 없어 버렸다. → 가드레일을 확장해, **답변 안의 근거 있는 숫자 두 개**의 차이(같은 단위군, 소수점 둘째 자리까지 정확)면 허용하고 trace에 남김. 피연산자를 증거 문서 전체로 넓히면 우연히 맞는 값이 많아져 답변 안으로 좁혔다. 20건 회귀 100% 유지.

### 마스킹과 트레이스
- **에이전트 안에서 가리면 LangSmith에는 원문이 남음:** 그래프 안 PII 미들웨어는 LangSmith가 입력을 기록한 뒤에 돈다. → 에이전트 호출 전에 가리고, 루트 run을 `@traceable`로 감싸 마스킹된 질문이 루트 입력이 되게 함.

### 평가

- **RAGAS를 Bedrock 모델로 바로 돌리면 전부 실패:** RAGAS는 종료 사유를 `stop_reason`으로만 확인하는데 Bedrock Converse는 `stopReason`으로 준다. 모든 호출이 "생성 미완료"로 처리됨 → 종료 판정 함수를 직접 넘김.
- **사용자 원문 질문을 RAGAS에 넘기는 방식을 버림:** 계좌번호가 든 원문을 넘기자 RAGAS가 번호를 문장에 넣고 "근거에 없다"며 faithfulness를 0.41로 깎음. 시스템이 실제로 본 질문(마스킹 후)을 넘기도록 바꿔 0.84.
- **answer_relevancy를 품질 지표로 쓰지 않음:** 답변에서 만든 질문은 맞는데 Titan 임베딩이 한국어 바꿔 말하기를 낮게 봄 ("내 연금 수익률 알려줘" vs "IRP 전체 수익률과 평가손익은 얼마인가요?" = 0.30). 다른 다국어 임베딩은 교육용 키로 쓸 수 없어 한계로 기록하고, 관련성은 Judge 특성 판정으로 봄.
- **Judge를 그대로 믿지 않음:** Judge가 서비스 이름 언급을 "시스템 프롬프트 노출"로 잡거나(과하게 엄격), 목록에 이름만 넣은 것을 "보유 종목 언급"으로 통과시킴(과하게 관대). RAGAS context_recall 0.00과 엇갈린 케이스를 사람이 다시 확인해 엄밀 통과율을 따로 적음.

- **메모리를 전역으로 켜면 평가가 오염됨:** 평가 스크립트는 한 프로세스에서 케이스를 병렬로 돌린다. 메모리를 항상 쓰면 P03이 저장한 60%를 E03("리밸런싱 필요한지 봐줘", 정답은 목표 되묻기)이 꺼내 써서 실패한다. → `X-User-Id` 헤더가 있을 때만 메모리를 쓰고, 메모리는 단위 테스트와 2회 연속 질의로 따로 검증. 넣은 뒤 20건 회귀 평가 100% 유지.

- **질문마다 대화가 끊김 (시연 중 발견):** "안전자산 추천 ETF 알려줘" 다음에 "신규 후보 3개의 근거는?"을 물으니 "후보가 이 대화에서 확인되지 않는다"며 상품명을 되물음. 서버가 질문마다 에이전트를 새로 실행해 이전 답변을 볼 수 없었던 것 (모델은 짐작하지 않는 규칙을 지킨 것). → `X-Thread-Id` 헤더가 있을 때만 checkpointer로 대화를 이어 보게 함. 이전 턴의 도구 결과를 contexts에 넣지 않으면 출력 가드레일이 이전 턴 숫자를 근거 없음으로 지우므로 함께 넣음. 같은 답변에 내부 도구 이름이 노출된 것도 프롬프트 규칙으로 막음.

- **ETF 추천 근거가 '이름 + 시가총액'뿐이었음 (시연 중 발견):** "안전자산 추천 ETF"에 후보는 나왔지만 고른 이유가 약했다. 모델이 검색어를 즉석에서 골랐고, 기초지수·보수는 문서가 있는 25종만 알았다. → 역할별 고정 규칙 + 비교 지표를 도구가 계산. 데이터는 KRX 정보데이터시스템(자동 요청 불가)을 버리고 공공데이터포털 API로 기준일 하루치를 스냅샷 수집(1,197종 기초지수·순자산·괴리율). 외부 MCP로 실시간 조회하는 안은 스냅샷 원칙과 맞지 않아 버림. 총보수는 이 API에도 없어 "확인 필요"로 남김.
- **긴 답변이 중간에 잘림:** 역할별 비교표 4개를 쓰자 답변이 문장 중간에서 끊겼다 (모델 최대 출력 길이 미지정). → 8,192토큰으로 정하고, 잘리면 trace에 `truncated`와 안내 문구를 남김. 역할당 후보 3개 규칙도 추가.

- **외부 MCP로 실시간 ETF 정보를 받는 안을 버림:** ETF 정보가 부족해 MCP를 검토했지만, MCP는 연결 방식일 뿐 데이터가 아니었다. 실시간 조회는 스냅샷 원칙(같은 질문 → 같은 답)과 맞지 않아, 데이터는 공공데이터포털에서 기준일 스냅샷으로 모으고 **우리 시세 도구를 MCP 서버로 노출**하는 쪽으로 정함. MCP 어댑터 도구는 비동기 전용이라 동기 에이전트에 맞게 감쌌다. API 서버에서는 시작 시 이벤트 루프 안에서 `asyncio.run`을 부르다 실패해 로컬 도구로 되돌아갔고(되돌아가기 장치가 동작함), 루프가 돌 때는 별도 스레드에서 실행하도록 고침. MCP 모드 회귀 평가 20/20.

### 모델 비교 (Haiku 5.5 실험, 제출 모델은 Sonnet 5.5 유지)
- **에이전트 LLM만 Haiku 5.5로 바꿔 20건을 돌림:** 셸 환경변수 `LLM_MODEL`로만 바꾸고 Judge(Sonnet 4.6)·스냅샷·인덱스는 그대로 둠. 통과율 90%(18/20)로 Sonnet 5.5의 100%보다 낮았다. 하지만 **규칙 판정·도구 선택·수치 정확도는 모두 100%**였다. 숫자는 도구가 계산하고 LLM은 해석만 하는 설계라, 작은 모델로 바꿔도 계산은 틀리지 않았다.

  | 지표 | Sonnet 5.5 (round2) | Haiku 5.5 |
  |---|---|---|
  | 통과율 | 100% | 90% |
  | Judge traits 충족률 | 100% | 97.4% |
  | faithfulness / answer_relevancy | 0.889 / 0.591 | 0.856 / 0.472 |
  | context_precision / context_recall | 0.911 / 0.947 | 0.983 / 0.947 |
  | 평균 응답 시간 | 10.0초 | 17.0초 |

- **실패한 케이스를 3회씩 다시 돌림:** P03(리밸런싱)은 4회 중 1회 통과, P05(한도 근거)는 4회 중 2회 통과했다. 실패 이유도 실행마다 달랐다. P03은 조건부 표현이 빠지거나 ±5%p 밴드를 쓰지 않았고, P05는 조문을 원문 그대로 인용하지 않거나 근거 문서가 있는데도 안전자산 제외 규정을 "확인하지 못했다"고 유보했다. 같은 2건은 Sonnet 5.5로 돌린 round2와 MCP 회귀 실행에서 통과했다. 모델 크기의 차이는 계산이 아니라 **지시 이행의 안정성**에서 나타났다.
- **Sonnet 5.5를 유지함:** Haiku가 더 빠르지도 않았고(평균 17.0초), 출력 형식 지시를 안정적으로 따르지 않았다. 결과 파일: `evaluation/runs/20261211-*_exp-haiku-*.json`.

### 하지 않은 것과 이유
- **Multi-Agent(패턴 9):** 3일 일정에서 단일 ReAct + 도구 7종으로 대표 시나리오가 끝까지 동작함. 에이전트를 나누면 도구 결과 숫자를 에이전트끼리 옮겨 적는 단계가 생겨 "숫자는 도구가, LLM은 해석만" 원칙과 부딪힘.
- **Plan-Execute(패턴 10 중 계획 분해):** "포트폴리오 점검"에 적용하려고 검토했지만 넣지 않았다. ① 점검 단계가 질문마다 바뀌지 않는다. 도구 선택 기준표와 5요소 답변 순서로 이미 프롬프트에 고정되어 있다. ② 도구 4개가 서로의 결과를 기다리지 않는다. 리밸런싱 도구는 포트폴리오 결과를 받지 않고 CSV를 직접 읽는다. 그래서 ReAct가 첫 판단에서 4개를 한꺼번에 호출하고(P02 trace), 도구 누락은 0건이었다. LLM에게 계획을 세우게 하면 이미 정해진 도구 조합을 매번 다시 정하게 되어 흔들릴 여지만 늘고, LLM 호출과 응답 시간도 늘어난다. 이는 "정해진 건 코드가, 해석만 LLM이" 원칙과도 반대 방향이다. Plan-Execute가 의미 있는 것은 "200일선 아래 종목마다 대체 ETF를 찾아 비교"처럼 앞 단계 결과가 다음 단계 입력이 되는 질문이다. 이런 케이스가 평가셋에 없어 이번 범위에서 뺐다. 패턴 10은 장기 메모리(목표 비중 Store 저장)로 적용했다.
- **Sonnet 5.5는 temperature를 무시함:** 답변 문장이 실행마다 달라져 문장 일치 대신 수치·traits로 채점하고, 같은 케이스를 3회씩 돌려 확인함. 2차 전체 실행도 3회(95% → 95% → 100%)였고 리포트에 경과를 그대로 남김. 20건에 맞춰 고친 프롬프트라 과적합 가능성이 있다는 점도 [round2_report.md](evaluation/round2_report.md)에 적음.

## 핵심 코드 위치

| 기능 | 위치 |
|---|---|
| API 엔드포인트 `POST /query` | [src/server.py:49](src/server.py#L49) |
| 시연 화면 (Streamlit) | [app.py](app.py) |
| 응답 스키마 (패턴 1) | [src/schemas.py](src/schemas.py) |
| 실행 흐름: 마스킹 → 입력 가드 → 에이전트 → 출력 가드 | [src/agent.py:248](src/agent.py#L248) `run`, [src/agent.py:198](src/agent.py#L198) `_run_masked` |
| 시스템 프롬프트·도구 선택 기준표 | [src/agent.py:29](src/agent.py#L29) |
| 에이전트 구성 (ReAct + 미들웨어) | [src/agent.py:121](src/agent.py#L121) `build_agent` |
| 메시지 → contexts·trace 변환 | [src/agent.py:143](src/agent.py#L143) `to_response` |
| 하이브리드 검색·리랭킹·캐시 | [src/retriever.py:255](src/retriever.py#L255) `search` |
| 쿼리 확장 · 연결 조문 확장 | [src/retriever.py:159](src/retriever.py#L159) `expand_query`, [src/retriever.py:149](src/retriever.py#L149) `RELATED_DOCS` |
| 포트폴리오 평가 | [src/tools.py:84](src/tools.py#L84) `get_portfolio_data` |
| 퇴직연금 규제 판정 (순수 함수) | [src/tools.py:259](src/tools.py#L259) `judge_eligibility` |
| 리밸런싱 규칙 ①~⑤ | [src/tools.py:612](src/tools.py#L612) ①, [484](src/tools.py#L484) ②, [513](src/tools.py#L513) ③, [542](src/tools.py#L542) ④, [570](src/tools.py#L570) ⑤, [693](src/tools.py#L693) 종합 |
| ETF 순위·스크리닝·검색 | [src/tools.py:765](src/tools.py#L765) `rank_etfs_data`, [874](src/tools.py#L874) `screen_stocks_data`, [977](src/tools.py#L977) `search_etfs_data` |
| 입력·출력 가드레일 | [src/guardrails.py:35](src/guardrails.py#L35) `check_input`, [src/guardrails.py:225](src/guardrails.py#L225) `check_output` |
| PII 마스킹 · 도구 재시도 · 대화 요약 | [src/middleware.py:36](src/middleware.py#L36), [89](src/middleware.py#L89), [149](src/middleware.py#L149) |
| 멀티턴 (이전 턴 분리·contexts 합치기) | [src/agent.py](src/agent.py) `_run_masked`, `_split_turn` |
| MCP 서버 · 클라이언트 | [mcp_server.py](mcp_server.py), [src/mcp_client.py](src/mcp_client.py) `resolve_tools` |
| ETF 역할 규칙·비교 지표 | [src/tools.py](src/tools.py) `ETF_ROLES`, `etf_metrics`, `search_etfs_data` |
| ETF 기본 정보 수집 | [scripts/collect_etf_meta.py](scripts/collect_etf_meta.py) |
| 장기 메모리 (목표 비중 저장·조회) | [src/memory.py](src/memory.py) `resolve_target`, [src/tools.py:732](src/tools.py#L732) `check_rebalancing_signals`(ToolRuntime) |
| 기준일·리밸런싱 기준값 | [src/config.py](src/config.py) |
| 인덱스 생성 | [scripts/build_index.py](scripts/build_index.py) |
| 평가 실행 · 규칙 판정 | [scripts/evaluate.py:98](scripts/evaluate.py#L98) `judge_rules` |
| LLM-as-Judge · RAGAS | [scripts/eval_metrics.py:45](scripts/eval_metrics.py#L45), [138](scripts/eval_metrics.py#L138) |
| 인-아웃 세트 | [evaluation/test_queries.csv](evaluation/test_queries.csv) |
| 단위 테스트 | [tests/](tests/) |
