---
title: 연금 내비
emoji: 💼
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: 퇴직연금(DC·IRP) ETF 점검 Agentic RAG 데모
---

<!-- 이 파일은 Hugging Face Space에 README.md라는 이름으로 올린다 (DEPLOY.md 4·6단계).
     GitHub 저장소의 README.md와는 별개다. 위 front-matter는 Space 설정이므로 지우지 않는다. -->

# 연금 내비 · 퇴직연금 Agentic RAG 어시스턴트

> 내 퇴직금! 잘 있니? — DC형·IRP 퇴직연금을 ETF로 직접 굴리는 사람이 "내 연금 지금 괜찮나, 뭘 살 수 있나"를 질문 하나로 확인하는 에이전트.

삼성SDS AX 미니 프로젝트 시연용 화면입니다.

- **비밀번호:** 화면을 열려면 비밀번호가 필요합니다. 비밀번호는 별도로 전달합니다.
- **데이터 기준일:** 2026-12-09 스냅샷입니다 (미국 지수는 현지 2026-12-08 종가). 실시간 시세와 기준일 이후 뉴스는 답하지 않습니다.
- **포트폴리오:** 점검 기능을 보여 주려고 문제를 일부러 심은 가짜 샘플입니다. 실제 계좌 정보가 아닙니다.
- **투자 권유가 아닙니다:** 답변은 규칙과 수치로 상태를 설명할 뿐, 매매를 권하지 않습니다.

## 해 볼 만한 질문

- `TQQQ 살 수 있어?`: 연금 계좌 매수 가능 여부와 근거 조항
- `내 연금 괜찮아? 목표 위험자산 비중은 60%야.`: 수익률·추세·규제·뉴스·리밸런싱 신호를 한 번에 점검
- `위험자산 60% 목표로, 이번 달 300만 원 넣으면?`: 신규 납입금 배분 계산

## 구성

- 화면: Streamlit (이 Space에서 외부로 열린 유일한 포트)
- API: FastAPI `POST /query` (컨테이너 안에서만 열림)
- 에이전트: LangGraph ReAct + 도구 7종, LLM은 AWS Bedrock
- 검색: BM25 + 벡터(Chroma) 하이브리드, `bge-reranker-v2-m3` 리랭킹

코드, 평가 리포트(RAGAS), 설계 문서: https://github.com/wonderaeri/mini-pjt_changaeri
