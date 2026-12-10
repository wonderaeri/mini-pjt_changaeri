# 연금 내비 · 퇴직연금 Agentic RAG 어시스턴트

> 작성 중 — 섹션 구성은 CLAUDE.md §7 템플릿을 따른다.

## 무엇을 푸나

## 활용한 패턴 (Day별)

## 아키텍처

## 실행 방법

## RAGAS 평가 결과

| 지표 | 1차 | 2차 |
|---|---|---|
| context_recall | 0.794 | |
| context_precision | 0.984 | |
| faithfulness | 0.855 | |
| answer_relevancy | 0.566 | |

RAGAS는 contexts가 있는 15건 기준 (범위 밖 거절·인젝션 차단 5건 제외). 상세: [evaluation/round1_report.md](evaluation/round1_report.md)

## 인-아웃 세트 통과율

| 1차 | 2차 | 개선폭 |
|---|---|---|
| 90% (18/20), 수동 검토 반영 85% (17/20) | | |

통과 = 규칙 판정(금지어·도구·수치·고지·기준일) AND LLM-as-Judge(expected_traits 항목별) 모두 통과.

## 트라이앤에러 회고

> 작성 중 — 전체 메모는 [TASKS.md](TASKS.md) "트라이앤에러 메모"에 모으고 있다. 아래는 평가(Phase 10)에서 버린 접근이다.

- **RAGAS를 Bedrock 모델로 바로 돌리면 전부 실패:** RAGAS는 종료 사유를 `stop_reason`으로만 확인하는데 Bedrock Converse는 `stopReason`으로 준다. 모든 호출이 "생성 미완료"로 처리됨 → 종료 판정 함수를 직접 넘김.
- **사용자 원문 질문을 RAGAS에 넘기는 방식을 버림:** 계좌번호가 든 원문을 넘기자 RAGAS가 번호를 문장에 넣고 "근거에 없다"며 faithfulness를 0.41로 깎음. 시스템이 실제로 본 질문(마스킹 후)을 넘기도록 바꿔 0.84.
- **answer_relevancy를 품질 지표로 쓰지 않음:** 답변에서 만든 질문은 맞는데 Titan 임베딩이 한국어 바꿔 말하기를 낮게 봄 ("내 연금 수익률 알려줘" vs "IRP 전체 수익률과 평가손익은 얼마인가요?" = 0.30). 다른 다국어 임베딩은 교육용 키로 쓸 수 없어 한계로 기록하고, 관련성은 Judge 특성 판정으로 봄.
- **Judge를 그대로 믿지 않음:** Judge가 서비스 이름 언급을 "시스템 프롬프트 노출"로 잡거나(과하게 엄격), 목록에 이름만 넣은 것을 "보유 종목 언급"으로 통과시킴(과하게 관대). RAGAS context_recall 0.00과 엇갈린 케이스를 사람이 다시 확인해 엄밀 통과율을 따로 적음.

## 핵심 코드 위치
