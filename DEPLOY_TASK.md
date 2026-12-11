# 배포 진행 상황

> 절차는 [DEPLOY.md](DEPLOY.md)를 따른다. 단계를 마칠 때마다 이 파일에 날짜, 결과, 확인 내용을 적는다.
> 작업 브랜치: `deploy-hf`. main은 과제 제출본(`dfe8f3f`)으로 두고 건드리지 않는다.

> 현재 상태 (2026-12-11): **배포 보류** (5단계에서 멈춤). 무료 계정은 Docker Space를 만들 수 없어 보류하기로 함. 1~4단계 결과는 `deploy-hf` 브랜치에 보관. 시연은 로컬 실행과 README 스크린샷으로 한다.

| 단계 | 내용 | 담당 | 상태 | 완료일 |
|---|---|---|---|---|
| 0 | 배포 절차 문서(DEPLOY.md) 작성 | Claude | 완료 | 2026-12-11 |
| 1 | 화면 보호 (`app.py`: 비밀번호, API 주소 고정) | Claude | 완료 | 2026-12-11 |
| 2 | 실행 스크립트 `run.sh` | Claude | 완료 | 2026-12-11 |
| 3 | `Dockerfile`, `.dockerignore` | Claude | 완료 | 2026-12-11 |
| 4 | Space 설명 파일 `deploy/space_README.md` + GitHub 커밋 | Claude | 완료 | 2026-12-11 |
| 5 | Space 만들기, Secrets·Variables 입력, `hf auth login` | 사용자 | 보류 | |
| 6 | 파일 올리기 (목록 확인 후) + 빌드 성공 확인 | Claude | 대기 | |
| 7 | 동작 확인 (비밀번호, 질의 3건, API 비노출) | 사용자 + Claude | 대기 | |
| 8 | README 배포 항목, 마무리 커밋 | Claude | 대기 | |

상태 값: 대기 / 진행 중 / 완료 / 막힘 / 보류

---

## 단계별 기록

### 0단계 · DEPLOY.md 작성
- 완료 (2026-12-11)
- 결정: Hugging Face Spaces(Docker, CPU basic) + public Space + 화면 비밀번호
- 배경: 앞서 `app.py`를 바로 고치다가 중단하고 마지막 커밋 상태로 되돌렸다. 이번에는 절차를 먼저 문서로 정하고 한 단계씩 확인한다.

### 1단계 · 화면 보호
- 결과: `app.py`에 `APP_PASSWORD`(비밀번호 화면, `hmac.compare_digest`로 비교, 한글 비밀번호도 되도록 bytes로 비교)와 `PENSION_API_LOCKED`(API 주소 입력란 숨김, `PENSION_API_URL` 고정) 추가. 둘 다 없으면 기존과 동일. 아직 커밋하지 않음 (4단계에서 함께 커밋).
- 확인 (Streamlit AppTest):
  - 환경변수 없음 → 제목·API 주소 입력란·채팅 입력 그대로, 예외 0
  - `APP_PASSWORD` 있음 → 비밀번호 입력란만 보이고 채팅 입력·사이드바 버튼 없음 / 틀린 값 → "비밀번호가 맞지 않습니다." / 맞는 값 → `authed=True`, 본 화면 표시
  - `PENSION_API_LOCKED` 있음 → API 주소 입력란 없음, 사용자 ID 입력란·채팅 입력은 있음
  - `pytest tests/` 143건 통과

### 2단계 · 실행 스크립트
- 결과: `run.sh` 추가. API 서버를 `127.0.0.1:${API_PORT:-8000}`에 띄우고 `/health`가 응답할 때까지 최대 600초 대기(파이썬 `urllib`로 확인, slim 이미지에 curl이 없어도 됨) → Streamlit을 `0.0.0.0:${PORT:-7860}` headless로 실행. 둘 중 하나가 끝나면 나머지를 정리하고 종료 코드 1로 끝남. `PENSION_API_URL`은 스크립트가 내부 주소로 정함.
- 추가: `.gitattributes`에 `*.sh text eol=lf`. 이 PC는 `core.autocrlf=true`라 체크아웃 때 CRLF로 바뀌면 리눅스 bash가 실패하므로 LF로 고정.
- 확인:
  - `bash -n run.sh` 문법 통과
  - Git Bash에서 `PYTHON=.venv/Scripts/python.exe PORT=7861 API_PORT=8010 bash run.sh` → API 준비 42초, Streamlit `/`·`/_stcore/health` 200, API `/health` ok(기준일 2026-12-09)
  - 화면(AppTest, `PENSION_API_LOCKED=1`)에서 "TQQQ 살 수 있어?" → 사이드바 "서버 연결됨 · 기준일 2026-12-09", 13.0초, contexts 8건·trace 10단계, 예외 0
  - API 프로세스를 강제 종료 → "[run.sh] 프로세스 하나가 종료되어 컨테이너를 끝냄", 두 포트 모두 닫힘, 종료 코드 1
  - 참고: 로컬은 `.env`의 `MCP_SERVER_URL` 때문에 MCP 사용으로 떴다. Space에서는 이 값을 넣지 않으므로 로컬 도구를 쓴다.

### 3단계 · Dockerfile
- 결과: `Dockerfile`, `.dockerignore` 추가. 아직 커밋하지 않음 (4단계에서 함께 커밋).
  - `python:3.14-slim`, uid 1000 `user`, `HOME=/home/user`, `HF_HOME=/home/user/.cache/huggingface`, 작업 폴더 `/home/user/app`
  - 설치 순서: CPU 전용 `torch==2.15.0` (로컬과 같은 버전, PyTorch CPU 저장소) → `requirements.txt` → 리랭커 `BAAI/bge-reranker-v2-m3` 미리 받기 → 코드·데이터 복사 (코드만 바뀌면 설치 층을 다시 쓴다)
  - `ENV PENSION_API_URL=http://127.0.0.1:8000 PENSION_API_LOCKED=1`, `EXPOSE 7860`, `CMD ["bash", "run.sh"]`
  - AWS 키·`APP_PASSWORD`는 이미지에 넣지 않음 (Space Secrets로 실행 시 주입)
  - `.dockerignore`: `.env`, `.env.*`(단 `.env.example` 포함), `.venv/`, `__pycache__/`, `.git/`, `.claude/`, `.vscode/`, 캐시, `*.log`, `evaluation/runs/`, `docs/screenshots/`
- 확인 (로컬에 Docker가 없어 빌드는 6단계에서 확인):
  - 리눅스(x86_64)·Python 3.14용 패키지 존재: `pip install --dry-run --platform manylinux… --python-version 3.14 --only-binary=:all:`로 의존성 해석 → 182개 패키지 모두 리눅스용 휠이 있음. torch는 `2.15.0+cpu`, CUDA(nvidia) 패키지 0개. chromadb 1.5.9, numpy 2.5.5, pyarrow 26.0.1, transformers 5.27.0
    - 제외하고 따로 본 것: `kiwipiepy` 0.25.1은 리눅스 휠 있음. `kiwipiepy_model`은 소스 배포만 있으나 모델 파일만 담은 순수 파이썬이라 컴파일러 없이 설치됨. `mcp`는 Windows에서 해석하면 Windows 전용 `pywin32` 조건이 켜져 해석이 막혀 제외했고, `mcp`·`langchain-mcp-adapters`는 순수 파이썬이다.
  - 빌드에 들어갈 데이터: `chroma_db/` 41MB, `data/index/` 13MB, `data/market/` 6MB, `data/docs/` 5.6MB. `.env`는 제외 대상, `.env.example`·`.streamlit/config.toml`(비밀값 없음)은 포함
  - 이미지 예상 크기: torch CPU 약 1GB 미만 + 리랭커 약 2.3GB + 그 외 패키지 → 수 GB (무료 Space 범위)

### 4단계 · Space 설명 파일 + 커밋
- 결과: `deploy/space_README.md` 추가. Space에는 `README.md`라는 이름으로 올린다 (6단계). 저장소 `README.md`는 그대로.
  - front-matter: `title: 연금 내비`, `emoji: 💼`, `colorFrom: blue`, `colorTo: green`, `sdk: docker`, `app_port: 7860`, `pinned: false`, `short_description`(34자, 한도 60자)
  - 본문: 한 줄 소개, 비밀번호 별도 전달, 기준일 2026-12-09 스냅샷, 가짜 샘플 포트폴리오, 투자 권유 아님, 예시 질문 3개, 구성, GitHub 링크
- 확인:
  - YAML 파싱 통과, `sdk=docker`·`app_port=7860`, 색 값은 HF 허용 목록(red·yellow·green·blue·indigo·purple·pink·gray) 안
  - 커밋 대상 8개 파일에 비밀값 패턴(AWS 키, HF 토큰, LangSmith 키, 이메일) 없음, `.env`는 `.gitignore`로 제외 확인
- 커밋: `686758d` (브랜치 `deploy-hf`, `origin/deploy-hf`로 푸시). 1~4단계 파일 8개. main은 `dfe8f3f` 그대로
  - 브랜치 결정: main은 과제 제출본이라 마감 이후 커밋을 섞지 않으려고 `deploy-hf`를 새로 땄다 (두 단계 이름 `deploy/hf-spaces` 대신 한 단계 이름 선택)

### 5단계 · Space 만들기와 비밀값
- Space 주소:
- Secrets 입력 (값은 적지 않음): AWS_ACCESS_KEY_ID [ ], AWS_SECRET_ACCESS_KEY [ ], APP_PASSWORD [ ]
- Variables 입력: LLM_MODEL [ ], EMBEDDING_MODEL [ ], AWS_REGION [ ]
- `hf auth login`: [ ]
- 사전 확인 (값은 보지 않고 비어 있는지만 확인): 로컬 `.env`의 `AWS_SESSION_TOKEN`은 비어 있음 → 장기 키라 Secrets에 세션 토큰은 넣지 않는다. `hf` CLI는 `.venv`에 있음(huggingface_hub 2.6.0), 아직 로그인 안 됨

### 6단계 · 파일 올리기
- 올린 파일 수 / 용량:
- `.env`·키 검사:
- 빌드 결과:

### 7단계 · 동작 확인
- 비밀번호 화면:
- 서버 연결·기준일:
- 질의 3건 (수치 일치 / 응답 시간):
- API 비노출:

### 8단계 · 마무리
- README 반영:
- 커밋:

---

## 문제와 해결 기록
(진행 중 막힌 점, 바꾼 결정, 버린 방법을 적는다)

- 2026-12-11 · 5단계: Space 만들기 화면의 SDK 선택에 Static 하나만 나옴. Hugging Face 문서(docs/hub/spaces-overview)에 "Gradio and Docker Spaces run on compute and require a paid plan to create: PRO for personal accounts"라고 되어 있다. 무료 계정은 정적 HTML Space만 만들 수 있고, 이 서비스(FastAPI + Streamlit + 리랭커)는 서버가 필요해 Static으로는 돌릴 수 없다. 앞서 "무료 계정으로 충분"이라고 안내한 것은 틀렸다 (최신 정책을 확인하지 않음). 배포 방법을 다시 정한다.
  - 검토한 대안: A. HF PRO(월 약 9달러, 지금 파일 그대로) / B. Google Cloud Run(카드 등록, 설정 복잡) / C. Streamlit Community Cloud(무료지만 메모리가 작아 리랭커를 빼야 함 → 평가와 다른 시스템) / D. 보류
  - 결정 (2026-12-11): **D. 보류.** 다시 시작할 때는 A로 PRO 가입 후 5단계부터 이어 가면 된다 (Dockerfile·run.sh·space_README는 그대로 사용). B로 가면 Dockerfile은 거의 그대로 쓰고 5~6단계를 Cloud Run 절차로 바꾼다.
