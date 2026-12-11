# 배포 절차 · Hugging Face Spaces

> 연금 내비(FastAPI + Streamlit)를 Hugging Face Spaces에 Docker로 배포하는 절차.
> 진행 상황과 단계별 확인 결과는 [DEPLOY_TASK.md](DEPLOY_TASK.md)에 기록한다.

> **현재 보류 (2026-12-11):** Hugging Face 무료 계정은 Docker Space를 만들 수 없다 (PRO 이상 필요). 5단계에서 멈췄고, 이어 가려면 PRO 가입 후 5단계부터 진행한다. 자세한 내용은 [DEPLOY_TASK.md](DEPLOY_TASK.md) "문제와 해결 기록".

## 결정 사항

| 항목 | 결정 | 이유 |
|---|---|---|
| 배포처 | Hugging Face Spaces (Docker, 무료 CPU basic, 메모리 16GB) | 리랭커(`BAAI/bge-reranker-v2-m3`, 약 2.3GB)를 메모리에 올릴 수 있는 무료 등급 |
| 접근 | public Space + 화면 비밀번호 (`APP_PASSWORD`) | 질의마다 교육용 AWS 키로 Bedrock을 여러 번 호출하므로, 링크와 비밀번호를 받은 사람만 쓰게 한다 |
| 노출 포트 | Streamlit 7860만 | API 서버(8000)는 컨테이너 안(`127.0.0.1`)에서만 연다 |
| 작업 브랜치 | `deploy-hf` (main은 제출본으로 고정) | 마감 이후 커밋이 제출본에 섞이지 않게 한다. Space에는 이 PC의 작업 폴더에서 바로 올리므로 브랜치와 무관하다 |

## 지킬 것

- `.env`(AWS 키)는 GitHub에도 Space에도 파일로 올리지 않는다. 키는 Space의 **Secrets**에만 넣고, 사용자가 직접 입력한다.
- 검색 인덱스(`chroma_db/` 약 41MB, `data/index/` 약 13MB)는 git 제외 대상이다. GitHub에는 올리지 않고 Space에만 올린다.
- 이 PC에는 Docker가 없다. 이미지 빌드는 Space의 빌드 로그로 확인한다.
- 데모는 스냅샷 데이터(기준일 2026-12-09)로만 동작한다. 배포 환경에서도 수집 스크립트(`scripts/collect_*.py`)는 실행하지 않는다.
- 커밋·푸시와 Space 업로드는 단계마다 사용자 확인을 받는다.

## 진행 방식

한 단계씩 실행한다. 각 단계가 끝나면 확인 결과를 [DEPLOY_TASK.md](DEPLOY_TASK.md)에 적고, 사용자가 "다음"이라고 할 때까지 멈춘다.

---

## 1단계 · 화면 보호 (`app.py`)

**담당:** Claude

**할 일**
- `APP_PASSWORD` 환경변수가 있으면 비밀번호를 맞혀야 화면이 열린다. 비교는 `hmac.compare_digest`를 쓰고, 통과하면 `st.session_state["authed"]`에 기록한다.
- `PENSION_API_LOCKED` 환경변수가 있으면 사이드바의 API 주소 입력란을 숨기고 `PENSION_API_URL`로 고정한다. 방문자가 서버를 시켜 임의 주소를 호출하게 하는 것을 막는다.
- 두 환경변수가 모두 비어 있으면 지금과 똑같이 동작한다 (로컬 시연에 영향 없음).

**확인**
- Streamlit `AppTest`로 세 경우를 본다.
  1. 환경변수 없음 → 기존 화면 그대로
  2. `APP_PASSWORD` 있음 → 비밀번호 입력만 보이고, 틀리면 오류, 맞으면 본 화면
  3. `PENSION_API_LOCKED` 있음 → API 주소 입력란이 없음
- `pytest tests/` 전체 통과

## 2단계 · 실행 스크립트 (`run.sh`)

**담당:** Claude

**할 일**
- uvicorn(`src.server:app`)을 `127.0.0.1:8000`에 백그라운드로 띄운다.
- `/health`가 응답할 때까지 기다린 뒤 Streamlit(`app.py`)을 `0.0.0.0:7860`, headless로 실행한다.
- API 서버가 죽으면 컨테이너도 끝나게 해서, Space가 "Running"인데 답이 안 나오는 상태를 막는다.

**확인**
- `bash -n run.sh`로 문법 검사
- Git Bash에서 `.venv` 파이썬으로 같은 순서를 실행해, `localhost:7860`에서 화면이 뜨고 질의 1건이 답하는지 확인

## 3단계 · `Dockerfile`과 `.dockerignore`

**담당:** Claude

**할 일**
- 기반 이미지는 `python:3.14-slim`이다. Hugging Face 규칙대로 uid 1000 사용자로 실행하고 `HOME=/home/user`로 둔다.
- CPU 전용 torch를 먼저 설치한다 (`--index-url https://download.pytorch.org/whl/cpu`). CUDA 판(수 GB)이 깔리는 것을 막는다. 그다음 `pip install -r requirements.txt`를 실행한다.
- 빌드할 때 리랭커 모델을 미리 내려받아 첫 접속 지연을 없앤다.
- 환경변수: `PENSION_API_URL=http://127.0.0.1:8000`, `PENSION_API_LOCKED=1`
- `EXPOSE 7860`, `CMD ["bash", "run.sh"]`
- `.dockerignore`: `.env*`(단 `.env.example`은 포함), `.venv/`, `__pycache__/`, `.git/`, `evaluation/runs/`, `docs/screenshots/`

**확인**
- 로컬에 Docker가 없으므로 파일 검토만 한다. 실제 빌드는 6단계에서 Space 빌드 로그로 확인한다.
- 대안: Python 3.14용 리눅스 패키지가 없어 빌드가 실패하면 `python:3.13-slim`으로 바꾼다.

## 4단계 · Space 설명 파일 (`deploy/space_README.md`)

**담당:** Claude

**할 일**
- Hugging Face가 요구하는 front-matter(`title`, `emoji`, `sdk: docker`, `app_port: 7860`)와 짧은 소개, GitHub 링크를 쓴다.
- Space에 올릴 때 이 파일을 `README.md`라는 이름으로 올린다. 저장소의 `README.md`는 건드리지 않는다.

**확인**
- front-matter 형식 검토
- 1~4단계 결과를 GitHub에 커밋·푸시할지 사용자에게 확인

## 5단계 · Space 만들기와 비밀값

**담당:** 사용자 (Claude가 안내)

**할 일**
- huggingface.co → New Space → SDK **Docker**, 템플릿 **Blank**, 공개 범위 **Public**, 하드웨어 **CPU basic**
- Settings → **Secrets** (값이 화면에 다시 보이지 않음)
  - `AWS_ACCESS_KEY_ID`
  - `AWS_SECRET_ACCESS_KEY`
  - `APP_PASSWORD`
  - (선택) `LANGSMITH_API_KEY`
- Settings → **Variables** (공개 설정값)
  - `LLM_MODEL=us.anthropic.claude-sonnet-5-5`
  - `EMBEDDING_MODEL=amazon.titan-embed-text-v2:0`
  - `AWS_REGION=us-east-1`
  - (선택) `LANGSMITH_TRACING=true`, `LANGSMITH_PROJECT=pension-navi`
  - `MCP_SERVER_URL`은 넣지 않는다. 비어 있으면 로컬 도구를 그대로 쓴다.
- 터미널에서 `hf auth login`을 실행해 write 권한 토큰을 입력한다. 토큰은 대화창에 붙여 넣지 않는다.

**확인**
- Space 주소(`<사용자>/<space 이름>`)를 알려 주면 Claude가 `hf` CLI로 Space가 있는지 확인한다.

## 6단계 · 파일 올리기

**담당:** Claude (실행 전 사용자 확인)

**할 일**
- 올릴 파일 목록을 먼저 뽑아 보여 주고, `.env`나 키 형태 문자열이 없는지 검사한다.
- 올릴 것: git이 추적하는 파일 + `chroma_db/` + `data/index/`
- 사용자 확인 후 `hf upload <사용자>/<space 이름> . --repo-type space`로 올린다 (제외 패턴 적용).
- `deploy/space_README.md`는 Space에 `README.md`로 올린다.

**확인**
- Space의 Files 탭에 파일이 올라갔는지
- Build 로그가 끝까지 성공해 상태가 **Running**이 되는지

## 7단계 · 동작 확인

**담당:** 사용자 + Claude

**확인 항목**
- 비밀번호 화면: 틀린 값은 거절되고, 맞는 값은 통과한다.
- 사이드바에 "서버 연결됨 · 기준일 2026-12-09"가 보인다.
- 질의 3건을 실행하고, 수치가 로컬 결과와 같은지와 응답 시간을 본다.
  - "TQQQ 살 수 있어?"
  - "내 연금 괜찮아? 목표 위험자산 비중은 60%야." (위험자산 77.88%, 한도까지 4,697,339원)
  - "장기채 ETF에 대한 전망을 알려줘."
- API(8000)가 외부에 열려 있지 않다. Space 주소 뒤에 `/health`를 붙여도 API 응답이 오지 않아야 한다.

## 8단계 · 마무리

**담당:** Claude

**할 일**
- README에 "배포" 항목을 추가한다 (Space 링크, 비밀번호는 별도 전달).
- DEPLOY_TASK.md의 결과를 채운다.
- 커밋·푸시는 사용자 확인 후에 한다.

---

## 배포를 멈추거나 되돌리기

- **잠시 멈춤:** Space Settings → **Pause**. 다시 켜기 전까지 접속과 Bedrock 호출이 모두 멈춘다.
- **완전 삭제:** Space Settings → **Delete this Space**
- **키 노출이 의심될 때:** Space Secrets에서 AWS 키를 지우고, 교육 담당자에게 키 교체를 요청한다.
- **코드 되돌리기:** 1~4단계 파일(`app.py` 수정, `run.sh`, `Dockerfile`, `.dockerignore`, `deploy/`)은 해당 커밋을 `git revert`하면 된다. 로컬 실행 방법은 바뀌지 않는다.
