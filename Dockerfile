# 연금 내비 · Hugging Face Spaces(Docker) 배포용 이미지 (DEPLOY.md 3단계)
# 컨테이너 안에서 API(127.0.0.1:8000)와 Streamlit 화면(0.0.0.0:7860)을 함께 띄운다 (run.sh).
# AWS 키·APP_PASSWORD는 이미지에 넣지 않는다. Space Settings의 Secrets로 실행 시에만 주입된다.
# Python 3.14용 리눅스 패키지가 없어 빌드가 실패하면 python:3.13-slim으로 바꾼다.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Hugging Face Spaces 규칙: uid 1000 사용자로 실행
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

# 1) CPU 전용 torch를 먼저 설치한다 (기본 PyPI 판은 CUDA 패키지까지 수 GB를 받는다).
#    로컬 개발 환경과 같은 버전(2.15.0+cpu). 이미 설치돼 있으므로 다음 단계에서 다시 받지 않는다.
RUN pip install --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# 2) 나머지 의존성. 코드보다 먼저 복사해 코드만 바뀔 때는 이 층을 다시 쓰게 한다.
COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

# 3) 리랭커(BAAI/bge-reranker-v2-m3, 약 2.3GB)를 빌드할 때 미리 받아 첫 질의 지연을 없앤다.
#    src/retriever.py와 같은 모델명을 쓴다 (config.RERANKER_MODEL 기본값).
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-v2-m3', device='cpu')"

# 4) 코드·데이터·검색 인덱스(chroma_db/, data/index/는 Space에만 올린다)
COPY --chown=user . .

# 화면은 컨테이너 안의 API만 호출하고, 방문자가 API 주소를 바꾸지 못하게 고정한다 (app.py)
ENV PENSION_API_URL=http://127.0.0.1:8000 \
    PENSION_API_LOCKED=1

EXPOSE 7860
CMD ["bash", "run.sh"]
