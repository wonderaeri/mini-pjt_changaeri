#!/usr/bin/env bash
# 컨테이너 실행 스크립트 (DEPLOY.md 2단계): API 서버(내부 전용) → 준비되면 Streamlit 화면(외부 노출)
#
#   API 서버: uvicorn src.server:app  127.0.0.1:${API_PORT:-8000}  (컨테이너 밖에서는 접근 불가)
#   화면:     streamlit run app.py    0.0.0.0:${PORT:-7860}        (Hugging Face Spaces app_port)
#
# 둘 중 하나라도 끝나면 스크립트도 끝난다 → Space가 "Running"인데 답이 안 나오는 상태를 막는다.
# 로컬 시험: PYTHON=.venv/Scripts/python.exe PORT=7861 API_PORT=8010 bash run.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
API_PORT="${API_PORT:-8000}"
APP_PORT="${PORT:-7860}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-600}"  # 초. 서버 시작 때 인덱스·리랭커를 올리므로 넉넉히
export PENSION_API_URL="http://127.0.0.1:${API_PORT}"

"$PY" -m uvicorn src.server:app --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!
APP_PID=""
cleanup() { kill "$API_PID" ${APP_PID:+"$APP_PID"} 2>/dev/null || true; }
trap cleanup EXIT INT TERM

echo "[run.sh] API 서버 시작 대기 (${PENSION_API_URL}/health, 최대 ${HEALTH_TIMEOUT}초)"
start=$SECONDS
until "$PY" -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=3)" "${PENSION_API_URL}/health" 2>/dev/null; do
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "[run.sh] API 서버가 시작 중에 종료됨" >&2
        exit 1
    fi
    if (( SECONDS - start >= HEALTH_TIMEOUT )); then
        echo "[run.sh] API 서버가 ${HEALTH_TIMEOUT}초 안에 준비되지 않음" >&2
        exit 1
    fi
    sleep 2
done
echo "[run.sh] API 서버 준비됨 ($((SECONDS - start))초) → 화면 시작 (0.0.0.0:${APP_PORT})"

"$PY" -m streamlit run app.py --server.address 0.0.0.0 --server.port "$APP_PORT" --server.headless true &
APP_PID=$!

# 먼저 끝나는 프로세스가 있으면 나머지도 정리하고 실패로 끝낸다
wait -n "$API_PID" "$APP_PID" || true
echo "[run.sh] 프로세스 하나가 종료되어 컨테이너를 끝냄" >&2
exit 1
