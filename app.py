"""시연용 채팅 화면 (Streamlit). API 서버(POST /query)를 호출만 하고, 에이전트를 직접 부르지 않는다.

실행:
    uvicorn src.server:app --port 8000      # 터미널 1: API 서버
    streamlit run app.py                    # 터미널 2: 화면 (http://localhost:8501)

- 대화마다 X-Thread-Id를 붙여 멀티턴으로 이어 묻는다. "새 대화"를 누르면 새 스레드.
- 사용자 ID(X-User-Id)를 넣으면 목표 위험자산 비중을 기억한다 (장기 메모리). 비우면 쓰지 않는다.
- 답변마다 근거(contexts)와 처리 과정(trace)을 펼쳐 볼 수 있다.

배포용 환경변수 (로컬에서는 비워 둔다, DEPLOY.md 1단계):
- APP_PASSWORD: 값이 있으면 비밀번호를 맞혀야 화면이 열린다 (LLM 호출 비용 보호).
- PENSION_API_LOCKED: 값이 있으면 API 주소 입력란을 숨기고 PENSION_API_URL로 고정한다 (임의 주소 호출 방지).
"""

from __future__ import annotations

import hmac
import os
import time
import uuid

import httpx
import streamlit as st

DEFAULT_API = os.getenv("PENSION_API_URL", "http://localhost:8000")
EXAMPLES = [
    "내 연금 괜찮아? 목표 위험자산 비중은 60%야.",
    "위험자산 60% 목표로, 이번 달 300만 원 넣으면?",
    "TQQQ 살 수 있어?",
    "장기채 ETF에 대한 전망을 알려줘.",
    "안전자산 추천 ETF 알려줘.",
    "IRP 위험자산 한도가 바뀐다던데?",
]

st.set_page_config(page_title="내 퇴직금! 괜찮아?", page_icon="💼", layout="wide")

APP_PASSWORD = os.getenv("APP_PASSWORD", "")
API_LOCKED = bool(os.getenv("PENSION_API_LOCKED"))


def _require_password() -> None:
    """APP_PASSWORD가 있으면 비밀번호를 맞힐 때까지 화면을 멈춘다."""
    if not APP_PASSWORD or st.session_state.get("authed"):
        return
    st.title("💼 내 퇴직금! 괜찮아?")
    pw = st.text_input("비밀번호", type="password")
    if pw:
        if hmac.compare_digest(pw.encode(), APP_PASSWORD.encode()):
            st.session_state["authed"] = True
            st.rerun()
        st.error("비밀번호가 맞지 않습니다.")
    st.stop()


_require_password()


def _md(text: str) -> str:
    """Streamlit 마크다운에서 '~'(취소선)과 '$'(수식)로 잘못 그려지는 것을 막는다."""
    return text.replace("~", r"\~").replace("$", r"\$")


def _init_state() -> None:
    st.session_state.setdefault("thread_id", uuid.uuid4().hex[:12])
    st.session_state.setdefault("messages", [])  # {"role", "content", "contexts", "trace", "elapsed"}
    st.session_state.setdefault("pending", None)


@st.cache_data(ttl=30, show_spinner=False)
def _health(api: str) -> dict | None:
    try:
        r = httpx.get(f"{api}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def _ask(api: str, question: str, thread_id: str, user_id: str) -> dict:
    headers = {"X-Thread-Id": thread_id}
    if user_id.strip():
        headers["X-User-Id"] = user_id.strip()
    r = httpx.post(f"{api}/query", json={"question": question}, headers=headers, timeout=300)
    r.raise_for_status()
    return r.json()


def _render_details(msg: dict) -> None:
    contexts, trace = msg.get("contexts") or [], msg.get("trace") or []
    meta = f"{msg['elapsed']:.1f}초" if msg.get("elapsed") else ""
    tools = [t["step"].split(":", 1)[1] for t in trace if t["step"].startswith("tool_result:")]
    if tools:
        meta += f" · 사용한 도구: {', '.join(dict.fromkeys(tools))}"
    if meta:
        st.caption(meta)
    if contexts:
        with st.expander(f"근거 {len(contexts)}건 (contexts)"):
            for c in contexts:
                label = "🛠️ 도구 결과" if c["doc_id"].startswith("tool:") else "📄 문서"
                st.markdown(f"**{label} · `{c['doc_id']}`**")
                st.text(c["text"][:1500] + (" …" if len(c["text"]) > 1500 else ""))
    if trace:
        with st.expander(f"처리 과정 {len(trace)}단계 (trace)"):
            for i, t in enumerate(trace, 1):
                st.markdown(f"**{i}. `{t['step']}`**")
                if t.get("input"):
                    st.text(f"입력: {t['input'][:500]}")
                if t.get("output"):
                    st.text(f"출력: {t['output'][:800]}")


_init_state()

# ── 사이드바 ──
with st.sidebar:
    st.header("설정")
    if API_LOCKED:
        api = DEFAULT_API.rstrip("/")
    else:
        api = st.text_input("API 서버 주소", DEFAULT_API).rstrip("/")
    h = _health(api)
    if h:
        st.success(f"서버 연결됨 · 기준일 {h.get('snapshot_date')}")
        mcp = (h.get("mcp") or {}).get("enabled")
        st.caption(f"MCP {'사용' if mcp else '미사용(로컬 도구)'} · LangSmith {'켜짐' if h.get('langsmith') else '꺼짐'}")
    else:
        st.error("서버에 연결할 수 없습니다.\n\n`uvicorn src.server:app --port 8000`으로 먼저 띄워 주세요.")

    user_id = st.text_input("사용자 ID (장기 메모리)", "demo-user",
                            help="목표 위험자산 비중을 기억합니다. 비우면 기억하지 않습니다.")
    st.caption(f"대화 ID: `{st.session_state.thread_id}`")
    if st.button("🆕 새 대화", use_container_width=True):
        st.session_state.thread_id = uuid.uuid4().hex[:12]
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("예시 질문")
    for q in EXAMPLES:
        if st.button(q, use_container_width=True, key=f"ex-{q}"):
            st.session_state.pending = q

# ── 본문 ──
st.title("💼 내 퇴직금! 괜찮아?")
st.caption("퇴직연금(DC·IRP) ETF 포트폴리오 점검·리밸런싱 어시스턴트 · 모든 수치는 기준일 스냅샷 기준이며 실시간 시세가 아닙니다.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(_md(m["content"]))
        if m["role"] == "assistant":
            _render_details(m)

question = st.chat_input("퇴직연금에 대해 물어보세요 (예: 내 연금 괜찮아?)")
if st.session_state.pending:
    question, st.session_state.pending = st.session_state.pending, None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(_md(question))
    with st.chat_message("assistant"):
        with st.spinner("도구로 데이터를 확인하고 답변을 쓰는 중입니다… (10~30초)"):
            t0 = time.time()
            try:
                res = _ask(api, question, st.session_state.thread_id, user_id)
                msg = {"role": "assistant", "content": res["answer"], "contexts": res.get("contexts", []),
                       "trace": res.get("trace", []), "elapsed": time.time() - t0}
            except httpx.HTTPStatusError as e:
                msg = {"role": "assistant", "content": f"서버 오류가 발생했습니다 (HTTP {e.response.status_code}). 잠시 뒤 다시 시도해 주세요."}
            except httpx.HTTPError:
                msg = {"role": "assistant", "content": "API 서버에 연결할 수 없습니다. 사이드바의 서버 주소와 서버 실행 상태를 확인해 주세요."}
        st.markdown(_md(msg["content"]))
        _render_details(msg)
    st.session_state.messages.append(msg)
