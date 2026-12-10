"""MCP 클라이언트: 시세·ETF 도구를 MCP 서버(mcp_server.py)에서 불러온다 (패턴 5).

- MCP_SERVER_URL(.env)이 있으면 search_etfs·rank_etfs·screen_stocks를 MCP 도구로 바꿔 끼운다. 없으면 로컬 도구 그대로.
- 서버에 연결하지 못하면 로컬 도구로 되돌아가고 그 사실을 기록한다 (서비스가 멈추지 않게).
- langchain-mcp-adapters의 도구는 비동기 전용이다. 에이전트는 동기로 돌기 때문에 asyncio.run으로 감싼 동기 도구로 바꾼다.
  도구 이름·설명·입력 스키마는 MCP 서버가 준 그대로 쓴다 (평가 세트 expected_tools와 같은 이름).
"""

from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor

from langchain_core.tools import BaseTool, StructuredTool

log = logging.getLogger(__name__)

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL") or ""
MCP_TOOL_NAMES = ("search_etfs", "rank_etfs", "screen_stocks")

# /health와 trace에서 보여 줄 현재 상태
STATUS: dict = {"enabled": bool(MCP_SERVER_URL), "url": MCP_SERVER_URL or None, "tools": [], "error": None}


def content_text(result) -> str:
    """MCP 도구 결과(문자열 또는 content 블록 목록)를 문자열로."""
    if isinstance(result, str):
        return result
    if isinstance(result, tuple):  # (content, artifact)
        result = result[0]
    if isinstance(result, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(getattr(b, "text", b)) for b in result)
    return str(result)


def run_sync(coro):
    """코루틴을 동기로 실행한다. 이미 이벤트 루프가 도는 스레드(예: FastAPI startup)에서는 별도 스레드에서 돌린다."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


def to_sync_tool(remote: BaseTool) -> BaseTool:
    """비동기 MCP 도구 → 동기 도구. 호출마다 asyncio.run으로 MCP 세션을 열고 닫는다 (서버는 stateless)."""
    def call(**kwargs):
        return content_text(run_sync(remote.ainvoke(kwargs)))

    return StructuredTool(name=remote.name, description=remote.description, args_schema=remote.args_schema,
                          func=call, metadata={"source": "mcp", "url": MCP_SERVER_URL})


def load_mcp_tools(url: str = MCP_SERVER_URL) -> list[BaseTool]:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient({"market": {"transport": "streamable_http", "url": url}})
    remote = run_sync(client.get_tools())
    return [to_sync_tool(t) for t in remote if t.name in MCP_TOOL_NAMES]


def resolve_tools(local: list[BaseTool]) -> list[BaseTool]:
    """로컬 도구 목록에서 MCP로 제공되는 도구를 바꿔 끼운다. 실패하면 로컬 그대로."""
    if not MCP_SERVER_URL:
        return list(local)
    try:
        remote = {t.name: t for t in load_mcp_tools(MCP_SERVER_URL)}
    except Exception as e:  # 서버 미기동·네트워크 오류 → 로컬 도구로 동작
        STATUS.update(tools=[], error=f"{type(e).__name__}: MCP 서버 연결 실패, 로컬 도구 사용")
        log.warning("MCP 서버(%s) 연결 실패, 로컬 도구 사용: %s", MCP_SERVER_URL, e)
        return list(local)
    STATUS.update(tools=sorted(remote), error=None)
    return [remote.get(t.name, t) for t in local]
