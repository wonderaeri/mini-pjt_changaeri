"""MCP 서버·클라이언트 (패턴 5)."""

import asyncio
import json

from langchain_core.tools import StructuredTool

import mcp_server
from src import mcp_client
from src import tools as T


def _call_in_memory(name: str, args: dict) -> tuple[list[str], str]:
    from mcp.shared.memory import create_connected_server_and_client_session

    async def go():
        async with create_connected_server_and_client_session(mcp_server.mcp._mcp_server) as session:
            listed = await session.list_tools()
            result = await session.call_tool(name, args)
            return [t.name for t in listed.tools], "".join(c.text for c in result.content)

    return asyncio.run(go())


def test_mcp_server_lists_market_tools_and_matches_local():
    """MCP로 부른 결과가 로컬 도구 결과와 같다 (스냅샷이라 같은 입력 → 같은 출력)."""
    names, text = _call_in_memory("search_etfs", {"role": "국고채", "top_n": 3})
    assert sorted(names) == sorted(mcp_server.MCP_TOOL_NAMES)
    assert json.loads(text) == json.loads(T.search_etfs.func("", 3, "국고채"))


def test_mcp_server_rank_etfs():
    _, text = _call_in_memory("rank_etfs", {"by": "return", "period": "3M", "top_n": 3})
    d = json.loads(text)
    assert len(d["results"]) == 3 and d == json.loads(T.rank_etfs.func("return", "3M", 3, True))


def test_to_sync_tool_wraps_async_tool():
    async def acall(keyword: str = "") -> list:
        return [{"type": "text", "text": json.dumps({"k": keyword})}]

    remote = StructuredTool.from_function(coroutine=acall, name="search_etfs", description="d")
    sync = mcp_client.to_sync_tool(remote)
    assert sync.name == "search_etfs" and sync.metadata["source"] == "mcp"
    assert json.loads(sync.invoke({"keyword": "국고채"})) == {"k": "국고채"}


def test_resolve_tools_without_url_keeps_local(monkeypatch):
    monkeypatch.setattr(mcp_client, "MCP_SERVER_URL", "")
    assert mcp_client.resolve_tools(T.TOOLS) == list(T.TOOLS)


def test_resolve_tools_falls_back_when_server_down(monkeypatch):
    """서버가 없으면 로컬 도구로 동작하고 상태에 오류를 남긴다 (서비스는 멈추지 않음)."""
    monkeypatch.setattr(mcp_client, "MCP_SERVER_URL", "http://127.0.0.1:9/mcp")
    tools = mcp_client.resolve_tools(T.TOOLS)
    assert [t.name for t in tools] == [t.name for t in T.TOOLS]
    assert all(getattr(t, "metadata", None) is None or t.metadata.get("source") != "mcp" for t in tools)
    assert "연결 실패" in mcp_client.STATUS["error"]


def test_run_sync_inside_running_loop():
    """FastAPI startup처럼 이벤트 루프가 도는 중에도 동작한다 (asyncio.run 중첩 오류 방지)."""
    async def value():
        return 42

    async def outer():
        return mcp_client.run_sync(value())

    assert asyncio.run(outer()) == 42
