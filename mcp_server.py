"""시세·ETF 도구 MCP 서버 (패턴 5 · Day 4).

src/tools.py의 시장 데이터 도구 3종을 MCP 표준 도구로 노출한다. 도구는 기준일 스냅샷만 읽으므로(실시간 호출 없음)
MCP로 불러도 같은 질문에 같은 답이 나온다. 에이전트는 MCP_SERVER_URL이 있으면 이 서버의 도구를 쓴다 (src/mcp_client.py).

실행:
    python mcp_server.py                 # Streamable HTTP, http://127.0.0.1:8001/mcp
    python mcp_server.py --stdio         # stdio (Claude Desktop·MCP Inspector 등)
"""

from __future__ import annotations

import os
import sys

from mcp.server.fastmcp import FastMCP

from src import tools as T
from src.config import SNAPSHOT_DATE

MCP_TOOL_NAMES = ("search_etfs", "rank_etfs", "screen_stocks")

mcp = FastMCP(
    "pension-navi-market",
    instructions=(f"퇴직연금 계좌용 국내 ETF 시세·검색 도구. 모든 값은 기준일 {SNAPSHOT_DATE.isoformat()} 스냅샷 기준이며, "
                  "연금 계좌에서 살 수 없는 상품(레버리지·인버스·해외 상장)은 결과에서 뺀다."),
    host="127.0.0.1",
    port=int(os.getenv("MCP_PORT") or 8001),
    stateless_http=True,   # 요청마다 독립 (에이전트가 도구 호출마다 새 세션을 연다)
    json_response=True,
)


@mcp.tool(name="search_etfs", description=T.search_etfs.description, structured_output=False)
def search_etfs(keyword: str = "", top_n: int = 5, role: str | None = None) -> str:
    return T.search_etfs.func(keyword, top_n, role)


@mcp.tool(name="rank_etfs", description=T.rank_etfs.description, structured_output=False)
def rank_etfs(by: str = "return", period: str = "3M", top_n: int = 5, pension_only: bool = True) -> str:
    return T.rank_etfs.func(by, period, top_n, pension_only)


@mcp.tool(name="screen_stocks", description=T.screen_stocks.description, structured_output=False)
def screen_stocks(condition: str = "cross_above_ma200", window: int = 5, universe: str = "all", top_n: int = 10) -> str:
    return T.screen_stocks.func(condition, window, universe, top_n)


def warmup() -> None:
    """첫 호출 지연을 줄이려고 시세·ETF 정보 스냅샷을 미리 읽는다."""
    T.load_etf_list(), T.load_etf_meta(), T._close_matrix(), T.load_etf_docs_meta()


if __name__ == "__main__":
    warmup()
    mcp.run("stdio" if "--stdio" in sys.argv else "streamable-http")
