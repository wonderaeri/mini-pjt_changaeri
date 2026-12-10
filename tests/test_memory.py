"""장기 메모리 (패턴 10 일부): 목표 위험자산 비중 저장·재사용."""

import json

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from src.memory import UserContext, load_target, resolve_target, valid_user_id
from src.tools import check_rebalancing_signals, check_rebalancing_signals_data


def test_no_user_id_disables_memory():
    """user_id가 없으면 저장도 조회도 하지 않는다 (평가 세트 격리)."""
    store = InMemoryStore()
    t, info = resolve_target(0.6, None, store)
    assert t == 0.6 and info == {"enabled": False, "source": "question", "saved": False}
    t, info = resolve_target(None, None, store)
    assert t is None and info["source"] == "none"
    assert store.search(("users",)) == []


def test_save_then_reuse():
    store = InMemoryStore()
    t, info = resolve_target(0.6, "u1", store)
    assert t == 0.6 and info["saved"] and info["source"] == "question"
    t, info = resolve_target(None, "u1", store)
    assert t == 0.6 and info["source"] == "memory" and "60.0%" in info["note"]


def test_users_are_separated():
    store = InMemoryStore()
    resolve_target(0.6, "u1", store)
    t, info = resolve_target(None, "u2", store)
    assert t is None and info["source"] == "none"


def test_question_overrides_memory():
    store = InMemoryStore()
    resolve_target(0.6, "u1", store)
    t, _ = resolve_target(0.5, "u1", store)
    assert t == 0.5 and load_target(store, "u1") == 0.5


def test_over_limit_not_saved():
    """70% 초과 목표는 계산도 저장도 하지 않는다. 기존 저장값도 그대로."""
    store = InMemoryStore()
    resolve_target(0.6, "u1", store)
    t, info = resolve_target(0.8, "u1", store)
    assert t == 0.8 and not info["saved"]
    assert load_target(store, "u1") == 0.6


def test_valid_user_id():
    assert valid_user_id("demo-user_1") == "demo-user_1"
    assert valid_user_id(" demo ") == "demo"
    assert valid_user_id("") is None and valid_user_id(None) is None
    assert valid_user_id("a b") is None and valid_user_id("x" * 65) is None


def test_rebalancing_uses_stored_target():
    """두 번째 질의에 목표가 없어도 ①이 needs_input이 아니라 저장된 60%로 계산된다."""
    store = InMemoryStore()
    first = check_rebalancing_signals_data(0.6, None, "u1", store)
    second = check_rebalancing_signals_data(None, None, "u1", store)
    assert first["rules"][0]["detail"] == "ok"
    assert second["rules"][0]["detail"] == "ok" and second["memory"]["source"] == "memory"
    assert second["rules"][0]["amounts"] == first["rules"][0]["amounts"]
    # 메모리 없이 부르면 되묻기 (E03 동작 유지)
    plain = check_rebalancing_signals_data(None)
    assert plain["rules"][0]["detail"] == "needs_input" and not plain["memory"]["enabled"]


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _agent(store, target):
    args = {} if target is None else {"target_risk_ratio": target}
    msgs = iter([
        AIMessage(content="", tool_calls=[{"name": "check_rebalancing_signals", "args": args, "id": "c1", "type": "tool_call"}]),
        AIMessage(content="끝"),
    ])
    return create_agent(FakeToolModel(messages=msgs), tools=[check_rebalancing_signals], store=store, context_schema=UserContext)


def _tool_result(out) -> dict:
    return json.loads([m for m in out["messages"] if isinstance(m, ToolMessage)][0].content)


def test_agent_injects_store_and_user_context():
    """에이전트 실행에서 ToolRuntime으로 store·user_id가 도구에 들어간다 (LLM 스키마에는 runtime이 없음)."""
    assert "runtime" not in check_rebalancing_signals.tool_call_schema.model_json_schema()["properties"]
    store = InMemoryStore()
    q = {"messages": [{"role": "user", "content": "x"}]}
    first = _tool_result(_agent(store, 0.6).invoke(q, context=UserContext(user_id="demo")))
    assert first["memory"]["saved"]
    second = _tool_result(_agent(store, None).invoke(q, context=UserContext(user_id="demo")))
    assert second["memory"]["source"] == "memory" and second["inputs"]["target_risk_ratio"] == 0.6
    anon = _tool_result(_agent(store, None).invoke(q, context=UserContext()))
    assert anon["rules"][0]["detail"] == "needs_input"
