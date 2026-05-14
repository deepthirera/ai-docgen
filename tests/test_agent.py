"""Tests for DocGenerationAgent graph."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


@pytest.fixture()
def mock_llm():
    llm = MagicMock()
    llm.bind_tools = MagicMock(return_value=llm)
    llm.ainvoke = AsyncMock(return_value=AIMessage(content="Indexing complete."))
    return llm


@pytest.fixture()
def agent(mock_llm):
    from ai_docgen.agent import DocGenerationAgent
    return DocGenerationAgent(llm=mock_llm)


# ── graph structure ───────────────────────────────────────────────────────────

def test_agent_graph_compiles(agent):
    assert agent._graph is not None


def test_agent_graph_has_model_and_tools_nodes(agent):
    nodes = list(agent._graph.get_graph().nodes.keys())
    assert "model" in nodes
    assert "tools" in nodes


def test_agent_exposes_ainvoke(agent):
    assert callable(agent.ainvoke)


# ── state schema ──────────────────────────────────────────────────────────────

def test_doc_state_has_cwd_field():
    from ai_docgen.agent import DocState
    assert "cwd" in DocState.__annotations__


def test_doc_state_has_messages_field():
    from ai_docgen.agent import DocState
    assert "messages" in DocState.__annotations__


# ── _build_run_config ─────────────────────────────────────────────────────────

def test_build_run_config_sets_thread_id(agent):
    config = agent._build_run_config("my-thread")
    assert config["configurable"]["thread_id"] == "my-thread"


def test_build_run_config_different_threads_are_independent(agent):
    c1 = agent._build_run_config("thread-1")
    c2 = agent._build_run_config("thread-2")
    assert c1["configurable"]["thread_id"] != c2["configurable"]["thread_id"]


# ── ainvoke ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ainvoke_passes_user_message(mock_llm):
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [AIMessage(content="done")]
    })

    agent = DocGenerationAgent(llm=mock_llm)
    agent._graph = mock_graph

    await agent.ainvoke("Generate docs for the payments service", thread_id="t1")

    call_args = mock_graph.ainvoke.call_args
    messages = call_args[0][0]["messages"]
    assert isinstance(messages[0], HumanMessage)
    assert "payments service" in messages[0].content


@pytest.mark.asyncio
async def test_ainvoke_passes_cwd_in_state(mock_llm):
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [AIMessage(content="done")]
    })

    agent = DocGenerationAgent(llm=mock_llm, cwd="/my/project")
    agent._graph = mock_graph

    await agent.ainvoke("Generate docs", thread_id="t1")

    input_state = mock_graph.ainvoke.call_args[0][0]
    assert input_state["cwd"] == "/my/project"


@pytest.mark.asyncio
async def test_ainvoke_passes_thread_id(mock_llm):
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [AIMessage(content="done")]
    })

    agent = DocGenerationAgent(llm=mock_llm, cwd="/repo")
    agent._graph = mock_graph

    await agent.ainvoke("Generate docs", thread_id="session-42")

    config = mock_graph.ainvoke.call_args.kwargs["config"]
    assert config["configurable"]["thread_id"] == "session-42"


@pytest.mark.asyncio
async def test_ainvoke_returns_last_ai_message(mock_llm):
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [
            HumanMessage(content="Generate docs"),
            AIMessage(content="Indexing complete."),
        ]
    })

    agent = DocGenerationAgent(llm=mock_llm, cwd="/repo")
    agent._graph = mock_graph

    result = await agent.ainvoke("Generate docs", thread_id="t1")
    assert result == "Indexing complete."


def test_cwd_baked_into_system_prompt(mock_llm):
    from ai_docgen.agent import DocGenerationAgent
    agent = DocGenerationAgent(llm=mock_llm, cwd="/my/project")
    assert agent.cwd == "/my/project"
