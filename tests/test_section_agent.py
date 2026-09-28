"""Tests for SectionGenerationAgent."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage


@pytest.fixture()
def mock_llm():
    llm = MagicMock()
    llm.bind_tools = MagicMock(return_value=llm)
    llm.ainvoke = AsyncMock(return_value=AIMessage(content="Generated section content."))
    return llm


@pytest.fixture()
def section_input():
    return {
        "cwd": "/project",
        "doc_title": "architecture.md",
        "section_outline": {
            "id": "overview",
            "heading": "1. Overview",
            "description": "Purpose and scope of the system.",
        },
        "repo_index": {"file_count": 10, "summary": "A payments service."},
    }


# ── SectionInput schema ───────────────────────────────────────────────────────

def test_section_input_has_cwd_field():
    from ai_docgen.agents.section import SectionInput
    assert "cwd" in SectionInput.__annotations__


def test_section_input_has_doc_title_field():
    from ai_docgen.agents.section import SectionInput
    assert "doc_title" in SectionInput.__annotations__


def test_section_input_has_section_outline_field():
    from ai_docgen.agents.section import SectionInput
    assert "section_outline" in SectionInput.__annotations__


def test_section_input_has_repo_index_field():
    from ai_docgen.agents.section import SectionInput
    assert "repo_index" in SectionInput.__annotations__


def test_section_input_has_no_content_field():
    from ai_docgen.agents.section import SectionInput
    assert "content" not in SectionInput.__annotations__


# ── SectionGenerationAgent construction ──────────────────────────────────────

def test_section_agent_constructs(mock_llm):
    from ai_docgen.agents.section import SectionGenerationAgent
    agent = SectionGenerationAgent(llm=mock_llm)
    assert agent.agent is not None


def test_section_agent_exposes_ainvoke(mock_llm):
    from ai_docgen.agents.section import SectionGenerationAgent
    agent = SectionGenerationAgent(llm=mock_llm)
    assert callable(agent.ainvoke)


# ── SectionGenerationAgent.ainvoke ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_ainvoke_returns_section_outputs_key(mock_llm, section_input):
    from ai_docgen.agents.section import SectionGenerationAgent

    inner = MagicMock()
    inner.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="Generated.")]})

    agent = SectionGenerationAgent(llm=mock_llm)
    agent.agent = inner

    result = await agent.ainvoke(section_input, config={})
    assert "section_outputs" in result


@pytest.mark.asyncio
async def test_ainvoke_section_outputs_is_list(mock_llm, section_input):
    from ai_docgen.agents.section import SectionGenerationAgent

    inner = MagicMock()
    inner.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="Generated.")]})

    agent = SectionGenerationAgent(llm=mock_llm)
    agent.agent = inner

    result = await agent.ainvoke(section_input, config={})
    assert isinstance(result["section_outputs"], list)
    assert len(result["section_outputs"]) == 1


@pytest.mark.asyncio
async def test_ainvoke_includes_section_id(mock_llm, section_input):
    from ai_docgen.agents.section import SectionGenerationAgent

    inner = MagicMock()
    inner.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="Generated.")]})

    agent = SectionGenerationAgent(llm=mock_llm)
    agent.agent = inner

    result = await agent.ainvoke(section_input, config={})
    assert result["section_outputs"][0]["section_id"] == "overview"


@pytest.mark.asyncio
async def test_ainvoke_includes_content(mock_llm, section_input):
    from ai_docgen.agents.section import SectionGenerationAgent

    inner = MagicMock()
    inner.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="Generated section content.")]})

    agent = SectionGenerationAgent(llm=mock_llm)
    agent.agent = inner

    result = await agent.ainvoke(section_input, config={})
    assert result["section_outputs"][0]["content"] == "Generated section content."


@pytest.mark.asyncio
async def test_ainvoke_prompt_includes_heading(mock_llm, section_input):
    from ai_docgen.agents.section import SectionGenerationAgent
    from langchain_core.messages import HumanMessage

    inner = MagicMock()
    inner.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="x")]})

    agent = SectionGenerationAgent(llm=mock_llm)
    agent.agent = inner

    await agent.ainvoke(section_input, config={})

    call_state = inner.ainvoke.call_args[0][0]
    prompt = call_state["messages"][0].content
    assert "1. Overview" in prompt


@pytest.mark.asyncio
async def test_ainvoke_prompt_includes_description(mock_llm, section_input):
    from ai_docgen.agents.section import SectionGenerationAgent

    inner = MagicMock()
    inner.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="x")]})

    agent = SectionGenerationAgent(llm=mock_llm)
    agent.agent = inner

    await agent.ainvoke(section_input, config={})

    call_state = inner.ainvoke.call_args[0][0]
    prompt = call_state["messages"][0].content
    assert "Purpose and scope" in prompt


@pytest.mark.asyncio
async def test_ainvoke_passes_cwd_to_inner_agent(mock_llm, section_input):
    from ai_docgen.agents.section import SectionGenerationAgent

    inner = MagicMock()
    inner.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="x")]})

    agent = SectionGenerationAgent(llm=mock_llm)
    agent.agent = inner

    await agent.ainvoke(section_input, config={})

    call_state = inner.ainvoke.call_args[0][0]
    assert call_state["cwd"] == "/project"
