"""Tests for DocGenerationAgent graph."""

import logging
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
    assert agent.graph is not None


def test_agent_graph_has_repo_info_node(agent):
    nodes = list(agent.graph.get_graph().nodes.keys())
    assert "_repo_info_agent_node" in nodes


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


def test_build_run_config_adds_langsmith_callback_when_configured(mock_llm):
    from unittest.mock import patch, MagicMock
    from ai_docgen.agent import DocGenerationAgent

    fake_handler = MagicMock()
    with patch("ai_docgen.agent.get_langsmith_handler", return_value=fake_handler):
        agent = DocGenerationAgent(llm=mock_llm)
        config = agent._build_run_config("sess-1")

    assert fake_handler in config["callbacks"]


def test_build_run_config_omits_callbacks_when_langsmith_not_configured(mock_llm):
    from unittest.mock import patch
    from ai_docgen.agent import DocGenerationAgent

    with patch("ai_docgen.agent.get_langsmith_handler", return_value=None):
        agent = DocGenerationAgent(llm=mock_llm)
        config = agent._build_run_config("sess-1")

    assert "callbacks" not in config


def test_build_run_config_passes_thread_id_to_langsmith(mock_llm):
    from unittest.mock import patch, MagicMock
    from ai_docgen.agent import DocGenerationAgent

    fake_handler = MagicMock()
    captured = {}

    def fake_get_handler(session_id):
        captured["session_id"] = session_id
        return fake_handler

    with patch("ai_docgen.agent.get_langsmith_handler", side_effect=fake_get_handler):
        agent = DocGenerationAgent(llm=mock_llm)
        agent._build_run_config("my-session")

    assert captured["session_id"] == "my-session"


# ── ainvoke ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ainvoke_passes_user_message(mock_llm):
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.aget_state = AsyncMock(return_value=MagicMock(tasks=[]))
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [AIMessage(content="done")]
    })

    agent = DocGenerationAgent(llm=mock_llm)
    agent.graph = mock_graph

    await agent.ainvoke("Generate docs for the payments service", thread_id="t1")

    call_args = mock_graph.ainvoke.call_args
    messages = call_args[0][0]["messages"]
    assert isinstance(messages[0], HumanMessage)
    assert "payments service" in messages[0].content


@pytest.mark.asyncio
async def test_ainvoke_passes_cwd_in_state(mock_llm):
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.aget_state = AsyncMock(return_value=MagicMock(tasks=[]))
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [AIMessage(content="done")]
    })

    agent = DocGenerationAgent(llm=mock_llm, cwd="/my/project")
    agent.graph = mock_graph

    await agent.ainvoke("Generate docs", thread_id="t1")

    input_state = mock_graph.ainvoke.call_args[0][0]
    assert input_state["cwd"] == "/my/project"


@pytest.mark.asyncio
async def test_ainvoke_passes_thread_id(mock_llm):
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.aget_state = AsyncMock(return_value=MagicMock(tasks=[]))
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [AIMessage(content="done")]
    })

    agent = DocGenerationAgent(llm=mock_llm, cwd="/repo")
    agent.graph = mock_graph

    await agent.ainvoke("Generate docs", thread_id="session-42")

    config = mock_graph.ainvoke.call_args.kwargs["config"]
    assert config["configurable"]["thread_id"] == "session-42"


@pytest.mark.asyncio
async def test_ainvoke_returns_last_ai_message(mock_llm):
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.aget_state = AsyncMock(return_value=MagicMock(tasks=[]))
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [
            HumanMessage(content="Generate docs"),
            AIMessage(content="Indexing complete."),
        ]
    })

    agent = DocGenerationAgent(llm=mock_llm, cwd="/repo")
    agent.graph = mock_graph

    result = await agent.ainvoke("Generate docs", thread_id="t1")
    assert result == "Indexing complete."


def test_cwd_baked_into_system_prompt(mock_llm):
    from ai_docgen.agent import DocGenerationAgent
    agent = DocGenerationAgent(llm=mock_llm, cwd="/my/project")
    assert agent.cwd == "/my/project"


# ── DocState schema additions ─────────────────────────────────────────────────

def test_doc_state_has_repo_index_field():
    from ai_docgen.agent import DocState
    assert "repo_index" in DocState.__annotations__


def test_doc_state_has_outline_field():
    from ai_docgen.agent import DocState
    assert "outline" in DocState.__annotations__


def test_doc_state_does_not_have_user_config_field():
    from ai_docgen.agent import DocState
    assert "user_config" not in DocState.__annotations__


@pytest.mark.asyncio
async def test_repo_info_agent_node_passes_langgraph_config_to_inner_agent(mock_llm):
    from langchain_core.runnables import RunnableConfig
    from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
    from ai_docgen.agent import DocGenerationAgent

    captured = {}

    async def fake_ainvoke(inp, config=None):
        captured["config"] = config
        return {"messages": [AIMessage(content="done"), ToolMessage(content='{"file_count": 1}', tool_call_id="1", name="index_repo")]}

    agent = DocGenerationAgent(llm=mock_llm)
    agent.repo_info_agent = MagicMock()
    agent.repo_info_agent.ainvoke = fake_ainvoke

    run_config = RunnableConfig(configurable={"thread_id": "t-test"})
    state = {
        "messages": [HumanMessage(content="Generate docs")],
        "cwd": "/repo",
        "doc_title": "doc.md",
        "doc_description": "desc",
        "length_constraint": "",
        "repo_index": {},
        "outline": {},
    }
    await agent.repo_info_agent_node(state, run_config)

    assert captured.get("config") is run_config


def test_agent_graph_has_extract_metadata_node(agent):
    nodes = list(agent.graph.get_graph().nodes.keys())
    assert "_extract_doc_metadata_node" in nodes


def test_agent_graph_has_outline_node(agent):
    nodes = list(agent.graph.get_graph().nodes.keys())
    assert "_outline_node" in nodes


# ── _outline_node ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_outline_node_loads_existing_outline(mock_llm, tmp_path):
    from unittest.mock import patch, MagicMock
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.constants import outline_path
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    from langchain_core.messages import HumanMessage, AIMessage

    p = outline_path(tmp_path, "existing.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("document:\n  title: existing.md\n  description: existing\nsections: []\n")

    regenerated = Outline(
        document=OutlineDocument(title="existing.md", description="existing"),
        sections=[Section(id="s1", heading="1. Intro", description="Enhanced intro.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=regenerated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="Generate docs")],
        "cwd": str(tmp_path),
        "doc_title": "existing.md",
        "doc_description": "existing",
        "length_constraint": "",
        "repo_index": {},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        result = await agent.outline_node(state)
    assert result["outline"]["document"]["title"] == "existing.md"
    assert isinstance(result["messages"][0], AIMessage)


@pytest.mark.asyncio
async def test_outline_node_generates_returns_confirmation_message(mock_llm, tmp_path):
    from unittest.mock import MagicMock, AsyncMock, patch
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    from langchain_core.messages import HumanMessage, AIMessage

    generated = Outline(
        document=OutlineDocument(title="gen.md", description="generated"),
        sections=[Section(id="s1", heading="1. Intro", description="Intro.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=generated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="x")],
        "cwd": str(tmp_path),
        "doc_title": "gen.md",
        "doc_description": "generated",
        "length_constraint": "",
        "repo_index": {},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        result = await agent.outline_node(state)
    assert isinstance(result["messages"][0], AIMessage)
    assert "gen.yaml" in result["messages"][0].content


@pytest.mark.asyncio
async def test_outline_node_generates_when_missing(mock_llm, tmp_path):
    from unittest.mock import MagicMock, AsyncMock, patch
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section  # schema only
    from langchain_core.messages import HumanMessage

    generated = Outline(
        document=OutlineDocument(title="gen.md", description="generated"),
        sections=[Section(id="s1", heading="1. Intro", description="Intro section.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=generated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="Generate docs")],
        "cwd": str(tmp_path),
        "doc_title": "gen.md",
        "doc_description": "generated",
        "length_constraint": "",
        "repo_index": {"summary": "a small repo"},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        result = await agent.outline_node(state)
    assert result["outline"]["document"]["title"] == "gen.md"


@pytest.mark.asyncio
async def test_outline_node_writes_file_when_generated(mock_llm, tmp_path):
    from unittest.mock import MagicMock, AsyncMock, patch
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section  # schema only
    from ai_docgen.constants import outline_path
    from langchain_core.messages import HumanMessage

    generated = Outline(
        document=OutlineDocument(title="gen.md", description="generated"),
        sections=[Section(id="s1", heading="1. Intro", description="Intro.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=generated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="x")],
        "cwd": str(tmp_path),
        "doc_title": "gen.md",
        "doc_description": "generated",
        "length_constraint": "",
        "repo_index": {},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        await agent.outline_node(state)
    assert outline_path(tmp_path, "gen.md").exists()


# ── ainvoke interrupt handling ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ainvoke_sends_command_resume_when_interrupted(mock_llm):
    from unittest.mock import patch
    from langchain_core.messages import AIMessage
    from langgraph.types import Command
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.aget_state = AsyncMock(return_value=MagicMock(tasks=["some-task"]))
    mock_graph.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="continuing")]})

    agent = DocGenerationAgent(llm=mock_llm)
    agent.graph = mock_graph

    await agent.ainvoke("ready", thread_id="t1")

    call_args = mock_graph.ainvoke.call_args[0][0]
    assert isinstance(call_args, Command)
    assert call_args.resume == "ready"


@pytest.mark.asyncio
async def test_ainvoke_sends_human_message_when_not_interrupted(mock_llm):
    from langchain_core.messages import HumanMessage, AIMessage
    from ai_docgen.agent import DocGenerationAgent

    mock_graph = MagicMock()
    mock_graph.aget_state = AsyncMock(return_value=MagicMock(tasks=[]))
    mock_graph.ainvoke = AsyncMock(return_value={"messages": [AIMessage(content="done")]})

    agent = DocGenerationAgent(llm=mock_llm)
    agent.graph = mock_graph

    await agent.ainvoke("Generate docs", thread_id="t1")

    inp = mock_graph.ainvoke.call_args[0][0]
    assert isinstance(inp, dict)
    assert isinstance(inp["messages"][0], HumanMessage)


@pytest.mark.asyncio
async def test_ainvoke_returns_interrupt_value(mock_llm):
    from ai_docgen.agent import DocGenerationAgent
    from langgraph.types import Interrupt

    mock_graph = MagicMock()
    mock_graph.aget_state = AsyncMock(return_value=MagicMock(tasks=[]))
    mock_graph.ainvoke = AsyncMock(return_value={
        "messages": [],
        "__interrupt__": [Interrupt(value="Edit the file, then reply 'ready' to continue.", resumable=True, ns=[], when="during")],
    })

    agent = DocGenerationAgent(llm=mock_llm)
    agent.graph = mock_graph

    result = await agent.ainvoke("Generate docs", thread_id="t1")
    assert "ready" in result


# ── _outline_node regeneration path ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_outline_node_writes_regenerated_outline_to_disk(mock_llm, tmp_path):
    from unittest.mock import MagicMock, AsyncMock, patch
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.constants import outline_path
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    from langchain_core.messages import HumanMessage

    p = outline_path(tmp_path, "old.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("document:\n  title: old.md\n  description: old\nsections: []\n")

    regenerated = Outline(
        document=OutlineDocument(title="old.md", description="old"),
        sections=[Section(id="s1", heading="1. Enhanced", description="Detailed prompt.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=regenerated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="x")],
        "cwd": str(tmp_path),
        "doc_title": "old.md",
        "doc_description": "old",
        "length_constraint": "",
        "repo_index": {},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        await agent.outline_node(state)

    content = outline_path(tmp_path, "old.md").read_text()
    assert "Enhanced" in content


@pytest.mark.asyncio
async def test_outline_node_uses_regeneration_prompt_for_existing_outline(mock_llm, tmp_path):
    from unittest.mock import MagicMock, AsyncMock, patch, call
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.constants import outline_path
    from ai_docgen.prompts import OUTLINE_REGENERATION_PROMPT
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    from langchain_core.messages import HumanMessage, SystemMessage

    p = outline_path(tmp_path, "existing.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("document:\n  title: existing.md\n  description: desc\nsections: []\n")

    regenerated = Outline(
        document=OutlineDocument(title="existing.md", description="desc"),
        sections=[Section(id="s1", heading="1. Intro", description="d.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=regenerated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="x")],
        "cwd": str(tmp_path),
        "doc_title": "existing.md",
        "doc_description": "desc",
        "length_constraint": "",
        "repo_index": {},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        await agent.outline_node(state)

    invoke_args = structured_llm.ainvoke.call_args[0][0]
    system_msg = next(m for m in invoke_args if isinstance(m, SystemMessage))
    assert system_msg.content == OUTLINE_REGENERATION_PROMPT


@pytest.mark.asyncio
async def test_outline_node_existing_outline_included_in_prompt(mock_llm, tmp_path):
    from unittest.mock import MagicMock, AsyncMock, patch
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.constants import outline_path
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    from langchain_core.messages import HumanMessage, HumanMessage as HM

    p = outline_path(tmp_path, "t.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("document:\n  title: t.md\n  description: d\nsections: []\n")

    regenerated = Outline(
        document=OutlineDocument(title="t.md", description="d"),
        sections=[Section(id="s1", heading="1. X", description="desc.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=regenerated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="x")],
        "cwd": str(tmp_path),
        "doc_title": "t.md",
        "doc_description": "d",
        "length_constraint": "",
        "repo_index": {},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        await agent.outline_node(state)

    invoke_args = structured_llm.ainvoke.call_args[0][0]
    human_msg = next(m for m in invoke_args if isinstance(m, HM))
    assert "Existing outline" in human_msg.content


# ── OUTLINE_REGENERATION_PROMPT content ──────────────────────────────────────

def test_regeneration_prompt_instructs_preserve_structure():
    from ai_docgen.prompts import OUTLINE_REGENERATION_PROMPT
    lower = OUTLINE_REGENERATION_PROMPT.lower()
    assert "preserve" in lower or "keep" in lower or "existing" in lower


def test_regeneration_prompt_instructs_enhance_descriptions():
    from ai_docgen.prompts import OUTLINE_REGENERATION_PROMPT
    lower = OUTLINE_REGENERATION_PROMPT.lower()
    assert "enhance" in lower or "enrich" in lower or "description" in lower


def test_regeneration_prompt_differs_from_generation_prompt():
    from ai_docgen.prompts import OUTLINE_GENERATION_PROMPT, OUTLINE_REGENERATION_PROMPT
    assert OUTLINE_REGENERATION_PROMPT != OUTLINE_GENERATION_PROMPT


# ── _extract_repo_index ───────────────────────────────────────────────────────

def test_extract_repo_index_finds_index_repo_message():
    from langchain_core.messages import ToolMessage
    from ai_docgen.agent import DocGenerationAgent
    msgs = [ToolMessage(content='{"summary": "s", "file_count": 3}', tool_call_id="1", name="index_repo")]
    result = DocGenerationAgent._extract_repo_index(msgs)
    assert result["file_count"] == 3


def test_extract_repo_index_finds_index_repos_message():
    from langchain_core.messages import ToolMessage
    from ai_docgen.agent import DocGenerationAgent
    msgs = [ToolMessage(content='{"repos": {"backend": {}}}', tool_call_id="1", name="index_repos")]
    result = DocGenerationAgent._extract_repo_index(msgs)
    assert "repos" in result


def test_extract_repo_index_returns_empty_when_no_tool_messages():
    from langchain_core.messages import AIMessage
    from ai_docgen.agent import DocGenerationAgent
    result = DocGenerationAgent._extract_repo_index([AIMessage(content="hi")])
    assert result == {}


def test_extract_repo_index_prefers_last_matching_message():
    from langchain_core.messages import ToolMessage
    from ai_docgen.agent import DocGenerationAgent
    msgs = [
        ToolMessage(content='{"file_count": 1}', tool_call_id="1", name="index_repo"),
        ToolMessage(content='{"file_count": 9}', tool_call_id="2", name="index_repo"),
    ]
    result = DocGenerationAgent._extract_repo_index(msgs)
    assert result["file_count"] == 9


# ── METADATA_EXTRACTION_PROMPT content ───────────────────────────────────────

def test_metadata_prompt_instructs_to_derive_from_doc_type():
    from ai_docgen.prompts import METADATA_EXTRACTION_PROMPT
    assert "type" in METADATA_EXTRACTION_PROMPT.lower()


def test_metadata_prompt_has_examples():
    from ai_docgen.prompts import METADATA_EXTRACTION_PROMPT
    assert "functional" in METADATA_EXTRACTION_PROMPT.lower()
    assert "architecture" in METADATA_EXTRACTION_PROMPT.lower()


def test_metadata_prompt_has_fallback_instruction():
    from ai_docgen.prompts import METADATA_EXTRACTION_PROMPT
    # must tell the LLM what to do when no doc type is mentioned
    assert "documentation.md" in METADATA_EXTRACTION_PROMPT


def test_metadata_prompt_ends_with_md_instruction():
    from ai_docgen.prompts import METADATA_EXTRACTION_PROMPT
    assert ".md" in METADATA_EXTRACTION_PROMPT


# ── DocState section_outputs field ───────────────────────────────────────────

def test_doc_state_has_section_outputs_field():
    from ai_docgen.agent import DocState
    assert "section_outputs" in DocState.__annotations__


def test_section_outputs_reducer_merges_lists():
    import operator
    from ai_docgen.agent import DocState
    hint = DocState.__annotations__["section_outputs"]
    # Annotated metadata carries the reducer
    args = getattr(hint, "__metadata__", None) or hint.__args__[1:]
    assert operator.add in args


# ── graph structure additions ─────────────────────────────────────────────────

def test_agent_graph_has_section_node(agent):
    nodes = list(agent.graph.get_graph().nodes.keys())
    assert "_section_node" in nodes


def test_agent_graph_has_merge_node(agent):
    nodes = list(agent.graph.get_graph().nodes.keys())
    assert "_merge_node" in nodes


# ── route_sections ────────────────────────────────────────────────────────────

def test_route_sections_returns_one_send_per_section(agent):
    from langgraph.types import Send
    state = {
        "cwd": "/project",
        "doc_title": "arch.md",
        "repo_index": {"file_count": 3},
        "outline": {
            "sections": [
                {"id": "overview", "heading": "1. Overview", "description": "d"},
                {"id": "design", "heading": "2. Design", "description": "d"},
            ]
        },
    }
    sends = agent.route_sections(state)
    assert len(sends) == 2
    assert all(isinstance(s, Send) for s in sends)


def test_route_sections_each_send_targets_section_node(agent):
    from langgraph.types import Send
    state = {
        "cwd": "/project",
        "doc_title": "arch.md",
        "repo_index": {},
        "outline": {
            "sections": [{"id": "s1", "heading": "1. H", "description": "d"}]
        },
    }
    sends = agent.route_sections(state)
    assert sends[0].node == "_section_node"


def test_route_sections_send_carries_cwd(agent):
    state = {
        "cwd": "/my/project",
        "doc_title": "arch.md",
        "repo_index": {},
        "outline": {
            "sections": [{"id": "s1", "heading": "1. H", "description": "d"}]
        },
    }
    sends = agent.route_sections(state)
    assert sends[0].arg["cwd"] == "/my/project"


def test_route_sections_send_carries_section_outline(agent):
    section = {"id": "overview", "heading": "1. Overview", "description": "d"}
    state = {
        "cwd": "/project",
        "doc_title": "arch.md",
        "repo_index": {},
        "outline": {"sections": [section]},
    }
    sends = agent.route_sections(state)
    assert sends[0].arg["section_outline"] == section


def test_route_sections_send_carries_repo_index(agent):
    state = {
        "cwd": "/project",
        "doc_title": "arch.md",
        "repo_index": {"file_count": 7},
        "outline": {
            "sections": [{"id": "s1", "heading": "1. H", "description": "d"}]
        },
    }
    sends = agent.route_sections(state)
    assert sends[0].arg["repo_index"] == {"file_count": 7}


def test_route_sections_empty_outline_returns_no_sends(agent):
    state = {
        "cwd": "/project",
        "doc_title": "arch.md",
        "repo_index": {},
        "outline": {"sections": []},
    }
    assert agent.route_sections(state) == []


# ── merge_node ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_merge_node_writes_document_file(agent, tmp_path):
    from langchain_core.messages import AIMessage

    state = {
        "cwd": str(tmp_path),
        "doc_title": "architecture",
        "outline": {
            "sections": [
                {"id": "overview", "heading": "1. Overview"},
                {"id": "design", "heading": "2. Design"},
            ]
        },
        "section_outputs": [
            {"section_id": "overview", "content": "Overview content."},
            {"section_id": "design", "content": "Design content."},
        ],
    }
    await agent.merge_node(state)

    from ai_docgen.constants import intermediate_path
    out = intermediate_path(tmp_path, "architecture.md")
    assert out.exists()


@pytest.mark.asyncio
async def test_merge_node_sorts_by_outline_order(agent, tmp_path):
    state = {
        "cwd": str(tmp_path),
        "doc_title": "arch.md",
        "outline": {
            "sections": [
                {"id": "overview", "heading": "1. Overview"},
                {"id": "design", "heading": "2. Design"},
            ]
        },
        "section_outputs": [
            {"section_id": "design", "content": "Design content."},
            {"section_id": "overview", "content": "Overview content."},
        ],
    }
    await agent.merge_node(state)

    from ai_docgen.constants import intermediate_path
    content = intermediate_path(tmp_path, "arch").read_text()
    assert content.index("Overview content.") < content.index("Design content.")


@pytest.mark.asyncio
async def test_merge_node_returns_ai_message(agent, tmp_path):
    from langchain_core.messages import AIMessage

    state = {
        "cwd": str(tmp_path),
        "doc_title": "arch.md",
        "outline": {"sections": [{"id": "s1", "heading": "1. H"}]},
        "section_outputs": [{"section_id": "s1", "content": "Content."}],
    }
    result = await agent.merge_node(state)
    assert isinstance(result["messages"][0], AIMessage)


@pytest.mark.asyncio
async def test_merge_node_message_mentions_output_path(agent, tmp_path):
    from langchain_core.messages import AIMessage

    state = {
        "cwd": str(tmp_path),
        "doc_title": "arch.md",
        "outline": {"sections": [{"id": "s1", "heading": "1. H"}]},
        "section_outputs": [{"section_id": "s1", "content": "Content."}],
    }
    result = await agent.merge_node(state)
    assert "intermediate" in result["messages"][0].content


# ── extract_user_query node ───────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_extract_user_query_sets_title_and_description(mock_llm):
    from langchain_core.messages import HumanMessage
    from ai_docgen.agent import DocGenerationAgent, DocMetadata

    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=DocMetadata(
        doc_title="api-reference.md",
        doc_description="REST API reference for the payments service",
    ))
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm)
    state = {"messages": [HumanMessage(content="Generate API docs for payments")]}
    result = await agent.extract_user_query(state)

    assert result["doc_title"] == "api-reference.md"
    assert result["doc_description"] == "REST API reference for the payments service"


# ── _log_state ────────────────────────────────────────────────────────────────

def test_log_state_emits_debug_with_node_name(caplog):
    from ai_docgen.agent import DocGenerationAgent
    from langchain_core.messages import HumanMessage

    state = {
        "messages": [HumanMessage(content="Generate docs")],
        "cwd": "/my/project",
        "doc_title": "arch.md",
        "doc_description": "architecture doc",
        "repo_index": {"file_count": 5},
    }
    with caplog.at_level(logging.DEBUG, logger="ai_docgen.agent"):
        DocGenerationAgent._log_state(state, "test_node")

    assert "test_node" in caplog.text


def test_log_state_includes_doc_title(caplog):
    from ai_docgen.agent import DocGenerationAgent
    from langchain_core.messages import HumanMessage

    state = {
        "messages": [HumanMessage(content="x")],
        "cwd": "/p",
        "doc_title": "my-doc.md",
        "doc_description": "",
        "repo_index": {},
    }
    with caplog.at_level(logging.DEBUG, logger="ai_docgen.agent"):
        DocGenerationAgent._log_state(state, "n")

    assert "my-doc.md" in caplog.text


def test_log_state_shows_message_count(caplog):
    from ai_docgen.agent import DocGenerationAgent
    from langchain_core.messages import HumanMessage, AIMessage

    state = {
        "messages": [HumanMessage(content="q"), AIMessage(content="a")],
        "cwd": "",
        "doc_title": "",
        "doc_description": "",
        "repo_index": {},
    }
    with caplog.at_level(logging.DEBUG, logger="ai_docgen.agent"):
        DocGenerationAgent._log_state(state, "n")

    assert "2" in caplog.text


@pytest.mark.asyncio
async def test_extract_user_query_passes_human_message_not_string(mock_llm):
    from langchain_core.messages import HumanMessage, SystemMessage
    from ai_docgen.agent import DocGenerationAgent, DocMetadata

    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=DocMetadata(
        doc_title="docs.md", doc_description="desc"
    ))
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm)
    msg = HumanMessage(content="Generate docs")
    await agent.extract_user_query({"messages": [msg]})

    call_messages = structured_llm.ainvoke.call_args[0][0]
    assert any(isinstance(m, SystemMessage) for m in call_messages)
    assert call_messages[-1] is msg  # the HumanMessage object, not a string


# ── length_constraint support ─────────────────────────────────────────────────

def test_doc_metadata_has_length_constraint_field():
    from ai_docgen.agent import DocMetadata
    assert "length_constraint" in DocMetadata.model_fields


def test_doc_state_has_length_constraint_field():
    from ai_docgen.agent import DocState
    assert "length_constraint" in DocState.__annotations__


def test_metadata_prompt_mentions_length_constraint():
    from ai_docgen.prompts import METADATA_EXTRACTION_PROMPT
    lower = METADATA_EXTRACTION_PROMPT.lower()
    assert "length" in lower or "page" in lower


def test_outline_generation_prompt_mentions_length_constraint():
    from ai_docgen.prompts import OUTLINE_GENERATION_PROMPT
    lower = OUTLINE_GENERATION_PROMPT.lower()
    assert "length" in lower or "page" in lower or "constraint" in lower


@pytest.mark.asyncio
async def test_extract_user_query_sets_length_constraint(mock_llm):
    from langchain_core.messages import HumanMessage
    from ai_docgen.agent import DocGenerationAgent, DocMetadata

    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=DocMetadata(
        doc_title="documentation.md",
        doc_description="one pager about business problem",
        length_constraint="one pager",
    ))
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm)
    state = {"messages": [HumanMessage(content="I want a one pager about the business problem")]}
    result = await agent.extract_user_query(state)

    assert result["length_constraint"] == "one pager"


@pytest.mark.asyncio
async def test_outline_node_includes_length_constraint_in_prompt(mock_llm, tmp_path):
    from unittest.mock import MagicMock, AsyncMock, patch
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    from langchain_core.messages import HumanMessage, HumanMessage as HM

    generated = Outline(
        document=OutlineDocument(title="doc.md", description="desc"),
        sections=[Section(id="s1", heading="1. Intro", description="d.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=generated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="one pager please")],
        "cwd": str(tmp_path),
        "doc_title": "doc.md",
        "doc_description": "desc",
        "length_constraint": "one pager",
        "repo_index": {},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        await agent.outline_node(state)

    invoke_args = structured_llm.ainvoke.call_args[0][0]
    human_msg = next(m for m in invoke_args if isinstance(m, HM))
    assert "one pager" in human_msg.content


# ── outline file named by doc title ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_outline_node_writes_file_with_slug_based_name(mock_llm, tmp_path):
    from unittest.mock import MagicMock, AsyncMock, patch
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    from ai_docgen.constants import outline_path
    from langchain_core.messages import HumanMessage

    generated = Outline(
        document=OutlineDocument(title="architecture.md", description="arch doc"),
        sections=[Section(id="s1", heading="1. Intro", description="d.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=generated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="arch docs")],
        "cwd": str(tmp_path),
        "doc_title": "architecture.md",
        "doc_description": "arch doc",
        "length_constraint": "",
        "repo_index": {},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        await agent.outline_node(state)

    assert outline_path(tmp_path, "architecture.md").exists()
    assert not outline_path(tmp_path).exists()


@pytest.mark.asyncio
async def test_outline_node_message_shows_slug_filename(mock_llm, tmp_path):
    from unittest.mock import MagicMock, AsyncMock, patch
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    from langchain_core.messages import HumanMessage, AIMessage

    generated = Outline(
        document=OutlineDocument(title="architecture.md", description="arch doc"),
        sections=[Section(id="s1", heading="1. Intro", description="d.")],
    )
    structured_llm = MagicMock()
    structured_llm.ainvoke = AsyncMock(return_value=generated)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)

    agent = DocGenerationAgent(llm=mock_llm, cwd=str(tmp_path))
    state = {
        "messages": [HumanMessage(content="x")],
        "cwd": str(tmp_path),
        "doc_title": "architecture.md",
        "doc_description": "arch doc",
        "length_constraint": "",
        "repo_index": {},
        "outline": {},
    }
    with patch("ai_docgen.agent.interrupt"):
        result = await agent.outline_node(state)

    assert isinstance(result["messages"][0], AIMessage)
    assert "architecture.yaml" in result["messages"][0].content
