"""Tests for ConsoleApp."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture()
def mock_agent():
    agent = MagicMock()
    agent.ainvoke = AsyncMock(return_value="Here is your documentation summary.")
    return agent


@pytest.fixture()
def app(mock_agent):
    from ai_docgen.console import ConsoleApp
    return ConsoleApp(agent=mock_agent, thread_id="test-thread")


# ── init ──────────────────────────────────────────────────────────────────────

def test_thread_id_set_explicitly(mock_agent):
    from ai_docgen.console import ConsoleApp
    app = ConsoleApp(agent=mock_agent, thread_id="my-thread")
    assert app.thread_id == "my-thread"


def test_thread_id_defaults_to_default(mock_agent):
    from ai_docgen.console import ConsoleApp
    app = ConsoleApp(agent=mock_agent)
    assert app.thread_id == "default"


def test_resumed_defaults_to_false(mock_agent):
    from ai_docgen.console import ConsoleApp
    app = ConsoleApp(agent=mock_agent)
    assert app.resumed is False


# ── _print_welcome ────────────────────────────────────────────────────────────

def test_welcome_shows_thread_id(app):
    with patch.object(app.console, "print") as mock_print:
        app._print_welcome()
    output = " ".join(str(c) for c in mock_print.call_args_list)
    assert "test-thread" in output


def test_welcome_new_session_message(mock_agent):
    from ai_docgen.console import ConsoleApp
    app = ConsoleApp(agent=mock_agent, thread_id="t1", resumed=False)
    with patch.object(app.console, "print") as mock_print:
        app._print_welcome()
    output = " ".join(str(c) for c in mock_print.call_args_list)
    assert "New session" in output


def test_welcome_resumed_message(mock_agent):
    from ai_docgen.console import ConsoleApp
    app = ConsoleApp(agent=mock_agent, thread_id="t1", resumed=True)
    with patch.object(app.console, "print") as mock_print:
        app._print_welcome()
    output = " ".join(str(c) for c in mock_print.call_args_list)
    assert "Resuming" in output


# ── _print_resume_hint ────────────────────────────────────────────────────────

def _panel_text(mock_print) -> str:
    """Extract text from all Panel renderables passed to a mocked console.print."""
    parts = []
    for call in mock_print.call_args_list:
        arg = call[0][0]
        parts.append(str(arg.renderable) if hasattr(arg, "renderable") else str(arg))
    return " ".join(parts)


def test_resume_hint_includes_thread_id(app):
    with patch.object(app.console, "print") as mock_print:
        app._print_resume_hint()
    assert "test-thread" in _panel_text(mock_print)


# ── run loop ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_run_invokes_agent_with_query(mock_agent):
    from ai_docgen.console import ConsoleApp
    app = ConsoleApp(agent=mock_agent, thread_id="t1")

    inputs = iter(["Generate docs for my payments service", "exit"])
    with patch.object(app.console, "input", side_effect=inputs):
        with patch.object(app.console, "print"):
            await app.run()

    mock_agent.ainvoke.assert_called_once_with(
        "Generate docs for my payments service",
        thread_id="t1",
    )


@pytest.mark.asyncio
async def test_run_skips_empty_input(mock_agent):
    from ai_docgen.console import ConsoleApp
    app = ConsoleApp(agent=mock_agent, thread_id="t1")

    inputs = iter(["", "exit"])
    with patch.object(app.console, "input", side_effect=inputs):
        with patch.object(app.console, "print"):
            await app.run()

    mock_agent.ainvoke.assert_not_called()


@pytest.mark.asyncio
async def test_run_handles_agent_error_gracefully(mock_agent):
    from ai_docgen.console import ConsoleApp
    mock_agent.ainvoke = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
    app = ConsoleApp(agent=mock_agent, thread_id="t1")

    inputs = iter(["Generate docs", "exit"])
    with patch.object(app.console, "input", side_effect=inputs):
        with patch.object(app.console, "print") as mock_print:
            await app.run()  # must not raise

    assert "LLM unavailable" in _panel_text(mock_print)


@pytest.mark.asyncio
async def test_run_exits_on_quit(mock_agent):
    from ai_docgen.console import ConsoleApp
    app = ConsoleApp(agent=mock_agent, thread_id="t1")

    inputs = iter(["quit"])
    with patch.object(app.console, "input", side_effect=inputs):
        with patch.object(app.console, "print"):
            await app.run()  # must exit cleanly, not loop forever
