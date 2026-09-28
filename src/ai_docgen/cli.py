import asyncio
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer()
console = Console()


@app.command()
def main(
    thread_id: Optional[str] = typer.Option(
        None, "--thread-id", help="Resume an existing session by its thread ID."
    ),
) -> None:
    """AI documentation generation assistant."""
    import logging
    import os
    from rich.logging import RichHandler
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.console import ConsoleApp
    from ai_docgen.config import get_settings

    settings = get_settings()
    if settings.langsmith_api_key:
        os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key)
        os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
        os.environ.setdefault("LANGCHAIN_TRACING_V2", settings.langchain_tracing_v2)

    logging.basicConfig(
        level=logging.WARNING,
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )
    logging.getLogger("ai_docgen").setLevel(logging.DEBUG)

    cwd = os.getcwd()
    agent = DocGenerationAgent(cwd=cwd)
    chat = ConsoleApp(
        agent=agent,
        thread_id=thread_id,
        resumed=thread_id is not None,
    )
    asyncio.run(chat.run())


if __name__ == "__main__":
    app()
