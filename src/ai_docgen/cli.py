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
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.console import ConsoleApp

    import os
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
