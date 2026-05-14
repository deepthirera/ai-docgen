import os

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel

EXIT_COMMANDS = {"exit", "quit"}


class ConsoleApp:
    def __init__(
        self,
        agent,
        thread_id: str | None = None,
        resumed: bool = False,
    ):
        self.agent = agent
        self.console = Console()
        self.thread_id = thread_id or "default"
        self.resumed = resumed
        self.cwd = os.getcwd()

    async def run(self) -> None:
        self._print_welcome()

        while True:
            query = self.console.input("\n[cyan]You:[/cyan] ").strip()

            if not query:
                continue

            if query.lower() in EXIT_COMMANDS:
                self._print_resume_hint()
                break

            try:
                response = await self.agent.ainvoke(query, thread_id=self.thread_id)
                self.console.print(
                    Panel(
                        Markdown(response),
                        title="[green]Assistant[/green]",
                        border_style="green",
                    )
                )
            except Exception as e:
                self.console.print(
                    Panel(
                        f"[bold red]Error:[/bold red] {escape(str(e))}",
                        border_style="red",
                    )
                )

    def _print_welcome(self) -> None:
        self.console.print("[bold]Doc Generation Assistant[/bold] — type 'exit' to quit")
        if self.resumed:
            self.console.print(
                f"Resuming conversation [bold cyan]{escape(self.thread_id)}[/bold cyan]."
            )
        else:
            self.console.print(
                f"New session started. Thread ID: [bold cyan]{escape(self.thread_id)}[/bold cyan]"
            )
        self.console.print("-" * 40)

    def _print_resume_hint(self) -> None:
        message = (
            f"[yellow]Goodbye![/yellow] To continue this conversation later, run:\n"
            f"[bold]ai_docgen --thread-id {escape(self.thread_id)}[/bold]"
        )
        self.console.print(Panel(message, border_style="yellow"))
