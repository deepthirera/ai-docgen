from pathlib import Path
from langchain.tools import tool
from langgraph.prebuilt import ToolRuntime

@tool
def read_file(relative_path: str, runtime: ToolRuntime):
    """Read a file from the project directory given its path relative to the project root."""

    cwd = runtime.state["cwd"]
    root = Path(cwd).resolve()
    target = (root / relative_path).resolve()
    if not target.is_relative_to(root):
        return "Error: path escapes project directory"
    try:
        return target.read_text()
    except FileNotFoundError:
        return f"Error: file not found: {relative_path}"