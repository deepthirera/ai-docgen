"""Codebase indexing tool using aider's RepoMap."""

import json
from pathlib import Path

from langchain_core.tools import tool

_SOURCE_EXTENSIONS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".java", ".rs",
    ".rb", ".cpp", ".c", ".h", ".cs", ".php", ".swift", ".kt",
    ".yaml", ".yml", ".toml", ".json", ".md",
}
_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".mypy_cache", "dist", "build"}


def _collect_source_files(root: Path) -> list[str]:
    return [
        str(p)
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix in _SOURCE_EXTENSIONS
        and not any(part in _SKIP_DIRS for part in p.parts)
    ]


def _build_file_manifest(root: Path, files: list[str]) -> dict[str, list[str]]:
    manifest: dict[str, list[str]] = {}
    for f in files:
        rel = Path(f).relative_to(root)
        parts = rel.parts
        if len(parts) > 1:
            key = parts[1] if parts[0] in ("src", "lib", "pkg") else parts[0]
        else:
            key = "root"
        manifest.setdefault(key, []).append(str(rel))
    return manifest


class _TokenCounter:
    """Minimal stub satisfying aider's RepoMap token_count interface."""

    def token_count(self, text: str | list) -> int:
        s = text if isinstance(text, str) else str(text)
        return max(1, len(s) // 4)


def _run_repomap(root: Path, files: list[str], token_budget: int) -> str:
    from aider.io import InputOutput
    from aider.repomap import RepoMap

    io = InputOutput(pretty=False, fancy_input=False, yes=True, root=str(root))
    rm = RepoMap(map_tokens=token_budget, root=str(root), main_model=_TokenCounter(), io=io)
    return rm.get_repo_map(chat_files=[], other_files=files) or ""


def _index_one(name: str, path_str: str, token_budget: int) -> dict:
    root = Path(path_str).resolve()
    if not root.is_dir():
        return {"error": f"Not a directory: {path_str}"}
    files = _collect_source_files(root)
    if not files:
        return {"error": "No source files found"}
    return {
        "path": str(root),
        "summary": _run_repomap(root, files, token_budget),
        "file_manifest": _build_file_manifest(root, files),
        "file_count": len(files),
    }


@tool
def index_repo(repo_path: str, token_budget: int = 2048) -> str:
    """Index a single code repository and return a structured summary.

    Produces a compact repo map (symbols, signatures, relationships) using
    aider's RepoMap, plus a file manifest mapping components to their files.

    Args:
        repo_path: Absolute or relative path to the repository root.
        token_budget: Max tokens for the repo map summary (default 2048).

    Returns:
        JSON with keys: summary, file_manifest, file_count.
    """
    root = Path(repo_path).resolve()
    if not root.is_dir():
        return json.dumps({"error": f"Not a directory: {repo_path}"})
    files = _collect_source_files(root)
    if not files:
        return json.dumps({"error": "No source files found", "path": str(root)})
    return json.dumps(
        {
            "summary": _run_repomap(root, files, token_budget),
            "file_manifest": _build_file_manifest(root, files),
            "file_count": len(files),
        },
        indent=2,
    )


@tool
def index_repos(repos: dict[str, str], token_budget_per_repo: int = 2048) -> str:
    """Index multiple repositories independently and return their summaries.

    Each repo is indexed with its own token budget so no single repo crowds
    out the others. Use this when documenting systems that span multiple
    services (e.g. a UI + backend, or microservices). The agent reads all
    summaries together to understand cross-repo flows.

    Args:
        repos: Dict mapping a readable label to the repo's path,
            e.g. {"frontend": "/path/to/ui", "backend": "/path/to/api"}.
            Pass the "repos" key from get_repo_structure directly.
        token_budget_per_repo: Max tokens per repo summary (default 2048).

    Returns:
        JSON with key "repos" mapping each label to its summary, file_manifest,
        and file_count.
    """
    result: dict[str, dict] = {}
    for name, path_str in repos.items():
        result[name] = _index_one(name, path_str, token_budget_per_repo)

    return json.dumps({"repos": result}, indent=2)


@tool
def get_repo_structure(current_folder_path: str) -> str:
    """Detect whether the given folder is a single repo or a group of repos.

    Checks for .git presence to determine structure:
    - If the folder itself contains .git → single repo
    - If subdirectories contain .git → multi-repo (returns all of them)

    Returns:
        JSON with keys:
            type  — "single" | "multi" | "unknown"
            repos — dict mapping repo name to its absolute path
    """
    current_dir = Path(current_folder_path).resolve()
    if not current_dir.is_dir():
        return json.dumps({"error": f"Not a directory: {current_folder_path}"})

    # User is already inside a repo
    if (current_dir / ".git").is_dir():
        return json.dumps({
            "type": "single",
            "repos": {current_dir.name: str(current_dir)},
        })

    # User is in a parent folder containing multiple repos
    child_repos = {
        p.name: str(p)
        for p in current_dir.iterdir()
        if p.is_dir() and (p / ".git").is_dir()
    }
    if child_repos:
        return json.dumps({"type": "multi", "repos": child_repos})

    return json.dumps({"type": "unknown", "repos": {}})
