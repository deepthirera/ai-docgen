"""Tests for ai_docgen.tools.indexer."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_docgen.tools.indexer import (
    _TokenCounter,
    _build_file_manifest,
    _collect_source_files,
    get_repo_structure,
    index_repo,
    index_repos,
)


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """Minimal fake repo with source files in a realistic layout."""
    (tmp_path / "src" / "app").mkdir(parents=True)
    (tmp_path / "src" / "app" / "main.py").write_text("def main(): pass")
    (tmp_path / "src" / "app" / "utils.py").write_text("def helper(): pass")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_main.py").write_text("def test_main(): pass")
    (tmp_path / "README.md").write_text("# Project")
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'app'")
    return tmp_path


# ── _collect_source_files ─────────────────────────────────────────────────────

def test_collect_finds_source_files(repo: Path):
    files = _collect_source_files(repo)
    names = {Path(f).name for f in files}
    assert {"main.py", "utils.py", "test_main.py", "README.md", "pyproject.toml"} <= names


def test_collect_skips_noise_dirs(tmp_path: Path):
    for skip in (".git", ".venv", "node_modules", "__pycache__", "dist", "build"):
        d = tmp_path / skip
        d.mkdir()
        (d / "should_not_appear.py").write_text("x = 1")
    (tmp_path / "real.py").write_text("x = 1")

    files = _collect_source_files(tmp_path)
    names = [Path(f).name for f in files]
    assert "should_not_appear.py" not in names
    assert "real.py" in names


def test_collect_ignores_unsupported_extensions(tmp_path: Path):
    (tmp_path / "binary.exe").write_text("")
    (tmp_path / "image.png").write_text("")
    (tmp_path / "script.py").write_text("x = 1")

    files = _collect_source_files(tmp_path)
    names = [Path(f).name for f in files]
    assert "binary.exe" not in names
    assert "image.png" not in names
    assert "script.py" in names


def test_collect_returns_empty_for_empty_dir(tmp_path: Path):
    assert _collect_source_files(tmp_path) == []


# ── _build_file_manifest ──────────────────────────────────────────────────────

def test_manifest_groups_under_src(tmp_path: Path):
    files = [
        str(tmp_path / "src" / "payments" / "routes.py"),
        str(tmp_path / "src" / "payments" / "models.py"),
        str(tmp_path / "src" / "auth" / "tokens.py"),
    ]
    manifest = _build_file_manifest(tmp_path, files)
    assert set(manifest.keys()) == {"payments", "auth"}
    assert len(manifest["payments"]) == 2
    assert len(manifest["auth"]) == 1


def test_manifest_groups_under_lib(tmp_path: Path):
    files = [str(tmp_path / "lib" / "core" / "base.ts")]
    manifest = _build_file_manifest(tmp_path, files)
    assert "core" in manifest


def test_manifest_groups_top_level_dir(tmp_path: Path):
    files = [
        str(tmp_path / "frontend" / "app.tsx"),
        str(tmp_path / "backend" / "server.py"),
    ]
    manifest = _build_file_manifest(tmp_path, files)
    assert "frontend" in manifest
    assert "backend" in manifest


def test_manifest_keys_root_for_flat_files(tmp_path: Path):
    files = [str(tmp_path / "main.py")]
    manifest = _build_file_manifest(tmp_path, files)
    assert "root" in manifest
    assert manifest["root"] == ["main.py"]


def test_manifest_values_are_relative_paths(tmp_path: Path):
    # Values are full relative paths from root; the key is the component name
    files = [str(tmp_path / "src" / "app" / "main.py")]
    manifest = _build_file_manifest(tmp_path, files)
    assert manifest["app"] == ["src/app/main.py"]


# ── _TokenCounter ─────────────────────────────────────────────────────────────

def test_token_counter_string():
    tc = _TokenCounter()
    assert tc.token_count("abcd") == 1       # 4 chars → 4//4 = 1
    assert tc.token_count("a" * 400) == 100  # 400 chars → 100 tokens


def test_token_counter_list_input():
    tc = _TokenCounter()
    result = tc.token_count(["hello", "world"])
    assert isinstance(result, int)
    assert result >= 1


def test_token_counter_minimum_is_one():
    tc = _TokenCounter()
    assert tc.token_count("") == 1
    assert tc.token_count("ab") == 1  # 2 chars → 2//4 = 0, clamped to 1


# ── index_repo ────────────────────────────────────────────────────────────────

def test_index_repo_returns_required_keys(repo: Path):
    with patch("ai_docgen.tools.indexer._run_repomap", return_value="repo map text"):
        result = json.loads(index_repo.invoke({"repo_path": str(repo)}))

    assert "summary" in result
    assert "file_manifest" in result
    assert "file_count" in result


def test_index_repo_file_count_matches_collected(repo: Path):
    with patch("ai_docgen.tools.indexer._run_repomap", return_value=""):
        result = json.loads(index_repo.invoke({"repo_path": str(repo)}))

    assert result["file_count"] == len(_collect_source_files(repo))


def test_index_repo_summary_from_repomap(repo: Path):
    with patch("ai_docgen.tools.indexer._run_repomap", return_value="def main(): ..."):
        result = json.loads(index_repo.invoke({"repo_path": str(repo)}))

    assert result["summary"] == "def main(): ..."


def test_index_repo_invalid_path():
    result = json.loads(index_repo.invoke({"repo_path": "/nonexistent/path"}))
    assert "error" in result


def test_index_repo_empty_dir(tmp_path: Path):
    result = json.loads(index_repo.invoke({"repo_path": str(tmp_path)}))
    assert "error" in result


# ── index_repos ───────────────────────────────────────────────────────────────

@pytest.fixture()
def two_repos(tmp_path: Path) -> tuple[Path, Path]:
    frontend = tmp_path / "ui"
    backend = tmp_path / "api"
    frontend.mkdir()
    backend.mkdir()
    (frontend / "app.tsx").write_text("export default function App() {}")
    (backend / "main.py").write_text("def main(): pass")
    return frontend, backend


def test_index_repos_labeled(two_repos: tuple[Path, Path]):
    frontend, backend = two_repos
    with patch("ai_docgen.tools.indexer._run_repomap", return_value=""):
        result = json.loads(index_repos.invoke({
            "repos": {"frontend": str(frontend), "backend": str(backend)},
        }))

    assert set(result["repos"].keys()) == {"frontend", "backend"}


def test_index_repos_each_repo_has_required_keys(two_repos: tuple[Path, Path]):
    frontend, backend = two_repos
    with patch("ai_docgen.tools.indexer._run_repomap", return_value="summary"):
        result = json.loads(index_repos.invoke({
            "repos": {"frontend": str(frontend), "backend": str(backend)},
        }))

    for repo in result["repos"].values():
        assert "summary" in repo
        assert "file_manifest" in repo
        assert "file_count" in repo


def test_index_repos_invalid_path_reports_error(two_repos: tuple[Path, Path]):
    frontend, _ = two_repos
    with patch("ai_docgen.tools.indexer._run_repomap", return_value=""):
        result = json.loads(index_repos.invoke({
            "repos": {"frontend": str(frontend), "missing": "/no/such/path"},
        }))

    assert "error" in result["repos"]["missing"]
    assert "summary" in result["repos"]["frontend"]


def test_index_repos_preserves_per_repo_isolation(two_repos: tuple[Path, Path]):
    frontend, backend = two_repos
    calls = []

    def capture_repomap(root, files, token_budget):
        calls.append({"root": root, "budget": token_budget})
        return ""

    with patch("ai_docgen.tools.indexer._run_repomap", side_effect=capture_repomap):
        index_repos.invoke({
            "repos": {"frontend": str(frontend), "backend": str(backend)},
            "token_budget_per_repo": 512,
        })

    assert len(calls) == 2
    assert all(c["budget"] == 512 for c in calls)
    roots = {c["root"] for c in calls}
    assert frontend.resolve() in roots
    assert backend.resolve() in roots


# ── get_repo_structure ────────────────────────────────────────────────────────

def test_get_repo_structure_single_repo(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    result = json.loads(get_repo_structure.invoke({"current_folder_path": str(tmp_path)}))
    assert result["type"] == "single"
    assert tmp_path.name in result["repos"]
    assert result["repos"][tmp_path.name] == str(tmp_path)


def test_get_repo_structure_multi_repo(tmp_path: Path):
    for name in ("frontend", "backend"):
        (tmp_path / name).mkdir()
        (tmp_path / name / ".git").mkdir()
    result = json.loads(get_repo_structure.invoke({"current_folder_path": str(tmp_path)}))
    assert result["type"] == "multi"
    assert set(result["repos"].keys()) == {"frontend", "backend"}


def test_get_repo_structure_multi_ignores_non_repos(tmp_path: Path):
    (tmp_path / "repo-a" / ".git").mkdir(parents=True)
    (tmp_path / "not-a-repo").mkdir()          # no .git
    (tmp_path / "some-file.txt").write_text("x")
    result = json.loads(get_repo_structure.invoke({"current_folder_path": str(tmp_path)}))
    assert result["type"] == "multi"
    assert "repo-a" in result["repos"]
    assert "not-a-repo" not in result["repos"]


def test_get_repo_structure_unknown_when_no_git(tmp_path: Path):
    (tmp_path / "just-a-folder").mkdir()
    result = json.loads(get_repo_structure.invoke({"current_folder_path": str(tmp_path)}))
    assert result["type"] == "unknown"
    assert result["repos"] == {}


def test_get_repo_structure_invalid_path():
    result = json.loads(get_repo_structure.invoke({"current_folder_path": "/no/such/path"}))
    assert "error" in result


def test_get_repo_structure_single_takes_priority_over_children(tmp_path: Path):
    # .git in current dir → single, even if children also have .git
    (tmp_path / ".git").mkdir()
    child = tmp_path / "sub"
    child.mkdir()
    (child / ".git").mkdir()
    result = json.loads(get_repo_structure.invoke({"current_folder_path": str(tmp_path)}))
    assert result["type"] == "single"
