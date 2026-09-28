"""Tests for the read_file tool."""

from unittest.mock import MagicMock


def _make_runtime(cwd: str) -> MagicMock:
    runtime = MagicMock()
    runtime.state = {"cwd": cwd}
    return runtime


# ── read_file tool ────────────────────────────────────────────────────────────

def test_reads_file_within_cwd(tmp_path):
    from ai_docgen.tools.file_reader import read_file
    (tmp_path / "main.py").write_text("print('hello')")
    result = read_file.func("main.py", _make_runtime(str(tmp_path)))
    assert result == "print('hello')"


def test_reads_nested_file(tmp_path):
    from ai_docgen.tools.file_reader import read_file
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "utils.py").write_text("x = 1")
    result = read_file.func("src/utils.py", _make_runtime(str(tmp_path)))
    assert result == "x = 1"


def test_blocks_path_traversal(tmp_path):
    from ai_docgen.tools.file_reader import read_file
    result = read_file.func("../../etc/passwd", _make_runtime(str(tmp_path)))
    assert "Error" in result


def test_blocks_absolute_path_outside_cwd(tmp_path):
    from ai_docgen.tools.file_reader import read_file
    result = read_file.func("/etc/passwd", _make_runtime(str(tmp_path)))
    assert "Error" in result


def test_file_not_found_returns_error(tmp_path):
    from ai_docgen.tools.file_reader import read_file
    result = read_file.func("missing.py", _make_runtime(str(tmp_path)))
    assert "Error" in result


def test_file_not_found_includes_path_in_message(tmp_path):
    from ai_docgen.tools.file_reader import read_file
    result = read_file.func("no_such_file.py", _make_runtime(str(tmp_path)))
    assert "no_such_file.py" in result
