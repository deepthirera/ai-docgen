"""Tests for app-wide constants and path helpers."""

from pathlib import Path


# ── directory / file name constants ──────────────────────────────────────────

def test_work_dir_name_is_hidden():
    from ai_docgen.constants import AI_DOCGEN_WORK_DIR
    assert AI_DOCGEN_WORK_DIR.startswith(".")


def test_outline_file_is_yaml():
    from ai_docgen.constants import OUTLINE_FILE
    assert OUTLINE_FILE.endswith(".yaml")


def test_review_file_is_yaml():
    from ai_docgen.constants import REVIEW_FILE
    assert REVIEW_FILE.endswith(".yaml")


def test_rules_file_exists_as_constant():
    from ai_docgen.constants import RULES_FILE
    assert RULES_FILE  # non-empty


def test_defaults_dir_is_path():
    from ai_docgen.constants import DEFAULTS_DIR
    assert isinstance(DEFAULTS_DIR, Path)


# ── get_work_dir helper ───────────────────────────────────────────────────────

def test_get_work_dir_returns_path(tmp_path):
    from ai_docgen.constants import get_work_dir
    result = get_work_dir(str(tmp_path))
    assert isinstance(result, Path)


def test_get_work_dir_is_child_of_cwd(tmp_path):
    from ai_docgen.constants import get_work_dir, AI_DOCGEN_WORK_DIR
    result = get_work_dir(str(tmp_path))
    assert result == tmp_path / AI_DOCGEN_WORK_DIR


def test_get_work_dir_accepts_path_object(tmp_path):
    from ai_docgen.constants import get_work_dir
    result = get_work_dir(tmp_path)
    assert isinstance(result, Path)


# ── outline_path helper ───────────────────────────────────────────────────────

def test_outline_path_inside_work_dir(tmp_path):
    from ai_docgen.constants import outline_path, get_work_dir, OUTLINE_FILE
    result = outline_path(str(tmp_path))
    assert result == get_work_dir(str(tmp_path)) / OUTLINE_FILE


def test_outline_path_has_yaml_suffix(tmp_path):
    from ai_docgen.constants import outline_path
    assert outline_path(str(tmp_path)).suffix == ".yaml"
