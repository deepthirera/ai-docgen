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


# ── _slugify helper ──────────────────────────────────────────────────────────

def test_slugify_lowercases():
    from ai_docgen.constants import _slugify
    assert _slugify("Architecture Doc") == "architecture-doc"


def test_slugify_spaces_to_hyphens():
    from ai_docgen.constants import _slugify
    assert _slugify("my document title") == "my-document-title"


def test_slugify_strips_md_extension():
    from ai_docgen.constants import _slugify
    assert _slugify("architecture.md") == "architecture"


def test_slugify_removes_special_chars():
    from ai_docgen.constants import _slugify
    assert _slugify("system: overview!") == "system-overview"


def test_slugify_collapses_underscores_to_hyphens():
    from ai_docgen.constants import _slugify
    assert _slugify("my_doc") == "my-doc"


# ── outline_path helper ───────────────────────────────────────────────────────

def test_outline_path_inside_work_dir(tmp_path):
    from ai_docgen.constants import outline_path, get_work_dir, OUTLINE_FILE
    result = outline_path(str(tmp_path))
    assert result == get_work_dir(str(tmp_path)) / OUTLINE_FILE


def test_outline_path_has_yaml_suffix(tmp_path):
    from ai_docgen.constants import outline_path
    assert outline_path(str(tmp_path)).suffix == ".yaml"


def test_outline_path_with_doc_title_uses_slug_as_filename(tmp_path):
    from ai_docgen.constants import outline_path
    result = outline_path(tmp_path, "architecture.md")
    assert result.name == "architecture.yaml"


def test_outline_path_with_doc_title_still_inside_work_dir(tmp_path):
    from ai_docgen.constants import outline_path, get_work_dir
    result = outline_path(tmp_path, "architecture.md")
    assert result.parent == get_work_dir(tmp_path)


def test_outline_path_without_doc_title_falls_back_to_default(tmp_path):
    from ai_docgen.constants import outline_path, OUTLINE_FILE
    result = outline_path(tmp_path)
    assert result.name == OUTLINE_FILE


def test_outline_path_doc_title_with_spaces_is_slugified(tmp_path):
    from ai_docgen.constants import outline_path
    result = outline_path(tmp_path, "business problem.md")
    assert result.name == "business-problem.yaml"


# ── intermediate_path helper ──────────────────────────────────────────────────

def test_intermediate_path_is_inside_work_dir(tmp_path):
    from ai_docgen.constants import intermediate_path, get_work_dir
    result = intermediate_path(tmp_path, "arch.md")
    assert str(result).startswith(str(get_work_dir(tmp_path)))


def test_intermediate_path_uses_doc_title_as_filename(tmp_path):
    from ai_docgen.constants import intermediate_path
    result = intermediate_path(tmp_path, "architecture.md")
    assert result.name == "architecture.md"


def test_intermediate_path_is_under_intermediate_dir(tmp_path):
    from ai_docgen.constants import intermediate_path, INTERMEDIATE_DIR
    result = intermediate_path(tmp_path, "arch.md")
    assert INTERMEDIATE_DIR in result.parts
