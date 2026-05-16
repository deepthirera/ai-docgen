"""Tests for outline schema models and DocGenerationAgent outline helpers."""

from pathlib import Path
import yaml
import pytest


# ── _find_outline ─────────────────────────────────────────────────────────────

def test_find_outline_returns_exists_false_when_missing(tmp_path):
    from ai_docgen.agent import DocGenerationAgent
    result = DocGenerationAgent._find_outline(str(tmp_path))
    assert result["exists"] is False


def test_find_outline_returns_path_when_missing(tmp_path):
    from ai_docgen.agent import DocGenerationAgent
    result = DocGenerationAgent._find_outline(str(tmp_path))
    assert result["path"].endswith("outline.yaml")


def test_find_outline_returns_exists_true_when_present(tmp_path):
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.constants import outline_path
    p = outline_path(tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text("document:\n  title: test\n")
    result = DocGenerationAgent._find_outline(str(tmp_path))
    assert result["exists"] is True


def test_find_outline_returns_content_when_present(tmp_path):
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.constants import outline_path
    p = outline_path(tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text("document:\n  title: my-doc\n")
    result = DocGenerationAgent._find_outline(str(tmp_path))
    assert "my-doc" in result["content"]


def test_find_outline_accepts_path_object(tmp_path):
    from ai_docgen.agent import DocGenerationAgent
    result = DocGenerationAgent._find_outline(tmp_path)
    assert "exists" in result


# ── _write_outline ────────────────────────────────────────────────────────────

def test_write_outline_creates_file(tmp_path):
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.constants import outline_path
    DocGenerationAgent._write_outline(tmp_path, "document:\n  title: test\n")
    assert outline_path(tmp_path).exists()


def test_write_outline_creates_parent_dirs(tmp_path):
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.constants import get_work_dir
    DocGenerationAgent._write_outline(tmp_path, "content")
    assert get_work_dir(tmp_path).is_dir()


def test_write_outline_content_is_readable(tmp_path):
    from ai_docgen.agent import DocGenerationAgent
    from ai_docgen.constants import outline_path
    DocGenerationAgent._write_outline(tmp_path, "document:\n  title: payments\n")
    assert "payments" in outline_path(tmp_path).read_text()


def test_write_outline_returns_path(tmp_path):
    from ai_docgen.agent import DocGenerationAgent
    result = DocGenerationAgent._write_outline(tmp_path, "x")
    assert isinstance(result, Path)


# ── Pydantic schema ───────────────────────────────────────────────────────────

def test_section_defaults_diagram_to_false():
    from ai_docgen.tools.outline import Section
    s = Section(id="overview", heading="1. Overview", description="Scope and purpose.")
    assert s.diagram is False


def test_section_diagram_type_none_when_no_diagram():
    from ai_docgen.tools.outline import Section
    s = Section(id="overview", heading="1. Overview", description="Scope.")
    assert s.diagram_type is None


def test_section_accepts_diagram_true_with_type():
    from ai_docgen.tools.outline import Section
    s = Section(id="arch", heading="2. Architecture", description="Components.", diagram=True, diagram_type="architecture")
    assert s.diagram is True
    assert s.diagram_type == "architecture"


def test_outline_has_document_and_sections():
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    o = Outline(
        document=OutlineDocument(title="test.md", description="A test doc"),
        sections=[Section(id="s1", heading="1. Intro", description="Intro section.")],
    )
    assert len(o.sections) == 1
    assert o.document.title == "test.md"


def test_outline_to_yaml_roundtrip():
    from ai_docgen.tools.outline import Outline, OutlineDocument, Section
    o = Outline(
        document=OutlineDocument(title="api.md", description="API reference"),
        sections=[
            Section(id="overview", heading="1. Overview", description="What the API does."),
            Section(id="auth", heading="2. Auth", description="Auth flow.", diagram=True, diagram_type="sequence"),
        ],
    )
    dumped = yaml.dump(o.model_dump(exclude_none=True), sort_keys=False)
    loaded = yaml.safe_load(dumped)
    assert loaded["document"]["title"] == "api.md"
    assert loaded["sections"][1]["diagram"] is True
