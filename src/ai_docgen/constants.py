import re
from pathlib import Path

# Working directory created inside the user's project root
AI_DOCGEN_WORK_DIR = ".ai-docgen"

# File names (all relative to AI_DOCGEN_WORK_DIR unless noted)
OUTLINE_FILE = "outline.yaml"
REVIEW_FILE = "review.yaml"
REVIEW_FLAGS_FILE = "review_flags.yaml"
TEMPLATE_STRUCTURE_FILE = "template_structure.yaml"
RULES_FILE = "rules.mdc"  # lives at project root, not inside work dir

# Subdirectory names (relative to AI_DOCGEN_WORK_DIR)
INTERMEDIATE_DIR = "intermediate"
SECTIONS_DIR = "sections"
DIAGRAMS_DIR = "diagrams"
OUTPUT_DIR = "output"
REPO_MAP_DIR = "repo_map"

# Bundled default outline templates shipped with the package
DEFAULTS_DIR = Path(__file__).parent.parent.parent / "defaults"


def get_work_dir(cwd: str | Path) -> Path:
    """Return the .ai-docgen working directory for the given project root."""
    return Path(cwd) / AI_DOCGEN_WORK_DIR


def _slugify(title: str) -> str:
    slug = re.sub(r"\.md$", "", title.lower().strip())
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s_]+", "-", slug)
    return slug.strip("-")


def outline_path(cwd: str | Path, doc_title: str = "") -> Path:
    """Absolute path to the outline YAML for the given project root and document title."""
    work_dir = get_work_dir(cwd)
    if doc_title:
        return work_dir / f"{_slugify(doc_title)}.yaml"
    return work_dir / OUTLINE_FILE

def intermediate_path(cwd: str | Path, doc_title: str) -> Path:
    return get_work_dir(cwd) / INTERMEDIATE_DIR / f"{_slugify(doc_title)}.md"