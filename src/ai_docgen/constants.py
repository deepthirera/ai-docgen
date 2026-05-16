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


def outline_path(cwd: str | Path) -> Path:
    """Absolute path to outline.yaml for the given project root."""
    return get_work_dir(cwd) / OUTLINE_FILE
