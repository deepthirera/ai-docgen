# ai-docgen — Claude Code Guide

## What this project is

An agentic CLI tool that reads a codebase, generates structured technical documentation,
supports human review rounds, and outputs to Word (.docx) and Confluence. No IDE dependency.
Built with LangGraph + Claude (Anthropic). Codebase understanding uses aider's RepoMap (Tree-sitter).

**Current state**: indexing tools done (`get_repo_structure`, `index_repo`, `index_repos`). Outline detection + generation next.

## Parking lot (deferred)
- `.docx` template inspection (Template Inspector) — skip for now, focus on `outline.yaml` flow only
- Intermediate streaming / progress narration — use `get_stream_writer()` inside nodes + `graph.astream(stream_mode="custom")` in `DocGenerationAgent.astream()` + update `ConsoleApp` to iterate the stream and print status lines with Rich as they arrive. Token streaming not needed — structured output means node-level narration is the right granularity.
- Repo index caching — store `{"head": "<git-sha>", "index": {...}}` in `.ai-docgen/repo_index.json`; compare `git rev-parse HEAD` on startup and skip re-indexing if SHA matches. Multi-repo: store `{repo_path: sha}` dict. Saves ~20s per run once iterating on section generation repeatedly. Local file store only — Redis/Memcache only makes sense if a server/API mode is added later.

---

## How to work in this repo

**Package manager**: `uv` — always use `uv run` or `uv add`, never `pip`.

**Task runner**: `just` — run `just` to see all commands.

| Command | What it does |
|---|---|
| `just test` | Run pytest |
| `just qa` | Format + lint + type-check + test |
| `just type-check` | Run `ty` type checker |
| `just docs-serve` | Serve docs locally |
| `just build` | Build the package |

**Python version**: 3.12+ (dev targets 3.14 via `just`, CI tests 3.12–3.14).

---

## Rules

### Testing — TDD strictly enforced

**Write the unit test first, then write or fix the code.**
No exceptions — do not write implementation code without a failing test already in place.

1. Write a failing test that captures the expected behaviour
2. Run it to confirm it fails for the right reason
3. Write the minimum code to make it pass
4. Run `just test` to confirm

### Dos and don'ts

**Do:**
- Keep tools generic — they must work on any codebase regardless of language or framework
- Let the LLM do the interpretation (cross-repo flows, API matching, architecture reasoning)
- Return structured data (JSON) from tools so the agent can reason over it

**Don't:**
- Hardcode framework-specific patterns in tools (no FastAPI decorators, no axios regexes, no Django URL detection)
- Add static analysis logic that assumes what the target project uses
- Pre-interpret results that the LLM should interpret itself

---

## Tech stack

| Layer | Choice |
|---|---|
| CLI | Typer + Rich |
| Agent orchestration | LangGraph 1.x |
| LLM | Claude via `langchain-anthropic` |
| Codebase parsing | aider's `RepoMap` (Tree-sitter + ctags) |
| Word output | `python-docx`, `lxml` |
| Confluence output | `md2cf` + Confluence MCP server |
| Diagram rendering | `mmdc` (Mermaid CLI) |
| Linting | Ruff |
| Type checking | `ty` |
| Testing | pytest + coverage |

---

## Code conventions

- Line length: 120 (Ruff enforced)
- Source layout: `src/ai_docgen/` — all new modules go here
- No comments unless the *why* is non-obvious
- No docstrings beyond one short summary line
- Prefer dedicated `langchain-*` integration packages over `langchain-community`
- LangChain/LangGraph versions pinned to `>=1.0,<2.0`

---

## Key files

```
src/ai_docgen/
  cli.py          # Typer app — thin entry point, no logic here
  utils.py        # Shared utilities
  agents/         # One module per agent (to be created)
  prompts/        # Prompt templates (to be created)

defaults/         # Default outline YAMLs per doc type (to be created)
templates/        # Client Word templates (runtime, not committed)
```

---

## Environment variables needed at runtime

```bash
ANTHROPIC_API_KEY=...
LANGSMITH_API_KEY=...        # optional but recommended for tracing
LANGSMITH_PROJECT=ai-docgen
```

---

## Architecture

### High-Level Flow

```mermaid
flowchart TD
    A[Codebase + Existing Docs] --> B[Indexer Agent\nTree-sitter parsing]
    T{Client template\nprovided?} --> |Yes| TI[Template Inspector\nExtract headings + controls]
    T --> |No| TD[Use default outline\nfor document type]
    TI --> C
    TD --> C
    B --> C[Outline Agent\nGenerate outline.yaml]
    C --> D{User reviews outline.yaml\nEdits descriptions\nConfirms instances\nMarks diagram: true}
    D -->|No template path| DS[User reviews Word skeleton\nUpload own template or proceed]
    DS --> E
    D -->|Template path| E
    E[Section Agents\nParallel generation]
    E --> F[Diagram Agent\nMermaid → PNG]
    F --> G[Intermediate Markdown\n+ YAML frontmatter]
    G --> R[review.yaml generated\nReviewers fill comments]
    R --> RI[Review Incorporation Agent\nApply comments to document.md]
    RI --> I{Approved?}
    I -->|No| R
    I -->|Yes| J[Output Agents]
    J --> K[Word Agent\n.docx via template]
    J --> L[Confluence Agent\nMCP push]
```

---

### Phase 0 — Template Detection

Before any indexing or generation, the pipeline checks whether a client Word template exists.
Two paths — both converge at the same outline review step.

**Path A — Client template provided**

Agent: Template Inspector  
Input: Client `.docx` template  
Output: `template_structure.yaml`

Parses the Word document XML to extract headings, named content controls (`<w:sdt>` tags),
table structures, and repeatable section markers (`REPEAT_<BlockName>`).

```yaml
# template_structure.yaml
headings:
  - level: 1
    text: "1. System Overview"
    content_control: "SystemOverview"
  - level: 1
    text: "2. Component Design"
    content_control: "ComponentDesign"
    repeatable: true
    repeat_unit: "Component"
tables:
  - id: "DependencyTable"
    content_control: "DependencyTable"
    headers: ["Dependency", "Version", "Purpose", "Owner"]
    dynamic_rows: true
```

**Path B — No template provided**

Outline Agent picks a default from `defaults/` based on doc type, generates:
1. `outline.yaml` using default headings
2. A Word skeleton `.docx` (headings only) for optional user branding

---

### Phase 1 — Codebase Indexing

Agent: Indexer  
Input: Source repositories, READMEs, config files, OpenAPI specs  
Output: `repo_map/` directory

Use aider's `RepoMap` directly as a library — do not shell out to the `aider` CLI:

```python
from aider.repomap import RepoMap

rm = RepoMap(root="/path/to/repo", main_model=None, io=None)
repo_map_text = rm.get_repo_map(chat_files=[], other_files=all_repo_files)
```

RepoMap handles multi-language Tree-sitter parsing, PageRank-based symbol ranking, and
token budget enforcement. Build the import graph, call graph, and file manifest on top of it.

```
repo_map/
  summary.md          # compact structural summary, token-budgeted
  import_graph.json   # file-level dependency graph
  call_graph.json     # function-level call relationships
  file_manifest.json  # maps each component/service to its file paths
```

No RAG — this pipeline generates docs for a whole repo in one pass. The outline defines
exactly what each section covers; section agents read files directly via the file manifest.

---

### Phase 2 — Outline Generation & User Alignment

Agent: Outline Agent  
Input: `template_structure.yaml` (or default), repo map, `rules.mdc`  
Output: `outline.yaml` for user review

```yaml
document:
  title: "Payment Service — Component Design Document"
  template: "templates/component_design.docx"
  audience: "Client infrastructure team"

sections:
  - id: overview
    heading: "1. System Overview"
    content_control: "SystemOverview"
    description: >
      Purpose and scope. What business problem it solves, which teams own it,
      what is out of scope.
    diagram: false

  - id: component_design
    heading: "2. Component Design"
    content_control: "ComponentDesign"
    repeatable: true
    repeat_unit: "Component"
    instances:
      - Payment Service API
      - Auth Service
      - Notification Worker
    description: >
      For each component: purpose, responsibilities, tech stack, interfaces.
    diagram: true
    diagram_type: architecture
```

User edits `description`, `instances`, `diagram` flags, and section order before generation proceeds.

---

### Phase 3 — Content Generation

One Section Agent per section, run in parallel.  
Input: Section entry from outline, repo map, `rules.mdc`  
Output: Per-section Markdown, merged into `document.md`

Each agent generates prose, calls the Diagram Agent if `diagram: true`, and clones
subsections for repeatable blocks.

`rules.mdc` — project-specific constraints file kept in the project root:

```markdown
# Documentation Generation Rules

## Repository naming
- Refer to `payments-api` as "Payment Service API"

## Audience constraints
- Do not mention internal Jira ticket numbers
- Avoid referencing the legacy monolith

## What to exclude
- Database credentials and connection strings
- Internal IP ranges
```

Intermediate output is a single `document.md` with YAML frontmatter and embedded Mermaid blocks.

---

### Phase 4 — Review Flow

After `document.md` is generated, a `review.yaml` is pre-filled with all sections.
Reviewers add comments; the Review Incorporation Agent applies them.

```yaml
sections:
  - id: component_design
    heading: "2. Component Design"
    comments:
      - reviewer: john
        type: addition
        instruction: "Add rate limiting note: 1000 req/min"
      - reviewer: sarah
        type: removal
        instruction: "Remove reference to internal retry queue"
```

Comment types: `correction` (find and replace), `addition` (generate and insert), `removal` (delete).  
Ambiguous or conflicting comments go to `review_flags.yaml` for human resolution.

Rounds repeat until all `comments: []`.

---

### Phase 5 — Output Generation

**Word Agent**: `python-docx` + `lxml` for XML deep-copy of repeatable blocks. `mmdc` renders
Mermaid to PNG. Maps sections to named content controls in the `.docx` template.

**Confluence Agent**: `md2cf` converts Markdown to Confluence storage format. Uploads PNGs
as attachments. Creates or updates page via Confluence MCP server.

---

### Agent Summary

| Agent | Runs when | Key inputs | Key outputs |
|---|---|---|---|
| Template Inspector | If client template provided | `.docx` template | `template_structure.yaml` |
| Indexer | Once at start | Codebase | `repo_map/` |
| Outline | After indexing | Repo map, template or default, `rules.mdc` | `outline.yaml` |
| Section (×N) | After outline approved | Section entry, repo map, `rules.mdc` | Per-section markdown |
| Diagram | Per `diagram: true` section | Section content, `diagram_type` | Mermaid source + PNG |
| Review Incorporation | After reviewers return `review.yaml` | `review.yaml`, `document.md` | Updated `document.md` |
| Word Output | After review complete | `document.md`, PNGs, `.docx` template | Final `.docx` |
| Confluence Output | After review complete | `document.md`, PNGs | Confluence page |

---

### Runtime File Structure

```
project/
  rules.mdc
  outline.yaml
  review.yaml
  review_flags.yaml
  template_structure.yaml
  intermediate/
    document.md
    sections/
      01_overview.md
      02_component_design.md
  diagrams/
    architecture.mmd
    architecture.png
  output/
    ComponentDesign_v1.0.docx
  templates/
    component_design.docx
  defaults/
    component_design.yaml
    installation_guide.yaml
    runbook.yaml
    api_reference.yaml
    architecture_document.yaml
  repo_map/
    summary.md
    import_graph.json
    call_graph.json
    file_manifest.json
```
