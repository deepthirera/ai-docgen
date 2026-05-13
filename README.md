# ai-docgen

![PyPI version](https://img.shields.io/pypi/v/ai-docgen.svg)

Agentic Documentation Generation application that can help with creation of documents for you projects.

* [GitHub](https://github.com/deepthirera/ai-docgen/) | [PyPI](https://pypi.org/project/ai-docgen/) | [Documentation](https://deepthirera.github.io/ai-docgen/)
* Created by [Deepthi R](nil) | GitHub [@deepthirera](https://github.com/deepthirera) | PyPI [@deepthirera](https://pypi.org/user/deepthirera/)
* MIT License

## Features

* TODO

## Documentation

Documentation is built with [Zensical](https://zensical.org/) and deployed to GitHub Pages.

* **Live site:** https://deepthirera.github.io/ai-docgen/
* **Preview locally:** `just docs-serve` (serves at http://localhost:8000)
* **Build:** `just docs-build`

API documentation is auto-generated from docstrings using [mkdocstrings](https://mkdocstrings.github.io/).

Docs deploy automatically on push to `main` via GitHub Actions. To enable this, go to your repo's Settings > Pages and set the source to **GitHub Actions**.

## Development

To set up for local development:

```bash
# Clone your fork
git clone git@github.com:your_username/ai-docgen.git
cd ai-docgen

# Install in editable mode with live updates
uv tool install --editable .
```

This installs the CLI globally but with live updates - any changes you make to the source code are immediately available when you run `ai_docgen`.

Run tests:

```bash
uv run pytest
```

Run quality checks (format, lint, type check, test):

```bash
just qa
```

## Author

ai-docgen was created in 2026 by Deepthi R.

Built with [Cookiecutter](https://github.com/cookiecutter/cookiecutter) and the [audreyfeldroy/cookiecutter-pypackage](https://github.com/audreyfeldroy/cookiecutter-pypackage) project template.
