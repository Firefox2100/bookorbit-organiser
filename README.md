# bookorbit-organiser

A tool to help organise books in the BookOrbit Library Dock.

## Development

The project targets Python 3.12 or newer, uses `uv` for environment and lockfile management, and derives its package version from Git through `hatch-vcs`.

```bash
uv sync --python 3.12
uv run python -m unittest discover -s tests -v
uv run bookorbit-organiser doctor
```

`uv sync` creates the development environment at `.venv`. Runtime configuration belongs in an ignored `.env`; start from `.env.example` and never commit credentials or book data.
