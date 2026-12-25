## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (if `uv` is not on your `PATH`, prefix commands below with `python -m`, e.g. `python -m uv sync`)

## Setup

```bash
# Install dependencies (including dev tools: pytest, ruff) into .venv
uv sync

# Create your local environment file and fill in values
cp .env.example .env
```

## Common Commands

### Run & Verify

```bash
# Verify .env and Pydantic config loading
uv run python -c "from ai_doc_qa.config import load_settings; print(load_settings())"

# Run the CLI entrypoint (once main() is wired up in src/ai_doc_qa/__init__.py)
uv run ai-doc-qa

# Run any standalone script inside the project environment
uv run python path/to/script.py
```

### Dependencies

```bash
# Add a runtime dependency (updates pyproject.toml and uv.lock)
uv add <package>

# Add a dev-only dependency (pytest, linters, etc.)
uv add --dev <package>

# Remove a dependency
uv remove <package>
```

### Testing

```bash
# Run the test suite
uv run pytest

# Verbose output
uv run pytest -v
```

### Lint & Format

```bash
# Check code for lint issues
uv run ruff check .

# Auto-fix safe lint issues (including import order if rule I is enabled)
uv run ruff check --fix .

# Format code
uv run ruff format .

# Check formatting without modifying files (useful in CI)
uv run ruff format --check .
```
