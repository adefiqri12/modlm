# Contributing to `modlm`

## Setup

```bash
python -m venv venv && . venv/bin/activate
pip install -e ".[dev]"
```

## Tests

```bash
PYTHONPATH=src pytest -q
```

Tests are CPU-only and offline by design. Keep new tests that way.

## Conventions

Read [AGENTS.md](AGENTS.md) first. The short version:

- Reusable layers go in `src/modlm/blocks/`, models in `src/modlm/architectures/`, tokenizers and loaders in `src/modlm/data/`, training utilities in `src/modlm/training/`.
- Export new public names in the package `__init__.py` `__all__`.
- Imports are absolute (`from modlm.blocks.attention import ...`), never relative.
- `assert cond, "msg"` in model and block code; `raise ValueError(...)` in data and tokenizer code.
- No docstrings; shapes as inline comments (`# x: (B, n_heads, T, head_dim)`).
- Tests: `test_<thing>.py`, one `test_<behavior>()` per behavior, `torch.manual_seed(0)` first.

## Pull requests

1. Run the suite and state the pass count in the PR description.
2. Keep the change scoped; no drive-by refactors.
3. Update `docs/` and the README when behaviour or public API changes.