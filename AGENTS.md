# AGENTS.md — modlm

Experimental from-scratch PyTorch framework for modular implementation of language and protein models. Shared building blocks feed multiple architectures (GPT-2 causal/MLM today, more coming), optimizers, and training utilities. Source in `src/modlm/`, tests mirror it under `tests/`.

## Dev environment

Python `>=3.10`. A local `venv/` exists (Python 3.12, torch 2.15.0+cpu, numpy 2.5.5) but the package is NOT installed into it — no egg-link and `venv/bin/pip` is broken.

```bash
python -m venv venv && . venv/bin/activate
pip install -e ".[dev]"
```

## Build & test

```bash
PYTHONPATH=src venv/bin/python -m pytest -q      # 24 passed, ~1.5s, CPU only
PYTHONPATH=src venv/bin/python -m pytest -v tests/blocks/test_blocks.py
```

`PYTHONPATH=src` required unless `pip install -e .` was run; bare `pytest` fails with `ModuleNotFoundError: No module named 'modlm'`.

No lint, format, type-check, or CI config. Notebooks in `notebooks/` rely on `%load_ext autoreload` / `%autoreload 2`.

## Conventions

- Packages: `blocks/` (reusable layers), `architectures/` (models), `data/` (tokenizers, loaders), `training/` (optimizers, schedulers, eval, generate). New code goes in the matching package; export it in that package's `__init__.py` `__all__`, and in `src/modlm/__init__.py` only if top-level public.
- Imports are absolute (`from modlm.blocks.attention import ...`), never relative.
- Validation: `assert cond, "msg"` in model/block code; `raise ValueError(...)` in data/tokenizer code. Match the file you edit.
- No docstrings; shapes as inline comments (`# x: (B, n_heads, T, head_dim)`).
- Tests: `test_<thing>.py`, one `test_<behavior>()` per behavior, `torch.manual_seed(0)` first, assert shape/dtype/finiteness. No fixtures, no classes.
- Model init pattern (see `architectures/gpt2.py`): `_init_weights` via `self.apply`, weight tying where applicable, residual `c_proj` rescaled by `1/sqrt(2*n_layer)`.
- Buffers that must stay out of checkpoints use `persistent=False`.

## Pitfalls

- KV-cache is causal-only; `MultiheadAttention` asserts `past_kv is None and not use_cache` when `causal=False`.
- `_is_compiling()` guards asserts so `torch.compile` tracing does not trip them — keep the guard on hot-path shape asserts.
- `venv/` is in the working tree and full of `__pycache__`; never edit or search inside it.
- Tests are CPU-only and offline by design; keep new tests that way.