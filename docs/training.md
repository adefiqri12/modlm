# Training, Generation & Evaluation Reference (`modlm.training`)

All optimization, scheduling, evaluation, and text generation utilities live in `src/modlm/training/`.

```python
from modlm.training import (
    RawAdamW,
    get_lr,
    estimate_loss_causal,
    estimate_loss_chat,
    estimate_loss_mlm,
    preview_mlm_reconstruction,
    compute_bpb,
    score_chat_responses,
    score_generated_texts,
    benchmark_run,
    generate,
    generate_chat_reply,
    stream_generate,
    set_seed_strict,
)
```

---

## Optimizer & LR Schedule

### `RawAdamW(params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)`

From-scratch decoupled AdamW optimizer:
- Applies decoupled weight decay (`p.mul_(1.0 - lr * weight_decay)`) **only to 2D+ parameters** (`p.ndim >= 2`), automatically skipping 1D biases and normalization gains.
- Tracks `step_num`, first moment `m`, and second moment `v` with bias correction `1 - beta^step_num`.
- Update `optimizer.lr = new_lr` at each step when using `get_lr`.

### `get_lr(step, warmup_steps, max_steps, max_lr, min_lr)`

Linear warmup + cosine decay learning rate schedule:
- `step < warmup_steps`: linear ramp from `max_lr / warmup_steps` to `max_lr`.
- `warmup_steps <= step < max_steps`: cosine annealing from `max_lr` down to `min_lr`.
- `step >= max_steps`: constant `min_lr`.

---

## Generation (`modlm.training.generate`)

### `generate(model, tokenizer, prompt, max_new_tokens=150, temperature=0.8, top_k=40, device=None, eos_token_id=None)`

Autoregressive generation with temperature scaling and top-k filtering. Crops context to `model.block_size` at each step, stops early if `eos_token_id` is sampled, and returns the full decoded string.

### `stream_generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8, top_k=40, device=None, eos_token_id=None)`

Streaming autoregressive generation using **KV caching** (`use_cache=True`):
- Step 0 prefills the prompt (up to `model.block_size`).
- Subsequent steps feed only the last token (`idx[:, -1:]`) along with `past_kvs`.
- Automatically resets the cache and slides the window if `past_kvs` reaches `model.block_size`.
- Stops early if `eos_token_id` is sampled.
- Tracks decoded UTF-8 length and avoids printing partial multi-byte replacement characters (`\ufffd`).

### `generate_chat_reply(model, tokenizer, messages, max_new_tokens=150, temperature=0.7, top_k=40, device=None, stream=False, return_meta=False, think=False, template="chatml")`

KV-cached autoregressive chat generation using `format_chat_prompt(messages, add_generation_prompt=True, think=think, template=template)`:
- Stops when the sampled token matches `<|im_end|>` (`CHATML_END_TOKEN`), `<turn|>` (`END_OF_TURN_TOKEN`), or `<|eos|>` (`EOS_TOKEN`) if present in `tokenizer.special_tokens`.
- `think=True` opens the reply with `<|think|>`; `template="turn"` switches to the legacy turn format.
- Slides and resets `past_kvs` when context length reaches `model.block_size`.
- When `stream=True`, prints decoded reply tokens incrementally while skipping incomplete UTF-8 sequences (`\ufffd`).
- Returns the stripped reply string by default, or `{"reply": str, "stopped_on_eos": bool, "num_tokens": int}` when `return_meta=True`.

---

## Evaluation & Benchmarking (`modlm.training.eval`)

### `estimate_loss_causal(model, train_data, val_data, device, eval_iters=25, batch_size=32, block_size=128)`

Estimates average cross-entropy loss on `"train"` and `"val"` splits for causal text models. Returns `{"train": float, "val": float}`.

### `estimate_loss_chat(model, loaders, eval_iters=25)`

Evaluates a chat SFT model using `loaders["train"]` (`get_batch()`) and `loaders["val"]` (`iter_batches(max_batches=eval_iters)`). Returns `{"train": float, "train_acc": float, "val": float, "val_acc": float}`, where accuracy is computed strictly over non-masked tokens (`yb != -100`).

### `estimate_loss_mlm(model, loaders, eval_iters=25)`

Evaluates a masked language model using `loaders["train"]` and `loaders["val"]` (`FastProteinMLMLoader`). Returns:
```python
{"train_loss": float, "train_acc": float, "val_loss": float, "val_acc": float}
```
where accuracy is computed strictly over masked tokens (`yb != -100`).

### `preview_mlm_reconstruction(model, tokenizer, device, amp_dtype=torch.bfloat16, use_amp=False)`

Masks every 6th residue of a sample Human Hemoglobin alpha sequence (`MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH`) and returns a formatted 3-line comparison (`Masked`, `Predicted`, `Actual`).

### `compute_bpb(model, tokenizer, val_text, block_size=128, batch_size=32, device="cpu")`

Computes **Bits-Per-Byte (BPB)** over non-overlapping windows of `val_text`—a tokenizer-independent validation metric for comparing models across different vocabulary sizes.

### `score_chat_responses(results)`

Scores a list of `generate_chat_reply(..., return_meta=True)` outputs on stopping behavior and diversity, returning `{"eos_rate": float, "non_empty_rate": float, "distinct_2": float, "avg_reply_words": float}`.

### `score_generated_texts(samples, reference_text)`

Computes heuristic quality metrics on generated play-script samples:
- `real_word_rate` (% of generated words present in `reference_text`)
- `distinct_2` (% of unique word bigrams, measuring repetition)
- `format_score` (% of speaker header lines matching `SPEAKER:`)

### `benchmark_run(model, tokenizer, train_text, val_text, generate_fn, run_name, hparams, device="cpu", eval_prompts=None)`

Runs `compute_bpb` + `score_generated_texts` under a locked seed (`42`) and logs `hparams` and metrics to TensorBoard under `runs/{run_name}`.

---

## Reproducibility (`modlm.training.utils`)

### `set_seed_strict(seed)`

Sets `random`, `numpy`, `torch` CPU/CUDA seeds, configures `cudnn.deterministic = True`, `cudnn.benchmark = False`, and calls `torch.use_deterministic_algorithms(True)`.

