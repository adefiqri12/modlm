# TODO — from text generation to chat-style assistant

## Current state

- `README.md` quickstart: train tiny `ByteBPE`, one causal forward pass, `generate()` continuation. No chat.
- `notebooks/gpt2-text.ipynb`: Tiny Shakespeare causal pretraining. Raw next-token prediction on a character/byte stream. `get_batch` randomly crops 128-token windows. No roles, no turn boundaries, no end-of-turn token.
- `src/modlm/data/text.py:4-9` — `get_batch` returns `(x, y)` shifted by one token; no label stream, no example boundaries.
- `src/modlm/architectures/gpt2.py` — decoder-only causal GPT-2. Supports `ignore_index=-100` in `cross_entropy` at lines 122-126. Architecture needs no change for chat.
- `src/modlm/training/generate.py:11-26` — `generate` runs a fixed `max_new_tokens`, never stops on EOS, returns prompt + answer as one decoded string.
- `src/modlm/training/generate.py:41-66` — `stream_generate` same behavior, with KV cache and sliding window.
- `src/modlm/training/eval.py:11-29` — `estimate_loss_causal` uses the random-window `get_batch`; cannot measure assistant-only loss.
- `src/modlm/training/eval.py:121-154` — `score_generated_texts` is Shakespeare-specific (`SPEAKER:` header lines). Not valid for chat eval.
- Notebook checkpoint cell saves only `model_state`, `merges`, `vocab`. `ByteBPE.special_tokens` is not persisted there, even though `ByteBPE.save()/load()` handles it (`src/modlm/data/tokenizers.py:161-181`). Must fix when chat markers become special tokens.

Diagnosis: current pipeline is text completion. Missing piece is supervised fine-tuning (SFT) around the existing causal model: data format, assistant-only labels, stop convention, chat inference loop.

## Web findings

1. Template every example into one fixed user/assistant format. Training and inference MUST use the same template; template mismatch sharply degrades output.
2. Compute loss only on assistant reply tokens plus end-of-turn token. Prompt/system/user/header tokens get label `-100`; `cross_entropy(ignore_index=-100)` skips them. Training on user tokens teaches the model to generate user-like text.
3. Always train on the end-of-turn token, and never truncate it away, or the model will not learn to stop.
4. Watch validation loss: training loss keeps falling while validation flattens then rises = overfit signal; use best checkpoint before the turn.
5. Keep style/role tokens consistent. Mixed formats teach noise.

Sources:
- https://ai-tldr.dev/learn/fine-tuning/fine-tuning-basics/chat-templates-and-loss-masking
- https://www.compilenrun.com/docs/ai/llm/llm-post-training/llm-supervised-fine-tuning
- https://123ofai.com/qnalab/system-design/blocks/instruction-tuning
- https://aiengineeringfromscratch.com/lesson?path=phases%2F10-llms-from-scratch%2F06-instruction-tuning-sft

## Small dataset candidates

1. `databricks/databricks-dolly-15k` — 15,011 rows, 13.1 MB JSONL, human-written, CC BY-SA 3.0. Best first choice. Fields: `instruction`, `context`, `response`, `category`. https://huggingface.co/datasets/databricks/databricks-dolly-15k
2. `tatsu-lab/alpaca` — 52k synthetic GPT-3.5 instruction/input/output examples. Second choice if Dolly too small. Format described at https://aiengineeringfromscratch.com/lesson?path=phases%2F10-llms-from-scratch%2F06-instruction-tuning-sft
3. `HuggingFaceH4/ultrachat_200k` — 200k multi-turn dialogues, MIT, `messages` field with `role`/`content`. Use when single-turn is limiting. https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
4. `HuggingFaceTB/smoltalk` — ~1.1M rows, Apache 2.0. Load only a slice (first 1k-5k); a few hundred to a few thousand examples can teach format/style. https://www.emergentmind.com/topics/smoltalk
5. `roneneldan/TinyStories` — 2.1M rows, ~2 GB train text. Too big for current disk; only if sliced. Good for language fluency, not chat. https://huggingface.co/datasets/roneneldan/TinyStories

## Questions to resolve before implementation

- Dataset choice: Dolly 15k (single-turn, small) vs UltraChat 200k (multi-turn, bigger). Default: Dolly first.
- One phase or two stages? See below.

### Can chat work in one training phase?

Mechanically yes. Nothing in the architecture requires two runs. Options:

- Single phase: train from random init directly on chat-formatted data, using assistant-only labels. Objective is identical to SFT; "SFT" is just the name when it follows pretraining. Result: learns role format and reply style, but 15k examples give a tiny model very little language knowledge. Output will be shallow and repetitive.
- Two stages: pretrain on general text for language fluency, then SFT on chat data for interaction. This is standard because pretraining supplies knowledge/grammar, SFT supplies format/behavior. Better quality.
- Hybrid single run: mix general pretraining corpus and chat-formatted examples in one shuffled stream, with assistant-only labels applied to chat examples. One optimizer run, two data sources.

Conclusion: two phases are a quality choice, not a hard requirement. For a from-scratch demo, one phase on Dolly proves the chat mechanics; expect weak content. For a useful assistant, do pretrain then SFT.

## Changes needed

1. Tokenizer: register chat markers as special tokens in `ByteBPE` via `special_tokens` arg, e.g. user header, assistant header, end-of-turn, pad. Persist them via `ByteBPE.save()/load()` or extend the notebook checkpoint to include `special_tokens`.
2. New loader in `src/modlm/data/` (e.g. `chat.py`): emits `(input_ids, labels)` pairs. Labels are `-100` for system/user/header/pad positions; real token ids for assistant reply and end-of-turn. Pad with `-100`. Do not reuse `get_batch` — it cuts conversations mid-turn and has no aligned labels.
3. Model config: keep `causal=True`; raise `block_size` from 128 to ~256-512; truncate long formatted examples. No architecture change.
4. Training loop: pass labels into `model(xb, yb)`; existing `ignore_index=-100` handles masking. Keep `RawAdamW`, warmup/cosine LR, gradient clipping. Replace `estimate_loss_causal` with chat-aware eval that masks prompt tokens too. Track val loss; stop at the upturn.
5. Inference: apply the same template prefix, ending with the assistant header. Stop generation on end-of-turn token and return only new assistant text. Multi-turn loop appends assistant reply + next user turn to context, respects `block_size`, resets KV cache when the window slides.
6. Eval: replace Shakespeare-only `score_generated_texts` with chat metrics (format compliance, end-of-turn validity, non-empty reply). `compute_bpb` on chat val text is usable but mixes roles.

Verify early: Check validation loss every 200 steps and run a 3-prompt generation test. As soon as the model outputs the assistant header, answers in structure, and emits EOS cleanly, your chat pipeline is verified.
  
## Reality check

- 15k examples teach format and style, not knowledge. Knowledge comes from pretraining.
- Tiny `ByteBPE` vocab (512-1000) keeps the model small but limits language quality; larger vocab increases embedding params under weight tying.

## Next actions

1. User picks dataset: Dolly 15k default, UltraChat 200k for multi-turn.
2. User picks one-phase demo vs two-stage quality run.
3. Then write implementation plan: loader + template + label masking + stop logic + chat loop.
4. Implement in `src/modlm/data/chat.py`, update exports in `src/modlm/data/__init__.py`, and add a new notebook (leave `gpt2-text.ipynb` intact).
5. Add offline CPU tests: template round-trip, `-100` mask positions, EOS in loss, stop-on-EOS generation.

Note: `README.md` was already modified in the working tree before this file was created. It was not touched.
