import math
import re

import torch

from modlm.data.text import get_batch


@torch.no_grad()
def estimate_loss_causal(model, train_data, val_data, device, eval_iters=25, batch_size=32, block_size=128):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(
                split,
                train_data=train_data,
                val_data=val_data,
                device=device,
                batch_size=batch_size,
                block_size=block_size,
            )
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


@torch.no_grad()
def estimate_loss_mlm(model, loaders, eval_iters=25):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        correct = 0
        total = 0
        for k in range(eval_iters):
            xb, yb, attn_mask = loaders[split].get_batch()
            logits, loss = model(xb, targets=yb, attention_mask=attn_mask)
            losses[k] = loss.item()

            # Track masked-residue prediction accuracy alongside loss
            valid = yb != -100
            if valid.any():
                preds = logits.argmax(dim=-1)
                correct += (preds[valid] == yb[valid]).sum().item()
                total += valid.sum().item()

        out[f"{split}_loss"] = losses.mean().item()
        out[f"{split}_acc"] = correct / max(total, 1)
    model.train()
    return out


@torch.no_grad()
def preview_mlm_reconstruction(model, tokenizer, device, amp_dtype=torch.bfloat16, use_amp=False):
    model.eval()
    sample_seq = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH"
    ids = tokenizer.encode(sample_seq, add_bos=True, add_eos=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    target = x.clone()

    mask_positions = torch.zeros_like(x, dtype=torch.bool)
    mask_positions[0, 1:-1:6] = True
    x[mask_positions] = tokenizer.mask_token_id

    attn_mask = torch.ones_like(x, dtype=torch.bool)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        logits, _ = model(x, attention_mask=attn_mask)
    preds = logits.argmax(dim=-1)

    reconstructed = x.clone()
    reconstructed[mask_positions] = preds[mask_positions]

    model.train()
    return (
        f"Masked:    {tokenizer.decode(x[0].tolist(), skip_special_tokens=True)}\n"
        f"Predicted: {tokenizer.decode(reconstructed[0].tolist(), skip_special_tokens=True)}\n"
        f"Actual:    {tokenizer.decode(target[0].tolist(), skip_special_tokens=True)}"
    )


@torch.inference_mode()
def compute_bpb(model, tokenizer, val_text, block_size=128, batch_size=32, device="cpu"):
    """Tokenizer-independent validation metric (Bits-Per-Byte)."""
    model.eval()
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long, device=device)
    num_bytes = len(val_text.encode("utf-8"))

    total_nll = 0.0
    total_tokens = 0

    # Slide non-overlapping windows across the entire validation set
    for i in range(0, len(val_ids) - block_size - 1, block_size * batch_size):
        xs, ys = [], []
        for b in range(batch_size):
            start = i + b * block_size
            if start + block_size + 1 > len(val_ids):
                break
            xs.append(val_ids[start : start + block_size])
            ys.append(val_ids[start + 1 : start + 1 + block_size])
        if not xs:
            break

        xb = torch.stack(xs)
        yb = torch.stack(ys)
        _, loss = model(xb, yb)
        tokens_in_batch = yb.numel()
        total_nll += loss.item() * tokens_in_batch
        total_tokens += tokens_in_batch

    avg_nats_per_token = total_nll / total_tokens
    total_estimated_nats = avg_nats_per_token * len(val_ids)
    bpb = total_estimated_nats / (num_bytes * math.log(2))
    return bpb


def score_generated_texts(samples, reference_text):
    """Scores grammar/hallucination rate, repetition, and play-script formatting."""
    valid_words = set(re.findall(r"[a-zA-Z']+", reference_text.lower()))

    all_words = []
    header_lines = 0
    valid_headers = 0

    for text in samples:
        words = re.findall(r"[a-zA-Z']+", text.lower())
        all_words.extend(words)

        for line in text.splitlines():
            if ":" in line:
                header_lines += 1
                if re.match(r"^[A-Z][A-Z\s\-']+:$", line.strip()):
                    valid_headers += 1

    # 1. Real-word rate (penalizes fake BPE word mashups)
    real_words = sum(1 for w in all_words if w in valid_words)
    real_word_rate = (real_words / max(len(all_words), 1)) * 100.0

    # 2. Distinct-2 (penalizes repetitive phrasing)
    bigrams = list(zip(all_words, all_words[1:]))
    distinct_2 = (len(set(bigrams)) / max(len(bigrams), 1)) * 100.0

    # 3. Speaker header format accuracy
    format_score = (valid_headers / max(header_lines, 1)) * 100.0

    return {
        "real_word_rate": real_word_rate,
        "distinct_2": distinct_2,
        "format_score": format_score,
    }


@torch.no_grad()
def estimate_loss_chat(model, loaders, eval_iters=25):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        loader = loaders[split]
        batches = (
            [loader.get_batch() for _ in range(eval_iters)]
            if split == "train"
            else list(loader.iter_batches(max_batches=eval_iters))
        )
        losses = []
        correct = 0
        total = 0
        for xb, yb in batches:
            logits, loss = model(xb, yb)
            losses.append(loss.item())
            valid = yb != -100
            if valid.any():
                preds = logits.argmax(dim=-1)
                correct += (preds[valid] == yb[valid]).sum().item()
                total += valid.sum().item()

        out[split] = sum(losses) / max(len(losses), 1)
        out[f"{split}_acc"] = correct / max(total, 1)
    model.train()
    return out


def _reply_repetition_rate(words, n=3):
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return (1.0 - len(set(ngrams)) / len(ngrams)) * 100.0


def _token_f1(pred_words, ref_words):
    if not pred_words or not ref_words:
        return 0.0
    pred_counts = {}
    for w in pred_words:
        pred_counts[w] = pred_counts.get(w, 0) + 1
    ref_counts = {}
    for w in ref_words:
        ref_counts[w] = ref_counts.get(w, 0) + 1
    common = sum(min(c, ref_counts.get(w, 0)) for w, c in pred_counts.items())
    if common == 0:
        return 0.0
    precision = common / len(pred_words)
    recall = common / len(ref_words)
    return (2 * precision * recall / (precision + recall)) * 100.0


def score_chat_responses(results, references=None, reference_text=None):
    """Scores chat replies on EOS stopping, non-emptiness, repetition, and optional QA/vocab checks."""
    n = max(len(results), 1)
    eos_hits = sum(1 for r in results if r.get("stopped_on_eos", False))
    non_empty = sum(1 for r in results if (r.get("reply") or "").strip())

    reply_words_list = []
    rep_rates = []
    for r in results:
        words = re.findall(r"[a-zA-Z0-9']+", (r.get("reply") or "").lower())
        reply_words_list.append(words)
        rep_rates.append(_reply_repetition_rate(words, n=3))

    metrics = {
        "eos_rate": (eos_hits / n) * 100.0,
        "non_empty_rate": (non_empty / n) * 100.0,
        "repetition_rate": sum(rep_rates) / n,
        "avg_reply_words": sum(len(w) for w in reply_words_list) / n,
    }

    if reference_text is not None:
        valid_words = set(re.findall(r"[a-zA-Z0-9']+", reference_text.lower()))
        all_words = [w for words in reply_words_list for w in words]
        real_words = sum(1 for w in all_words if w in valid_words)
        metrics["real_word_rate"] = (real_words / max(len(all_words), 1)) * 100.0

    if references is not None:
        if len(references) != len(results):
            raise ValueError(f"references length ({len(references)}) must match results ({len(results)})")
        keyword_hits = 0
        f1_scores = []
        for r, pred_words, ref in zip(results, reply_words_list, references):
            reply_lower = (r.get("reply") or "").lower()
            aliases = [ref] if isinstance(ref, str) else list(ref)
            if any(re.search(rf"\b{re.escape(a.lower())}\b", reply_lower) for a in aliases if a):
                keyword_hits += 1
            best_f1 = max(
                (_token_f1(pred_words, re.findall(r"[a-zA-Z0-9']+", a.lower())) for a in aliases if a),
                default=0.0,
            )
            f1_scores.append(best_f1)
        metrics["keyword_acc"] = (keyword_hits / n) * 100.0
        metrics["token_f1"] = sum(f1_scores) / n

    return metrics


def benchmark_run(
    model,
    tokenizer,
    train_text,
    val_text,
    generate_fn,
    run_name,
    hparams,
    device="cpu",
    eval_prompts=None,
):
    if eval_prompts is None:
        raise ValueError("eval_prompts must be provided")

    # Lock seed so every model version is tested on identical sampling noise
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    bpb = compute_bpb(model, tokenizer, val_text, block_size=model.block_size, device=device)

    samples = [
        generate_fn(model, tokenizer, prompt=p, max_new_tokens=150, temperature=0.75, top_k=30)
        for p in eval_prompts
    ]
    text_metrics = score_generated_texts(samples, train_text + "\n" + val_text)

    metrics = {
        "Eval/bpb": bpb,
        "Eval/real_word_rate": text_metrics["real_word_rate"],
        "Eval/distinct_2": text_metrics["distinct_2"],
        "Eval/format_score": text_metrics["format_score"],
    }

    # Log to TensorBoard HParams tab for side-by-side comparison across runs
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=f"runs/{run_name}")
    writer.add_hparams(hparams, metrics)
    writer.close()

    print(f"=== Benchmark: {run_name} ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")
    return metrics
