import torch

from modlm.data.chat import (
    CHATML_END_TOKEN,
    END_OF_TURN_TOKEN,
    EOS_TOKEN,
    format_chat_prompt,
)


def _cache_len(past_kvs) -> int:
    if hasattr(past_kvs, "seq_len"):
        return past_kvs.seq_len
    return past_kvs[0][0].size(2)


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt,
    max_new_tokens=150,
    temperature=0.8,
    top_k=40,
    device=None,
    eos_token_id=None,
):
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        # Crop context to model's block_size
        idx_cond = idx[:, -model.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)
        if eos_token_id is not None and next_id.item() == eos_token_id:
            break

    if was_training:
        model.train()
    return tokenizer.decode(idx[0].tolist())


@torch.inference_mode()
def stream_generate(
    model,
    tokenizer,
    prompt,
    max_new_tokens=200,
    temperature=0.8,
    top_k=40,
    device=None,
    eos_token_id=None,
):
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)
    print(prompt, end="", flush=True)

    # Track decoded byte length to stream UTF-8 cleanly without broken multi-byte chars
    printed_len = len(tokenizer.decode(idx[0].tolist()))
    past_kvs = None

    for _ in range(max_new_tokens):
        # 1. Crop context and reset cache if total length hits block_size
        if past_kvs is not None and _cache_len(past_kvs) >= model.block_size:
            idx_cond = idx[:, -model.block_size:]
            past_kvs = None
        else:
            # 2. Prefill with full prompt (capped to block_size) on step 0; feed 1 token thereafter
            idx_cond = idx[:, -model.block_size:] if past_kvs is None else idx[:, -1:]

        # 3. Enable cache and capture updated past_kvs
        logits, _, past_kvs = model(idx_cond, past_kvs=past_kvs, use_cache=True)
        logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        if eos_token_id is not None and next_id.item() == eos_token_id:
            break
        idx = torch.cat((idx, next_id), dim=1)

        full_text = tokenizer.decode(idx[0].tolist())
        if len(full_text) > printed_len and not full_text.endswith("\ufffd"):
            print(full_text[printed_len:], end="", flush=True)
            printed_len = len(full_text)
    print()
    if was_training:
        model.train()


@torch.inference_mode()
def generate_chat_reply(
    model,
    tokenizer,
    messages,
    max_new_tokens=150,
    temperature=0.7,
    top_k=40,
    device=None,
    stream=False,
    return_meta=False,
    think=False,
    template="chatml",
):
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    prompt = format_chat_prompt(
        messages, add_generation_prompt=True, think=think, template=template
    )
    prompt_ids = tokenizer.encode(prompt)
    stop_ids = {
        tid
        for tid in (
            tokenizer.special_tokens.get(CHATML_END_TOKEN),
            tokenizer.special_tokens.get(END_OF_TURN_TOKEN),
            tokenizer.special_tokens.get(EOS_TOKEN),
        )
        if tid is not None
    }

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids = []
    past_kvs = None
    stopped_on_eos = False
    printed_len = 0

    for _ in range(max_new_tokens):
        if past_kvs is not None and _cache_len(past_kvs) >= model.block_size:
            idx_cond = idx[:, -model.block_size:]
            past_kvs = None
        else:
            idx_cond = idx[:, -model.block_size:] if past_kvs is None else idx[:, -1:]

        logits, _, past_kvs = model(idx_cond, past_kvs=past_kvs, use_cache=True)
        logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        tid = next_id.item()
        if tid in stop_ids:
            stopped_on_eos = True
            break

        idx = torch.cat((idx, next_id), dim=1)
        generated_ids.append(tid)

        if stream:
            reply_so_far = tokenizer.decode(generated_ids)
            if len(reply_so_far) > printed_len and not reply_so_far.endswith("\ufffd"):
                print(reply_so_far[printed_len:], end="", flush=True)
                printed_len = len(reply_so_far)

    if stream:
        print()
    if was_training:
        model.train()

    reply = tokenizer.decode(generated_ids).strip()
    if return_meta:
        return {"reply": reply, "stopped_on_eos": stopped_on_eos, "num_tokens": len(generated_ids)}
    return reply
