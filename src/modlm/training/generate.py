import torch


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=150, temperature=0.8, top_k=40, device=None):
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        # Crop context to model's block_size
        idx_cond = idx[:, -model.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)

    model.train()
    return tokenizer.decode(idx[0].tolist())


@torch.inference_mode()
def stream_generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8, top_k=40, device=None):
    if device is None:
        device = next(model.parameters()).device
    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)
    print(prompt, end="", flush=True)

    # Track decoded byte length to stream UTF-8 cleanly without broken multi-byte chars
    printed_len = len(tokenizer.decode(idx[0].tolist()))
    past_kvs = None

    for _ in range(max_new_tokens):
        # 1. Crop context and reset cache if total length hits block_size
        if past_kvs is not None and past_kvs[0][0].size(2) >= model.block_size:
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
        idx = torch.cat((idx, next_id), dim=1)

        full_text = tokenizer.decode(idx[0].tolist())
        if len(full_text) > printed_len and not full_text.endswith("\ufffd"):
            print(full_text[printed_len:], end="", flush=True)
            printed_len = len(full_text)
    print()
