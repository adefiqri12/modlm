from modlm.data import ByteBPE, ProteinTokenizer


def test_byte_bpe_roundtrip_and_special_tokens():
    corpus = (
        "To be, or not to be, that is the question.\n"
        "Whether 'tis nobler in the mind to suffer.\n"
        "<|endoftext|>\n"
        "To sleep, perchance to dream.\n"
    ) * 4
    tok = ByteBPE()
    tok.train(corpus, vocab_size=280, special_tokens=["<|endoftext|>"])

    assert tok.vocab_size <= 280
    assert "<|endoftext|>" in tok.special_tokens

    sample = "To be, or not to be.<|endoftext|>To dream!"
    ids = tok.encode(sample, allowed_special="all")
    assert tok.special_tokens["<|endoftext|>"] in ids
    assert tok.decode(ids) == sample

    # With allowed_special="none", the special token is encoded as ordinary bytes
    ids_plain = tok.encode(sample, allowed_special="none")
    assert tok.special_tokens["<|endoftext|>"] not in ids_plain
    assert tok.decode(ids_plain) == sample


def test_protein_tokenizer_specials_and_roundtrip():
    tok = ProteinTokenizer()
    for special in ("<bos>", "<pad>", "<eos>", "<unk>", "<mask>"):
        assert special in tok.special_tokens

    assert tok.bos_token_id == tok.special_tokens["<bos>"]
    assert tok.pad_token_id == tok.special_tokens["<pad>"]
    assert tok.eos_token_id == tok.special_tokens["<eos>"]
    assert tok.unk_token_id == tok.special_tokens["<unk>"]
    assert tok.mask_token_id == tok.special_tokens["<mask>"]

    seq = "ACDEFGHIKLMNPQRSTVWY"
    ids = tok.encode(seq, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_token_id
    assert ids[-1] == tok.eos_token_id
    assert len(ids) == len(seq) + 2

    assert tok.decode(ids, skip_special_tokens=True) == seq
    assert tok.decode(ids, skip_special_tokens=False) == f"<bos>{seq}<eos>"

    masked_seq = "ACD<mask>FGH<pad>"
    masked_ids = tok.encode(masked_seq, allowed_special="all")
    assert tok.mask_token_id in masked_ids
    assert tok.pad_token_id in masked_ids
    assert tok.decode(masked_ids, skip_special_tokens=False) == masked_seq

