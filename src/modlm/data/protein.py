import gzip
from collections import defaultdict

import torch


def read_fasta(path):
    seq = []
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq:
                    yield "".join(seq)
                    seq = []
            else:
                seq.append(line)
        if seq:
            yield "".join(seq)


def read_fasta_grouped(path):
    groups = defaultdict(list)
    cur_group = None
    seq = []
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq and cur_group is not None:
                    groups[cur_group].append("".join(seq))
                    seq = []
                # Header format: >sp|P69905|HBA_HUMAN ... -> group key "HBA"
                header_id = line[1:].split()[0]
                parts = header_id.split("|")
                entry_name = parts[2] if len(parts) >= 3 else header_id
                cur_group = entry_name.split("_")[0]
            else:
                seq.append(line)
        if seq and cur_group is not None:
            groups[cur_group].append("".join(seq))
    return groups


class FastProteinMLMLoader:
    def __init__(
        self,
        sequences,
        tokenizer,
        batch_size=32,
        block_size=512,
        mask_prob=0.15,
        pool_batches=16,
        bucket_multiple=64,
        device="cuda",
    ):
        self.batch_size = batch_size
        self.block_size = block_size
        self.mask_prob = mask_prob
        self.pool_batches = pool_batches
        self.bucket_multiple = bucket_multiple
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"

        self.pad_id = tokenizer.pad_token_id
        self.mask_id = tokenizer.mask_token_id
        self.num_specials = len(tokenizer.special_tokens)
        self.residue_ids = torch.tensor(
            list(tokenizer.residue_to_id.values()), dtype=torch.long
        )

        # Pack all sequences into a single uint8 tensor + CSR offsets (~210 MB vs 1.65 GB)
        encoded = [
            tokenizer.encode(s, add_bos=True, add_eos=True) for s in sequences
        ]
        lengths = torch.tensor([len(s) for s in encoded], dtype=torch.long)
        self.offsets = torch.zeros(len(encoded) + 1, dtype=torch.long)
        self.offsets[1:] = torch.cumsum(lengths, dim=0)

        flat_ids = [tok for seq in encoded for tok in seq]
        self.data = torch.tensor(flat_ids, dtype=torch.uint8)
        self.num_seqs = len(encoded)

        # Buffer of length-grouped batches to avoid statistical length bias
        self._batch_queue = []

    def _refill_queue(self):
        pool_size = self.batch_size * self.pool_batches
        chosen = torch.randint(self.num_seqs, (pool_size,))

        # Gather slices and random-crop proteins exceeding block_size
        slices = []
        for idx in chosen.tolist():
            start = self.offsets[idx].item()
            end = self.offsets[idx + 1].item()
            seq = self.data[start:end]
            if seq.size(0) > self.block_size:
                crop_start = torch.randint(
                    0, seq.size(0) - self.block_size + 1, (1,)
                ).item()
                seq = seq[crop_start : crop_start + self.block_size]
            slices.append(seq)

        # Sort pool by length so each batch groups similarly sized proteins
        slices.sort(key=lambda s: s.size(0))

        batches = [
            slices[i : i + self.batch_size]
            for i in range(0, pool_size, self.batch_size)
        ]
        # Shuffle batch order so training doesn't see short-to-long curriculum spikes
        perm = torch.randperm(len(batches)).tolist()
        self._batch_queue = [batches[i] for i in perm]

    def get_batch(self):
        if not self._batch_queue:
            self._refill_queue()
        batch_seqs = self._batch_queue.pop()

        # Round max length up to nearest multiple of 64 to prevent torch.compile thrashing
        raw_max = max(s.size(0) for s in batch_seqs)
        m = self.bucket_multiple
        seq_len = min(self.block_size, ((raw_max + m - 1) // m) * m)

        x = torch.full((self.batch_size, seq_len), self.pad_id, dtype=torch.long)
        for b, seq in enumerate(batch_seqs):
            x[b, : seq.size(0)] = seq.to(torch.long)

        y = x.clone()

        # Special tokens occupy IDs [0, num_specials - 1]; residues are >= num_specials
        can_mask = x >= self.num_specials

        # Single RNG draw for 80% <mask>, 10% random residue, 10% unchanged
        rand = torch.rand((self.batch_size, seq_len), dtype=torch.float32)
        masked = (rand < self.mask_prob) & can_mask
        y[~masked] = -100

        t_mask = self.mask_prob * 0.8
        t_rand = self.mask_prob * 0.9

        replace_mask = (rand < t_mask) & can_mask
        replace_rand = (rand >= t_mask) & (rand < t_rand) & can_mask

        x[replace_mask] = self.mask_id
        num_rand = int(replace_rand.sum().item())
        if num_rand > 0:
            x[replace_rand] = self.residue_ids[
                torch.randint(self.residue_ids.size(0), (num_rand,))
            ]

        attention_mask = x != self.pad_id

        if self.use_cuda:
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
            attention_mask = attention_mask.pin_memory().to(
                self.device, non_blocking=True
            )
        else:
            x = x.to(self.device)
            y = y.to(self.device)
            attention_mask = attention_mask.to(self.device)

        return x, y, attention_mask

