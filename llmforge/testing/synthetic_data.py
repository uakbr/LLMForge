"""Synthetic datasets for fast validation."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class SyntheticSequenceDataset(Dataset):
    """Generates synthetic token sequences for quick smoke tests."""

    def __init__(self, length: int = 128, vocab_size: int = 100, seq_len: int = 32) -> None:
        self.length = length
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    def __len__(self) -> int:  # type: ignore[override]
        return self.length

    def __getitem__(self, index: int):  # type: ignore[override]
        rng = torch.Generator().manual_seed(index)
        input_ids = torch.randint(0, self.vocab_size, (self.seq_len,), generator=rng)
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
