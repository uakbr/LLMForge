from __future__ import annotations

import torch
from torch import nn

from llmforge.algorithms.lora import LoraAlgorithm, LoRALinear


def test_lora_wraps_linear_layers() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(16, 16)

        def forward(self, x):  # type: ignore[override]
            return self.linear(x)

    base_model = Model()
    algo = LoraAlgorithm(rank=4, alpha=16)
    prepared = algo.prepare_model(base_model)

    assert isinstance(prepared.linear, LoRALinear)
    params = list(algo.get_trainable_parameters())
    assert params, "LoRA algorithm should expose trainable parameters"
    grads = torch.autograd.Variable(torch.ones(1, 16))
    output = prepared(grads)
    assert output.shape == grads.shape
