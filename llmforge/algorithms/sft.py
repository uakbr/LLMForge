"""Standard full-parameter fine-tuning."""

from __future__ import annotations

from typing import Iterator

import torch
from torch import nn

from .base import FineTuningAlgorithm


class SFTAlgorithm(FineTuningAlgorithm):
    """Full fine-tuning for causal language models and classifiers."""

    def __init__(self, loss_ignore_index: int = -100) -> None:
        self.loss_ignore_index = loss_ignore_index
        self._trainable_params: list[nn.Parameter] = []

    def prepare_model(self, base_model: nn.Module) -> nn.Module:
        base_model.train()
        self._trainable_params = [p for p in base_model.parameters() if p.requires_grad]
        return base_model

    def compute_loss(self, model: nn.Module, batch) -> torch.Tensor:
        if isinstance(batch, dict):
            forward_kwargs = dict(batch)
        else:
            raise TypeError("SFTAlgorithm expects batches as dictionaries")

        labels = forward_kwargs.get("labels")
        if labels is None and "input_ids" in forward_kwargs:
            labels = forward_kwargs["input_ids"].clone()
            forward_kwargs["labels"] = labels

        outputs = model(**forward_kwargs)
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        if loss is None:
            raise ValueError("Model did not return a loss value")
        return loss

    def get_trainable_parameters(self) -> Iterator[nn.Parameter]:
        return iter(self._trainable_params)
