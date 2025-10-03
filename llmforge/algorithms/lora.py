"""LoRA fine-tuning implementation."""

from __future__ import annotations

import math
from typing import Iterator, List

import torch
from torch import nn

from .base import FineTuningAlgorithm


class LoRALinear(nn.Module):
    """Wraps a linear module with LoRA adapters."""

    def __init__(self, linear: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.linear = linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        for param in self.linear.parameters():
            param.requires_grad = False

        self.lora_a = nn.Parameter(torch.zeros(rank, linear.in_features))
        self.lora_b = nn.Parameter(torch.zeros(linear.out_features, rank))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        result = self.linear(x)
        adaptation = x.matmul(self.lora_a.t()).matmul(self.lora_b.t())
        return result + self.scaling * adaptation

    @property
    def trainable_parameters(self) -> List[nn.Parameter]:
        return [self.lora_a, self.lora_b]


class LoraAlgorithm(FineTuningAlgorithm):
    """Applies LoRA adapters on top of transformer linear layers."""

    def __init__(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: tuple[type[nn.Module], ...] = (nn.Linear,),
    ) -> None:
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.rank = rank
        self.alpha = alpha
        self.target_modules = target_modules
        self._trainable_params: list[nn.Parameter] = []

    def prepare_model(self, base_model: nn.Module) -> nn.Module:
        self._trainable_params.clear()
        self._apply_lora(base_model)
        base_model.train()
        return base_model

    def _apply_lora(self, module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, self.target_modules) and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, self.rank, self.alpha)
                setattr(module, name, wrapped)
                self._trainable_params.extend(wrapped.trainable_parameters)
            else:
                self._apply_lora(child)

    def compute_loss(self, model: nn.Module, batch) -> torch.Tensor:
        if not isinstance(batch, dict):
            raise TypeError("LoRA fine-tuning expects dict batches")
        outputs = model(**batch)
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        if loss is None:
            raise ValueError("Model did not return a loss")
        return loss

    def get_trainable_parameters(self) -> Iterator[nn.Parameter]:
        return iter(self._trainable_params)
