"""Base interfaces for fine-tuning algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

import torch
from torch import nn


class FineTuningAlgorithm(ABC):
    """Interface that encapsulates algorithm-specific behavior."""

    @abstractmethod
    def prepare_model(self, base_model: nn.Module) -> nn.Module:
        """Return a model ready for training."""

    @abstractmethod
    def compute_loss(self, model: nn.Module, batch) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abstractmethod
    def get_trainable_parameters(self) -> Iterator[nn.Parameter]:
        """Return iterator over parameters to optimize."""
