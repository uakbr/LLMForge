"""Direct Preference Optimization algorithm implementation."""

from __future__ import annotations

import copy
from typing import Dict, Iterator

import torch
from torch import nn
import torch.nn.functional as F

from .base import FineTuningAlgorithm


class DPOAlgorithm(FineTuningAlgorithm):
    """Direct Preference Optimization for preference data."""

    def __init__(
        self,
        beta: float = 0.1,
        reference_model: nn.Module | None = None,
    ) -> None:
        self.beta = beta
        self._reference_model = reference_model
        self._trainable_params: list[nn.Parameter] = []

    def prepare_model(self, base_model: nn.Module) -> nn.Module:
        base_model.train()
        if self._reference_model is None:
            self._reference_model = copy.deepcopy(base_model).eval()
            for param in self._reference_model.parameters():
                param.requires_grad = False
        self._trainable_params = [p for p in base_model.parameters() if p.requires_grad]
        return base_model

    def _compute_log_probs(self, model: nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = model(**batch)
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs[0]
        labels = batch.get("labels")
        if labels is None:
            raise ValueError("labels must be provided for DPO batches")

        log_probs = F.log_softmax(logits, dim=-1)
        selected = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        mask = batch.get("attention_mask")
        if mask is not None:
            selected = selected * mask
            lengths = mask.sum(dim=-1)
            return selected.sum(dim=-1) / lengths.clamp_min(1)
        return selected.mean(dim=-1)

    def compute_loss(self, model: nn.Module, batch) -> torch.Tensor:
        if not isinstance(batch, dict):
            raise TypeError("DPOAlgorithm expects dictionary batch")
        if "chosen" not in batch or "rejected" not in batch:
            raise KeyError("Batch must contain 'chosen' and 'rejected'")

        chosen_batch = batch["chosen"]
        rejected_batch = batch["rejected"]

        chosen_logps = self._compute_log_probs(model, chosen_batch)
        rejected_logps = self._compute_log_probs(model, rejected_batch)

        assert self._reference_model is not None
        with torch.no_grad():
            ref_chosen = self._compute_log_probs(self._reference_model, chosen_batch)
            ref_rejected = self._compute_log_probs(self._reference_model, rejected_batch)

        logits = self.beta * (chosen_logps - rejected_logps) - self.beta * (
            ref_chosen - ref_rejected
        )
        loss = -F.logsigmoid(logits).mean()
        return loss

    def get_trainable_parameters(self) -> Iterator[nn.Parameter]:
        return iter(self._trainable_params)
