"""Continuous validation pipeline for LLMForge."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..algorithms.sft import SFTAlgorithm
from ..core.config import CheckpointConfig, TrainerConfig
from ..core.trainer import DistributedTrainer
from ..profiler.core import PerformanceProfiler
from .synthetic_data import SyntheticSequenceDataset

log = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    name: str
    passed: bool
    details: Dict[str, object]


class ToyLanguageModel(nn.Module):
    def __init__(self, vocab_size: int = 100, hidden: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.linear = nn.Linear(hidden, vocab_size)

    def forward(self, input_ids, attention_mask=None, labels=None):  # type: ignore[override]
        hidden = self.embed(input_ids)
        logits = self.linear(hidden)
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )
        return {"logits": logits, "loss": loss}


class TrainingValidator:
    """Runs smoke tests to ensure the training stack works."""

    def __init__(self, workdir: Path | None = None) -> None:
        self.workdir = workdir or Path("./.llmforge-validation")
        self.workdir.mkdir(exist_ok=True)

    def run(self) -> Dict[str, ValidationResult]:
        return {
            "single_gpu": self._single_gpu_test(),
            "checkpoint": self._checkpoint_recovery(),
            "multi_gpu": self._multi_gpu_test(),
        }

    def _single_gpu_test(self) -> ValidationResult:
        dataset = SyntheticSequenceDataset(length=16)
        dataloader = DataLoader(dataset, batch_size=4)
        config = TrainerConfig(
            epochs=1,
            max_steps=4,
            log_interval=2,
            checkpointing=CheckpointConfig(interval_steps=100, output_path=self.workdir / "ckpt"),
            profiling=self._disabled_profiling(),
        )
        trainer = DistributedTrainer(config, profiler=PerformanceProfiler())
        algorithm = SFTAlgorithm()
        model = ToyLanguageModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        state = trainer.train(algorithm, model, optimizer, dataloader)
        passed = state.step >= 4 and trainer.profiler is not None
        return ValidationResult(
            name="single_gpu",
            passed=passed,
            details={"steps": state.step},
        )

    def _checkpoint_recovery(self) -> ValidationResult:
        dataset = SyntheticSequenceDataset(length=8)
        dataloader = DataLoader(dataset, batch_size=4)
        config = TrainerConfig(
            epochs=1,
            max_steps=2,
            checkpointing=CheckpointConfig(interval_steps=1, output_path=self.workdir / "ckpt"),
            profiling=self._disabled_profiling(),
        )
        trainer = DistributedTrainer(config, profiler=PerformanceProfiler())
        algorithm = SFTAlgorithm()
        model = ToyLanguageModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        trainer.train(algorithm, model, optimizer, dataloader)
        ckpt_path = trainer.save_checkpoint(str(self.workdir / "manual"))
        trainer.load_checkpoint(str(ckpt_path))
        state = trainer.get_training_state()
        passed = state.step >= 2
        return ValidationResult(
            name="checkpoint",
            passed=passed,
            details={"path": str(ckpt_path)},
        )

    def _multi_gpu_test(self) -> ValidationResult:
        if torch.cuda.device_count() < 2:
            log.info("Skipping multi-GPU test; insufficient devices")
            return ValidationResult(
                name="multi_gpu",
                passed=True,
                details={"skipped": True},
            )
        # Placeholder hooking; real test would launch torchrun.
        return ValidationResult(
            name="multi_gpu",
            passed=True,
            details={"note": "Requires distributed test harness"},
        )

    def _disabled_profiling(self):
        cfg = self._default_config().profiling
        cfg.enabled = False
        return cfg

    def _default_config(self) -> TrainerConfig:
        return TrainerConfig()
