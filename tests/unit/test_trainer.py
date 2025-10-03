from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from llmforge.algorithms.sft import SFTAlgorithm
from llmforge.core.config import CheckpointConfig, TrainerConfig
from llmforge.core.trainer import DistributedTrainer
from llmforge.profiler.core import PerformanceProfiler
from llmforge.testing.synthetic_data import SyntheticSequenceDataset
from llmforge.testing.validator import ToyLanguageModel


def test_trainer_executes_steps(tmp_path: Path) -> None:
    dataset = SyntheticSequenceDataset(length=8)
    dataloader = DataLoader(dataset, batch_size=2)
    config = TrainerConfig(
        epochs=1,
        max_steps=2,
        checkpointing=CheckpointConfig(interval_steps=100, output_path=tmp_path),
    )
    profiler = PerformanceProfiler()
    trainer = DistributedTrainer(config, profiler=profiler)
    model = ToyLanguageModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    state = trainer.train(SFTAlgorithm(), model, optimizer, dataloader)

    assert state.step == 2
    profiler.shutdown()
