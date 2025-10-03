"""Benchmark harness for LLMForge."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import click

from llmforge.algorithms.sft import SFTAlgorithm
from llmforge.core.config import TrainerConfig
from llmforge.core.trainer import DistributedTrainer
from llmforge.profiler.reporter import ProfileReporter
from llmforge.testing.synthetic_data import SyntheticSequenceDataset
from llmforge.testing.validator import ToyLanguageModel


@click.command()
@click.option("--steps", default=50, help="Number of training steps")
@click.option("--batch-size", default=8, help="Batch size for synthetic run")
@click.option("--output", type=click.Path(path_type=Path), default=Path("benchmarks/results/profile.json"))
def main(steps: int, batch_size: int, output: Path) -> None:
    dataset = SyntheticSequenceDataset(length=steps * batch_size)
    trainer = DistributedTrainer(TrainerConfig(max_steps=steps))
    model = ToyLanguageModel()
    optimizer = __import__("torch").optim.Adam(model.parameters(), lr=1e-3)
    algorithm = SFTAlgorithm()
    dataloader = __import__("torch").utils.data.DataLoader(dataset, batch_size=batch_size)

    trainer.train(algorithm, model, optimizer, dataloader)
    ProfileReporter(trainer.profiler).export(output)


if __name__ == "__main__":
    main()
