"""Checkpoint handling utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import torch

from .config import CheckpointConfig, TrainingState

log = logging.getLogger(__name__)


def save_checkpoint(
    checkpoint_dir: Path,
    model_state: Dict[str, object],
    optimizer_state: Dict[str, object],
    state: TrainingState,
    metadata: Dict[str, object],
) -> Path:
    """Persist model, optimizer, and training state."""

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    step_dir = checkpoint_dir / f"step-{state.step:08d}"
    step_dir.mkdir(exist_ok=True)

    torch.save(model_state, step_dir / "model.pt")
    torch.save(optimizer_state, step_dir / "optimizer.pt")

    with (step_dir / "state.json").open("w", encoding="utf-8") as fp:
        json.dump(
            {
                "state": state.__dict__,
                "metadata": metadata,
            },
            fp,
            indent=2,
        )

    log.info("Saved checkpoint to %s", step_dir)
    return step_dir


def _sorted_checkpoint_dirs(checkpoint_dir: Path) -> List[Path]:
    """Return checkpoint directories ordered by step number."""

    checkpoints = []
    for state_file in checkpoint_dir.glob("step-*/state.json"):
        try:
            step = int(state_file.parent.name.split("-")[1])
        except (IndexError, ValueError):
            continue
        checkpoints.append((step, state_file.parent))
    checkpoints.sort(key=lambda item: item[0])
    return [folder for _, folder in checkpoints]


def cleanup_checkpoints(config: CheckpointConfig, latest_step: int) -> None:
    """Keep only the most recent checkpoints."""

    checkpoint_dir = config.output_path
    if not checkpoint_dir.exists() or config.keep_last_n <= 0:
        return

    folders = _sorted_checkpoint_dirs(checkpoint_dir)
    if len(folders) <= config.keep_last_n:
        return

    to_delete = [folder for folder in folders if folder.name != f"step-{latest_step:08d}"]
    to_delete = to_delete[: max(0, len(folders) - config.keep_last_n)]

    for folder in to_delete:
        log.info("Removing checkpoint %s", folder)
        for file in folder.iterdir():
            file.unlink()
        folder.rmdir()


def load_checkpoint(path: Path) -> Dict[str, object]:
    """Load checkpoint components from a checkpoint folder."""

    model_state = torch.load(path / "model.pt", map_location="cpu")
    optimizer_state = torch.load(path / "optimizer.pt", map_location="cpu")
    with (path / "state.json").open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    return {
        "model": model_state,
        "optimizer": optimizer_state,
        "state": TrainingState(**payload["state"]),
        "metadata": payload["metadata"],
    }
