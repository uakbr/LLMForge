# Fine-Tuning Algorithms

LLMForge ships with three algorithm families that share the `FineTuningAlgorithm` interface.

## Standard Fine-Tuning (SFT)

- Full-parameter training for causal language models and classifiers.
- Automatically infers labels when not provided (uses `input_ids`).
- Compatible with both single GPU and distributed modes.

## LoRA Fine-Tuning

- Injects low-rank adapters into target linear layers.
- Freezes base weights and trains only the injected parameters.
- Reuses optimizer param groups by registering adapter weights via the trainer.
- Ideal for resource-constrained fine-tuning with minimal memory footprint.

## Direct Preference Optimization (DPO)

- Optimizes for preference data using chosen/rejected pair batches.
- Maintains a frozen reference model to compute KL penalties.
- Supports arbitrary transformer backbones as long as logits are returned.

## Writing Custom Algorithms

1. Subclass `FineTuningAlgorithm` and implement `prepare_model`, `compute_loss`, and `get_trainable_parameters`.
2. Register any new parameters so the trainer can update optimizer groups.
3. Add targeted unit tests under `tests/unit/` to validate loss computation and parameter selection.
