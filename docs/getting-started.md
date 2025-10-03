# Getting Started

This guide walks through installing LLMForge, running the local training loop, and deploying to Kubernetes.

## Prerequisites

- Python 3.10+
- Optional: CUDA-enabled GPU for accelerated training
- Docker and Kubernetes (1.25+) for cluster workloads

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Local Training Workflow

1. Prepare a configuration (or reuse `examples/configs/gpt2-sft.yaml`).
2. Launch a local run:
   ```bash
   llmforge train-local --algorithm sft --model gpt2 --dataset synthetic --epochs 1
   ```
3. Inspect the generated `profile-report.json` for performance metrics.

## Submitting Jobs to the Orchestrator

Use the CLI to submit jobs to the in-memory orchestrator:

```bash
llmforge train --config examples/configs/gpt2-sft.yaml
llmforge list
llmforge describe <job-id>
```

## Deploying to Kubernetes

1. Install the CRD and operator manifests in `k8s/`.
2. Build and push the Docker images from `docker/`.
3. Install the Helm chart in `helm/llmforge`.
4. Submit a `TrainingJob` CR from `k8s/examples/`.

## Validation Suite

Run quick smoke tests to verify the stack:

```bash
pytest tests
python -m llmforge.testing.validator
```

The validator spins up a toy model, exercises checkpoint save/load, and optionally verifies multi-GPU communication when hardware is available.
