# LLMForge

LLMForge is a Kubernetes-native platform for orchestrating, profiling, and optimizing distributed fine-tuning workloads for large language models. It combines a modular PyTorch training engine, production-grade orchestration services, rich observability tooling, and a developer-friendly CLI/API.

## Features

- **Distributed Trainer** supporting DDP/FSDP, gradient accumulation, AMP, and checkpoint recovery.
- **Algorithm Suite** with full-parameter SFT, LoRA adapters, and Direct Preference Optimization.
- **Performance Profiling** including GPU metrics, step breakdowns, anomaly detection, and GIL monitoring.
- **Kubernetes Operator** managing TrainingJob custom resources with intelligent scheduling and resource management.
- **Monitoring Stack** powered by Prometheus metrics and Grafana dashboards for training, performance, and infrastructure views.
- **CLI & REST API** for submitting jobs, managing checkpoints, analyzing profiles, and running local experiments.

## Quick Start

```bash
pip install -e .[dev]
llmforge train-local --algorithm sft --model gpt2 --dataset synthetic
```

To submit a job via YAML:

```bash
llmforge train --config examples/configs/gpt2-sft.yaml
```

## Project Layout

```
llmforge/
  core/                # Training engine
  algorithms/          # Fine-tuning strategies
  profiler/            # Performance instrumentation
  orchestrator/        # Job manager and scheduler
  operator/            # Kubernetes operator
  monitoring/          # Metrics export and dashboards
  testing/             # Validation utilities
  cli/                 # Command line interface
  api/                 # REST API server
```

Additional resources:

- `docs/getting-started.md` – setup guide and local workflows
- `docs/architecture.md` – system component overview
- `docs/profiling.md` – profiling pipeline and reports
- `docs/api-reference.md` – REST endpoints and schemas

## Development

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .[dev]
   ```
2. Run the smoke test suite:
   ```bash
   pytest
   ```
3. Lint and format:
   ```bash
   ruff check llmforge
   black llmforge
   ```

## Kubernetes Deployment

1. Apply the CRD and operator:
   ```bash
   kubectl apply -f k8s/crd/trainingjob.yaml
   kubectl apply -f k8s/operator/deployment.yaml
   ```
2. Install the Helm chart:
   ```bash
   helm install llmforge ./helm/llmforge
   ```
3. Submit a distributed job:
   ```bash
   kubectl apply -f k8s/examples/gpt2-sft.yaml
   ```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request with a clear description of the change and related tests. See `docs/getting-started.md` for local development guidelines.
