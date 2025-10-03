# Architecture

LLMForge separates concerns across the control plane, data plane, and observability layers to provide a production-grade fine-tuning platform.

## Control Plane

- **CLI & API** expose user-facing entry points for job submission and monitoring.
- **Job Orchestrator** coordinates scheduling, retries, and lifecycle management.
- **Scheduler** performs priority queuing, resource bin packing, and preemption checks.
- **Resource Manager** tracks consumable resources (GPUs, CPUs, memory) to prevent oversubscription.
- **Kubernetes Operator** reconciles `TrainingJob` CRDs into worker pods and handles failure recovery.

## Data Plane

- **Distributed Trainer** wraps PyTorch DDP/FSDP, gradient accumulation, AMP, and checkpoint logic.
- **Algorithms** allow pluggable fine-tuning strategies (SFT, LoRA, DPO) with shared abstractions.
- **Profiler** instruments each step to gather timings, GPU metrics, and anomalies with minimal overhead.

## Observability

- **Metrics Exporter** publishes Prometheus metrics for job status, throughput, and hardware utilization.
- **Grafana Dashboards** (in `llmforge/monitoring/dashboards`) provide ready-to-import visualizations.
- **GIL Monitor** surfaces Python interpreter contention to guide performance tuning.

## Data Flow

1. Users submit jobs via CLI/API (YAML or JSON).
2. The orchestrator enqueues requests and the scheduler decides execution order.
3. The operator materializes worker pods and shared volumes for checkpoints.
4. The trainer runs distributed fine-tuning, emitting metrics and checkpoints.
5. Profiling data is exported for offline analysis, and results are surfaced through the API and dashboards.

## Extensibility

- Implement new fine-tuning algorithms by extending `FineTuningAlgorithm`.
- Add profiling hooks by emitting events through `PerformanceProfiler.record_event`.
- Extend scheduling policies by adjusting `Scheduler` and `ResourceManager` heuristics.
- Deploy additional services via the Helm chart without modifying core components.
