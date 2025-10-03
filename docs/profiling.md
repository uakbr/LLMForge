# Profiling Guide

LLMForge integrates a low-overhead profiler for distributed training workloads.

## Core Concepts

- **PerformanceProfiler** collects per-step timings, GPU metrics, and metadata.
- **GIL Monitor** runs in a background thread to estimate interpreter contention.
- **Anomaly Detector** flags spikes, drops, and gradual degradations in step duration.
- **Profile Reporter** exports structured JSON or text reports for offline analysis.

## Capturing Profiles

Profiles are enabled by default and store data in memory. Export reports using the CLI:

```bash
llmforge profile --job-id <id> --profile /path/to/profile.json --output report.json
```

Alternatively, call `ProfileReporter(trainer.profiler).export(Path("report.json"))` from Python.

## Interpreting Reports

- **step_count / average_step_time** highlight throughput.
- **events** capture timings for forward/backward phases (custom hooks may enrich metadata).
- **anomalies** list severity-tagged observations for quick triage.

## Extending Profiling

Use `PerformanceProfiler.record_event("data-loading", duration, metadata={...})` within data pipelines or custom callbacks to gain deeper visibility into bottlenecks.
