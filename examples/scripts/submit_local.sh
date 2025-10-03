#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-../configs/gpt2-sft.yaml}
llmforge train --config "$CONFIG"
