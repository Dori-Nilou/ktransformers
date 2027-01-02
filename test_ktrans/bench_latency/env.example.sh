#!/usr/bin/env bash
# Example environment configuration for test_ktrans/bench_latency.
# Copy to env.sh and fill in absolute paths for your machine.
# Note: Only asset paths and runtime env flags belong here; model/GPU configs in
# test_ktrans/configs/*.json are human reference only and are NOT auto-loaded.

export PYTHON=""
export MODEL_ROOT=""
export DATA_ROOT=""
export KTRANS_DATA_ROOT=""
export OUTPUT_ROOT=""

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Example (single-H20 machine):
# export PYTHON="/path/to/pyenv/ktrans/bin/python"
# export MODEL_ROOT="/path/to/Models"
# export DATA_ROOT="/path/to/data_latency"
# export KTRANS_DATA_ROOT="/path/to/ktrans_data"
# export OUTPUT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/results"
