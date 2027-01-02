# `test_ktrans/bench_latency`

Offline latency benchmark framework for KTransformers (`sglang-kt` + `kt-kernel` v0.7.3), aligned with FineMoE's `bench_latency` 5-metric contract and `latency_evaluator` three-stage protocol.

## Metrics & Timing Contract

- Exact `D + 1` monotonic `time.perf_counter()` timestamps `[t_start, t_1, ..., t_D]` in seconds, captured via `sglang.Engine.generate(input_ids=..., sampling_params=..., stream=True)` with `stream_interval=1` at batch-wide step completion.
- Five standard metrics (`latency_bench/results.py`):
  - `TTFT = 1000 * (t_1 - t_start)` (ms)
  - `TPOT = 1000 * (t_D - t_1) / (D - 1)` (ms)
  - `decode_TPS = B * (D - 1) / (t_D - t_1)` (tokens/s)
  - `prefill_TPS = B * P / (t_1 - t_start)` (tokens/s)
  - `TPS = B * (P + D) / (t_D - t_start)` (tokens/s)
- EOS suppression via `ignore_eos=True`, `min_new_tokens=D`, and `logit_bias=-1000.0` on all resolved EOS token IDs, validated on every saved request.

## Usage & Config Policy (FineMoE-Aligned)

- `test_ktrans/configs/*.json` stores reference model/GPU configurations for humans and scripts only — **`run_bench.py` does NOT auto-load any JSON config file**, and `env.sh` only sets asset paths.
- Local run scripts must explicitly pass the confirmed KTransformers/SGLang parameters via CLI flags.

```bash
source test_ktrans/bench_latency/env.sh
B=1
"$PYTHON" test_ktrans/bench_latency/run_bench.py \
  --model_name Qwen3.5-122B-A10B \
  --run_id my_run \
  --input_length 64 --batch_size "$B" --max_running_requests "$B" \
  --num_new_tokens 32 --num_samples 10 \
  --kt_method BF16 --kt_num_gpu_experts 70 \
  --kt_expert_placement_strategy frequency \
  --init_expert_location Qwen3.5-122B-A10B/lmsys-chat-1m__n256_max2048/activation_stats.pt \
  --no-kt_enable_dynamic_expert_update --kt_max_deferred_experts_per_token 0 \
  --kt_gpu_prefill_token_threshold 16385 --kt_cpuinfer 80 \
  --kt_threadpool_count 2 --kt_numa_nodes 0,1 \
  --tp_size 1 --attention_backend triton --mem_fraction_static 0.85 \
  --chunked_prefill_size 131072 --max_prefill_tokens 131072 \
  --disable_shared_experts_fusion --disable_radix_cache \
  --disable_chunked_prefix_cache --disable_overlap_schedule --no-enable_multimodal

"$PYTHON" test_ktrans/bench_latency/summarize.py \
  --run_dir "$OUTPUT_ROOT/<hardware_label>/Qwen3.5-122B-A10B/my_run"
```

> **Note on `max_running_requests`**: `test_ktrans/configs/Qwen3.5-122B-A10B_H20_default_config.json` records `"max_running_requests": 8` as a reference ceiling, while offline latency sweeps explicitly pass `--max_running_requests "$B"` so the 36-layer GatedDeltaNet (Mamba/linear-attention) state pool scales with the actual batch size `B` (`147.38 MiB × B`, matching FineMoE's on-demand linear state allocation without affecting the weight VRAM budget).

## Important Parameter & Whole-Batch Prefill Checks

1. **Required explicit CLI flags**: `--kt_num_gpu_experts`, `--kt_expert_placement_strategy`, `--kt_cpuinfer`, and `--kt_gpu_prefill_token_threshold` are **required** on the CLI (no silent fallback defaults). Also explicitly confirm `--chunked_prefill_size`, `--max_prefill_tokens`, `--max_running_requests`, `--kt_threadpool_count`, `--kt_numa_nodes`, `--disable_overlap_schedule`, and `--no-enable_multimodal` in your run script before launching a sweep.
2. **Verify whole-batch Prefill when changing engine versions or scheduling flags**: Startup checks (`server_info_audit`) and first-token sync checks (`batch_sync_audit`) do not exhaustively rule out all multi-prefill batch splits. Before formal cross-engine comparison after upgrading SGLang-KT / KTransformers or altering scheduling options, inspect `run.log` on a representative point (especially high `B × P`) to confirm every measured round runs **one single Prefill** with `#new-req: B`, `#new-token: B * P`, and `#cached-token: 0`.

## Archive Directory & `method_label` Naming Convention

Results are archived under:

```text
results/<hardware_label>/<model_label>/<run_id>/<method_label>/N<N>_B<B>_P<P>_D<D>/
```

`method_label` is generated deterministically by `latency_bench/artifacts.py:make_method_label`:

```text
ktrans_<kt_method>_E<gpu_experts>_<placement>_D<deferred>_PT<prefill_thr>_C<cpuinfer>_CP<chunked_prefill>[_MP<max_prefill>]_OV<0|1>[_DYN]
```

- `CP<chunked_prefill>`: `chunked_prefill_size` (e.g. `CP131072` for unchunked vs `CP4096`).
- `_MP<max_prefill>`: appended only when `max_prefill_tokens != chunked_prefill_size`.
- `OV0` / `OV1`: `disable_overlap_schedule=true` (`OV0`, synchronous) vs `false` (`OV1`, overlap enabled).
- `_DYN`: appended only when `kt_enable_dynamic_expert_update=true`.
- Backward compatibility: `summarize.py` matches `result["method_label"] == root.parent.name`, so historical runs (e.g. `ktrans_BF16_E75_freq_D0_PT0_C88`) continue to summarize cleanly without renaming.

## Experiment Report Convention

Every experiment report under `reports/` must open with a complete KTransformers parameter configuration table (explicit config values, dynamically computed per-point values, and any relevant runtime defaults) before the summary and analysis sections.


