"""Collect MoE expert activation frequency statistics for KTransformers frequency placement.

Reads a deterministic bounded subset of lmsys-chat-1m parquet conversations,
runs SGLang-KT Engine with expert_distribution_recorder_mode="stat", dumps raw
SGLang recorder output, and writes canonical activation_stats.pt + meta.json
into --output-dir.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List


def load_lmsys_prompts(
    dataset_dir: str,
    model_path: str,
    num_samples: int,
    max_tokens: int,
    min_tokens: int = 32,
) -> tuple[List[List[int]], dict]:
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parquet_files = sorted(glob.glob(os.path.join(dataset_dir, "*.parquet")))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {dataset_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)

    input_ids_list: List[List[int]] = []
    scanned_rows = 0
    total_prompt_tokens = 0
    source_file = parquet_files[0]

    pf = pq.ParquetFile(source_file)
    for batch in pf.iter_batches(batch_size=128, columns=["conversation", "redacted"]):
        rows = batch.to_pylist()
        for row in rows:
            scanned_rows += 1
            if row.get("redacted"):
                continue
            conv = row.get("conversation") or []
            if not conv:
                continue
            parts = []
            for turn in conv:
                role = (turn.get("role") or "user").strip()
                content = (turn.get("content") or "").strip()
                if content:
                    parts.append(f"{role}: {content}")
            if not parts:
                continue
            text = "\n\n".join(parts)
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < min_tokens:
                continue
            if len(ids) > max_tokens:
                ids = ids[:max_tokens]
            input_ids_list.append(ids)
            total_prompt_tokens += len(ids)
            if len(input_ids_list) >= num_samples:
                break
        if len(input_ids_list) >= num_samples:
            break

    if len(input_ids_list) < num_samples:
        raise RuntimeError(f"Only found {len(input_ids_list)} valid samples, requested {num_samples}")

    lengths = [len(x) for x in input_ids_list]
    stats = {
        "source_file": source_file,
        "scanned_rows": scanned_rows,
        "num_samples": len(input_ids_list),
        "total_prompt_tokens": total_prompt_tokens,
        "min_prompt_tokens": min(lengths),
        "max_prompt_tokens": max(lengths),
        "avg_prompt_tokens": round(total_prompt_tokens / len(input_ids_list), 2),
    }
    return input_ids_list, stats


def collect_stats(args: argparse.Namespace) -> Path:
    out_dir = Path(args.output_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR"] = str(raw_dir)

    print(f"[COLLECT] Loading {args.num_samples} samples (max_tokens={args.max_tokens}) from {args.dataset_dir}", flush=True)
    input_ids_list, sample_stats = load_lmsys_prompts(
        dataset_dir=args.dataset_dir,
        model_path=args.model_path,
        num_samples=args.num_samples,
        max_tokens=args.max_tokens,
    )
    print(f"[COLLECT] Sample stats: {json.dumps(sample_stats)}", flush=True)

    import sglang as sgl
    import torch

    existing_raw = set(raw_dir.glob("*.pt"))

    t0 = time.perf_counter()
    engine_kwargs = dict(
        model_path=args.model_path,
        kt_weight_path=args.model_path,
        kt_method=args.kt_method,
        kt_num_gpu_experts=args.kt_num_gpu_experts,
        kt_expert_placement_strategy="uniform",
        kt_enable_dynamic_expert_update=False,
        kt_gpu_prefill_token_threshold=args.kt_gpu_prefill_token_threshold or None,
        kt_max_deferred_experts_per_token=0,
        kt_cpuinfer=args.kt_cpuinfer,
        kt_threadpool_count=args.kt_threadpool_count,
        tp_size=args.tp_size,
        attention_backend="triton",
        trust_remote_code=True,
        mem_fraction_static=args.mem_fraction_static,
        chunked_prefill_size=args.chunked_prefill_size,
        max_total_tokens=args.max_total_tokens,
        max_running_requests=max(16, args.batch_size),
        disable_shared_experts_fusion=True,
        disable_radix_cache=True,
        disable_chunked_prefix_cache=True,
        disable_cuda_graph=True,
        expert_distribution_recorder_mode="stat",
        expert_distribution_recorder_buffer_size=args.buffer_size,
    )
    if args.kt_numa_nodes:
        engine_kwargs["kt_numa_nodes"] = args.kt_numa_nodes

    print(f"[COLLECT] Starting sglang.Engine (tp_size={args.tp_size}, kt_num_gpu_experts={args.kt_num_gpu_experts})...", flush=True)
    engine = sgl.Engine(**engine_kwargs)
    init_sec = time.perf_counter() - t0
    print(f"[COLLECT] Engine initialized in {init_sec:.1f}s", flush=True)

    t_run = time.perf_counter()
    try:
        engine.start_expert_distribution_record()
        sampling_params = {
            "max_new_tokens": args.max_new_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
        }
        total_batches = (len(input_ids_list) + args.batch_size - 1) // args.batch_size
        for bi in range(total_batches):
            batch_ids = input_ids_list[bi * args.batch_size : (bi + 1) * args.batch_size]
            _ = engine.generate(input_ids=batch_ids, sampling_params=sampling_params)
            if (bi + 1) % 4 == 0 or (bi + 1) == total_batches:
                elapsed = time.perf_counter() - t_run
                print(f"[COLLECT] Batch {bi + 1}/{total_batches} done ({elapsed:.1f}s elapsed)", flush=True)

        engine.dump_expert_distribution_record()
        engine.stop_expert_distribution_record()
    finally:
        engine.shutdown()

    run_sec = time.perf_counter() - t_run
    new_raw = sorted(set(raw_dir.glob("*.pt")) - existing_raw, key=lambda p: p.stat().st_mtime)
    if not new_raw:
        new_raw = sorted(raw_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime)
    if not new_raw:
        raise RuntimeError(f"No .pt file dumped in {raw_dir}")

    latest_raw = new_raw[-1]
    print(f"[COLLECT] Inspecting raw dump: {latest_raw}", flush=True)
    raw_data = torch.load(str(latest_raw), map_location="cpu", weights_only=False)
    if isinstance(raw_data, dict) and "logical_count" in raw_data:
        lc = raw_data["logical_count"]
    elif isinstance(raw_data, torch.Tensor):
        lc = raw_data
    else:
        raise ValueError(f"Unexpected raw dump format: {type(raw_data)} keys={getattr(raw_data, 'keys', lambda: None)()}")

    print(f"[COLLECT] raw logical_count shape={tuple(lc.shape)} dtype={lc.dtype} sum={lc.sum().item()}", flush=True)
    if lc.ndim != 3:
        raise ValueError(f"Expected 3D logical_count [steps, layers, experts], got {tuple(lc.shape)}")
    if lc.sum().item() <= 0:
        raise RuntimeError("logical_count sum is 0 — recorder did not capture activations!")

    # Sum across recorded steps into [1, num_layers, num_experts] so it is compact,
    # 3D (compatible with kt_ep_wrapper's dim=0 sum), and deterministic.
    summed = lc.to(torch.int64).sum(dim=0, keepdim=True)
    num_layers, num_experts = int(summed.shape[1]), int(summed.shape[2])
    layer_sums = summed[0].sum(dim=1)
    nonzero_experts_per_layer = (summed[0] > 0).sum(dim=1)

    out_pt = out_dir / "activation_stats.pt"
    torch.save(
        {
            "logical_count": summed,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "raw_steps": int(lc.shape[0]),
            "source_raw_file": str(latest_raw),
        },
        str(out_pt),
    )

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": args.model_path,
        "dataset": "lmsys-chat-1m",
        "dataset_dir": args.dataset_dir,
        "sample_stats": sample_stats,
        "collection_config": {
            "tp_size": args.tp_size,
            "cuda_visible_devices": args.cuda_visible_devices,
            "kt_method": args.kt_method,
            "kt_num_gpu_experts": args.kt_num_gpu_experts,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "buffer_size": args.buffer_size,
        },
        "timing_sec": {
            "engine_init": round(init_sec, 2),
            "collection_forward": round(run_sec, 2),
        },
        "stats_summary": {
            "activation_stats_pt": str(out_pt),
            "raw_dump_pt": str(latest_raw),
            "raw_logical_count_shape": list(lc.shape),
            "canonical_logical_count_shape": list(summed.shape),
            "total_expert_activations": int(summed.sum().item()),
            "min_layer_activations": int(layer_sums.min().item()),
            "max_layer_activations": int(layer_sums.max().item()),
            "min_nonzero_experts_in_layer": int(nonzero_experts_per_layer.min().item()),
            "max_nonzero_experts_in_layer": int(nonzero_experts_per_layer.max().item()),
        },
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[COLLECT] Saved {out_pt} and {meta_path}", flush=True)
    print(f"[COLLECT] Summary: {json.dumps(meta['stats_summary'], indent=2)}", flush=True)
    return out_pt


def verify_single_gpu_load(args: argparse.Namespace, stats_pt: Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.verify_gpu_id
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import sglang as sgl
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    sample_ids = tokenizer.encode("Hello, how are you?", add_special_tokens=True)

    print(f"\n[VERIFY] Verifying tp_size=1 frequency placement load from {stats_pt}...", flush=True)
    t0 = time.perf_counter()
    engine_kwargs = dict(
        model_path=args.model_path,
        kt_weight_path=args.model_path,
        kt_method=args.kt_method,
        kt_num_gpu_experts=args.verify_kt_num_gpu_experts or args.kt_num_gpu_experts,
        kt_expert_placement_strategy="frequency",
        init_expert_location=str(stats_pt),
        kt_enable_dynamic_expert_update=False,
        kt_gpu_prefill_token_threshold=args.kt_gpu_prefill_token_threshold or None,
        kt_max_deferred_experts_per_token=0,
        kt_cpuinfer=args.kt_cpuinfer,
        kt_threadpool_count=args.kt_threadpool_count,
        tp_size=1,
        attention_backend="triton",
        trust_remote_code=True,
        mem_fraction_static=args.mem_fraction_static,
        chunked_prefill_size=args.chunked_prefill_size,
        max_total_tokens=16384,
        max_running_requests=4,
        disable_shared_experts_fusion=True,
        disable_radix_cache=True,
        disable_chunked_prefix_cache=True,
        disable_cuda_graph=True,
    )
    if args.kt_numa_nodes:
        engine_kwargs["kt_numa_nodes"] = args.kt_numa_nodes

    engine = sgl.Engine(**engine_kwargs)
    try:
        out = engine.generate(
            input_ids=[sample_ids],
            sampling_params={"max_new_tokens": 4, "temperature": 0.0, "ignore_eos": True},
        )
        print(f"[VERIFY] Single-GPU frequency load & generate OK in {time.perf_counter() - t0:.1f}s: output_ids={out[0].get('output_ids')}", flush=True)
    finally:
        engine.shutdown()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect expert activation frequency stats for KTransformers")
    p.add_argument("--model-path", required=True, help="Absolute path to HuggingFace model directory")
    p.add_argument("--dataset-dir", required=True, help="Directory containing lmsys-chat-1m parquet files")
    p.add_argument("--output-dir", required=True, help="Output directory for activation_stats.pt and meta.json")
    p.add_argument("--num-samples", type=int, default=256)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--buffer-size", type=int, default=4096)
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument("--cuda-visible-devices", default="0")
    p.add_argument("--kt-method", default="BF16")
    p.add_argument("--kt-num-gpu-experts", type=int, required=True)
    p.add_argument("--kt-gpu-prefill-token-threshold", type=int, default=0)
    p.add_argument("--kt-cpuinfer", type=int, required=True)
    p.add_argument("--kt-threadpool-count", type=int, default=1)
    p.add_argument("--kt-numa-nodes", type=int, nargs="*", default=None)
    p.add_argument("--mem-fraction-static", type=float, default=0.82)
    p.add_argument("--chunked-prefill-size", type=int, default=4096)
    p.add_argument("--max-total-tokens", type=int, default=32768)
    p.add_argument("--verify-single-gpu", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--verify-gpu-id", default="0")
    p.add_argument("--verify-kt-num-gpu-experts", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_pt = Path(args.output_dir) / "activation_stats.pt"
    if not args.verify_only:
        out_pt = collect_stats(args)
    if args.verify_single_gpu or args.verify_only:
        verify_single_gpu_load(args, out_pt)


if __name__ == "__main__":
    main()
