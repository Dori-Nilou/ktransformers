"""Single-GPU smoke test for KTransformers + SGLang-KT offline Engine."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time


def query_gpu_mem_mib(gpu_id: str) -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_id),
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    used, total = [int(x.strip()) for x in out.split(",")]
    return {"gpu_id": str(gpu_id), "used_mib": used, "total_mib": total, "used_gib": used / 1024.0, "total_gib": total / 1024.0}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-GPU smoke test for KTransformers + SGLang-KT")
    p.add_argument("--model-dir", required=True, help="Absolute path to HuggingFace model directory")
    p.add_argument("--data-file", required=True, help="Path to measured JSONL file with at least 2 input_ids rows")
    p.add_argument("--gpu-id", default="0", help="Physical GPU index for CUDA_VISIBLE_DEVICES and nvidia-smi")
    p.add_argument("--kt-method", default="BF16")
    p.add_argument("--kt-num-gpu-experts", type=int, required=True)
    p.add_argument("--kt-cpuinfer", type=int, required=True)
    p.add_argument("--kt-threadpool-count", type=int, default=1)
    p.add_argument("--kt-numa-nodes", type=int, nargs="*", default=None)
    p.add_argument("--kt-gpu-prefill-token-threshold", type=int, default=0)
    p.add_argument("--mem-fraction-static", type=float, default=0.85)
    p.add_argument("--chunked-prefill-size", type=int, default=131072)
    p.add_argument("--max-total-tokens", type=int, default=16384)
    p.add_argument("--decode-tokens", type=int, default=8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import kt_kernel
    import sglang as sgl
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    print(f"[SMOKE] kt_kernel={kt_kernel.__version__} variant={getattr(kt_kernel, '__cpu_variant__', None)}", flush=True)
    print(f"[SMOKE] GPU{args.gpu_id} before init: {query_gpu_mem_mib(args.gpu_id)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    try:
        gcfg = GenerationConfig.from_pretrained(args.model_dir, local_files_only=True)
    except Exception:
        gcfg = GenerationConfig.from_model_config(
            AutoConfig.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False).get_text_config()
        )
    masked = []
    for val in (gcfg.eos_token_id, tok.eos_token_id):
        ids = val if isinstance(val, (list, tuple)) else (() if val is None else (val,))
        for tid in ids:
            if tid not in masked:
                masked.append(int(tid))
    print(f"[SMOKE] masked_eos_ids={masked}", flush=True)

    with open(args.data_file, encoding="utf-8") as f:
        rows = [json.loads(next(f)) for _ in range(2)]
    b1_ids = [rows[0]["input_ids"]]
    b2_ids = [rows[0]["input_ids"], rows[1]["input_ids"]]
    print(f"[SMOKE] sample lengths: {[len(x) for x in b2_ids]}", flush=True)

    engine_kwargs = dict(
        model_path=args.model_dir,
        kt_weight_path=args.model_dir,
        kt_method=args.kt_method,
        kt_num_gpu_experts=args.kt_num_gpu_experts,
        kt_expert_placement_strategy="uniform",
        kt_enable_dynamic_expert_update=False,
        kt_gpu_prefill_token_threshold=(
            args.kt_gpu_prefill_token_threshold if args.kt_gpu_prefill_token_threshold > 0 else None
        ),
        kt_max_deferred_experts_per_token=0,
        kt_cpuinfer=args.kt_cpuinfer,
        kt_threadpool_count=args.kt_threadpool_count,
        tp_size=1,
        attention_backend="triton",
        trust_remote_code=True,
        mem_fraction_static=args.mem_fraction_static,
        chunked_prefill_size=args.chunked_prefill_size,
        max_prefill_tokens=args.chunked_prefill_size,
        max_total_tokens=args.max_total_tokens,
        max_running_requests=2,
        disable_shared_experts_fusion=True,
        disable_radix_cache=True,
        disable_chunked_prefix_cache=True,
        disable_overlap_schedule=True,
        enable_multimodal=False,
        cuda_graph_bs=[1, 2],
    )
    if args.kt_numa_nodes:
        engine_kwargs["kt_numa_nodes"] = args.kt_numa_nodes

    t0 = time.perf_counter()
    engine = sgl.Engine(**engine_kwargs)
    print(f"[SMOKE] Engine init took {time.perf_counter() - t0:.1f}s", flush=True)
    print(f"[SMOKE] GPU{args.gpu_id} after init: {query_gpu_mem_mib(args.gpu_id)}", flush=True)

    try:
        D = args.decode_tokens
        sampling_params = {
            "max_new_tokens": D,
            "min_new_tokens": D,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream_interval": 1,
            "logit_bias": {str(tid): -1000.0 for tid in masked},
        }

        print("\n=== TEST B=1 STREAM ===", flush=True)
        ts = [time.perf_counter()]
        chunks = []
        for chunk in engine.generate(input_ids=b1_ids, sampling_params=sampling_params, stream=True):
            chunks.append((time.perf_counter() - ts[0], chunk))
        print(f"B=1 total yielded items: {len(chunks)}", flush=True)

        engine.flush_cache()
        print("[SMOKE] flush_cache() OK", flush=True)

        print("\n=== TEST B=2 STREAM ===", flush=True)
        t_start = time.perf_counter()
        b2_chunks = []
        for chunk in engine.generate(input_ids=b2_ids, sampling_params=sampling_params, stream=True):
            b2_chunks.append((time.perf_counter() - t_start, chunk))
        print(f"B=2 total yielded items: {len(b2_chunks)}", flush=True)
        print(f"[SMOKE] GPU{args.gpu_id} after generate: {query_gpu_mem_mib(args.gpu_id)}", flush=True)
    finally:
        engine.shutdown()
        print("[SMOKE] Engine shutdown OK", flush=True)


if __name__ == "__main__":
    main()
