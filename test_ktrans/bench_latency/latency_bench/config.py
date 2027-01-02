"""Explicit configuration and path boundaries for KTransformers offline latency benchmarks."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import sys
from typing import Mapping


def inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def absolute_path(value: str | Path | None, name: str) -> Path:
    if not value or not Path(value).expanduser().is_absolute():
        raise ValueError(f"{name} requires an explicit absolute path")
    return Path(value).expanduser().resolve()


def safe_label(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError(f"unsafe directory label: {value!r}")
    return value


def _parse_int_list(raw: str | list[int] | None, name: str) -> tuple[int, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        items = raw
    else:
        text = str(raw).strip()
        if not text:
            return ()
        items = [tok.strip() for tok in text.split(",") if tok.strip()]
    out = []
    for item in items:
        try:
            val = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain integers, got {item!r}") from exc
        if val < 0:
            raise ValueError(f"{name} entries must be nonnegative, got {val}")
        out.append(val)
    return tuple(out)


@dataclass(frozen=True)
class KTransBenchConfig:
    # Common paths and identifiers
    bench_root: Path
    python: Path
    model_dir: Path
    data_dir: Path
    output_root: Path
    model_label: str
    run_id: str

    # Workload parameters (FineMoE-aligned)
    method: str
    device: str
    input_length: int
    num_new_tokens: int
    num_samples: int
    batch_size: int
    start_index: int

    # KTransformers + SGLang-KT runtime parameters (explicit CLI args; no JSON auto-loading)
    kt_weight_path: Path
    kt_method: str
    kt_num_gpu_experts: int
    kt_expert_placement_strategy: str
    init_expert_location: Path | None
    kt_enable_dynamic_expert_update: bool
    kt_max_deferred_experts_per_token: int
    kt_gpu_prefill_token_threshold: int
    kt_cpuinfer: int
    kt_threadpool_count: int
    kt_numa_nodes: tuple[int, ...]
    tp_size: int
    attention_backend: str
    mem_fraction_static: float
    chunked_prefill_size: int
    max_prefill_tokens: int
    max_total_tokens: int | None
    max_running_requests: int
    disable_shared_experts_fusion: bool
    disable_radix_cache: bool
    disable_chunked_prefix_cache: bool
    disable_overlap_schedule: bool
    enable_multimodal: bool
    disable_cuda_graph: bool
    cuda_graph_bs: tuple[int, ...]
    skip_shared_warmup: bool

    def to_dict(self) -> dict:
        raw = asdict(self)
        out = {}
        for k, v in raw.items():
            if isinstance(v, Path):
                out[k] = str(v)
            elif isinstance(v, tuple):
                out[k] = list(v)
            else:
                out[k] = v
        return out


def case_parser(env: Mapping[str, str] | None = None) -> argparse.ArgumentParser:
    env = os.environ if env is None else env
    parser = argparse.ArgumentParser(
        description="One independent KTransformers offline latency configuration",
        allow_abbrev=False,
    )

    # Paths & identifiers
    parser.add_argument("--python", default=env.get("PYTHON") or sys.executable)
    for key in ("model_root", "data_root", "output_root", "ktrans_data_root"):
        parser.add_argument(f"--{key}", default=env.get(key.upper()) or None)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model_name", help="model directory name under model_root")
    model.add_argument("--model_dir", help="explicit absolute model directory")
    parser.add_argument("--data_dir", help="absolute dataset directory; overrides data_root/<model_name>")
    parser.add_argument("--model_label")
    parser.add_argument("--run_id", required=True)

    # Method & workload
    parser.add_argument("--method", default="ktrans", choices=("ktrans",))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input_length", required=True, type=int)
    parser.add_argument("--num_new_tokens", default=32, type=int)
    parser.add_argument("--num_samples", default=10, type=int)
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--start_index", default=0, type=int)

    # KTransformers + SGLang-KT runtime parameters.
    # Hardware/experiment-critical flags are required so historical scripts cannot silently
    # fall back to stale or placeholder defaults when reused across models/machines.
    parser.add_argument("--kt_weight_path", default=None)
    parser.add_argument("--kt_method", default="BF16")
    parser.add_argument("--kt_num_gpu_experts", type=int, required=True)
    parser.add_argument(
        "--kt_expert_placement_strategy",
        required=True,
        choices=("uniform", "frequency", "front-loaded", "back-loaded", "middle-loaded"),
    )
    parser.add_argument(
        "--init_expert_location",
        default=None,
        help="Expert activation stats file (absolute path or relative under ktrans_data_root/expert_stats); required when kt_expert_placement_strategy=frequency",
    )
    parser.add_argument(
        "--kt_enable_dynamic_expert_update",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable dynamic GPU expert replacement during layerwise GPU prefill",
    )
    parser.add_argument("--kt_max_deferred_experts_per_token", type=int, default=0)
    parser.add_argument("--kt_gpu_prefill_token_threshold", type=int, required=True)
    parser.add_argument("--kt_cpuinfer", type=int, required=True)
    parser.add_argument("--kt_threadpool_count", type=int, default=1)
    parser.add_argument("--kt_numa_nodes", default=None, help="comma-separated NUMA node IDs, e.g. 0,1 (omit to let kt-kernel auto-detect)")
    parser.add_argument("--tp_size", type=int, default=1)
    parser.add_argument("--attention_backend", default="triton")
    parser.add_argument("--mem_fraction_static", type=float, default=0.85)
    parser.add_argument("--chunked_prefill_size", type=int, default=131072)
    parser.add_argument("--max_prefill_tokens", type=int, default=131072)
    parser.add_argument("--max_total_tokens", type=int, default=None)
    parser.add_argument("--max_running_requests", type=int, default=None)
    parser.add_argument(
        "--disable_shared_experts_fusion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable shared experts fusion (required for KTransformers routed expert offloading)",
    )
    parser.add_argument(
        "--disable_radix_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable SGLang radix prefix cache",
    )
    parser.add_argument(
        "--disable_chunked_prefix_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable SGLang chunked prefix cache",
    )
    parser.add_argument(
        "--disable_overlap_schedule",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable SGLang overlap scheduler (synchronous execution)",
    )
    parser.add_argument(
        "--enable_multimodal",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable SGLang multimodal request handling",
    )
    parser.add_argument("--disable_cuda_graph", action="store_true", default=False)
    parser.add_argument("--cuda_graph_bs", default=None, help="comma-separated batch sizes; defaults to [batch_size]")
    parser.add_argument(
        "--skip_shared_warmup",
        action="store_true",
        default=False,
        help="Skip 4096-token shared warmup (only for targeted micro-ablations; keep False for main bench)",
    )
    return parser


def _under_root(root: Path | None, key: str, *parts: str) -> Path:
    if root is None:
        raise ValueError(f"{key} is required to resolve this asset; otherwise provide its explicit CLI path")
    if any(not part or part in (".", "..") or "/" in part or "\\" in part for part in parts):
        raise ValueError(f"asset name must be a single filename under {key}")
    path = root.joinpath(*parts).resolve()
    if not inside(path, root) or path == root:
        raise ValueError(f"asset path escapes {key}")
    return path


def _resolve_expert_location(raw: str | None, ktrans_data_root: Path | None) -> Path | None:
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        if ktrans_data_root is None:
            raise ValueError("ktrans_data_root is required to resolve relative init_expert_location")
        resolved = (ktrans_data_root / "expert_stats" / raw).resolve()
        if not inside(resolved, ktrans_data_root):
            raise ValueError("init_expert_location escapes ktrans_data_root")
    if not resolved.is_file():
        raise ValueError(f"init_expert_location does not exist: {resolved}")
    return resolved


def make_config(args: argparse.Namespace, bench_root: Path) -> KTransBenchConfig:
    root = bench_root.resolve()
    asset_roots = {
        key: absolute_path(getattr(args, key), key) if getattr(args, key) else None
        for key in ("model_root", "data_root", "ktrans_data_root")
    }
    model_dir = (
        absolute_path(args.model_dir, "model_dir")
        if args.model_dir is not None
        else _under_root(asset_roots["model_root"], "model_root", safe_label(args.model_name))
    )
    asset_name = args.model_name if args.model_name is not None else model_dir.name
    output_root = absolute_path(args.output_root, "output_root")
    data_dir = (
        absolute_path(args.data_dir, "data_dir")
        if args.data_dir is not None
        else _under_root(asset_roots["data_root"], "data_root", asset_name)
    )

    if not args.python or not Path(args.python).expanduser().is_absolute():
        raise ValueError("python requires an explicit absolute path")
    python = Path(os.path.abspath(Path(args.python).expanduser()))
    current = Path(sys.executable)
    if python.parent.resolve() != current.parent.resolve() or python.resolve() != current.resolve():
        raise ValueError("--python must identify the current interpreter within the same environment directory")

    for key, p in (("model_dir", model_dir), ("data_dir", data_dir)):
        if not p.is_dir():
            raise ValueError(f"{key} is not a directory: {p}")

    kt_weight_path = (
        absolute_path(args.kt_weight_path, "kt_weight_path")
        if args.kt_weight_path is not None
        else model_dir
    )
    if not kt_weight_path.is_dir():
        raise ValueError(f"kt_weight_path is not a directory: {kt_weight_path}")

    kt_method = str(args.kt_method)
    kt_num_gpu_experts = int(args.kt_num_gpu_experts)
    if kt_num_gpu_experts <= 0:
        raise ValueError("kt_num_gpu_experts must be a positive integer")

    strategy = str(args.kt_expert_placement_strategy)
    init_expert_location = (
        _resolve_expert_location(args.init_expert_location, asset_roots["ktrans_data_root"])
        if strategy == "frequency"
        else None
    )
    if strategy == "frequency" and init_expert_location is None:
        raise ValueError("frequency placement strategy requires explicit --init_expert_location")

    kt_enable_dynamic_expert_update = bool(args.kt_enable_dynamic_expert_update)
    kt_max_deferred = int(args.kt_max_deferred_experts_per_token)
    if kt_max_deferred < 0:
        raise ValueError("kt_max_deferred_experts_per_token must be nonnegative")

    kt_prefill_threshold = int(args.kt_gpu_prefill_token_threshold)
    if kt_prefill_threshold < 0:
        raise ValueError("kt_gpu_prefill_token_threshold must be nonnegative (0 disables layerwise GPU prefill)")

    kt_cpuinfer = int(args.kt_cpuinfer)
    if kt_cpuinfer <= 0:
        raise ValueError("kt_cpuinfer must be positive")
    kt_threadpool_count = int(args.kt_threadpool_count)
    kt_numa_nodes = _parse_int_list(args.kt_numa_nodes, "kt_numa_nodes")

    tp_size = int(args.tp_size)
    attention_backend = str(args.attention_backend)
    mem_fraction_static = float(args.mem_fraction_static)
    if not 0.1 <= mem_fraction_static <= 0.98:
        raise ValueError("mem_fraction_static must be in [0.1, 0.98]")
    chunked_prefill_size = int(args.chunked_prefill_size)
    if chunked_prefill_size <= 0:
        raise ValueError("chunked_prefill_size must be a positive integer (sglang-kt SharedStagingBuffer cannot use -1)")
    max_prefill_tokens = int(args.max_prefill_tokens)
    if max_prefill_tokens <= 0:
        raise ValueError("max_prefill_tokens must be a positive integer")
    max_total_tokens = int(args.max_total_tokens) if args.max_total_tokens is not None else None
    max_running_requests = (
        int(args.max_running_requests)
        if args.max_running_requests is not None
        else max(8, args.batch_size)
    )
    disable_shared_experts_fusion = bool(args.disable_shared_experts_fusion)
    disable_radix_cache = bool(args.disable_radix_cache)
    disable_chunked_prefix_cache = bool(args.disable_chunked_prefix_cache)
    disable_overlap_schedule = bool(args.disable_overlap_schedule)
    enable_multimodal = bool(args.enable_multimodal)

    # Workload validation
    for key in ("input_length", "num_new_tokens", "num_samples", "batch_size"):
        value = getattr(args, key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(args.start_index) is not int or args.start_index < 0:
        raise ValueError("start_index must be a nonnegative integer")
    if not re.fullmatch(r"cuda:[0-9]+", args.device):
        raise ValueError("device must be one explicit CUDA ordinal (cuda:N)")

    if args.cuda_graph_bs is not None:
        cuda_graph_bs = _parse_int_list(args.cuda_graph_bs, "cuda_graph_bs")
    else:
        cuda_graph_bs = (args.batch_size,)

    protected = [model_dir, data_dir, kt_weight_path]
    protected += [p for p in asset_roots.values() if p is not None]
    if init_expert_location is not None:
        protected.append(init_expert_location)
    if any(inside(output_root, p) or inside(p, output_root) for p in protected):
        raise ValueError("output_root overlaps an asset path")

    return KTransBenchConfig(
        bench_root=root,
        python=python,
        model_dir=model_dir,
        data_dir=data_dir,
        output_root=output_root,
        model_label=safe_label(args.model_label or model_dir.name),
        run_id=safe_label(args.run_id),
        method=args.method,
        device=args.device,
        input_length=args.input_length,
        num_new_tokens=args.num_new_tokens,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        start_index=args.start_index,
        kt_weight_path=kt_weight_path,
        kt_method=kt_method,
        kt_num_gpu_experts=kt_num_gpu_experts,
        kt_expert_placement_strategy=strategy,
        init_expert_location=init_expert_location,
        kt_enable_dynamic_expert_update=kt_enable_dynamic_expert_update,
        kt_max_deferred_experts_per_token=kt_max_deferred,
        kt_gpu_prefill_token_threshold=kt_prefill_threshold,
        kt_cpuinfer=kt_cpuinfer,
        kt_threadpool_count=kt_threadpool_count,
        kt_numa_nodes=kt_numa_nodes,
        tp_size=tp_size,
        attention_backend=attention_backend,
        mem_fraction_static=mem_fraction_static,
        chunked_prefill_size=chunked_prefill_size,
        max_prefill_tokens=max_prefill_tokens,
        max_total_tokens=max_total_tokens,
        max_running_requests=max_running_requests,
        disable_shared_experts_fusion=disable_shared_experts_fusion,
        disable_radix_cache=disable_radix_cache,
        disable_chunked_prefix_cache=disable_chunked_prefix_cache,
        disable_overlap_schedule=disable_overlap_schedule,
        enable_multimodal=enable_multimodal,
        disable_cuda_graph=bool(args.disable_cuda_graph),
        cuda_graph_bs=cuda_graph_bs,
        skip_shared_warmup=bool(args.skip_shared_warmup),
    )
