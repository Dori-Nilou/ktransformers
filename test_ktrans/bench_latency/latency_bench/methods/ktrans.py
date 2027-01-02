"""KTransformers (SGLang-KT in-process Engine) offline latency benchmark method."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import re
import struct
import threading
import time

from ..results import METRIC_UNITS, postprocess_record
from . import check_tokenizer, query_gpu_memory_mib, resolve_generation_tokens, resolve_physical_gpu_index


class KVCacheCapacityOOMError(RuntimeError):
    """Raised when SGLang's profiled KV pool cannot hold one full unsplit B*(P+D) batch."""


@dataclass(frozen=True)
class TimedResult:
    generated_ids: list[list[int]]
    timestamps: tuple[float, ...]
    prompt_length: int
    num_new_tokens: int
    first_token_spread_ms: float = 0.0
    max_req_step_when_all_prefilled: int = 1


class PhysicalMemoryRecorder:
    """Poll nvidia-smi physical VRAM during each stage (captures SGLang scheduler subprocess)."""

    def __init__(self, gpu_id: str, artifacts, poll_interval: float = 0.25):
        self.gpu_id = gpu_id
        self.artifacts = artifacts
        self.poll_interval = poll_interval
        baseline = query_gpu_memory_mib(gpu_id)
        self.data = {
            "scope": "nvidia-smi physical GPU VRAM (includes SGLang scheduler subprocess weights, KV cache, CUDA graphs, and activation peaks)",
            "gpu_id": gpu_id,
            "total_mib": baseline.get("total_mib"),
            "baseline_used_mib": baseline.get("used_mib"),
            "stages": {},
            "run_peak_used_mib": baseline.get("used_mib") or 0,
        }

    @contextmanager
    def stage(self, name: str):
        stop = threading.Event()
        start_snap = query_gpu_memory_mib(self.gpu_id)
        peak_mib = start_snap.get("used_mib") or 0

        def _poll():
            nonlocal peak_mib
            while not stop.is_set():
                snap = query_gpu_memory_mib(self.gpu_id)
                used = snap.get("used_mib")
                if used is not None and used > peak_mib:
                    peak_mib = used
                stop.wait(self.poll_interval)

        self.data["current_stage"] = name
        self.artifacts.update_config({"memory": self.data})
        thread = threading.Thread(target=_poll, daemon=True)
        thread.start()
        status = "completed"
        try:
            yield
        except BaseException:
            status = "failed"
            raise
        finally:
            stop.set()
            thread.join(timeout=2.0)
            end_snap = query_gpu_memory_mib(self.gpu_id)
            end_used = end_snap.get("used_mib")
            if end_used is not None and end_used > peak_mib:
                peak_mib = end_used
            self.data["stages"][name] = {
                "status": status,
                "start_used_mib": start_snap.get("used_mib"),
                "end_used_mib": end_used,
                "peak_used_mib": peak_mib,
                "peak_used_gib": round(peak_mib / 1024.0, 4),
            }
            if peak_mib > self.data["run_peak_used_mib"]:
                self.data["run_peak_used_mib"] = peak_mib
                self.data["run_peak_used_gib"] = round(peak_mib / 1024.0, 4)
            try:
                self.artifacts.update_config({"memory": self.data})
            except Exception:
                pass


def generation_metadata(masked_token_ids, pad_token_id=None, batch_size=1):
    return dict(
        batch_size=batch_size,
        step_timing="timestamps=[t_start,t_1,...,t_D] in seconds; time.perf_counter before Engine.generate and at every batch-wide step completion (all B requests reach completion_tokens==k) with stream=True, stream_interval=1",
        tpot_policy="1000*(t_D-t_1)/(D-1) ms; null for one output token; not divided by batch_size",
        masked_token_ids=list(masked_token_ids),
        pad_token_id=pad_token_id,
        generation_token_source="configured model generation config (text config fallback) and tokenizer EOS/PAD",
        eos_suppression=(
            "ignore_eos=True + min_new_tokens=num_new_tokens + logit_bias=-1000.0 on masked_token_ids"
            if masked_token_ids
            else "ignore_eos=True + fixed max_new_tokens=num_new_tokens"
        ),
        timing_clock={
            "name": "time.perf_counter",
            "unit": "seconds",
            "origin": "undefined; timestamps comparable only within this process",
        },
        metric_units=dict(METRIC_UNITS),
        metric_formulas={
            "TTFT": "1000*(t_1-t_start)",
            "TPOT": "1000*(t_D-t_1)/(D-1)",
            "decode_TPS": "B*(D-1)/(t_D-t_1)",
            "prefill_TPS": "B*P/(t_1-t_start)",
            "TPS": "B*(P+D)/(t_D-t_start)",
        },
        result_aggregation="mean TTFT/TPOT over measured rounds; TPS metrics use total tokens / total corresponding durations; TPOT/decode_TPS null for D=1",
    )


def _compute_max_total_tokens(config) -> int:
    if config.max_total_tokens is not None:
        return config.max_total_tokens
    max_prompt = max(config.input_length, 4096 if not config.skip_shared_warmup else config.input_length)
    margin = max(1024, config.batch_size * 256)
    needed = config.batch_size * (max_prompt + config.num_new_tokens) + margin
    # Round up to multiple of 1024 with a safe minimum of 16384
    rounded = ((needed + 1023) // 1024) * 1024
    return max(16384, rounded)


def timed_generate(engine, input_ids: list[list[int]], *, masked_token_ids: tuple[int, ...], num_new_tokens: int) -> TimedResult:
    """Run one offline streaming batch through sglang.Engine and capture [t_start, t_1, ..., t_D]."""
    if type(num_new_tokens) is not int or num_new_tokens < 1:
        raise ValueError("latency measurement requires at least one new token")
    if not isinstance(input_ids, list) or not input_ids or not all(isinstance(row, list) and row for row in input_ids):
        raise ValueError("benchmark input_ids must be nonempty [batch, sequence]")
    lengths = {len(row) for row in input_ids}
    if len(lengths) != 1:
        raise ValueError(f"batch input lengths must be equal, got {sorted(lengths)}")
    batch_size = len(input_ids)
    prompt_length = next(iter(lengths))

    sampling_params = {
        "max_new_tokens": num_new_tokens,
        "min_new_tokens": num_new_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream_interval": 1,
    }
    if masked_token_ids:
        sampling_params["logit_bias"] = {str(tid): -1000.0 for tid in masked_token_ids}

    step_done_counts = [0] * num_new_tokens
    step_timestamps: list[float | None] = [None] * num_new_tokens
    per_req_max_step = [0] * batch_size
    per_req_first_token_ts: list[float | None] = [None] * batch_size
    per_req_output_ids: list[list[int] | None] = [None] * batch_size
    max_req_step_when_all_prefilled = 1

    gc.collect()
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        t_start = time.perf_counter()
        for chunk in engine.generate(
            input_ids=input_ids,
            sampling_params=sampling_params,
            stream=True,
        ):
            now = time.perf_counter()
            if not isinstance(chunk, dict):
                raise RuntimeError(f"unexpected stream chunk type: {type(chunk).__name__}")
            req_idx = int(chunk.get("index", 0))
            if not 0 <= req_idx < batch_size:
                raise RuntimeError(f"unexpected chunk index {req_idx} for batch_size={batch_size}")
            out_ids = chunk.get("output_ids") or []
            comp_toks = len(out_ids)
            per_req_output_ids[req_idx] = [int(t) for t in out_ids]
            prev = per_req_max_step[req_idx]
            if comp_toks > prev:
                upper = min(comp_toks, num_new_tokens)
                per_req_max_step[req_idx] = comp_toks
                for k in range(prev + 1, upper + 1):
                    if k == 1 and per_req_first_token_ts[req_idx] is None:
                        per_req_first_token_ts[req_idx] = now
                    step_done_counts[k - 1] += 1
                    if step_done_counts[k - 1] == batch_size:
                        step_timestamps[k - 1] = now
                        if k == 1:
                            max_req_step_when_all_prefilled = max(per_req_max_step)
    finally:
        if gc_enabled:
            gc.enable()
        else:
            gc.disable()

    if any(ts is None for ts in step_timestamps):
        raise RuntimeError(
            f"missing generation timestamps: got {sum(ts is not None for ts in step_timestamps)}/{num_new_tokens}, "
            f"step_done_counts={step_done_counts}"
        )
    if any(row is None or len(row) != num_new_tokens for row in per_req_output_ids):
        got_lens = [None if row is None else len(row) for row in per_req_output_ids]
        raise RuntimeError(f"generation did not produce {num_new_tokens} tokens for all requests: {got_lens}")

    # Guarantee strict monotonicity if multi-token flush ever gave identical clock ticks
    stamps = [t_start] + [float(ts) for ts in step_timestamps]
    for i in range(1, len(stamps)):
        if stamps[i] <= stamps[i - 1]:
            raise RuntimeError(
                f"non-monotonic step timestamps at step {i}: {stamps[i - 1]} -> {stamps[i]}"
            )

    first_times = [ts for ts in per_req_first_token_ts if ts is not None]
    first_token_spread_ms = (
        round(1000.0 * (max(first_times) - min(first_times)), 3)
        if len(first_times) >= 2
        else 0.0
    )

    return TimedResult(
        generated_ids=[row for row in per_req_output_ids if row is not None],
        timestamps=tuple(stamps),
        prompt_length=prompt_length,
        num_new_tokens=num_new_tokens,
        first_token_spread_ms=first_token_spread_ms,
        max_req_step_when_all_prefilled=max_req_step_when_all_prefilled,
    )


def record_to_dict(record, masked_token_ids: tuple[int, ...]) -> dict:
    result: TimedResult = record.result
    generated_ids = result.generated_ids
    if (
        type(result.num_new_tokens) is not int
        or result.num_new_tokens < 1
        or len(generated_ids) != len(record.requests)
        or any(len(row) != result.num_new_tokens for row in generated_ids)
    ):
        raise RuntimeError("saved output must contain batch_size rows of the requested new tokens")
    if any(token in masked_token_ids for row in generated_ids for token in row):
        raise RuntimeError("generation produced a suppressed token")
    return dict(
        index=record.index,
        case_ids=[request.case_id for request in record.requests],
        input_ids=[list(request.input_ids) for request in record.requests],
        timestamps=list(result.timestamps),
        timestamps_unit="s",
        generated_ids=generated_ids,
        num_new_tokens=result.num_new_tokens,
    )


def _resolve_safetensors_shards(model_dir: Path) -> tuple[list[Path], set[str] | None, str]:
    """Resolve the exact safetensors files HF/SGLang will load (avoiding shard + merged double counting)."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if isinstance(weight_map, dict) and weight_map:
            shard_names = sorted({str(fname) for fname in weight_map.values()})
            shards = [model_dir / name for name in shard_names if (model_dir / name).is_file()]
            return shards, set(weight_map.keys()), "model.safetensors.index.json"
    single = model_dir / "model.safetensors"
    if single.is_file():
        return [single], None, "model.safetensors"
    return sorted(model_dir.glob("*.safetensors")), None, "glob(*.safetensors)"


def _estimate_weight_memory_budget(config, resolved_max_total_tokens: int) -> dict:
    """Estimate theoretical weight VRAM budget dynamically from active safetensors headers."""
    base = {
        "kt_num_gpu_experts": config.kt_num_gpu_experts,
        "kt_method": config.kt_method,
        "tp_size": config.tp_size,
        "resolved_max_total_tokens": resolved_max_total_tokens,
    }
    model_dir = Path(config.model_dir)
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return {
            **base,
            "source": "unavailable",
            "reason": "missing config.json in model_dir",
        }
    try:
        sf_files, indexed_tensors, shard_source = _resolve_safetensors_shards(model_dir)
        if not sf_files:
            return {
                **base,
                "source": "unavailable",
                "reason": "no active *.safetensors files found in model_dir",
            }
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
        num_experts = (
            text_cfg.get("num_experts")
            or text_cfg.get("n_routed_experts")
            or text_cfg.get("num_local_experts")
        )
        num_hidden_layers = text_cfg.get("num_hidden_layers")
        if not isinstance(num_experts, int) or num_experts <= 0:
            return {
                **base,
                "source": "unavailable",
                "reason": "could not resolve routed expert count from model config.json",
            }

        routed_bytes = 0
        non_routed_bytes = 0
        excluded_extra_bytes = 0
        moe_layers: set[int] = set()
        routed_dtypes: set[str] = set()
        seen_tensors: set[str] = set()
        layer_pat = re.compile(r"(?:^|\.)layers\.(\d+)\.")

        for sf in sf_files:
            with sf.open("rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(header_len))
            for name, meta in header.items():
                if name == "__metadata__" or not isinstance(meta, dict):
                    continue
                if indexed_tensors is not None and name not in indexed_tensors:
                    continue
                if name in seen_tensors:
                    continue
                seen_tensors.add(name)
                offsets = meta.get("data_offsets")
                if not isinstance(offsets, list) or len(offsets) != 2:
                    continue
                nbytes = int(offsets[1]) - int(offsets[0])
                match = layer_pat.search(name)
                layer_idx = int(match.group(1)) if match else None
                is_extra_layer = (
                    name.startswith("mtp.")
                    or ".mtp." in name
                    or (
                        isinstance(num_hidden_layers, int)
                        and num_hidden_layers > 0
                        and layer_idx is not None
                        and layer_idx >= num_hidden_layers
                    )
                )
                if is_extra_layer:
                    excluded_extra_bytes += nbytes
                    continue
                if ".experts." in name and "shared_expert" not in name:
                    routed_bytes += nbytes
                    if isinstance(meta.get("dtype"), str):
                        routed_dtypes.add(meta["dtype"])
                    if layer_idx is not None:
                        moe_layers.add(layer_idx)
                else:
                    non_routed_bytes += nbytes

        if routed_bytes <= 0 or not moe_layers:
            return {
                **base,
                "source": "unavailable",
                "reason": "no routed expert tensors detected in active safetensors headers",
            }

        gib = float(1024 ** 3)
        per_expert_gib = (routed_bytes / num_experts) / gib
        eff_gpu_experts = min(config.kt_num_gpu_experts, num_experts)
        routed_gpu_gib = eff_gpu_experts * per_expert_gib
        non_routed_gib = non_routed_bytes / gib
        layerwise_1layer_gib = (
            (routed_bytes / len(moe_layers)) / gib
            if config.kt_gpu_prefill_token_threshold > 0
            else 0.0
        )
        kt_weight_path = getattr(config, "kt_weight_path", None)
        separate_kt_weights = (
            kt_weight_path is not None and Path(kt_weight_path).resolve() != model_dir.resolve()
        )
        return {
            **base,
            "source": "safetensors_headers",
            "shard_source": shard_source,
            "num_experts": num_experts,
            "num_hidden_layers": num_hidden_layers,
            "num_moe_layers": len(moe_layers),
            "routed_tensor_dtypes": sorted(routed_dtypes),
            "separate_kt_weight_path": separate_kt_weights,
            "per_gpu_expert_all_layers_gib": round(per_expert_gib, 5),
            "routed_gpu_experts_gib": round(routed_gpu_gib, 3),
            "non_routed_gib": round(non_routed_gib, 3),
            "extra_layers_excluded_gib": round(excluded_extra_bytes / gib, 3),
            "layerwise_1layer_buffer_gib": round(layerwise_1layer_gib, 3),
            "resident_weight_gib_est": round(routed_gpu_gib + non_routed_gib, 3),
            "total_weight_gib_est": round(routed_gpu_gib + non_routed_gib + layerwise_1layer_gib, 3),
            "scope": (
                "estimated from active model_dir safetensors storage bytes for main layers; "
                "verify loaded GPU storage format when using quantized checkpoints or a separate kt_weight_path"
            ),
        }
    except Exception as exc:
        return {
            **base,
            "source": "unavailable",
            "reason": f"failed to parse safetensors headers: {type(exc).__name__}: {exc}",
        }


def run(config, evaluator, artifacts):
    # Ensure offline HuggingFace / Transformers operation and pin physical GPU before SGLang import
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    phys_gpu = resolve_physical_gpu_index(config.device)
    if config.tp_size == 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = phys_gpu

    tokenizer_check = check_tokenizer(config, evaluator.dataset.manifest)
    masked, pad = resolve_generation_tokens(config.model_dir)

    import kt_kernel
    import sglang as sgl

    cpu_variant = getattr(kt_kernel, "__cpu_variant__", None)
    max_total_tokens = _compute_max_total_tokens(config)
    reset = dict(
        supported=True,
        executed=False,
        api="engine.flush_cache()",
        scope="KV cache & radix state flush between shape_warmup and shared_warmup",
    )

    # Record theoretical weight VRAM budget dynamically from safetensors headers for auditability
    weight_budget = _estimate_weight_memory_budget(config, max_total_tokens)
    artifacts.update_config(
        dict(
            masked_token_ids=list(masked),
            pad_token_id=pad,
            generation=generation_metadata(masked, pad, config.batch_size),
            tokenizer_verification=tokenizer_check,
            cpu_variant=cpu_variant,
            reset=reset,
            weight_memory_budget=weight_budget,
        )
    )

    memory = PhysicalMemoryRecorder(phys_gpu, artifacts)

    engine_kwargs = dict(
        model_path=str(config.model_dir),
        kt_weight_path=str(config.kt_weight_path),
        kt_method=config.kt_method,
        kt_num_gpu_experts=config.kt_num_gpu_experts,
        kt_expert_placement_strategy=config.kt_expert_placement_strategy,
        kt_enable_dynamic_expert_update=config.kt_enable_dynamic_expert_update,
        kt_max_deferred_experts_per_token=config.kt_max_deferred_experts_per_token,
        kt_gpu_prefill_token_threshold=(
            config.kt_gpu_prefill_token_threshold
            if config.kt_gpu_prefill_token_threshold > 0
            else None
        ),
        kt_cpuinfer=config.kt_cpuinfer,
        kt_threadpool_count=config.kt_threadpool_count,
        tp_size=config.tp_size,
        attention_backend=config.attention_backend,
        trust_remote_code=True,
        mem_fraction_static=config.mem_fraction_static,
        chunked_prefill_size=config.chunked_prefill_size,
        max_prefill_tokens=config.max_prefill_tokens,
        max_total_tokens=max_total_tokens,
        max_running_requests=max(config.max_running_requests, config.batch_size),
        disable_shared_experts_fusion=config.disable_shared_experts_fusion,
        disable_radix_cache=config.disable_radix_cache,
        disable_chunked_prefix_cache=config.disable_chunked_prefix_cache,
        disable_overlap_schedule=config.disable_overlap_schedule,
        enable_multimodal=config.enable_multimodal,
        disable_cuda_graph=config.disable_cuda_graph,
        log_level="info",
    )
    if config.kt_numa_nodes:
        engine_kwargs["kt_numa_nodes"] = list(config.kt_numa_nodes)
    if config.init_expert_location is not None:
        engine_kwargs["init_expert_location"] = str(config.init_expert_location)
    if not config.disable_cuda_graph and config.cuda_graph_bs:
        engine_kwargs["cuda_graph_bs"] = list(config.cuda_graph_bs)

    t_init = time.perf_counter()
    with memory.stage("engine_init"):
        engine = sgl.Engine(**engine_kwargs)
    init_sec = round(time.perf_counter() - t_init, 2)
    artifacts.update_config({"engine_init_sec": init_sec})

    try:
        # Guard 1: Startup hard validation via synchronous engine.scheduler_info + server_args (zero ZMQ RPC)
        sched_info = getattr(engine, "scheduler_info", None) or {}
        srv_args = getattr(getattr(engine, "tokenizer_manager", None), "server_args", None)
        token_capacity = sched_info.get("max_total_num_tokens")
        eff_max_req_input_len = sched_info.get("max_req_input_len")
        eff_max_running = getattr(srv_args, "max_running_requests", None)
        eff_chunked = getattr(srv_args, "chunked_prefill_size", None)
        eff_max_prefill = getattr(srv_args, "max_prefill_tokens", None)
        eff_page_size = int(getattr(srv_args, "page_size", 1) or 1)
        eff_disable_overlap = getattr(srv_args, "disable_overlap_schedule", None)

        padded_p = ((config.input_length + eff_page_size - 1) // eff_page_size) * eff_page_size
        # PrefillAdder.add_one_req_ignore_eos requires strictly > IGNORE_EOS_RESERVE_TOKENS * bs (1 * B)
        required_kv_tokens = config.batch_size * (padded_p + config.num_new_tokens + 1)
        total_prefill_tokens = config.batch_size * config.input_length

        audit = {
            "token_capacity": token_capacity,
            "required_kv_tokens_strict": required_kv_tokens,
            "total_prefill_tokens": total_prefill_tokens,
            "effective_max_req_input_len": eff_max_req_input_len,
            "effective_max_running_requests": eff_max_running,
            "effective_chunked_prefill_size": eff_chunked,
            "effective_max_prefill_tokens": eff_max_prefill,
            "effective_page_size": eff_page_size,
            "effective_disable_overlap_schedule": eff_disable_overlap,
        }
        artifacts.update_config({"server_info_audit": audit})

        if eff_chunked is not None and eff_chunked > 0 and eff_chunked < total_prefill_tokens:
            raise RuntimeError(
                f"ChunkedPrefillGuardFailed: effective chunked_prefill_size={eff_chunked} < B*P={total_prefill_tokens}"
            )
        if eff_max_prefill is not None and eff_max_prefill < total_prefill_tokens:
            raise RuntimeError(
                f"MaxPrefillTokensGuardFailed: effective max_prefill_tokens={eff_max_prefill} < B*P={total_prefill_tokens}"
            )
        if eff_max_running is not None and eff_max_running < config.batch_size:
            raise RuntimeError(
                f"MaxRunningRequestsGuardFailed: effective_max_running_requests={eff_max_running} < B={config.batch_size}"
            )
        if token_capacity is not None and int(token_capacity) <= required_kv_tokens:
            raise KVCacheCapacityOOMError(
                f"KVCacheCapacityOOM: SGLang profiled token_capacity={token_capacity} <= required_kv_tokens={required_kv_tokens} "
                f"for B={config.batch_size}, P={config.input_length}, D={config.num_new_tokens} (silent batch split prevented; out of memory)"
            )

        batch_sync_audit = {
            "measured_rounds": [],
            "max_first_token_spread_ms": 0.0,
            "max_req_step_when_all_prefilled": 1,
        }

        def generate(*, input_ids):
            return timed_generate(
                engine,
                input_ids,
                masked_token_ids=masked,
                num_new_tokens=config.num_new_tokens,
            )

        with memory.stage("shape_warmup"):
            evaluator.run_shape_warmup(generate)

        engine.flush_cache()
        artifacts.update_config({"reset": dict(reset, executed=True)})

        if not config.skip_shared_warmup:
            with memory.stage("shared_warmup"):
                evaluator.run_warmup(generate)
            engine.flush_cache()

        count = 0
        with memory.stage("measured"):
            with closing(evaluator.iter_bench(generate)) as records:
                for record in records:
                    # Guard 2: Runtime streaming sync fingerprint check
                    res = record.result
                    batch_sync_audit["measured_rounds"].append(
                        {
                            "index": record.index,
                            "first_token_spread_ms": res.first_token_spread_ms,
                            "max_req_step_when_all_prefilled": res.max_req_step_when_all_prefilled,
                        }
                    )
                    if res.first_token_spread_ms > batch_sync_audit["max_first_token_spread_ms"]:
                        batch_sync_audit["max_first_token_spread_ms"] = res.first_token_spread_ms
                    if res.max_req_step_when_all_prefilled > batch_sync_audit["max_req_step_when_all_prefilled"]:
                        batch_sync_audit["max_req_step_when_all_prefilled"] = res.max_req_step_when_all_prefilled
                    if config.batch_size > 1 and res.max_req_step_when_all_prefilled > 1:
                        artifacts.update_config({"batch_sync_audit": batch_sync_audit})
                        raise RuntimeError(
                            f"SilentBatchSplitDetected at round {record.index}: "
                            f"max_req_step_when_all_prefilled={res.max_req_step_when_all_prefilled}, "
                            f"first_token_spread_ms={res.first_token_spread_ms}"
                        )
                    saved = record_to_dict(record, masked)
                    saved["metrics"] = postprocess_record(saved)
                    artifacts.record(saved)
                    count += 1
                    del record
            artifacts.update_config({"batch_sync_audit": batch_sync_audit})
            if count != config.num_samples:
                raise RuntimeError(f"measured request count mismatch: {count} != {config.num_samples}")
    finally:
        try:
            engine.shutdown()
        except Exception:
            pass
