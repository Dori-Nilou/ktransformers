"""Unit tests for test_ktrans/bench_latency core modules (uses workspace ./tmp)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import uuid

import pytest

BENCH_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from latency_bench.artifacts import RunArtifacts, make_method_label
from latency_bench.config import case_parser, make_config
from latency_bench.methods.ktrans import _estimate_weight_memory_budget, timed_generate
from latency_bench.results import build_run_result, metrics, postprocess_record
from latency_bench.summary import write_summaries


def _workspace_tmp() -> Path:
    root = WORKSPACE_ROOT / "tmp" / f"pytest_ktrans_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_metrics_and_build_run_result():
    stamps = [10.0, 10.5, 10.55, 10.60, 10.65]  # D=4, first=0.5s, decode=0.15s, total=0.65s
    m = metrics(stamps, num_new_tokens=4, batch_size=2, prefill_length=64)
    assert abs(m["TTFT"] - 500.0) < 1e-6
    assert abs(m["TPOT"] - 50.0) < 1e-6
    assert abs(m["decode_TPS"] - (2 * 3 / 0.15)) < 1e-6
    assert abs(m["prefill_TPS"] - (2 * 64 / 0.5)) < 1e-6
    assert abs(m["TPS"] - (2 * 68 / 0.65)) < 1e-6

    cfg = {
        "model_name": "Qwen3.5-122B-A10B",
        "method_label": "ktrans_BF16_E75_freq_D0_PT1024_C128",
        "batch_size": 2,
        "input_length": 64,
        "num_new_tokens": 4,
        "num_samples": 1,
        "masked_token_ids": [248046, 248044],
    }
    rec = {
        "index": 0,
        "case_ids": ["c0", "c1"],
        "input_ids": [[1] * 64, [2] * 64],
        "generated_ids": [[10, 11, 12, 13], [20, 21, 22, 23]],
        "num_new_tokens": 4,
        "timestamps": stamps,
        "timestamps_unit": "s",
        "metrics": m,
    }
    assert postprocess_record(rec) == m
    res = build_run_result(cfg, [rec])
    assert abs(res["TTFT"] - 500.0) < 1e-6
    assert abs(res["TPOT"] - 50.0) < 1e-6


def test_suppressed_token_rejected():
    cfg = {
        "model_name": "Qwen3.5-122B-A10B",
        "method_label": "ktrans_BF16_E75_freq_D0_PT1024_C128",
        "batch_size": 1,
        "input_length": 4,
        "num_new_tokens": 2,
        "num_samples": 1,
        "masked_token_ids": [248046],
    }
    stamps = [1.0, 1.2, 1.3]
    rec = {
        "index": 0,
        "case_ids": ["c0"],
        "input_ids": [[1, 2, 3, 4]],
        "generated_ids": [[10, 248046]],
        "num_new_tokens": 2,
        "timestamps": stamps,
        "timestamps_unit": "s",
        "metrics": metrics(stamps, 2, 1, 4),
    }
    with pytest.raises(ValueError, match="suppressed token"):
        build_run_result(cfg, [rec])


def test_config_artifacts_and_summary_roundtrip():
    base = _workspace_tmp()
    model_dir = base / "models" / "DummyModel"
    data_dir = base / "data" / "DummyModel"
    ktrans_data = base / "ktrans_data"
    stats_file = ktrans_data / "expert_stats" / "DummyModel" / "activation_stats.pt"
    out_root = base / "results"
    for d in (model_dir, data_dir, stats_file.parent):
        d.mkdir(parents=True, exist_ok=True)
    stats_file.write_bytes(b"dummy")

    parser = case_parser(env={})
    # Verify --default_config is no longer accepted (configs/*.json is reference only)
    with pytest.raises(SystemExit):
        parser.parse_args(["--default_config", "/tmp/does_not_exist.json"])
    # Verify critical KT parameters cannot silently fall back to hidden defaults
    with pytest.raises(SystemExit):
        parser.parse_args(["--model_name", "DummyModel", "--run_id", "r", "--input_length", "64"])

    common_cli = [
        "--python",
        sys.executable,
        "--model_root",
        str(base / "models"),
        "--data_root",
        str(base / "data"),
        "--ktrans_data_root",
        str(ktrans_data),
        "--output_root",
        str(out_root),
        "--model_name",
        "DummyModel",
        "--run_id",
        "unit_run",
        "--kt_method",
        "BF16",
        "--kt_num_gpu_experts",
        "75",
        "--kt_expert_placement_strategy",
        "frequency",
        "--init_expert_location",
        "DummyModel/activation_stats.pt",
        "--kt_max_deferred_experts_per_token",
        "2",
        "--kt_gpu_prefill_token_threshold",
        "1024",
        "--kt_cpuinfer",
        "128",
        "--kt_threadpool_count",
        "2",
        "--kt_numa_nodes",
        "0,1",
        "--tp_size",
        "1",
        "--attention_backend",
        "triton",
        "--mem_fraction_static",
        "0.85",
        "--chunked_prefill_size",
        "131072",
        "--max_prefill_tokens",
        "131072",
        "--disable_overlap_schedule",
        "--no-enable_multimodal",
    ]
    args = parser.parse_args(
        common_cli
        + [
            "--input_length",
            "64",
            "--batch_size",
            "1",
            "--num_new_tokens",
            "3",
            "--num_samples",
            "1",
        ]
    )
    cfg = make_config(args, BENCH_ROOT)
    assert cfg.kt_num_gpu_experts == 75
    assert cfg.kt_max_deferred_experts_per_token == 2
    assert cfg.init_expert_location == stats_file.resolve()
    assert cfg.disable_overlap_schedule is True
    assert cfg.chunked_prefill_size == 131072
    assert cfg.max_prefill_tokens == 131072
    assert cfg.enable_multimodal is False

    machine = {"hardware_label": "H20-2", "machine_id": "abc", "gpu_count": 2, "software": {}, "cpu": {}}
    art = RunArtifacts(cfg.to_dict(), machine)
    expected_label = "ktrans_BF16_E75_freq_D2_PT1024_C128_CP131072_OV0"
    assert make_method_label(cfg.to_dict()) == expected_label
    # Verify alignment axes produce distinct, collision-free labels
    alt = dict(cfg.to_dict(), disable_overlap_schedule=False, max_prefill_tokens=16384, kt_enable_dynamic_expert_update=True)
    assert make_method_label(alt) == "ktrans_BF16_E75_freq_D2_PT1024_C128_CP131072_MP16384_OV1_DYN"
    stamps = [1.0, 1.1, 1.15, 1.2]
    m = metrics(stamps, 3, 1, 64)
    art.record(
        {
            "index": 0,
            "case_ids": ["s0"],
            "input_ids": [[7] * 64],
            "generated_ids": [[11, 12, 13]],
            "num_new_tokens": 3,
            "timestamps": stamps,
            "timestamps_unit": "s",
            "metrics": m,
        }
    )
    res = build_run_result(art.config, [json.loads((art.root / "requests.jsonl").read_text().strip())])
    art.write_result(res)
    art.complete()

    # Also archive a simulated OOM point in the same run_id
    args_oom = parser.parse_args(
        common_cli
        + [
            "--input_length",
            "16384",
            "--batch_size",
            "8",
            "--num_new_tokens",
            "3",
            "--num_samples",
            "1",
        ]
    )
    cfg_oom = make_config(args_oom, BENCH_ROOT)
    art_oom = RunArtifacts(cfg_oom.to_dict(), machine)
    art_oom.fail(RuntimeError("CUDA out of memory while allocating workspace"))

    summary, rows = write_summaries(art.group_dir)
    assert len(rows) == 2
    by_scale = {r["scale_label"]: r for r in rows}
    assert by_scale["N1_B1_P64_D3"]["status"] == "completed"
    assert by_scale["N1_B8_P16384_D3"]["status"] == "failed"
    assert by_scale["N1_B8_P16384_D3"]["is_oom"] is True
    assert summary[expected_label]["N1_B8_P16384_D3"] is None


def test_timed_generate_fake_stream_b2():
    class FakeEngine:
        def generate(self, input_ids, sampling_params, stream=False):
            assert stream is True
            assert sampling_params["stream_interval"] == 1
            b = len(input_ids)
            d = sampling_params["max_new_tokens"]
            import time

            for step in range(1, d + 1):
                time.sleep(0.002)
                for req_idx in reversed(range(b)):
                    yield {
                        "index": req_idx,
                        "output_ids": [100 * (req_idx + 1) + k for k in range(1, step + 1)],
                    }

    res = timed_generate(FakeEngine(), [[1, 2, 3], [4, 5, 6]], masked_token_ids=(999,), num_new_tokens=4)
    assert len(res.timestamps) == 5
    assert all(b > a for a, b in zip(res.timestamps, res.timestamps[1:]))
    assert res.generated_ids == [[101, 102, 103, 104], [201, 202, 203, 204]]


def test_estimate_weight_memory_budget_dynamic():
    import struct
    from types import SimpleNamespace

    base = _workspace_tmp()
    model_dir = base / "GenericMoE"
    model_dir.mkdir(parents=True, exist_ok=True)
    # Synthetic generic MoE: 4 main layers (0..3), 8 routed experts; total routed = 8 GiB -> 1 GiB/expert, 2 GiB/layer;
    # non-routed = 2 GiB; extra prediction layers (mtp.* + layers.4.* where 4 >= num_hidden_layers) = 2 GiB excluded;
    # plus an extra unindexed merged model.safetensors that must NOT be double-counted when index.json exists.
    gib = 1024 ** 3
    (model_dir / "config.json").write_text(
        json.dumps({"num_hidden_layers": 4, "num_local_experts": 8}), encoding="utf-8"
    )
    header = {}
    weight_map = {}
    shard_name = "model-00001-of-00001.safetensors"
    offset = 0
    for layer_idx in range(4):
        tname = f"model.layers.{layer_idx}.mlp.experts.gate_up_proj"
        header[tname] = {"dtype": "BF16", "shape": [8, 1024, 1024], "data_offsets": [offset, offset + 2 * gib]}
        weight_map[tname] = shard_name
        offset += 2 * gib
    header["model.embed_tokens.weight"] = {"dtype": "BF16", "shape": [1], "data_offsets": [offset, offset + 2 * gib]}
    weight_map["model.embed_tokens.weight"] = shard_name
    offset += 2 * gib
    header["mtp.head.weight"] = {"dtype": "BF16", "shape": [1], "data_offsets": [offset, offset + gib]}
    weight_map["mtp.head.weight"] = shard_name
    offset += gib
    header["model.layers.4.mlp.experts.gate_up_proj"] = {"dtype": "BF16", "shape": [8, 1], "data_offsets": [offset, offset + gib]}
    weight_map["model.layers.4.mlp.experts.gate_up_proj"] = shard_name
    hdr_bytes = json.dumps(header).encode("utf-8")
    with (model_dir / shard_name).open("wb") as handle:
        handle.write(struct.pack("<Q", len(hdr_bytes)))
        handle.write(hdr_bytes)
    # Add an extra consolidated safetensors file to ensure index.json prevents double counting
    with (model_dir / "model.safetensors").open("wb") as handle:
        handle.write(struct.pack("<Q", len(hdr_bytes)))
        handle.write(hdr_bytes)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    cfg = SimpleNamespace(
        model_dir=model_dir,
        kt_weight_path=model_dir,
        kt_num_gpu_experts=3,
        kt_method="BF16",
        tp_size=1,
        kt_gpu_prefill_token_threshold=16385,
    )
    budget = _estimate_weight_memory_budget(cfg, resolved_max_total_tokens=16384)
    assert budget["source"] == "safetensors_headers"
    assert budget["shard_source"] == "model.safetensors.index.json"
    assert budget["num_experts"] == 8
    assert budget["num_hidden_layers"] == 4
    assert budget["num_moe_layers"] == 4
    assert budget["routed_tensor_dtypes"] == ["BF16"]
    assert budget["per_gpu_expert_all_layers_gib"] == 1.0
    assert budget["routed_gpu_experts_gib"] == 3.0
    assert budget["non_routed_gib"] == 2.0
    assert budget["extra_layers_excluded_gib"] == 2.0
    assert budget["layerwise_1layer_buffer_gib"] == 2.0
    assert budget["resident_weight_gib_est"] == 5.0
    assert budget["total_weight_gib_est"] == 7.0

    # Graceful fallback when safetensors are absent
    empty_dir = base / "EmptyModel"
    empty_dir.mkdir(parents=True, exist_ok=True)
    cfg_empty = SimpleNamespace(
        model_dir=empty_dir,
        kt_num_gpu_experts=3,
        kt_method="BF16",
        tp_size=1,
        kt_gpu_prefill_token_threshold=0,
    )
    fallback = _estimate_weight_memory_budget(cfg_empty, resolved_max_total_tokens=16384)
    assert fallback["source"] == "unavailable"
