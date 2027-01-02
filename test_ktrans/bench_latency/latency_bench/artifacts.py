"""Single-point atomic archive under a shared experiment directory."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from datetime import datetime, timezone

from .results import RECORD_FIELDS, postprocess_record, validate_metrics, validate_run_result


_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}\Z")
_PLACEMENT_SHORT = {
    "frequency": "freq",
    "uniform": "unif",
    "front-loaded": "front",
    "back-loaded": "back",
    "middle-loaded": "mid",
}
_LAYOUT_FIELDS = frozenset(
    {
        "output_root",
        "model_dir",
        "model_name",
        "model_label",
        "run_id",
        "method",
        "method_label",
        "input_length",
        "num_new_tokens",
        "num_samples",
        "batch_size",
        "start_index",
        "data_dir",
        "kt_method",
        "kt_num_gpu_experts",
        "kt_expert_placement_strategy",
        "kt_max_deferred_experts_per_token",
        "kt_gpu_prefill_token_threshold",
        "kt_cpuinfer",
        "kt_enable_dynamic_expert_update",
        "chunked_prefill_size",
        "max_prefill_tokens",
        "disable_overlap_schedule",
    }
)
_WORKLOAD_FIELDS = ("num_samples", "batch_size", "input_length", "num_new_tokens", "start_index")
_RUNTIME_FIELDS = ("model_dir", "data_dir", "device", "tp_size", "attention_backend")
_KTRANS_FIELDS = (
    "kt_weight_path",
    "kt_method",
    "kt_num_gpu_experts",
    "kt_expert_placement_strategy",
    "init_expert_location",
    "kt_enable_dynamic_expert_update",
    "kt_max_deferred_experts_per_token",
    "kt_gpu_prefill_token_threshold",
    "kt_cpuinfer",
    "kt_threadpool_count",
    "kt_numa_nodes",
    "mem_fraction_static",
    "chunked_prefill_size",
    "max_prefill_tokens",
    "max_total_tokens",
    "max_running_requests",
    "disable_shared_experts_fusion",
    "disable_radix_cache",
    "disable_chunked_prefix_cache",
    "disable_overlap_schedule",
    "enable_multimodal",
    "disable_cuda_graph",
    "cuda_graph_bs",
    "skip_shared_warmup",
)


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _snapshot(value: dict) -> dict:
    if not isinstance(value, dict):
        raise TypeError("configuration and artifact values must be dictionaries")
    return json.loads(_json(value))


def _label(value: object, field: str) -> str:
    if not isinstance(value, str) or not _LABEL.fullmatch(value):
        raise ValueError(f"unsafe {field}: expected a single ASCII path label of at most 128 characters")
    return value


def _new_text(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_text(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, value: dict) -> None:
    _atomic_text(path, _json(value))


def _child(parent: Path, name: str) -> Path:
    path = parent / name
    if path.is_symlink():
        raise ValueError(f"refusing symlinked archive directory: {path}")
    path.mkdir(exist_ok=True)
    if not path.is_dir() or path.resolve().parent != parent.resolve():
        raise ValueError(f"archive directory escapes its parent: {path}")
    return path


def make_method_label(config: dict) -> str:
    if config.get("method") != "ktrans":
        raise ValueError("method must be ktrans")
    kt_method = _label(str(config.get("kt_method", "BF16")), "kt_method")
    num_gpu = config.get("kt_num_gpu_experts")
    if type(num_gpu) is not int or num_gpu <= 0:
        raise ValueError("kt_num_gpu_experts must be a positive integer")
    placement = _PLACEMENT_SHORT.get(
        str(config.get("kt_expert_placement_strategy", "frequency")),
        str(config.get("kt_expert_placement_strategy", "unknown")),
    )
    deferred = config.get("kt_max_deferred_experts_per_token", 0)
    prefill_thr = config.get("kt_gpu_prefill_token_threshold", 0)
    cpuinfer = config.get("kt_cpuinfer", 80)
    chunk_size = config.get("chunked_prefill_size", 131072)
    max_prefill = config.get("max_prefill_tokens", chunk_size)
    ov_flag = 0 if config.get("disable_overlap_schedule", True) else 1
    label = (
        f"ktrans_{kt_method}_E{num_gpu}_{placement}_D{deferred}"
        f"_PT{prefill_thr}_C{cpuinfer}_CP{chunk_size}"
    )
    if max_prefill != chunk_size:
        label += f"_MP{max_prefill}"
    label += f"_OV{ov_flag}"
    if config.get("kt_enable_dynamic_expert_update"):
        label += "_DYN"
    return _label(label, "method_label")


def _saved_config(config: dict) -> dict:
    saved = {
        "method": config["method"],
        "method_label": config["method_label"],
        "run_id": config["run_id"],
        "model_name": config["model_name"],
        "runtime": {key: config[key] for key in _RUNTIME_FIELDS if key in config},
        "workload": {key: config[key] for key in _WORKLOAD_FIELDS if key in config},
        "ktrans": {key: config[key] for key in _KTRANS_FIELDS if key in config},
    }
    for extra_key in (
        "machine",
        "actual_device",
        "tokenizer_verification",
        "generation",
        "reset",
        "batching",
        "memory",
        "weight_memory_budget",
        "server_info_audit",
        "batch_sync_audit",
        "engine_init_sec",
        "cpu_variant",
        "masked_token_ids",
        "pad_token_id",
    ):
        if extra_key in config:
            saved[extra_key] = config[extra_key]
    return saved


class RunArtifacts:
    """Reserve one leaf exclusively; its single status file commits completion."""

    def __init__(self, config: dict, machine: dict):
        self.config = _snapshot(config)
        hardware_label = _label(machine.get("hardware_label"), "hardware_label")
        for field in ("model_label", "run_id", "method"):
            _label(self.config.get(field), field)
        model_dir = self.config.get("model_dir")
        if not isinstance(model_dir, (str, Path)) or not str(model_dir).strip():
            raise ValueError("model_dir must identify the configured model directory")
        self.config["model_name"] = _label(Path(model_dir).name, "model_name")
        for field in ("input_length", "num_new_tokens", "num_samples", "batch_size"):
            value = self.config.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        method_label = make_method_label(self.config)
        if "method_label" in self.config and self.config["method_label"] != method_label:
            raise ValueError("method_label must match the archive-generated configuration label")
        self.config["method_label"] = method_label
        self.config["machine"] = {
            "hardware_label": hardware_label,
            "machine_id": machine.get("machine_id"),
            "gpu_count": machine.get("gpu_count"),
            "software": machine.get("software"),
            "cpu": {
                k: machine.get("cpu", {}).get(k, {}).get("value")
                for k in ("model", "sockets", "cores_per_socket", "physical_cores", "logical_cpus")
            },
        }
        if not isinstance(self.config.get("output_root"), str) or not self.config["output_root"]:
            raise ValueError("output_root must be a nonempty path string")
        scale_label = _label(
            f"N{self.config['num_samples']}_B{self.config['batch_size']}_P{self.config['input_length']}_D{self.config['num_new_tokens']}",
            "scale label",
        )
        self._result_written = False
        self.count = 0
        self._case_ids = set()
        self._state = "incomplete"
        self._io_error = False
        self._requests = None
        self._closed_ok = False
        self._started_at = datetime.now(timezone.utc).isoformat()
        output = Path(self.config["output_root"]).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        hardware = _child(output, hardware_label)
        model = _child(hardware, self.config["model_label"])
        self.group_dir = _child(model, self.config["run_id"])
        method_dir = _child(self.group_dir, method_label)
        self.root = self.case_dir = method_dir / scale_label
        if self.root.is_symlink():
            raise FileExistsError(f"point path already exists: {self.root}")
        self.root.mkdir()
        self.log_path = self.root / "run.log"
        try:
            _new_text(self.root / "config.json", _json(_saved_config(self.config)))
            _new_text(self.root / "status.json", _json(self._status("incomplete")))
            _new_text(self.log_path, "")
            self._requests = (self.root / "requests.jsonl").open("x", encoding="utf-8")
        except BaseException as exc:
            self.fail(exc)
            raise

    def _status(self, state: str, **extra: object) -> dict:
        return {
            "status": state,
            "completed_count": self.count,
            "num_samples": self.config["num_samples"],
            "run_id": self.config["run_id"],
            "started_at": self._started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **extra,
        }

    def _require_open(self) -> None:
        if self._state != "incomplete":
            raise RuntimeError(f"run is already {self._state}")
        if self._io_error:
            raise RuntimeError("a previous output operation failed; run cannot be completed")

    def record(self, item: dict) -> None:
        self._require_open()
        if self._result_written:
            raise RuntimeError("cannot record after result.json has been written")
        if self._requests is None or self._requests.closed:
            raise RuntimeError("request output is closed")
        if not isinstance(item, dict):
            raise TypeError("request item must be a dictionary")
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or index != self.count:
            raise ValueError(f"request index must be the next zero-based index {self.count}")
        case_ids = item.get("case_ids")
        if (
            not isinstance(case_ids, list)
            or len(case_ids) != self.config["batch_size"]
            or any(not isinstance(value, str) or not value.strip() for value in case_ids)
            or len(set(case_ids)) != len(case_ids)
            or self._case_ids.intersection(case_ids)
        ):
            raise ValueError("case_ids must contain batch_size nonempty globally unique strings")
        if self.count >= self.config["num_samples"]:
            raise ValueError("request count exceeds num_samples")
        saved = {key: item[key] for key in RECORD_FIELDS}
        expected = postprocess_record(saved)
        if saved["num_new_tokens"] != self.config["num_new_tokens"] or any(
            len(row) != self.config["input_length"] for row in saved["input_ids"]
        ):
            raise ValueError("request input/output lengths do not match this run")
        validate_metrics(saved["metrics"], expected)
        if any(
            token in self.config.get("masked_token_ids", [])
            for row in saved["generated_ids"]
            for token in row
        ):
            raise ValueError("saved output contains a suppressed token")
        line = json.dumps(saved, ensure_ascii=False, allow_nan=False) + "\n"
        try:
            if self._requests.write(line) != len(line):
                raise OSError("short request write")
            self._requests.flush()
        except BaseException:
            self._io_error = True
            raise
        self._case_ids.update(case_ids)
        self.count += 1

    def update_config(self, extra: dict) -> None:
        self._require_open()
        if self._result_written:
            raise RuntimeError("cannot update config after result.json has been written")
        extra = _snapshot(extra)
        for field in _LAYOUT_FIELDS & extra.keys():
            if extra[field] != self.config.get(field):
                raise ValueError(f"cannot change archive layout/count field after creation: {field}")
        updated = {**self.config, **extra}
        try:
            _atomic_json(self.root / "config.json", _saved_config(updated))
            self.config = updated
        except BaseException:
            self._io_error = True
            raise

    def flush_requests(self) -> None:
        self._require_open()
        if self._requests is None or self._requests.closed:
            if self._closed_ok:
                return
            raise RuntimeError("request output is closed")
        try:
            self._requests.flush()
            os.fsync(self._requests.fileno())
        except BaseException:
            self._io_error = True
            raise

    def write_result(self, result: dict) -> None:
        self._require_open()
        if self._result_written:
            raise FileExistsError("result.json has already been written")
        if self.count != self.config["num_samples"]:
            raise ValueError("cannot write result before all configured samples are saved")
        result = _snapshot(result)
        validate_run_result(result, self.config)
        self.flush_requests()
        try:
            _new_text(self.root / "result.json", _json(result))
        except BaseException:
            self._io_error = True
            raise
        self._result_written = True

    def close(self) -> None:
        if self._closed_ok:
            return
        if self._requests is None:
            self._closed_ok = True
            return
        if self._requests.closed and self._io_error:
            return
        try:
            try:
                self._requests.flush()
                os.fsync(self._requests.fileno())
            finally:
                self._requests.close()
        except BaseException:
            self._io_error = True
            raise
        self._closed_ok = True

    def complete(self) -> None:
        self._require_open()
        if self.count != self.config["num_samples"]:
            raise ValueError(f"cannot complete: saved {self.count}, expected {self.config['num_samples']}")
        if not self._result_written or not (self.root / "result.json").is_file():
            raise ValueError("cannot complete without result.json")
        try:
            self.close()
            _atomic_json(self.root / "status.json", self._status("completed"))
        except BaseException as exc:
            self.fail(exc)
            raise
        self._state = "completed"

    def fail(self, exc: BaseException) -> None:
        if self._state == "completed":
            raise RuntimeError("cannot fail an already completed run")
        self._state = "failed"
        self.failure_write_errors = []
        try:
            self.close()
        except BaseException as close_error:
            self.failure_write_errors.append(
                f"requests.jsonl close: {type(close_error).__name__}: {close_error}"
            )
        msg = str(exc)
        oom_tokens = (
            "out of memory",
            "outofmemoryerror",
            "cuda error: out of memory",
            "kvcachecapacityoom",
        )
        msg_lower = msg.lower()
        is_oom = any(tok in msg_lower for tok in oom_tokens) or "oom" in msg_lower
        if not is_oom and self.log_path.is_file():
            try:
                with self.log_path.open("rb") as log_stream:
                    log_stream.seek(0, os.SEEK_END)
                    size = log_stream.tell()
                    log_stream.seek(max(0, size - 65536))
                    tail = log_stream.read().decode("utf-8", errors="ignore").lower()
                is_oom = any(tok in tail for tok in oom_tokens)
            except Exception:
                pass
        extra = {
            "error_type": type(exc).__name__,
            "error_message": msg[:1000],
            "is_oom": is_oom,
        }
        try:
            _atomic_json(self.root / "status.json", self._status("failed", **extra))
        except BaseException as save_error:
            self.failure_write_errors.append(
                f"status.json: {type(save_error).__name__}: {save_error}"
            )
