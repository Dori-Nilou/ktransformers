"""Pure per-generate metrics and single-run results, aligned with FineMoE contract."""
from __future__ import annotations

import math
from pathlib import Path


METRIC_UNITS = {
    "TTFT": "ms",
    "TPOT": "ms",
    "decode_TPS": "tokens/s",
    "prefill_TPS": "tokens/s",
    "TPS": "tokens/s",
}
RECORD_FIELDS = (
    "index",
    "case_ids",
    "input_ids",
    "generated_ids",
    "num_new_tokens",
    "timestamps",
    "timestamps_unit",
    "metrics",
)
RESULT_FIELDS = (
    "model_name",
    "method_label",
    "batch_size",
    "prefill_length",
    "num_new_tokens",
    "num_samples",
)


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")


def metrics(timestamps, num_new_tokens, batch_size, prefill_length):
    """Calculate one batch's latency and throughput from [t_start, t_1, ..., t_D]."""
    d = _positive_int(num_new_tokens, "num_new_tokens")
    b = _positive_int(batch_size, "batch_size")
    p = _positive_int(prefill_length, "prefill_length")
    if not isinstance(timestamps, (list, tuple)) or len(timestamps) != d + 1:
        raise ValueError("timestamps must contain D+1 entries: [t_start, t_1, ..., t_D]")
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in timestamps
    ):
        raise ValueError("timestamps must be finite nonnegative numbers")
    if any(end <= start for start, end in zip(timestamps, timestamps[1:])):
        raise ValueError("timestamps must be strictly increasing")
    first = timestamps[1] - timestamps[0]
    decode = timestamps[-1] - timestamps[1]
    total = timestamps[-1] - timestamps[0]
    values = dict(
        TTFT=1000.0 * first,
        TPOT=1000.0 * decode / (d - 1) if d > 1 else None,
        decode_TPS=b * (d - 1) / decode if d > 1 else None,
        prefill_TPS=b * p / first,
        TPS=b * (p + d) / total,
    )
    for key, value in values.items():
        if value is not None:
            _finite_positive(value, key)
    return values


def _record_dimensions(record):
    if not isinstance(record, dict):
        raise ValueError("generation record must be an object")
    inputs, case_ids = record.get("input_ids"), record.get("case_ids")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("input_ids must contain a nonempty batch")
    b = len(inputs)
    if (
        not isinstance(case_ids, list)
        or len(case_ids) != b
        or any(not isinstance(value, str) or not value.strip() for value in case_ids)
        or len(set(case_ids)) != b
    ):
        raise ValueError("case_ids must match the batch and be unique nonempty strings")
    lengths = []
    for ids in inputs:
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(token) is not int or not 0 <= token < 2**63 for token in ids)
        ):
            raise ValueError("request input_ids must be a nonempty list of token IDs")
        lengths.append(len(ids))
    if len(set(lengths)) != 1:
        raise ValueError("batch input lengths must be equal")
    d = _positive_int(record.get("num_new_tokens"), "num_new_tokens")
    generated = record.get("generated_ids")
    if (
        not isinstance(generated, list)
        or len(generated) != b
        or any(
            not isinstance(row, list)
            or len(row) != d
            or any(type(token) is not int or token < 0 for token in row)
            for row in generated
        )
    ):
        raise ValueError("generated_ids must contain batch_size rows of num_new_tokens IDs")
    return b, lengths[0], d


def postprocess_record(record):
    b, p, d = _record_dimensions(record)
    if record.get("timestamps_unit") != "s":
        raise ValueError("timestamps_unit must be s")
    return metrics(record.get("timestamps"), d, b, p)


def validate_metrics(saved, expected):
    if not isinstance(saved, dict) or set(saved) != set(METRIC_UNITS):
        raise ValueError("metrics must contain exactly TTFT, TPOT, decode_TPS, prefill_TPS and TPS")
    for key, value in expected.items():
        if value is None:
            if saved[key] is not None:
                raise ValueError(f"{key} must be null for one output token")
        else:
            _finite_positive(saved[key], key)
            if not math.isclose(saved[key], value, rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError(f"{key} does not match recorded timing")


def result_identity(config):
    model_name = config.get("model_name")
    if model_name is None:
        model_dir = config.get("model_dir")
        if not isinstance(model_dir, (str, Path)) or not str(model_dir).strip():
            raise ValueError("model_name or model_dir must identify the configured model")
        model_name = Path(model_dir).name
    if (
        not isinstance(model_name, str)
        or not model_name.strip()
        or model_name in (".", "..")
        or "/" in model_name
        or "\\" in model_name
    ):
        raise ValueError("model_name must be a nonempty model directory name")
    method_label = config.get("method_label")
    if not isinstance(method_label, str) or not method_label.strip():
        raise ValueError("method_label must be provided by the run archive")
    return dict(
        model_name=model_name,
        method_label=method_label,
        batch_size=_positive_int(config.get("batch_size"), "batch_size"),
        prefill_length=_positive_int(config.get("input_length"), "input_length"),
        num_new_tokens=_positive_int(config.get("num_new_tokens"), "num_new_tokens"),
        num_samples=_positive_int(config.get("num_samples"), "num_samples"),
    )


def validate_result(result):
    """Validate a self-contained single-point result without reading other artifacts."""
    if not isinstance(result, dict) or set(result) != set(RESULT_FIELDS) | set(METRIC_UNITS):
        raise ValueError("result must contain exactly the six run fields and five metrics")
    for key in ("model_name", "method_label"):
        value = result[key]
        if (
            not isinstance(value, str)
            or not value.strip()
            or value in (".", "..")
            or "/" in value
            or "\\" in value
        ):
            raise ValueError(f"invalid result {key}")
    for key in ("batch_size", "prefill_length", "num_new_tokens", "num_samples"):
        _positive_int(result[key], key)
    for key in METRIC_UNITS:
        if result["num_new_tokens"] == 1 and key in ("TPOT", "decode_TPS"):
            if result[key] is not None:
                raise ValueError(f"{key} must be null for one output token")
        else:
            _finite_positive(result[key], key)


def validate_run_result(result, config):
    validate_result(result)
    for key, value in result_identity(config).items():
        if type(result[key]) is not type(value) or result[key] != value:
            raise ValueError(f"result {key} does not match this run")


def build_run_result(config, records):
    """Aggregate only the supplied run: mean latencies, total tokens / total durations."""
    result = result_identity(config)
    b, p, d, n = (
        result[key]
        for key in ("batch_size", "prefill_length", "num_new_tokens", "num_samples")
    )
    durations, seen = [], set()
    for index, record in enumerate(records):
        if index >= n:
            raise ValueError("saved request count exceeds configured num_samples")
        if not isinstance(record, dict) or set(record) != set(RECORD_FIELDS):
            raise ValueError("request record must contain exactly the archive fields")
        if type(record["index"]) is not int or record["index"] != index:
            raise ValueError("request indices must be consecutive from zero")
        if _record_dimensions(record) != (b, p, d):
            raise ValueError("record batch/input/output lengths do not match this run")
        if seen.intersection(record["case_ids"]):
            raise ValueError("case_ids must be globally unique within this run")
        seen.update(record["case_ids"])
        if any(
            token in config.get("masked_token_ids", [])
            for row in record["generated_ids"]
            for token in row
        ):
            raise ValueError("saved output contains a suppressed token")
        stamps = record.get("timestamps")
        expected = postprocess_record(record)
        validate_metrics(record.get("metrics"), expected)
        durations.append((stamps[1] - stamps[0], stamps[-1] - stamps[1], stamps[-1] - stamps[0]))
    if len(durations) != n:
        raise ValueError("saved request count does not match configured num_samples")
    first, decode, total = (math.fsum(items[i] for items in durations) for i in range(3))
    result.update(
        TTFT=1000.0 * first / n,
        TPOT=1000.0 * decode / (n * (d - 1)) if d > 1 else None,
        decode_TPS=n * b * (d - 1) / decode if d > 1 else None,
        prefill_TPS=n * b * p / first,
        TPS=n * b * (p + d) / total,
    )
    validate_run_result(result, config)
    return result
