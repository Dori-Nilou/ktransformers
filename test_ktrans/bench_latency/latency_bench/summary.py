"""Collect single-point results within one experiment group, without recomputing metrics."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from .artifacts import _atomic_text
from .config import absolute_path
from .results import METRIC_UNITS, validate_result


METRICS = tuple(METRIC_UNITS)
CSV_FIELDS = (
    "method_label",
    "scale_label",
    "num_samples",
    "batch_size",
    "prefill_length",
    "num_new_tokens",
    *METRICS,
    "status",
    "error_type",
    "is_oom",
)


def _read(path: Path):
    if path.is_symlink():
        raise ValueError(f"refusing symlinked input: {path}")

    def invalid(value):
        raise ValueError(f"non-finite JSON value in {path}: {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid)


def _directories(root: Path):
    children = []
    for path in sorted(root.iterdir()):
        if path.is_symlink():
            raise ValueError(f"refusing symlinked archive entry: {path}")
        if path.is_dir():
            children.append(path)
    if not children:
        raise ValueError(f"archive directory has no points: {root}")
    return children


def _detect_log_oom(log_path: Path) -> bool:
    if not log_path.is_file() or log_path.is_symlink():
        return False
    try:
        with log_path.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - 65536))
            tail = stream.read().decode("utf-8", errors="ignore").lower()
        return any(
            tok in tail
            for tok in ("outofmemoryerror", "cuda out of memory", "out of memory", "kvcachecapacityoom")
        )
    except Exception:
        return False


def _point(root: Path) -> dict:
    status = _read(root / "status.json")
    if not isinstance(status, dict) or status.get("status") not in ("completed", "failed", "incomplete"):
        raise ValueError(f"invalid run status: {root}")
    n, completed = status.get("num_samples"), status.get("completed_count")
    if (
        type(n) is not int
        or n < 1
        or type(completed) is not int
        or not 0 <= completed <= n
        or not isinstance(status.get("run_id"), str)
        or not status["run_id"].strip()
    ):
        raise ValueError(f"invalid status fields: {root}")
    is_oom = bool(status.get("is_oom", False))
    err_type = status.get("error_type") or ""
    if status["status"] != "completed" and not is_oom and _detect_log_oom(root / "run.log"):
        is_oom = True
        if not err_type:
            err_type = "CUDAOutOfMemoryError"
    row = dict(
        method_label=root.parent.name,
        scale_label=root.name,
        status=status["status"],
        error_type=err_type,
        is_oom=is_oom,
    )
    if status["status"] == "completed":
        result = _read(root / "result.json")
        validate_result(result)
        if completed != n or result["num_samples"] != n or result["method_label"] != root.parent.name:
            raise ValueError(f"status/result identity or count mismatch: {root}")
        row.update(
            {
                key: result[key]
                for key in ("num_samples", "batch_size", "prefill_length", "num_new_tokens", *METRICS)
            }
        )
    else:
        config = _read(root / "config.json")
        if not isinstance(config, dict) or config.get("method") != "ktrans":
            raise ValueError(f"failed/incomplete point requires a ktrans config: {root}")
        workload = config.get("workload")
        if not isinstance(workload, dict):
            raise ValueError(f"missing workload for failed/incomplete point: {root}")
        for key in ("num_samples", "batch_size", "input_length", "num_new_tokens"):
            if type(workload.get(key)) is not int or workload[key] < 1:
                raise ValueError(f"invalid workload {key}: {root}")
        if workload["num_samples"] != n:
            raise ValueError(f"status/workload count mismatch: {root}")
        row.update(
            num_samples=n,
            batch_size=workload["batch_size"],
            prefill_length=workload["input_length"],
            num_new_tokens=workload["num_new_tokens"],
        )
        row.update({key: None for key in METRICS})
    return row


def summarize_group(run_dir) -> tuple[dict, list[dict]]:
    root = absolute_path(run_dir, "run_dir")
    if not root.is_dir():
        raise ValueError(f"experiment group does not exist: {root}")
    rows = []
    for method in _directories(root):
        if not method.name.startswith("ktrans_"):
            raise ValueError(f"group summary supports ktrans points only: {method}")
        for point in _directories(method):
            rows.append(_point(point))
    rows.sort(
        key=lambda r: (
            r["method_label"],
            r["batch_size"],
            r["prefill_length"],
            r["num_new_tokens"],
            r["num_samples"],
        )
    )
    summary = {}
    for row in rows:
        value = {key: row[key] for key in METRICS} if row["status"] == "completed" else None
        summary.setdefault(row["method_label"], {})[row["scale_label"]] = value
    return summary, rows


def write_summaries(run_dir) -> tuple[dict, list[dict]]:
    root = absolute_path(run_dir, "run_dir")
    summary, rows = summarize_group(root)
    json_text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    outputs = ((root / "summary.json", json_text), (root / "summary.csv", stream.getvalue()))
    for path, _ in outputs:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"summary output must be a regular file: {path}")
    for path, text in outputs:
        _atomic_text(path, text)
    return summary, rows
