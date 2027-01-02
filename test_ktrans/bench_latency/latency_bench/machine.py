"""Standard-library machine snapshots, collected outside benchmark timing."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone


_COMMAND_TIMEOUT = 5
_HOST_ID_PATHS = ("/etc/machine-id", "/var/lib/dbus/machine-id")
_GPU_QUERY = (
    "nvidia-smi",
    "--query-gpu=index,name,uuid,memory.total,pci.bus_id,driver_version",
    "--format=csv,noheader,nounits",
)


class MachineIdentityError(RuntimeError):
    """A stable observable GPU inventory could not be established."""


def _unknown(reason: str) -> dict:
    return {"value": None, "reason": reason}


def _run_command(args: tuple[str, ...]) -> dict:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            check=False,
            timeout=_COMMAND_TIMEOUT,
            env={**os.environ, "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired:
        return _unknown(f"command timed out after {_COMMAND_TIMEOUT}s: {args[0]}")
    except OSError as exc:
        return _unknown(f"command unavailable: {args[0]} ({type(exc).__name__})")
    if result.returncode:
        return _unknown(f"command failed: {args[0]} (exit {result.returncode})")
    return {"value": result.stdout, "reason": None}


def _read_text(path: str | Path) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        return _unknown(f"cannot read {path}: {type(exc).__name__}")
    if not text:
        return _unknown(f"empty field: {path}")
    return {"value": text, "reason": None}


def _field(value: str, field: str, *, integer: bool = False) -> dict:
    value = value.strip()
    if not value or value.lower() in {"n/a", "[n/a]", "unknown", "not supported", "[not supported]"}:
        return _unknown(f"nvidia-smi did not report {field}")
    if integer:
        try:
            number = int(value)
            if number < 0:
                raise ValueError
            return {"value": number, "reason": None}
        except ValueError:
            return _unknown(f"invalid integer reported for {field}")
    return {"value": value, "reason": None}


def _gpu_inventory() -> list[dict]:
    result = _run_command(_GPU_QUERY)
    if result["value"] is None:
        raise MachineIdentityError(f"no stable GPU identity: {result['reason']}")
    gpus = []
    for row in csv.reader(result["value"].splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != 6:
            raise MachineIdentityError("malformed nvidia-smi inventory; stable GPU identity unavailable")
        index, name, uuid, memory, pci, driver = row
        uuid = uuid.strip()
        if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
            raise MachineIdentityError("GPU inventory contains a missing or invalid stable UUID")
        uuid = "GPU-" + uuid[4:].lower()
        gpus.append(
            {
                "uuid": uuid,
                "index": _field(index, "index", integer=True),
                "name": _field(name, "name"),
                "memory_total_mib": _field(memory, "memory.total", integer=True),
                "pci_bus_id": _field(pci, "pci.bus_id"),
                "driver_version": _field(driver, "driver_version"),
            }
        )
    if not gpus or len({gpu["uuid"] for gpu in gpus}) != len(gpus):
        raise MachineIdentityError("GPU inventory has no stable UUIDs or contains duplicate UUIDs")
    return sorted(gpus, key=lambda gpu: gpu["uuid"])


def _host_identity() -> dict:
    reasons = []
    for path in _HOST_ID_PATHS:
        result = _read_text(path)
        if result["value"] is not None:
            digest = hashlib.sha256(result["value"].encode("utf-8")).hexdigest()
            return {"source": path, "sha256": digest, "reason": None}
        reasons.append(result["reason"])
    return {"source": None, "sha256": None, "reason": "; ".join(reasons)}


def _hardware_label(gpus: list[dict]) -> str:
    counts = Counter()
    for gpu in gpus:
        name = gpu["name"]["value"] or "unknown_gpu"
        name = re.sub(r"^NVIDIA\s+", "", name, flags=re.IGNORECASE)
        label = re.sub(r"[^A-Za-z0-9._+-]+", "_", name).strip("._+-") or "unknown_gpu"
        counts[label] += 1
    label = "__".join(f"{name}-{count}" for name, count in sorted(counts.items()))
    if len(label) > 120:
        label = label[:100].rstrip("._+-") + "_" + hashlib.sha256(label.encode()).hexdigest()[:12]
    return label


def _cpu_snapshot() -> dict:
    result = _run_command(("lscpu", "--json"))
    fields = {}
    reason = result["reason"]
    if result["value"] is not None:
        try:
            entries = json.loads(result["value"])["lscpu"]
            fields = {entry["field"].rstrip(":"): entry["data"] for entry in entries}
        except (ValueError, KeyError, TypeError, AttributeError):
            reason = "lscpu returned invalid JSON or an unsupported schema"
    snapshot = {}
    for key, source in (
        ("model", "Model name"),
        ("sockets", "Socket(s)"),
        ("cores_per_socket", "Core(s) per socket"),
        ("logical_cpus", "CPU(s)"),
    ):
        value = fields.get(source)
        snapshot[key] = (
            {"value": value, "reason": None}
            if value is not None
            else _unknown(reason or f"lscpu omitted {source}")
        )
    try:
        cores = int(fields["Socket(s)"]) * int(fields["Core(s) per socket"])
        snapshot["physical_cores"] = {"value": cores, "reason": None}
    except (KeyError, ValueError, TypeError):
        snapshot["physical_cores"] = _unknown(reason or "socket/core counts unavailable")
    try:
        snapshot["process_affinity"] = {"value": sorted(os.sched_getaffinity(0)), "reason": None}
    except (AttributeError, OSError) as exc:
        snapshot["process_affinity"] = _unknown(f"affinity unavailable: {type(exc).__name__}")
    snapshot["affinity_modified"] = False
    return snapshot


def _numa_snapshot() -> dict:
    root = Path("/sys/devices/system/node")
    try:
        paths = sorted(
            path for path in root.glob("node[0-9]*") if re.fullmatch(r"node\d+", path.name)
        )
        if not paths:
            return _unknown("no observable NUMA nodes under /sys/devices/system/node")
        nodes = [
            {
                "node": path.name,
                "cpulist": _read_text(path / "cpulist"),
                "meminfo": _read_text(path / "meminfo"),
                "distance": _read_text(path / "distance"),
            }
            for path in paths
        ]
        return {"value": nodes, "reason": None}
    except OSError as exc:
        return _unknown(f"NUMA enumeration failed: {type(exc).__name__}")


def _software_snapshot() -> dict:
    versions = {}
    for package in ("torch", "transformers", "transformers-kt", "triton", "sglang-kt", "kt-kernel", "latency-evaluator"):
        try:
            versions[package] = {"value": importlib.metadata.version(package), "reason": None}
        except importlib.metadata.PackageNotFoundError:
            versions[package] = _unknown("distribution metadata not installed")
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "packages": versions,
    }


def collect_machine(device: str) -> dict:
    """Collect observable inventory without importing torch or initializing CUDA."""
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a nonempty requested device string")
    gpus = _gpu_inventory()
    host = _host_identity()
    basis = {
        "schema": "ktrans_machine_identity_v1",
        "gpu_uuids": sorted(gpu["uuid"] for gpu in gpus),
        "host_identifier_sha256": host["sha256"],
    }
    digest = hashlib.sha256(
        json.dumps(basis, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "hardware_label": _hardware_label(gpus),
        "machine_id": digest[:12],
        "identity_sha256": digest,
        "identity_basis": basis,
        "host_identifier": host,
        "gpus": gpus,
        "gpu_count": len(gpus),
        "selected_device": device,
        "cpu": _cpu_snapshot(),
        "numa": _numa_snapshot(),
        "software": _software_snapshot(),
    }
