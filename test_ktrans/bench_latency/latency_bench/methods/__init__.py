"""Method-side validation and GPU/token helpers for KTransformers latency benchmarks."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import os
from pathlib import Path
import re
import subprocess


def check_tokenizer(config, manifest):
    """Check tokenizer files in model_dir against the dataset manifest."""
    expected = manifest.get("tokenizer_files_sha256")
    if not isinstance(expected, Mapping) or not expected:
        raise ValueError("manifest must contain tokenizer_files_sha256")
    root = Path(config.model_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("model_dir must be a directory")
    hashes = {}
    for name, digest in expected.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("invalid tokenizer file name or SHA256")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"tokenizer path escapes model_dir: {name}")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"tokenizer path escapes model_dir or is not a file: {name}")
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"tokenizer SHA256 mismatch in model_dir: {name}")
        hashes[name] = actual
    protocol_files = {
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "special_tokens_map.json",
        "added_tokens.json",
    }
    present = {name for name in protocol_files if (root / name).is_file()}
    if present != set(expected):
        raise ValueError("tokenizer file set mismatch in model_dir")
    return {
        "status": "matched",
        "directories": {"model_dir": {"path": str(root), "files_sha256": hashes}},
        "scope": "schema-v5 tokenizer file set and bytes; no model-weight identity claim",
        "historical_manifest_model_path_used": False,
    }


def resolve_generation_tokens(model_dir):
    """Resolve EOS token IDs to suppress and PAD token ID from local model files."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False
    )
    if (Path(model_dir) / "generation_config.json").is_file():
        generation = GenerationConfig.from_pretrained(str(model_dir), local_files_only=True)
    else:
        config = AutoConfig.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False
        ).get_text_config()
        generation = GenerationConfig.from_model_config(config)
    masked = []
    for value in (generation.eos_token_id, tokenizer.eos_token_id):
        ids = value if isinstance(value, (list, tuple)) else (() if value is None else (value,))
        for token in ids:
            if type(token) is not int or token < 0:
                raise ValueError("eos_token_id must contain nonnegative integers, not bool")
            if token not in masked:
                masked.append(token)
    pad = generation.pad_token_id
    if pad is None:
        pad = tokenizer.pad_token_id
    if pad is None and masked:
        pad = masked[0]
    if pad is not None and (type(pad) is not int or pad < 0):
        raise ValueError("pad_token_id must be a nonnegative integer or None")
    return tuple(masked), pad


def resolve_physical_gpu_index(device: str) -> str:
    """Resolve physical GPU index string for nvidia-smi from device ('cuda:N') and CUDA_VISIBLE_DEVICES."""
    ordinal = int(device.split(":")[1])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        tokens = [t.strip() for t in visible.split(",") if t.strip()]
        if ordinal < len(tokens):
            return tokens[ordinal]
    return str(ordinal)


def query_gpu_memory_mib(gpu_id: str) -> dict:
    """Query physical GPU memory usage via nvidia-smi (captures SGLang subprocess VRAM)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu_id),
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        used, total = [int(x.strip()) for x in out.split(",")]
        return {
            "gpu_id": str(gpu_id),
            "used_mib": used,
            "total_mib": total,
            "used_gib": round(used / 1024.0, 4),
            "total_gib": round(total / 1024.0, 4),
        }
    except Exception as exc:
        return {"gpu_id": str(gpu_id), "used_mib": None, "total_mib": None, "error": str(exc)}
