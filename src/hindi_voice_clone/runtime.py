"""Shared runtime utilities: seeding, CUDA cleanup, Windows DLL discovery, and manifest paths."""

from __future__ import annotations

import gc
import importlib.util
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def cleanup_cuda() -> None:
    """Run Python GC and release cached CUDA allocations."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def register_windows_cuda_dlls() -> list[Path]:
    """Register nvidia.cublas / nvidia.cudnn DLL directories on Windows when installed."""
    registered: list[Path] = []
    if os.name != "nt":
        return registered

    candidate_dirs: list[Path] = []
    for pkg_name in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cublas.bin", "nvidia.cudnn.bin"):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except Exception:
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        for location in spec.submodule_search_locations:
            root = Path(location)
            for sub in (root / "bin", root / "lib", root):
                if sub.is_dir():
                    candidate_dirs.append(sub)

    seen: set[str] = set()
    current_path = os.environ.get("PATH", "")
    path_parts = [p for p in current_path.split(os.pathsep) if p]
    path_lower = {p.lower() for p in path_parts}

    for dll_dir in candidate_dirs:
        key = str(dll_dir.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(dll_dir))
            except OSError:
                continue
        if key not in path_lower:
            path_parts.insert(0, str(dll_dir))
            path_lower.add(key)
        registered.append(dll_dir)

    if registered:
        os.environ["PATH"] = os.pathsep.join(path_parts)
    return registered


def resolve_manifest_audio_path(raw_path: str | Path, manifest_path: Path) -> Path:
    """Resolve an audio path stored in a JSONL manifest (absolute or relative to manifest)."""
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    for base in (manifest_path.parent, manifest_path.parent.parent):
        joined = base / candidate
        if joined.is_file():
            return joined
    return candidate


def whisper_audio_arg(whisper_model: Any, path: Path) -> str | np.ndarray:
    """Pass 16 kHz float32 NumPy arrays directly to real `faster_whisper` models (bypasses PyAV)."""
    if type(whisper_model).__module__.startswith("faster_whisper"):
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr == 16000:
            return np.ascontiguousarray(wav, dtype=np.float32)
    return str(path)


__all__ = [
    "cleanup_cuda",
    "register_windows_cuda_dlls",
    "resolve_manifest_audio_path",
    "set_seed",
    "whisper_audio_arg",
]
