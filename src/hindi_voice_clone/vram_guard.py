"""Continuous GPU VRAM monitoring and readiness checks (<= 4096 MB hardware guard)."""

from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Any

from hindi_voice_clone.config import DEFAULT_VRAM_LIMIT_MB


class VramExceededError(RuntimeError):
    """Raised when measured total GPU VRAM usage exceeds the configured limit."""


@dataclass(slots=True)
class GpuMemorySample:
    """Single GPU memory reading in MiB."""

    used_mb: float
    total_mb: float | None
    source: str


@dataclass(slots=True)
class VramStats:
    """Summary statistics collected by `VramMonitor`."""

    limit_mb: float
    poll_interval_ms: int
    baseline_gpu_total_vram_mb: float
    peak_gpu_total_vram_mb: float
    peak_torch_vram_mb: float
    peak_torch_reserved_mb: float
    gpu_total_capacity_mb: float | None
    samples_collected: int
    exceeded: bool
    query_source: str


@dataclass(slots=True)
class GpuReadiness:
    """Snapshot of CUDA, PyTorch, and GPU VRAM readiness for `doctor`."""

    cuda_available: bool
    device_count: int
    device_name: str | None
    torch_version: str
    cuda_version: str | None
    used_vram_mb: float | None
    total_vram_mb: float | None
    free_vram_mb: float | None
    limit_mb: float
    within_limit: bool
    query_source: str


def _query_via_pynvml(device_index: int = 0) -> GpuMemorySample | None:
    try:
        import pynvml  # type: ignore[import-untyped]
    except Exception:
        return None

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        mib = 1024.0 * 1024.0
        return GpuMemorySample(
            used_mb=float(info.used) / mib,
            total_mb=float(info.total) / mib,
            source="pynvml",
        )
    except Exception:
        return None
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _query_via_nvidia_smi(device_index: int = 0) -> GpuMemorySample | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [
                smi,
                f"--id={device_index}",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0:
            return None
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            return None
        return GpuMemorySample(
            used_mb=float(parts[0]),
            total_mb=float(parts[1]),
            source="nvidia-smi",
        )
    except Exception:
        return None


def query_gpu_memory_mb(device_index: int = 0) -> GpuMemorySample:
    """Query total GPU memory used/capacity in MiB via pynvml, falling back to nvidia-smi."""
    sample = _query_via_pynvml(device_index=device_index)
    if sample is not None:
        return sample
    sample = _query_via_nvidia_smi(device_index=device_index)
    if sample is not None:
        return sample
    return GpuMemorySample(used_mb=0.0, total_mb=None, source="unavailable")


def _query_torch_vram_mb(device_index: int = 0) -> tuple[float, float]:
    """Return (max_memory_allocated_mb, max_memory_reserved_mb)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0, 0.0
        mib = 1024.0 * 1024.0
        alloc = float(torch.cuda.max_memory_allocated(device_index)) / mib
        reserved = float(torch.cuda.max_memory_reserved(device_index)) / mib
        return alloc, reserved
    except Exception:
        return 0.0, 0.0


class VramMonitor:
    """Context manager polling GPU VRAM at <= 100 ms intervals and enforcing a hard limit."""

    def __init__(
        self,
        poll_interval_ms: int = 75,
        limit_mb: float = DEFAULT_VRAM_LIMIT_MB,
        raise_on_exceed: bool = True,
        device_index: int = 0,
    ) -> None:
        if not (1 <= poll_interval_ms <= 100):
            raise ValueError(
                f"poll_interval_ms must be between 1 and 100 ms (got {poll_interval_ms})"
            )
        if limit_mb <= 0:
            raise ValueError(f"limit_mb must be positive (got {limit_mb})")

        self.poll_interval_ms = int(poll_interval_ms)
        self.limit_mb = float(limit_mb)
        self.raise_on_exceed = bool(raise_on_exceed)
        self.device_index = int(device_index)

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

        self._baseline_mb: float = 0.0
        self._peak_total_mb: float = 0.0
        self._peak_torch_alloc_mb: float = 0.0
        self._peak_torch_reserved_mb: float = 0.0
        self._capacity_mb: float | None = None
        self._samples_collected: int = 0
        self._query_source: str = "unavailable"
        self.stats: VramStats | None = None

    def _record_sample(self) -> None:
        sample = query_gpu_memory_mb(self.device_index)
        torch_alloc_mb, torch_reserved_mb = _query_torch_vram_mb(self.device_index)
        with self._lock:
            self._samples_collected += 1
            self._query_source = sample.source
            if sample.total_mb is not None:
                self._capacity_mb = sample.total_mb
            if self._samples_collected == 1:
                self._baseline_mb = sample.used_mb
            if sample.used_mb > self._peak_total_mb:
                self._peak_total_mb = sample.used_mb
            if torch_alloc_mb > self._peak_torch_alloc_mb:
                self._peak_torch_alloc_mb = torch_alloc_mb
            if torch_reserved_mb > self._peak_torch_reserved_mb:
                self._peak_torch_reserved_mb = torch_reserved_mb

    def _poll_loop(self) -> None:
        interval_sec = self.poll_interval_ms / 1000.0
        while not self._stop_event.wait(timeout=interval_sec):
            self._record_sample()

    def current_stats(self) -> VramStats:
        with self._lock:
            exceeded = self._peak_total_mb > self.limit_mb
            return VramStats(
                limit_mb=self.limit_mb,
                poll_interval_ms=self.poll_interval_ms,
                baseline_gpu_total_vram_mb=round(self._baseline_mb, 2),
                peak_gpu_total_vram_mb=round(self._peak_total_mb, 2),
                peak_torch_vram_mb=round(self._peak_torch_alloc_mb, 2),
                peak_torch_reserved_mb=round(self._peak_torch_reserved_mb, 2),
                gpu_total_capacity_mb=(
                    round(self._capacity_mb, 2) if self._capacity_mb is not None else None
                ),
                samples_collected=self._samples_collected,
                exceeded=exceeded,
                query_source=self._query_source,
            )

    def __enter__(self) -> VramMonitor:
        with self._lock:
            self._baseline_mb = 0.0
            self._peak_total_mb = 0.0
            self._peak_torch_alloc_mb = 0.0
            self._peak_torch_reserved_mb = 0.0
            self._capacity_mb = None
            self._samples_collected = 0
            self._query_source = "unavailable"
            self.stats = None

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device_index)
        except Exception:
            pass

        self._stop_event.clear()
        self._record_sample()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="vram-guard-monitor",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._record_sample()
        self.stats = self.current_stats()
        if exc_type is None and self.raise_on_exceed and self.stats.exceeded:
            raise VramExceededError(
                f"Peak GPU total VRAM {self.stats.peak_gpu_total_vram_mb:.1f} MB "
                f"exceeded limit {self.limit_mb:.1f} MB "
                f"(PyTorch peak allocated: {self.stats.peak_torch_vram_mb:.1f} MB)."
            )


def check_gpu_readiness(
    limit_mb: float = DEFAULT_VRAM_LIMIT_MB,
    device_index: int = 0,
) -> GpuReadiness:
    """Inspect CUDA availability, PyTorch version, and current GPU VRAM headroom."""
    import torch

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    device_name = (
        str(torch.cuda.get_device_name(device_index))
        if cuda_available and device_count > device_index
        else None
    )
    sample = query_gpu_memory_mb(device_index=device_index)
    used_mb = round(sample.used_mb, 2) if sample.source != "unavailable" else None
    total_mb = round(sample.total_mb, 2) if sample.total_mb is not None else None
    free_mb = (
        round(sample.total_mb - sample.used_mb, 2)
        if sample.total_mb is not None and used_mb is not None
        else None
    )
    within_limit = True if used_mb is None else (used_mb <= limit_mb)

    return GpuReadiness(
        cuda_available=cuda_available,
        device_count=device_count,
        device_name=device_name,
        torch_version=str(torch.__version__),
        cuda_version=getattr(torch.version, "cuda", None),
        used_vram_mb=used_mb,
        total_vram_mb=total_mb,
        free_vram_mb=free_mb,
        limit_mb=float(limit_mb),
        within_limit=within_limit,
        query_source=sample.source,
    )


__all__ = [
    "GpuMemorySample",
    "GpuReadiness",
    "VramExceededError",
    "VramMonitor",
    "VramStats",
    "check_gpu_readiness",
    "query_gpu_memory_mb",
]
