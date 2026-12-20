"""Unit tests for audio utilities (`audio_utils.py`) and VRAM guard (`vram_guard.py`)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from hindi_voice_clone import audio_utils, vram_guard
from hindi_voice_clone.audio_utils import (
    TARGET_PEAK_LINEAR,
    discover_ffmpeg,
    load_audio_mono,
    measure_audio_metrics,
    save_wav,
    stitch_clauses,
    write_mp3,
)
from hindi_voice_clone.vram_guard import (
    GpuMemorySample,
    VramExceededError,
    VramMonitor,
    check_gpu_readiness,
)


def _sine_wave(freq_hz: float = 440.0, dur_sec: float = 0.5, sr: int = 16000, amp: float = 0.4) -> np.ndarray:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_discover_ffmpeg_works_and_errors_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    ffmpeg_bin, ffprobe_bin = discover_ffmpeg()
    assert Path(ffmpeg_bin).is_file()
    assert Path(ffprobe_bin).is_file()

    monkeypatch.delenv("FFMPEG_PATH", raising=False)
    monkeypatch.delenv("FFPROBE_PATH", raising=False)
    monkeypatch.setattr(audio_utils.shutil, "which", lambda _name: None)
    monkeypatch.setattr(audio_utils, "_candidate_bin_dirs", lambda: [])
    # Disable imageio-ffmpeg fallback in this negative test
    import builtins

    real_import = builtins.__import__

    def _block_imageio(name, *args, **kwargs):
        if name == "imageio_ffmpeg":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_imageio)
    with pytest.raises(FileNotFoundError):
        discover_ffmpeg()


def test_wav_mp3_roundtrip_and_metrics(tmp_path: Path) -> None:
    sr = 16000
    tone = _sine_wave(440.0, 0.5, sr=sr, amp=0.5)
    wav_path = tmp_path / "tone.wav"
    save_wav(wav_path, tone, sample_rate=sr)

    loaded = load_audio_mono(wav_path, target_sr=sr)
    assert loaded.dtype == np.float32
    assert loaded.ndim == 1
    assert abs(len(loaded) - len(tone)) <= 16
    assert float(np.max(np.abs(loaded))) <= 1.0

    mp3_path = tmp_path / "tone.mp3"
    write_mp3(wav_path, mp3_path)
    loaded_mp3 = load_audio_mono(mp3_path, target_sr=sr)
    assert loaded_mp3.dtype == np.float32
    assert len(loaded_mp3) > sr * 0.4

    metrics = measure_audio_metrics(loaded, sample_rate=sr, segments=[tone])
    assert metrics.duration_sec == pytest.approx(0.5, abs=0.02)
    assert metrics.clipping_ratio == 0.0
    assert metrics.non_silent_ratio > 0.9
    assert metrics.has_silence_only_segments is False

    silent_seg = np.zeros(int(sr * 0.3), dtype=np.float32)
    bad_metrics = measure_audio_metrics(loaded, sample_rate=sr, segments=[tone, silent_seg])
    assert bad_metrics.has_silence_only_segments is True


def test_stitch_clauses_trim_fade_resample_and_peak_limit() -> None:
    sr = 16000
    # Segment 1: 250 ms leading silence + 300 ms tone + 250 ms trailing silence
    silence = np.zeros(int(sr * 0.25), dtype=np.float32)
    tone1 = _sine_wave(330.0, 0.3, sr=sr, amp=0.95) + 0.05  # includes DC offset & high peak
    seg1 = np.concatenate([silence, tone1, silence])

    # Segment 2: strong impulse/square-like signal that overshoots during polyphase resampling
    tone2 = np.full(int(sr * 0.25), 0.92, dtype=np.float32)
    tone2[::2] = -0.92

    stitched = stitch_clauses(
        [(seg1, 200), (tone2, 0)],
        sample_rate=sr,
        fade_ms=12,
        target_sample_rate=44100,
    )
    metrics = measure_audio_metrics(stitched, sample_rate=44100)
    assert metrics.sample_rate == 44100
    assert metrics.peak_abs <= TARGET_PEAK_LINEAR + 1e-6
    assert metrics.peak_abs < 1.0
    assert metrics.clipping_ratio == 0.0
    # Trimmed >80ms silence from seg1 (500ms -> ~30ms), total ~0.3 + 0.03 + 0.2 + 0.25 = ~0.78s
    assert 0.65 <= metrics.duration_sec <= 0.95


def test_vram_monitor_polling_and_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        VramMonitor(poll_interval_ms=150)

    samples = iter(
        [
            GpuMemorySample(used_mb=200.0, total_mb=4096.0, source="mock"),
            GpuMemorySample(used_mb=1850.0, total_mb=4096.0, source="mock"),
            GpuMemorySample(used_mb=1200.0, total_mb=4096.0, source="mock"),
        ]
    )
    last = GpuMemorySample(used_mb=1200.0, total_mb=4096.0, source="mock")

    def _mock_query(_device_index: int = 0) -> GpuMemorySample:
        nonlocal last
        try:
            last = next(samples)
        except StopIteration:
            pass
        return last

    monkeypatch.setattr(vram_guard, "query_gpu_memory_mb", _mock_query)

    with VramMonitor(poll_interval_ms=25, limit_mb=4096.0, raise_on_exceed=True) as mon:
        time.sleep(0.12)
    assert mon.stats is not None
    assert mon.stats.samples_collected >= 3
    assert mon.stats.peak_gpu_total_vram_mb == pytest.approx(1850.0)
    assert mon.stats.exceeded is False

    # Re-entering the same VramMonitor instance resets prior peak & sample counts
    monkeypatch.setattr(
        vram_guard,
        "query_gpu_memory_mb",
        lambda _idx=0: GpuMemorySample(used_mb=350.0, total_mb=4096.0, source="mock"),
    )
    with mon:
        time.sleep(0.05)
    assert mon.stats is not None
    assert mon.stats.peak_gpu_total_vram_mb == pytest.approx(350.0)
    assert mon.stats.exceeded is False

    # Exceeding limit raises VramExceededError
    monkeypatch.setattr(
        vram_guard,
        "query_gpu_memory_mb",
        lambda _idx=0: GpuMemorySample(used_mb=4250.0, total_mb=4096.0, source="mock"),
    )
    with pytest.raises(VramExceededError):
        with VramMonitor(poll_interval_ms=25, limit_mb=4096.0, raise_on_exceed=True):
            time.sleep(0.05)


def test_gpu_readiness_snapshot() -> None:
    info = check_gpu_readiness(limit_mb=4096.0)
    assert info.torch_version
    if info.cuda_available:
        assert info.device_count >= 1
        assert info.total_vram_mb is not None
        assert info.within_limit is True
