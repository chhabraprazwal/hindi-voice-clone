"""FFmpeg discovery, audio I/O, quality metrics, and clause stitching utilities."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

TARGET_PEAK_LINEAR = 0.891  # <= -1.0 dBFS (10 ** (-1 / 20) = 0.89125...)
SILENCE_THRESHOLD_DBFS = -45.0
CLIPPING_THRESHOLD = 0.999


@dataclass(slots=True)
class AudioMetrics:
    """Objective audio quality and validity metrics."""

    duration_sec: float
    sample_rate: int
    peak_abs: float
    rms_dbfs: float
    clipping_ratio: float
    non_silent_ratio: float
    has_silence_only_segments: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_sec": round(self.duration_sec, 4),
            "sample_rate": self.sample_rate,
            "peak_abs": round(self.peak_abs, 6),
            "rms_dbfs": round(self.rms_dbfs, 3),
            "clipping_ratio": round(self.clipping_ratio, 6),
            "non_silent_ratio": round(self.non_silent_ratio, 4),
            "has_silence_only_segments": self.has_silence_only_segments,
        }


@dataclass(slots=True)
class ClauseTiming:
    """Timing span for a stitched speech clause."""

    index: int
    start_ms: int
    end_ms: int
    pause_after_ms: int


def _resolve_executable(candidate: str | Path | None) -> str | None:
    if candidate is None:
        return None
    text = str(candidate).strip()
    if not text:
        return None
    path = Path(text)
    if path.is_file():
        return str(path.resolve())
    found = shutil.which(text)
    return found


def _candidate_bin_dirs() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[2]
    dirs = [
        Path.cwd() / "bin",
        repo_root / "bin",
    ]
    deduped: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(d)
    return deduped


def _find_in_dirs(names: Sequence[str], dirs: Sequence[Path]) -> str | None:
    for d in dirs:
        for name in names:
            candidate = d / name
            if candidate.is_file():
                return str(candidate.resolve())
    return None


def discover_ffmpeg(
    ffmpeg_bin: str | Path | None = None,
    ffprobe_bin: str | Path | None = None,
) -> tuple[str, str]:
    """Discover (ffmpeg_bin, ffprobe_bin) from explicit paths, PATH, local bin/, or imageio-ffmpeg."""
    exe_suffix = ".exe" if os.name == "nt" else ""
    ffmpeg_names = [f"ffmpeg{exe_suffix}", "ffmpeg"] if exe_suffix else ["ffmpeg"]
    ffprobe_names = [f"ffprobe{exe_suffix}", "ffprobe"] if exe_suffix else ["ffprobe"]

    # 1. Explicit arguments or environment variables
    resolved_ffmpeg = _resolve_executable(ffmpeg_bin) or _resolve_executable(
        os.environ.get("FFMPEG_PATH")
    )
    resolved_ffprobe = _resolve_executable(ffprobe_bin) or _resolve_executable(
        os.environ.get("FFPROBE_PATH")
    )

    # 2. System PATH
    if not resolved_ffmpeg:
        resolved_ffmpeg = shutil.which("ffmpeg")
    if not resolved_ffprobe:
        resolved_ffprobe = shutil.which("ffprobe")

    # 3. Optional imageio-ffmpeg binary
    if not resolved_ffmpeg:
        try:
            import imageio_ffmpeg  # type: ignore[import-untyped]

            candidate = imageio_ffmpeg.get_ffmpeg_exe()
            if candidate and Path(candidate).is_file():
                resolved_ffmpeg = str(Path(candidate).resolve())
        except Exception:
            pass

    # Check sibling directory of resolved ffmpeg for ffprobe before directory fallback
    if resolved_ffmpeg and not resolved_ffprobe:
        resolved_ffprobe = _find_in_dirs(ffprobe_names, [Path(resolved_ffmpeg).parent])

    # 4. Local repo bin/ or sibling murli-karaoke/bin/ fallback
    bin_dirs = _candidate_bin_dirs()
    if not resolved_ffmpeg:
        resolved_ffmpeg = _find_in_dirs(ffmpeg_names, bin_dirs)
        if resolved_ffmpeg and not resolved_ffprobe:
            resolved_ffprobe = _find_in_dirs(ffprobe_names, [Path(resolved_ffmpeg).parent])
    if not resolved_ffprobe:
        resolved_ffprobe = _find_in_dirs(ffprobe_names, bin_dirs)
    # imageio-ffmpeg bundles ffmpeg without a separate ffprobe binary; fall back cleanly when ffmpeg is present
    if resolved_ffmpeg and not resolved_ffprobe:
        resolved_ffprobe = resolved_ffmpeg

    # 5. Raise actionable FileNotFoundError if unresolved
    if not resolved_ffmpeg:
        searched = ", ".join(str(d) for d in bin_dirs)
        raise FileNotFoundError(
            "Could not locate ffmpeg. "
            "Pass --ffmpeg-bin, set FFMPEG_PATH, "
            f"add it to PATH, or place binaries in one of: {searched}"
        )

    return resolved_ffmpeg, resolved_ffprobe


def load_audio_mono(
    path: str | Path,
    target_sr: int = 16000,
    ffmpeg_bin: str | Path | None = None,
    highpass_hz: int | None = None,
) -> np.ndarray:
    """Decode any audio file via ffmpeg into mono float32 samples in [-1.0, 1.0]."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if target_sr <= 0:
        raise ValueError(f"target_sr must be positive (got {target_sr})")

    resolved_ffmpeg = _resolve_executable(ffmpeg_bin)
    if not resolved_ffmpeg:
        resolved_ffmpeg, _ = discover_ffmpeg()

    cmd = [
        resolved_ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
    ]
    if highpass_hz is not None and highpass_hz > 0:
        cmd.extend(["-af", f"highpass=f={int(highpass_hz)}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(int(target_sr)),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding {audio_path}: {stderr}")

    audio = np.frombuffer(proc.stdout, dtype="<f4").copy()
    if audio.size == 0:
        raise ValueError(f"Decoded empty audio stream from {audio_path}")
    if not np.all(np.isfinite(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)


def save_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 16000,
    clip: bool = True,
) -> Path:
    """Write mono/stereo float audio to 16-bit PCM WAV with clipping guard."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive (got {sample_rate})")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot save empty audio array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Audio array contains NaN or Inf values")

    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        if clip:
            arr = np.clip(arr, -0.999969, 0.999969)
        else:
            raise ValueError(f"Audio peak {peak:.4f} exceeds 1.0 and clip=False")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), arr, int(sample_rate), subtype="PCM_16")
    return out_path


def write_mp3(
    wav_path: str | Path,
    mp3_path: str | Path,
    bitrate: str = "192k",
    ffmpeg_bin: str | Path | None = None,
) -> Path:
    """Encode a WAV file to MP3 via ffmpeg."""
    src = Path(wav_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input WAV not found: {src}")
    resolved_ffmpeg = _resolve_executable(ffmpeg_bin)
    if not resolved_ffmpeg:
        resolved_ffmpeg, _ = discover_ffmpeg()

    dst = Path(mp3_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolved_ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        str(bitrate),
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed encoding MP3 {dst}: {stderr}")
    return dst


def peak_normalize(
    audio: np.ndarray,
    target_dbfs: float = -1.0,
) -> np.ndarray:
    """Peak-normalize non-silent audio to `target_dbfs` (e.g. -1.0 dBFS -> <= 0.891)."""
    arr = np.asarray(audio, dtype=np.float32).copy()
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-8:
        return arr
    target_linear = min(TARGET_PEAK_LINEAR, 10.0 ** (target_dbfs / 20.0))
    arr *= target_linear / peak
    return np.clip(arr, -target_linear, target_linear).astype(np.float32, copy=False)


def _frame_rms_dbfs(audio: np.ndarray, sample_rate: int, frame_ms: float = 20.0) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    n_full = arr.size // frame_len
    frames_rms: list[float] = []
    if n_full > 0:
        reshaped = arr[: n_full * frame_len].reshape(n_full, frame_len)
        rms = np.sqrt(np.mean(reshaped * reshaped, axis=1))
        frames_rms.extend(rms.tolist())
    rem = arr[n_full * frame_len :]
    if rem.size > 0:
        frames_rms.append(float(np.sqrt(np.mean(rem * rem))))
    rms_arr = np.maximum(np.asarray(frames_rms, dtype=np.float64), 1e-12)
    return (20.0 * np.log10(rms_arr)).astype(np.float32)


def measure_audio_metrics(
    audio: np.ndarray,
    sample_rate: int = 16000,
    segments: Sequence[np.ndarray] | None = None,
) -> AudioMetrics:
    """Compute objective audio validity, loudness, clipping, and silence metrics."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive (got {sample_rate})")
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return AudioMetrics(
            duration_sec=0.0,
            sample_rate=int(sample_rate),
            peak_abs=0.0,
            rms_dbfs=-120.0,
            clipping_ratio=0.0,
            non_silent_ratio=0.0,
            has_silence_only_segments=True,
        )

    duration_sec = float(arr.size) / float(sample_rate)
    peak_abs = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    rms_dbfs = -120.0 if rms <= 1e-6 else float(20.0 * math.log10(rms))
    clipping_ratio = float(np.mean(np.abs(arr) >= CLIPPING_THRESHOLD))

    frame_db = _frame_rms_dbfs(arr, sample_rate, frame_ms=20.0)
    non_silent_ratio = float(np.mean(frame_db > SILENCE_THRESHOLD_DBFS)) if frame_db.size else 0.0

    if segments is not None:
        has_silence_only = len(segments) == 0
        for seg in segments:
            seg_arr = np.asarray(seg, dtype=np.float32).reshape(-1)
            if seg_arr.size == 0:
                has_silence_only = True
                break
            seg_db = _frame_rms_dbfs(seg_arr, sample_rate, frame_ms=20.0)
            if seg_db.size == 0 or not bool(np.any(seg_db > SILENCE_THRESHOLD_DBFS)):
                has_silence_only = True
                break
    else:
        has_silence_only = non_silent_ratio <= 0.0

    return AudioMetrics(
        duration_sec=duration_sec,
        sample_rate=int(sample_rate),
        peak_abs=peak_abs,
        rms_dbfs=rms_dbfs,
        clipping_ratio=clipping_ratio,
        non_silent_ratio=non_silent_ratio,
        has_silence_only_segments=has_silence_only,
    )


def _trim_excess_silence(
    audio: np.ndarray,
    sample_rate: int,
    max_edge_silence_ms: float = 80.0,
    keep_pad_ms: float = 15.0,
    threshold_dbfs: float = SILENCE_THRESHOLD_DBFS,
) -> np.ndarray:
    """Trim leading/trailing silence exceeding `max_edge_silence_ms` down to `keep_pad_ms`."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    frame_ms = 10.0
    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    frame_db = _frame_rms_dbfs(arr, sample_rate, frame_ms=frame_ms)
    active = np.flatnonzero(frame_db > threshold_dbfs)
    if active.size == 0:
        return arr

    first_active = int(active[0])
    last_active = int(active[-1])
    leading_ms = first_active * frame_ms
    trailing_frames = max(0, len(frame_db) - 1 - last_active)
    trailing_ms = trailing_frames * frame_ms

    pad_samples = int(round(sample_rate * keep_pad_ms / 1000.0))
    if leading_ms > max_edge_silence_ms:
        start_idx = max(0, first_active * frame_len - pad_samples)
    else:
        start_idx = 0

    if trailing_ms > max_edge_silence_ms:
        end_idx = min(arr.size, (last_active + 1) * frame_len + pad_samples)
    else:
        end_idx = arr.size

    if end_idx <= start_idx:
        return arr
    return arr[start_idx:end_idx]


def _apply_raised_cosine_fade(audio: np.ndarray, sample_rate: int, fade_ms: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).copy()
    if arr.size == 0 or fade_ms <= 0:
        return arr
    fade_samples = int(round(sample_rate * fade_ms / 1000.0))
    fade_samples = min(fade_samples, arr.size // 2)
    if fade_samples <= 1:
        return arr
    theta = np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(theta))
    fade_out = fade_in[::-1]
    arr[:fade_samples] *= fade_in
    arr[-fade_samples:] *= fade_out
    return arr


def _unpack_segment(item: Any) -> tuple[np.ndarray, int]:
    if isinstance(item, tuple) and len(item) == 2:
        return np.asarray(item[0], dtype=np.float32).reshape(-1), int(item[1])
    if isinstance(item, dict):
        return (
            np.asarray(item["audio"], dtype=np.float32).reshape(-1),
            int(item.get("pause_after_ms", 0)),
        )
    if hasattr(item, "audio"):
        return (
            np.asarray(item.audio, dtype=np.float32).reshape(-1),
            int(getattr(item, "pause_after_ms", 0)),
        )
    return np.asarray(item, dtype=np.float32).reshape(-1), 0


def stitch_clauses_with_timings(
    segments: Sequence[Any],
    sample_rate: int = 16000,
    fade_ms: int = 12,
    target_sample_rate: int | None = None,
) -> tuple[np.ndarray, list[ClauseTiming]]:
    """Stitch speech clauses with trimming, fades, pauses, resampling, and -1 dBFS limiting."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive (got {sample_rate})")
    if target_sample_rate is not None and target_sample_rate <= 0:
        raise ValueError(f"target_sample_rate must be positive (got {target_sample_rate})")

    if not segments:
        return np.zeros(0, dtype=np.float32), []

    chunks: list[np.ndarray] = []
    timings: list[ClauseTiming] = []
    cursor_samples = 0
    out_sr = target_sample_rate if target_sample_rate is not None else sample_rate

    for idx, raw_item in enumerate(segments):
        seg, pause_ms = _unpack_segment(raw_item)
        pause_ms = max(0, pause_ms)
        if seg.size > 0:
            if not np.all(np.isfinite(seg)):
                seg = np.nan_to_num(seg, nan=0.0, posinf=1.0, neginf=-1.0)
            seg = _trim_excess_silence(seg, sample_rate=sample_rate)
            seg = seg - float(np.mean(seg))
            seg = _apply_raised_cosine_fade(seg, sample_rate=sample_rate, fade_ms=fade_ms)

        start_ms = int(round(cursor_samples * 1000.0 / sample_rate))
        if seg.size > 0:
            chunks.append(seg.astype(np.float32, copy=False))
            cursor_samples += seg.size
        end_ms = int(round(cursor_samples * 1000.0 / sample_rate))

        timings.append(
            ClauseTiming(
                index=idx,
                start_ms=start_ms,
                end_ms=end_ms,
                pause_after_ms=pause_ms,
            )
        )

        # Insert calibrated pause between segments (and preserve trailing pause if requested)
        if pause_ms > 0 and idx < len(segments) - 1:
            pause_samples = int(round(sample_rate * pause_ms / 1000.0))
            if pause_samples > 0:
                chunks.append(np.zeros(pause_samples, dtype=np.float32))
                cursor_samples += pause_samples

    if not chunks:
        return np.zeros(0, dtype=np.float32), timings

    stitched = np.concatenate(chunks).astype(np.float32, copy=False)

    if out_sr != sample_rate and stitched.size > 0:
        gcd = math.gcd(out_sr, sample_rate)
        up = out_sr // gcd
        down = sample_rate // gcd
        stitched = signal.resample_poly(stitched, up=up, down=down).astype(np.float32, copy=False)

    # Peak limit AFTER resampling so inter-sample peaks never exceed -1.0 dBFS (<= 0.891)
    if stitched.size > 0:
        peak = float(np.max(np.abs(stitched)))
        if peak > TARGET_PEAK_LINEAR:
            stitched = (stitched * (TARGET_PEAK_LINEAR / peak)).astype(np.float32, copy=False)
            stitched = np.clip(stitched, -TARGET_PEAK_LINEAR, TARGET_PEAK_LINEAR)

    return stitched, timings


def stitch_clauses(
    segments: Sequence[Any],
    sample_rate: int = 16000,
    fade_ms: int = 12,
    target_sample_rate: int | None = None,
) -> np.ndarray:
    """Stitch speech clauses and return the final float32 waveform."""
    stitched, _ = stitch_clauses_with_timings(
        segments=segments,
        sample_rate=sample_rate,
        fade_ms=fade_ms,
        target_sample_rate=target_sample_rate,
    )
    return stitched


__all__ = [
    "AudioMetrics",
    "CLIPPING_THRESHOLD",
    "ClauseTiming",
    "SILENCE_THRESHOLD_DBFS",
    "TARGET_PEAK_LINEAR",
    "discover_ffmpeg",
    "load_audio_mono",
    "measure_audio_metrics",
    "peak_normalize",
    "save_wav",
    "stitch_clauses",
    "stitch_clauses_with_timings",
    "write_mp3",
]
