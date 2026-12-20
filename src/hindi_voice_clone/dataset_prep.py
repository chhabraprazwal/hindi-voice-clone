"""Dataset preparation pipeline: decode, offline Silero VAD, QC, local Whisper ASR, and split."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import logging
import os
import random
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from hindi_voice_clone.audio_utils import (
    discover_ffmpeg,
    measure_audio_metrics,
    peak_normalize,
    save_wav,
)
from hindi_voice_clone.config import DEFAULT_VRAM_LIMIT_MB, PrepConfig
from hindi_voice_clone.runtime import (
    cleanup_cuda,
    register_windows_cuda_dlls,
    whisper_audio_arg,
)
from hindi_voice_clone.text_norm import normalize_devanagari_text, validate_vocab_coverage
from hindi_voice_clone.vram_guard import VramMonitor, query_gpu_memory_mb

logger = logging.getLogger(__name__)

MIN_CUDA_FREE_VRAM_MB = 2800.0

REJECT_KEYS: tuple[str, ...] = (
    "too_short",
    "too_long",
    "too_quiet",
    "clipped",
    "vocab_unk",
    "too_few_devanagari_chars",
    "bad_chars_per_sec",
)


def _new_rejected_counts() -> dict[str, int]:
    return {key: 0 for key in REJECT_KEYS}


def _count_devanagari_chars(text: str) -> int:
    return sum(1 for ch in text if "\u0900" <= ch <= "\u097f")


def compute_prep_fingerprint(config: PrepConfig) -> str:
    """Compute a deterministic fingerprint from source audio metadata and key PrepConfig fields."""
    src = Path(config.source_audio)
    if not src.is_file():
        raise FileNotFoundError(
            f"Source audio file not found: {src}. "
            "Pass --source-audio or set VOICE_SAMPLE_PATH."
        )
    stat = src.stat()
    payload = {
        "source_audio": str(src.resolve()),
        "source_size": int(stat.st_size),
        "source_mtime_ns": int(stat.st_mtime_ns),
        "sample_rate": config.sample_rate,
        "highpass_hz": config.highpass_hz,
        "min_speech_duration_ms": config.min_speech_duration_ms,
        "min_silence_duration_ms": config.min_silence_duration_ms,
        "speech_pad_ms": config.speech_pad_ms,
        "min_clip_sec": config.min_clip_sec,
        "max_clip_sec": config.max_clip_sec,
        "hard_max_clip_sec": config.hard_max_clip_sec,
        "min_rms_dbfs": config.min_rms_dbfs,
        "max_clipping_ratio": config.max_clipping_ratio,
        "target_peak_dbfs": config.target_peak_dbfs,
        "asr_model_id": config.asr_model_id,
        "asr_language": config.asr_language,
        "asr_beam_size": config.asr_beam_size,
        "min_devanagari_chars": config.min_devanagari_chars,
        "min_chars_per_sec": config.min_chars_per_sec,
        "max_chars_per_sec": config.max_chars_per_sec,
        "val_ratio": config.val_ratio,
        "min_val_clips": config.min_val_clips,
        "seed": config.seed,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _try_reuse_existing_dataset(
    config: PrepConfig,
    fingerprint: str,
) -> dict[str, Any] | None:
    if config.overwrite:
        return None
    out_dir = Path(config.out_dir)
    train_manifest = out_dir / "train.jsonl"
    val_manifest = out_dir / "val.jsonl"
    stats_path = out_dir / "dataset_stats.json"
    if not (train_manifest.is_file() and val_manifest.is_file() and stats_path.is_file()):
        return None

    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(stats, dict):
        return None
    if stats.get("config_fingerprint") != fingerprint:
        return None

    try:
        train_lines = [ln for ln in train_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        val_lines = [ln for ln in val_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(train_lines) != stats.get("train_count") or len(val_lines) != stats.get("val_count"):
            return None
        for ln in (*train_lines, *val_lines):
            rec = json.loads(ln)
            if not Path(rec["audio_path"]).is_file():
                return None
    except Exception:
        return None

    reused_stats = dict(stats)
    reused_stats["reused"] = True
    return reused_stats


def decode_source_audio(config: PrepConfig) -> tuple[Path, np.ndarray, int]:
    """Stage 1: Decode source audio via FFmpeg (highpass + 16 kHz mono PCM16 WAV)."""
    src = Path(config.source_audio)
    if not src.is_file():
        raise FileNotFoundError(
            f"Source audio file not found: {src}. "
            "Pass --source-audio or set VOICE_SAMPLE_PATH."
        )

    ffmpeg_bin, _ = discover_ffmpeg(config.ffmpeg_bin, config.ffprobe_bin)
    interim_dir = Path(config.interim_dir)
    interim_dir.mkdir(parents=True, exist_ok=True)
    interim_wav = interim_dir / "source_16k.wav"

    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
    ]
    if config.highpass_hz > 0:
        cmd.extend(["-af", f"highpass=f={int(config.highpass_hz)}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(int(config.sample_rate)),
            "-acodec",
            "pcm_s16le",
            str(interim_wav),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding {src} to {interim_wav}: {stderr}")

    audio, sr = sf.read(str(interim_wav), dtype="float32", always_2d=False)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    arr = arr.reshape(-1)
    if arr.size == 0:
        raise ValueError(f"Decoded empty audio stream from {src}")
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
    return interim_wav, arr, int(sr)


def _normalize_vad_segments(
    raw_segments: Sequence[tuple[int, int] | dict[str, Any]],
    total_samples: int,
) -> list[tuple[int, int]]:
    normalized: list[tuple[int, int]] = []
    for seg in raw_segments:
        if isinstance(seg, dict):
            start = int(seg["start"])
            end = int(seg["end"])
        elif isinstance(seg, (tuple, list)) and len(seg) >= 2:
            start = int(seg[0])
            end = int(seg[1])
        else:
            raise TypeError(f"Unsupported VAD segment format: {seg!r}")
        start = max(0, min(start, total_samples))
        end = max(0, min(end, total_samples))
        if end > start:
            normalized.append((start, end))
    normalized.sort(key=lambda item: (item[0], item[1]))
    return normalized


def segment_speech_vad(
    audio: np.ndarray,
    sample_rate: int,
    config: PrepConfig,
    vad_model: Any | None = None,
    get_speech_timestamps_fn: Any | None = None,
) -> list[tuple[int, int]]:
    """Stage 2a: Run bundled offline Silero VAD directly on a pre-decoded 16 kHz tensor."""
    import torch

    if get_speech_timestamps_fn is None or vad_model is None:
        import silero_vad  # type: ignore[import-untyped]

        if vad_model is None:
            vad_model = silero_vad.load_silero_vad()
        if get_speech_timestamps_fn is None:
            get_speech_timestamps_fn = silero_vad.get_speech_timestamps

    arr = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
    audio_tensor = torch.from_numpy(arr)
    raw = get_speech_timestamps_fn(
        audio_tensor,
        vad_model,
        sampling_rate=int(sample_rate),
        min_speech_duration_ms=int(config.min_speech_duration_ms),
        min_silence_duration_ms=int(config.min_silence_duration_ms),
        speech_pad_ms=int(config.speech_pad_ms),
        return_seconds=False,
    )
    return _normalize_vad_segments(raw, total_samples=arr.size)


def _find_lowest_energy_split(
    audio: np.ndarray,
    sample_rate: int,
    search_start: int,
    search_end: int,
) -> int:
    """Locate the sample index of the lowest-energy 20 ms frame within [search_start, search_end]."""
    if search_end <= search_start:
        return search_end
    frame_len = max(1, int(round(0.02 * sample_rate)))
    hop_len = max(1, int(round(0.01 * sample_rate)))

    if search_end - search_start <= frame_len:
        return search_end

    best_energy = float("inf")
    best_split = search_end
    pos = search_start
    while pos + frame_len <= search_end:
        frame = audio[pos : pos + frame_len]
        energy = float(np.mean(frame.astype(np.float64) ** 2))
        if energy <= best_energy:
            best_energy = energy
            best_split = pos + frame_len // 2
        pos += hop_len

    return max(search_start, min(best_split, search_end))


def merge_and_split_segments(
    segments: Sequence[tuple[int, int] | dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    max_clip_sec: float = 8.0,
    min_split_sec: float = 6.0,
) -> list[tuple[int, int]]:
    """Stage 2b: Greedily merge adjacent short segments <= max_clip_sec and split > max_clip_sec."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    ordered = _normalize_vad_segments(segments, total_samples=arr.size)
    if not ordered:
        return []

    max_samples = max(1, int(round(max_clip_sec * sample_rate)))
    effective_min_split_sec = min(min_split_sec, max_clip_sec * 0.75) if max_clip_sec < min_split_sec else min_split_sec
    min_split_samples = max(1, int(round(effective_min_split_sec * sample_rate)))
    if min_split_samples >= max_samples:
        min_split_samples = max(1, int(round(max_samples * 0.75)))

    # 1. Coalesce overlapping/touching intervals first, and greedily merge adjacent short spans <= max_samples.
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = ordered[0]
    for next_start, next_end in ordered[1:]:
        candidate_end = max(cur_end, next_end)
        if next_start <= cur_end or (candidate_end - cur_start) <= max_samples:
            cur_end = candidate_end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = next_start, next_end
    merged.append((cur_start, cur_end))

    # 2. Split any continuous speech > max_samples at the lowest-energy frame near [6.0s, 8.0s].
    final_segments: list[tuple[int, int]] = []
    for seg_start, seg_end in merged:
        pos = seg_start
        while (seg_end - pos) > max_samples:
            search_start = min(seg_end - 1, pos + min_split_samples)
            search_end = min(seg_end, pos + max_samples)
            split_idx = _find_lowest_energy_split(
                arr,
                sample_rate=sample_rate,
                search_start=search_start,
                search_end=search_end,
            )
            if split_idx <= pos or (split_idx - pos) > max_samples:
                split_idx = min(seg_end, pos + max_samples)
            final_segments.append((pos, split_idx))
            pos = split_idx
        if seg_end > pos:
            final_segments.append((pos, seg_end))

    return final_segments


def qc_and_export_clips(
    audio: np.ndarray,
    sample_rate: int,
    segments: Sequence[tuple[int, int]],
    config: PrepConfig,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Stage 3: Filter clips by duration/RMS/clipping, peak-normalize to -1 dBFS, write WAVs."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    wavs_dir = Path(config.out_dir) / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    if config.overwrite:
        for old_wav in wavs_dir.glob("clip_*.wav"):
            old_wav.unlink(missing_ok=True)

    rejected = _new_rejected_counts()
    accepted: list[dict[str, Any]] = []
    clip_idx = 0

    for start, end in segments:
        clip = arr[start:end]
        metrics = measure_audio_metrics(clip, sample_rate=sample_rate)
        if metrics.duration_sec < config.min_clip_sec:
            rejected["too_short"] += 1
            continue
        if metrics.duration_sec > config.max_clip_sec:
            rejected["too_long"] += 1
            continue
        if metrics.rms_dbfs < config.min_rms_dbfs:
            rejected["too_quiet"] += 1
            continue
        if metrics.clipping_ratio >= config.max_clipping_ratio:
            rejected["clipped"] += 1
            continue

        norm_clip = peak_normalize(clip, target_dbfs=config.target_peak_dbfs)
        clip_path = wavs_dir / f"clip_{clip_idx:04d}.wav"
        save_wav(clip_path, norm_clip, sample_rate=sample_rate, clip=True)
        clip_idx += 1
        accepted.append(
            {
                "audio_path": str(clip_path.resolve()),
                "duration_sec": float(len(norm_clip)) / float(sample_rate),
                "rms_dbfs": float(metrics.rms_dbfs),
                "clipping_ratio": float(metrics.clipping_ratio),
            }
        )

    return accepted, rejected


_register_nvidia_dll_dirs = register_windows_cuda_dlls


def _query_free_cuda_vram_mb(device_index: int = 0) -> float | None:
    sample = query_gpu_memory_mb(device_index=device_index)
    if sample.source != "unavailable" and sample.total_mb is not None:
        return max(0.0, float(sample.total_mb - sample.used_mb))
    try:
        import torch

        if torch.cuda.is_available():
            free_bytes, _total_bytes = torch.cuda.mem_get_info(device_index)
            return float(free_bytes) / (1024.0 * 1024.0)
    except Exception:
        pass
    return None


def _select_whisper_device(vram_min_free_mb: float = MIN_CUDA_FREE_VRAM_MB) -> tuple[str, str]:
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False

    if not cuda_ok:
        return "cpu", "int8"

    free_mb = _query_free_cuda_vram_mb()
    if free_mb is not None and free_mb < vram_min_free_mb:
        logger.warning(
            "Free CUDA VRAM (%.1f MB) is below %.1f MB threshold; using CPU int8 for Whisper ASR.",
            free_mb,
            vram_min_free_mb,
        )
        return "cpu", "int8"

    return "cuda", "int8"


def _create_whisper_model(
    config: PrepConfig,
    device: str,
    compute_type: str,
) -> Any:
    from faster_whisper import WhisperModel  # type: ignore[import-untyped]

    kwargs: dict[str, Any] = {
        "device": device,
        "compute_type": compute_type,
        "local_files_only": bool(config.local_files_only),
    }
    if config.cache_dir is not None:
        kwargs["download_root"] = str(config.cache_dir)
    return WhisperModel(config.asr_model_id, **kwargs)


def _release_whisper_model(model: Any) -> None:
    if model is not None:
        del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def transcribe_clips(
    clips: Sequence[dict[str, Any]],
    config: PrepConfig,
    transcriber: Callable[[Path], str] | None = None,
) -> tuple[list[dict[str, Any]], str, dict[str, float]]:
    """Stage 4: Transcribe accepted WAV clips locally via faster-whisper with CPU fallback."""
    if not clips:
        return [], "none", {"peak_gpu_total_vram_mb": 0.0, "peak_torch_vram_mb": 0.0}

    if transcriber is not None:
        out_records: list[dict[str, Any]] = []
        for item in clips:
            raw_text = str(transcriber(Path(item["audio_path"])))
            out_records.append({**item, "raw_text": raw_text})
        return out_records, "custom", {"peak_gpu_total_vram_mb": 0.0, "peak_torch_vram_mb": 0.0}

    _register_nvidia_dll_dirs()
    device, compute_type = _select_whisper_device()
    model: Any = None
    out_records = []

    with VramMonitor(
        poll_interval_ms=75,
        limit_mb=DEFAULT_VRAM_LIMIT_MB,
        raise_on_exceed=True,
    ) as mon:
        try:
            if device == "cuda":
                try:
                    model = _create_whisper_model(config, device="cuda", compute_type=compute_type)
                except Exception as exc:
                    logger.warning(
                        "Failed initializing faster-whisper on CUDA (%s); falling back to CPU int8.",
                        exc,
                    )
                    _release_whisper_model(model)
                    model = None
                    device = "cpu"
            if model is None:
                model = _create_whisper_model(config, device="cpu", compute_type="int8")
                device = "cpu"

            for idx, item in enumerate(clips):
                clip_path = Path(item["audio_path"])
                try:
                    segments, _info = model.transcribe(
                        whisper_audio_arg(model, clip_path),
                        language=config.asr_language,
                        beam_size=int(config.asr_beam_size),
                        condition_on_previous_text=False,
                    )
                    raw_text = " ".join(
                        str(getattr(seg, "text", "")).strip() for seg in segments
                    ).strip()
                except Exception as exc:
                    if device != "cuda":
                        raise
                    logger.warning(
                        "CUDA transcription failed on clip %d (%s); falling back to CPU int8.",
                        idx,
                        exc,
                    )
                    _release_whisper_model(model)
                    model = _create_whisper_model(config, device="cpu", compute_type="int8")
                    device = "cpu"
                    segments, _info = model.transcribe(
                        whisper_audio_arg(model, clip_path),
                        language=config.asr_language,
                        beam_size=int(config.asr_beam_size),
                        condition_on_previous_text=False,
                    )
                    raw_text = " ".join(
                        str(getattr(seg, "text", "")).strip() for seg in segments
                    ).strip()

                out_records.append({**item, "raw_text": raw_text})
        finally:
            _release_whisper_model(model)
            model = None

    vram_summary = {
        "peak_gpu_total_vram_mb": mon.stats.peak_gpu_total_vram_mb if mon.stats else 0.0,
        "peak_torch_vram_mb": mon.stats.peak_torch_vram_mb if mon.stats else 0.0,
    }
    return out_records, device, vram_summary


def filter_transcripts_and_split(
    transcribed: Sequence[dict[str, Any]],
    config: PrepConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Stage 5: Normalize Devanagari transcripts, enforce QC filters, and split deterministically."""
    rejected = _new_rejected_counts()
    accepted: list[dict[str, Any]] = []

    for item in transcribed:
        clip_path = Path(item["audio_path"])
        raw_text = str(item.get("raw_text", "")).strip()
        duration_sec = float(item["duration_sec"])

        norm_text = normalize_devanagari_text(raw_text, preserve_punctuation=False)
        vocab_ok, _unknown = validate_vocab_coverage(norm_text)
        if not vocab_ok:
            rejected["vocab_unk"] += 1
            clip_path.unlink(missing_ok=True)
            continue

        dev_chars = _count_devanagari_chars(norm_text)
        if dev_chars < config.min_devanagari_chars:
            rejected["too_few_devanagari_chars"] += 1
            clip_path.unlink(missing_ok=True)
            continue

        chars_per_sec = (len(norm_text) / duration_sec) if duration_sec > 0 else 0.0
        if chars_per_sec < config.min_chars_per_sec or chars_per_sec > config.max_chars_per_sec:
            rejected["bad_chars_per_sec"] += 1
            clip_path.unlink(missing_ok=True)
            continue

        accepted.append(
            {
                "audio_path": str(clip_path),
                "text": norm_text,
                "raw_text": raw_text,
                "duration_sec": round(duration_sec, 4),
                "chars_per_sec": round(chars_per_sec, 4),
            }
        )

    total = len(accepted)
    if total == 0:
        return [], [], rejected

    if total == 1:
        n_val = 0
    elif total >= config.min_val_clips + 1:
        n_val = max(config.min_val_clips, int(round(total * config.val_ratio)))
        n_val = min(n_val, total - 1)
    else:
        n_val = max(1, int(round(total * config.val_ratio)))
        n_val = min(n_val, total - 1)

    indices = list(range(total))
    rng = random.Random(config.seed)
    rng.shuffle(indices)
    val_indices = set(indices[:n_val])

    train_records = [rec for idx, rec in enumerate(accepted) if idx not in val_indices]
    val_records = [rec for idx, rec in enumerate(accepted) if idx in val_indices]
    return train_records, val_records, rejected


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    content = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(content, encoding="utf-8")


def prepare_dataset(
    config: PrepConfig,
    *,
    vad_fn: Callable[[np.ndarray, int, PrepConfig], Sequence[tuple[int, int] | dict[str, Any]]] | None = None,
    transcriber: Callable[[Path], str] | None = None,
) -> dict[str, Any]:
    """Run the 5-stage local dataset preparation pipeline with idempotent reuse."""
    fingerprint = compute_prep_fingerprint(config)
    reused = _try_reuse_existing_dataset(config, fingerprint=fingerprint)
    if reused is not None:
        return reused

    interim_wav, audio, sample_rate = decode_source_audio(config)

    if vad_fn is not None:
        raw_segments = _normalize_vad_segments(
            vad_fn(audio, sample_rate, config),
            total_samples=audio.size,
        )
    else:
        raw_segments = segment_speech_vad(audio, sample_rate=sample_rate, config=config)

    segments = merge_and_split_segments(
        raw_segments,
        audio=audio,
        sample_rate=sample_rate,
        max_clip_sec=config.max_clip_sec,
    )

    accepted_audio, audio_rejected = qc_and_export_clips(
        audio=audio,
        sample_rate=sample_rate,
        segments=segments,
        config=config,
    )

    transcribed, asr_device, vram_summary = transcribe_clips(
        accepted_audio,
        config=config,
        transcriber=transcriber,
    )

    train_records, val_records, text_rejected = filter_transcripts_and_split(
        transcribed,
        config=config,
    )

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = out_dir / "train.jsonl"
    val_manifest = out_dir / "val.jsonl"
    stats_path = out_dir / "dataset_stats.json"

    _write_jsonl(train_manifest, train_records)
    _write_jsonl(val_manifest, val_records)

    rejected_counts = _new_rejected_counts()
    for key in REJECT_KEYS:
        rejected_counts[key] = audio_rejected.get(key, 0) + text_rejected.get(key, 0)

    train_duration = sum(float(r["duration_sec"]) for r in train_records)
    val_duration = sum(float(r["duration_sec"]) for r in val_records)
    total_duration = train_duration + val_duration

    stats: dict[str, Any] = {
        "source_audio": str(Path(config.source_audio)),
        "interim_wav": str(interim_wav),
        "out_dir": str(out_dir),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "accepted_count": len(train_records) + len(val_records),
        "raw_vad_segments": len(raw_segments),
        "merged_split_segments": len(segments),
        "total_duration_sec": round(total_duration, 4),
        "train_duration_sec": round(train_duration, 4),
        "val_duration_sec": round(val_duration, 4),
        "rejected_counts": rejected_counts,
        "asr_device": asr_device,
        "asr_model_id": config.asr_model_id,
        "peak_gpu_total_vram_mb": vram_summary["peak_gpu_total_vram_mb"],
        "peak_torch_vram_mb": vram_summary["peak_torch_vram_mb"],
        "config_fingerprint": fingerprint,
        "reused": False,
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


__all__ = [
    "MIN_CUDA_FREE_VRAM_MB",
    "REJECT_KEYS",
    "compute_prep_fingerprint",
    "decode_source_audio",
    "filter_transcripts_and_split",
    "merge_and_split_segments",
    "prepare_dataset",
    "qc_and_export_clips",
    "segment_speech_vad",
    "transcribe_clips",
]
