"""Local VITS inference pipeline for Hindi & Sanskrit voice-cloned speech."""

from __future__ import annotations

import gc
import inspect
import random
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hindi_voice_clone.audio_utils import (
    AudioMetrics,
    ClauseTiming,
    measure_audio_metrics,
    save_wav,
    stitch_clauses_with_timings,
)
from hindi_voice_clone.config import InferConfig
from hindi_voice_clone.text_norm import (
    TextClause,
    load_pronunciation_lexicon,
    split_into_clauses,
    validate_vocab_coverage,
)
from hindi_voice_clone.vram_guard import VramMonitor


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass(slots=True)
class SynthesisResult:
    """In-memory synthesis output with clause timings, audio metrics, and VRAM stats."""

    audio: np.ndarray
    sample_rate: int
    clauses: list[TextClause]
    timings: list[ClauseTiming]
    audio_metrics: AudioMetrics
    peak_torch_vram_mb: float
    peak_gpu_total_vram_mb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "duration_sec": round(self.audio_metrics.duration_sec, 4),
            "num_clauses": len(self.clauses),
            "clauses": [
                {
                    "index": timing.index,
                    "start_ms": timing.start_ms,
                    "end_ms": timing.end_ms,
                    "pause_after_ms": timing.pause_after_ms,
                    "boundary_type": clause.boundary_type,
                    "text": clause.text,
                }
                for clause, timing in zip(self.clauses, self.timings)
            ],
            "audio_metrics": self.audio_metrics.to_dict(),
            "peak_torch_vram_mb": self.peak_torch_vram_mb,
            "peak_gpu_total_vram_mb": self.peak_gpu_total_vram_mb,
        }


class VoiceSynthesizer:
    """Wrapper around Hugging Face `VitsModel` + `VitsTokenizer` with clean GPU unload."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "auto",
        fp16: bool = False,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        from transformers import VitsModel, VitsTokenizer

        self.model_dir = str(model_dir)
        self.device = _resolve_device(device)
        self.fp16 = bool(fp16) and self.device.type == "cuda"
        self.local_files_only = bool(local_files_only)
        self.cache_dir = str(cache_dir) if cache_dir is not None else None

        source_path = Path(model_dir)
        model_source = str(source_path) if source_path.exists() else str(model_dir)

        self.tokenizer: Any = VitsTokenizer.from_pretrained(
            model_source,
            local_files_only=self.local_files_only,
            cache_dir=self.cache_dir,
        )
        self.model: Any = VitsModel.from_pretrained(
            model_source,
            local_files_only=self.local_files_only,
            cache_dir=self.cache_dir,
        )
        self.model.to(self.device)
        self.model.eval()

        config = getattr(self.model, "config", None)
        self.sample_rate: int = int(getattr(config, "sampling_rate", 16000))

        try:
            self._forward_params: set[str] = set(inspect.signature(self.model.forward).parameters)
        except (TypeError, ValueError):
            self._forward_params = set()

    def __enter__(self) -> VoiceSynthesizer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unload()

    def synthesize_clause(
        self,
        clause_text: str,
        *,
        speaking_rate: float = 1.0,
        noise_scale: float = 0.667,
        noise_scale_duration: float = 0.8,
        seed: int | None = None,
    ) -> np.ndarray:
        """Synthesize a single normalized Devanagari clause into 1D float32 audio."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("VoiceSynthesizer has been unloaded.")
        if not (0.75 <= float(speaking_rate) <= 1.35):
            raise ValueError(f"speaking_rate must be within [0.75, 1.35] (got {speaking_rate})")

        text = clause_text.strip()
        if not text:
            raise ValueError("Cannot synthesize empty clause text.")

        is_valid, unknown = validate_vocab_coverage(text)
        if not is_valid:
            raise ValueError(f"Clause contains out-of-vocab characters: {unknown}")

        if seed is not None:
            _set_deterministic_seed(int(seed))

        self.model.speaking_rate = float(speaking_rate)
        self.model.noise_scale = float(noise_scale)
        self.model.noise_scale_duration = float(noise_scale_duration)

        config = getattr(self.model, "config", None)
        if config is not None:
            config.speaking_rate = float(speaking_rate)
            config.noise_scale = float(noise_scale)
            config.noise_scale_duration = float(noise_scale_duration)

        inputs = self.tokenizer(text, return_tensors="pt")
        input_ids = inputs["input_ids"]
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if unk_id is not None and bool((input_ids == int(unk_id)).any()):
            raise ValueError(f"Tokenizer produced <unk> token for clause: {text!r}")

        forward_kwargs: dict[str, Any] = {
            "input_ids": input_ids.to(self.device),
        }
        if "attention_mask" in inputs and inputs["attention_mask"] is not None:
            forward_kwargs["attention_mask"] = inputs["attention_mask"].to(self.device)
        if "speaking_rate" in self._forward_params:
            forward_kwargs["speaking_rate"] = float(speaking_rate)
        if "noise_scale" in self._forward_params:
            forward_kwargs["noise_scale"] = float(noise_scale)
        if "noise_scale_duration" in self._forward_params:
            forward_kwargs["noise_scale_duration"] = float(noise_scale_duration)

        use_autocast = self.fp16 and self.device.type == "cuda"
        autocast_ctx: Any = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if use_autocast
            else nullcontext()
        )
        with torch.inference_mode():
            with autocast_ctx:
                outputs = self.model(**forward_kwargs)

        waveform = outputs.waveform if hasattr(outputs, "waveform") else outputs[0]
        audio = waveform.detach().float().cpu().numpy().reshape(-1).astype(np.float32, copy=False)
        if not np.all(np.isfinite(audio)):
            audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0).astype(
                np.float32, copy=False
            )
        return audio

    def unload(self) -> None:
        """Release model weights and clear CUDA memory caches."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


def synthesize_clauses_with_synthesizer(
    clauses: Sequence[TextClause],
    synthesizer: VoiceSynthesizer | Any,
    config: InferConfig,
) -> tuple[np.ndarray, list[ClauseTiming], AudioMetrics, int]:
    """Synthesize validated `TextClause`s, stitch with timings, resample, and validate audio."""
    active_clauses = [c for c in clauses if c.text.strip()]
    if not active_clauses:
        raise ValueError("No speakable clauses provided for synthesis.")

    for clause in active_clauses:
        ok, unknown = validate_vocab_coverage(clause.text)
        if not ok:
            raise ValueError(f"Unsupported characters in clause {clause.text!r}: {unknown}")

    raw_segments: list[np.ndarray] = []
    for idx, clause in enumerate(active_clauses):
        seg = synthesizer.synthesize_clause(
            clause.text,
            speaking_rate=config.speaking_rate,
            noise_scale=config.noise_scale,
            noise_scale_duration=config.noise_scale_duration,
            seed=config.seed + idx,
        )
        seg_arr = np.asarray(seg, dtype=np.float32).reshape(-1)
        raw_segments.append(seg_arr)

    model_sr = int(getattr(synthesizer, "sample_rate", config.sample_rate))
    out_sr = int(config.output_sample_rate) if config.output_sample_rate else model_sr

    stitched, timings = stitch_clauses_with_timings(
        segments=[(seg, clause.pause_after_ms) for seg, clause in zip(raw_segments, active_clauses)],
        sample_rate=model_sr,
        fade_ms=config.fade_ms,
        target_sample_rate=out_sr,
    )

    metrics = measure_audio_metrics(stitched, sample_rate=out_sr, segments=raw_segments)
    if metrics.duration_sec <= 0.0:
        raise RuntimeError("Synthesized audio has zero duration.")
    if metrics.clipping_ratio > 0.0 or metrics.peak_abs >= 1.0:
        raise RuntimeError(
            f"Synthesized audio exceeded clipping guard: peak_abs={metrics.peak_abs:.4f}, "
            f"clipping_ratio={metrics.clipping_ratio:.6f}"
        )
    if metrics.has_silence_only_segments:
        raise RuntimeError("Synthesized output contains one or more silence-only speech clauses.")

    return stitched, timings, metrics, out_sr


def synthesize_text(
    text: str,
    config: InferConfig,
    synthesizer: VoiceSynthesizer | Any | None = None,
    monitor_vram: bool = True,
) -> SynthesisResult:
    """Normalize, split into clauses, synthesize locally, and return audio + metrics."""
    lexicon = (
        load_pronunciation_lexicon(config.lexicon_path)
        if config.lexicon_path is not None
        else None
    )
    clauses = split_into_clauses(
        text,
        max_chars=config.max_clause_chars,
        lexicon=lexicon,
        on_unknown_latin=config.on_unknown_latin,
    )
    if not clauses:
        raise ValueError("Input text produced no speakable clauses after normalization.")

    owns_synthesizer = synthesizer is None
    vram_ctx: Any = (
        VramMonitor(
            poll_interval_ms=config.poll_interval_ms,
            limit_mb=config.vram_limit_mb,
            raise_on_exceed=True,
        )
        if monitor_vram
        else nullcontext()
    )

    active_synth = synthesizer
    with vram_ctx as mon:
        try:
            if active_synth is None:
                active_synth = VoiceSynthesizer(
                    model_dir=config.model_dir,
                    device=config.device,
                    fp16=config.fp16,
                    local_files_only=config.local_files_only,
                    cache_dir=config.cache_dir,
                )
            stitched, timings, metrics, out_sr = synthesize_clauses_with_synthesizer(
                clauses=clauses,
                synthesizer=active_synth,
                config=config,
            )
        finally:
            if owns_synthesizer and active_synth is not None:
                active_synth.unload()

    peak_torch_vram_mb = mon.stats.peak_torch_vram_mb if mon is not None and mon.stats else 0.0
    peak_gpu_total_vram_mb = (
        mon.stats.peak_gpu_total_vram_mb if mon is not None and mon.stats else 0.0
    )
    return SynthesisResult(
        audio=stitched,
        sample_rate=out_sr,
        clauses=clauses,
        timings=timings,
        audio_metrics=metrics,
        peak_torch_vram_mb=peak_torch_vram_mb,
        peak_gpu_total_vram_mb=peak_gpu_total_vram_mb,
    )


def synthesize_to_file(
    text: str,
    out_path: str | Path,
    config: InferConfig,
    synthesizer: VoiceSynthesizer | Any | None = None,
    monitor_vram: bool = True,
) -> dict[str, Any]:
    """Synthesize `text` to a 16-bit PCM WAV file and return structured metadata."""
    result = synthesize_text(
        text=text,
        config=config,
        synthesizer=synthesizer,
        monitor_vram=monitor_vram,
    )
    wav_path = save_wav(out_path, result.audio, sample_rate=result.sample_rate, clip=False)
    payload = result.to_dict()
    payload["out_wav"] = str(wav_path)
    return payload


__all__ = [
    "SynthesisResult",
    "VoiceSynthesizer",
    "synthesize_clauses_with_synthesizer",
    "synthesize_text",
    "synthesize_to_file",
]
