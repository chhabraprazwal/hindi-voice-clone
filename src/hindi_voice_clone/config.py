"""Pydantic configuration schemas and defaults for `hindi_voice_clone`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DEFAULT_VOICE_SAMPLE_PATH = Path("data/raw/voice_sample.mp3")
DEFAULT_BASE_MODEL_ID = "facebook/mms-tts-hin"
DEFAULT_DISCRIMINATOR_REPO_ID = "facebook/mms-tts"
DEFAULT_DISCRIMINATOR_FILENAME = "full_models/hin/D_100000.pth"
DEFAULT_ASR_MODEL_ID = "deepdml/faster-whisper-large-v3-turbo-ct2"
DEFAULT_SPEAKER_SIM_MODEL_ID = "microsoft/wavlm-base-plus-sv"
DEFAULT_VRAM_LIMIT_MB = 4096.0


def resolve_default_source_audio() -> Path:
    """Resolve default voice sample path, honoring VOICE_SAMPLE_PATH if set."""
    env_path = os.environ.get("VOICE_SAMPLE_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_VOICE_SAMPLE_PATH


class PrepConfig(BaseModel):
    """Dataset preparation & ASR transcription configuration."""

    source_audio: Path = Field(default_factory=resolve_default_source_audio)
    interim_dir: Path = Path("data/interim")
    out_dir: Path = Path("data/processed")
    sample_rate: int = 16000
    highpass_hz: int = 70
    min_speech_duration_ms: int = 1500
    min_silence_duration_ms: int = 350
    speech_pad_ms: int = 120
    min_clip_sec: float = 1.5
    max_clip_sec: float = 8.0
    hard_max_clip_sec: float = 8.5
    min_rms_dbfs: float = -45.0
    max_clipping_ratio: float = 0.005
    target_peak_dbfs: float = -1.0
    asr_model_id: str = DEFAULT_ASR_MODEL_ID
    asr_language: str = "hi"
    asr_beam_size: int = 5
    min_devanagari_chars: int = 4
    min_chars_per_sec: float = 3.0
    max_chars_per_sec: float = 30.0
    val_ratio: float = 0.1
    min_val_clips: int = 5
    seed: int = 42
    overwrite: bool = False
    local_files_only: bool = False
    cache_dir: Path | None = None
    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None


class TrainConfig(BaseModel):
    """4 GB VRAM bounded VITS fine-tuning configuration."""

    dataset_dir: Path = Path("data/processed")
    base_train_dir: Path = Path("artifacts/base_vits_hin_train")
    output_dir: Path = Path("artifacts/checkpoints")
    base_model_id: str = DEFAULT_BASE_MODEL_ID
    discriminator_repo_id: str = DEFAULT_DISCRIMINATOR_REPO_ID
    discriminator_filename: str = DEFAULT_DISCRIMINATOR_FILENAME
    sample_rate: int = 16000
    segment_size: int = 8192
    hop_length: int = 256
    n_fft: int = 1024
    win_length: int = 1024
    n_mel_channels: int = 80
    f_min: float = 0.0
    f_max: float = 8000.0
    batch_size: int = Field(default=2, ge=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    num_workers: int = 0
    fp16: bool = True
    epochs: int = Field(default=100, ge=1)
    max_steps: int | None = None
    learning_rate: float = 5e-5
    text_encoder_lr_scale: float = Field(default=0.2, ge=0.0, le=1.0)
    freeze_text_encoder: bool = True
    adam_betas: tuple[float, float] = (0.8, 0.99)
    adam_eps: float = 1e-9
    warmup_steps: int = 100
    lr_decay: float = 0.999
    grad_clip_norm: float = 1.0
    c_disc: float = 1.0
    c_fmaps: float = 1.0
    c_gen: float = 1.0
    c_kl: float = 1.0
    c_dur: float = 1.0
    c_mel: float = 45.0
    save_every_epochs: int = Field(default=10, ge=1)
    eval_every_epochs: int = Field(default=10, ge=1)
    vram_limit_mb: float = DEFAULT_VRAM_LIMIT_MB
    poll_interval_ms: int = Field(default=75, ge=10, le=100)
    seed: int = 42
    resume: Path | None = None
    local_files_only: bool = False
    cache_dir: Path | None = None


class InferConfig(BaseModel):
    """Local inference synthesis configuration."""

    model_dir: Path = Path("artifacts/checkpoints/best")
    device: str = "auto"
    fp16: bool = False
    speaking_rate: float = Field(default=1.0, ge=0.75, le=1.35)
    noise_scale: float = Field(default=0.667, ge=0.0, le=2.0)
    noise_scale_duration: float = Field(default=0.8, ge=0.0, le=2.0)
    seed: int = 42
    max_clause_chars: int = Field(default=180, ge=40)
    fade_ms: int = Field(default=12, ge=0)
    sample_rate: int = 16000
    output_sample_rate: int | None = None
    on_unknown_latin: Literal["transliterate", "strip", "raise"] = "transliterate"
    lexicon_path: Path | None = None
    vram_limit_mb: float = DEFAULT_VRAM_LIMIT_MB
    poll_interval_ms: int = Field(default=75, ge=10, le=100)
    local_files_only: bool = False
    cache_dir: Path | None = None

    @field_validator("output_sample_rate")
    @classmethod
    def _validate_output_sr(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("output_sample_rate must be positive")
        return value


class ShortsConfig(InferConfig):
    """YouTube Shorts narration pipeline configuration."""

    script_path: Path | None = None
    out_wav: Path = Path("outputs/shorts_eval.wav")
    emit_mp3: bool = False
    mp3_bitrate: str = "192k"
    max_recommended_duration_sec: float = 180.0
    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None


class EvalConfig(BaseModel):
    """Automated speaker-similarity and ASR pronunciation evaluation configuration."""

    model_dir: Path = Path("artifacts/checkpoints/best")
    base_model_id: str = DEFAULT_BASE_MODEL_ID
    reference_audio: Path = Field(default_factory=resolve_default_source_audio)
    val_manifest: Path = Path("data/processed/val.jsonl")
    passage_path: Path = Path("assets/eval_texts/test_passage.txt")
    shorts_script_path: Path = Path("assets/eval_texts/shorts_script.md")
    out_dir: Path = Path("outputs/eval")
    speaker_sim_model_id: str = DEFAULT_SPEAKER_SIM_MODEL_ID
    asr_model_id: str = DEFAULT_ASR_MODEL_ID
    num_val_clips: int = Field(default=5, ge=1)
    min_finetuned_sim: float = 0.78
    min_sim_improvement: float = 0.08
    max_passage_tolerant_cer: float = 0.15
    max_shorts_tolerant_cer: float = 0.18
    vram_limit_mb: float = DEFAULT_VRAM_LIMIT_MB
    poll_interval_ms: int = Field(default=75, ge=10, le=100)
    seed: int = 42
    local_files_only: bool = False
    cache_dir: Path | None = None
    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None


__all__ = [
    "DEFAULT_ASR_MODEL_ID",
    "DEFAULT_BASE_MODEL_ID",
    "DEFAULT_DISCRIMINATOR_FILENAME",
    "DEFAULT_DISCRIMINATOR_REPO_ID",
    "DEFAULT_SPEAKER_SIM_MODEL_ID",
    "DEFAULT_VOICE_SAMPLE_PATH",
    "DEFAULT_VRAM_LIMIT_MB",
    "EvalConfig",
    "InferConfig",
    "PrepConfig",
    "ShortsConfig",
    "TrainConfig",
    "resolve_default_source_audio",
]
