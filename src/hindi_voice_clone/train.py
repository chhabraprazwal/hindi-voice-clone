"""Training entrypoint for 4 GB VRAM bounded `facebook/mms-tts-hin` VITS fine-tuning."""

from __future__ import annotations

from typing import Any, Callable

from hindi_voice_clone.config import TrainConfig
from hindi_voice_clone.model.vits_trainer import run_vits_training


def train_voice_model(
    config: TrainConfig,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Fine-tune `facebook/mms-tts-hin` on prepared dataset clips within <= 4096 MB VRAM."""
    return run_vits_training(config=config, progress_callback=progress_callback)


__all__ = ["train_voice_model"]
