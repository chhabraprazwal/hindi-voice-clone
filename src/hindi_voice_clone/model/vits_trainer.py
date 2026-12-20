"""4 GB VRAM bounded VITS GAN trainer with two-phase microbatching and dual export."""

from __future__ import annotations

import gc
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hindi_voice_clone.config import TrainConfig
from hindi_voice_clone.model.vits_discriminator import (
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
    mel_spectrogram_torch,
    prepare_base_training_checkpoint,
)
from hindi_voice_clone.model.vits_training import (
    VitsModelForPreTraining,
    VitsTrainingDataset,
    slice_segments,
    vits_collate_fn,
)
from hindi_voice_clone.runtime import cleanup_cuda, set_seed as _set_seed
from hindi_voice_clone.vram_guard import VramMonitor

logger = logging.getLogger(__name__)


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and "cuda" in msg


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device, non_blocking=(device.type == "cuda"))
        else:
            moved[k] = v
    return moved


def _compute_generator_losses(
    model_outputs: Any,
    batch: dict[str, Any],
    d_fake_for_g: Sequence[torch.Tensor],
    fmaps_real: Sequence[Sequence[torch.Tensor]],
    fmaps_fake: Sequence[Sequence[torch.Tensor]],
    config: TrainConfig,
    latent_segment_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=amp_device, enabled=False):
        mel_target = slice_segments(
            batch["mel_scaled_input_features"].float(),
            model_outputs.ids_slice,
            segment_size=latent_segment_size,
        )
        mel_gen = mel_spectrogram_torch(
            model_outputs.waveform.squeeze(1).float(),
            n_fft=config.n_fft,
            n_mel_channels=config.n_mel_channels,
            sampling_rate=config.sample_rate,
            hop_length=config.hop_length,
            win_length=config.win_length,
            f_min=config.f_min,
            f_max=config.f_max,
        )
        min_frames = min(mel_target.shape[-1], mel_gen.shape[-1])
        loss_mel = F.l1_loss(mel_gen[..., :min_frames], mel_target[..., :min_frames])

        loss_kl = kl_loss(
            model_outputs.prior_latents,
            model_outputs.posterior_log_variances,
            model_outputs.prior_means,
            model_outputs.prior_log_variances,
            model_outputs.labels_padding_mask,
        )
        loss_dur = model_outputs.loss_duration.float()
        loss_gen, _ = generator_loss(d_fake_for_g)
        loss_fmaps = feature_loss(fmaps_real, fmaps_fake)

        total_g = (
            loss_mel * config.c_mel
            + loss_kl * config.c_kl
            + loss_dur * config.c_dur
            + loss_gen * config.c_gen
            + loss_fmaps * config.c_fmaps
        )

    metrics = {
        "loss_g": float(total_g.detach().item()),
        "loss_mel": float(loss_mel.detach().item()),
        "loss_kl": float(loss_kl.detach().item()),
        "loss_dur": float(loss_dur.detach().item()),
        "loss_gen": float(loss_gen.detach().item()),
        "loss_fmaps": float(loss_fmaps.detach().item()),
    }
    return total_g, metrics


def run_gan_microbatches(
    model: VitsModelForPreTraining,
    microbatches: Sequence[dict[str, Any]],
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    scaler_g: torch.amp.GradScaler,
    scaler_d: torch.amp.GradScaler,
    trainable_g_params: Sequence[torch.nn.Parameter],
    config: TrainConfig,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """Execute one optimizer step using exact VRAM-safe two-phase GAN ordering."""
    n_accum = len(microbatches)
    if n_accum == 0:
        raise ValueError("microbatches must not be empty")

    amp_device = "cuda" if device.type == "cuda" else "cpu"
    hop_length = model.hop_length
    latent_seg_size = model.latent_segment_size
    wav_seg_size = model.segment_size

    disc_params = model.discriminator_parameters()
    for p in disc_params:
        p.requires_grad_(True)

    d_loss_acc = 0.0
    d_real_acc = 0.0
    d_fake_acc = 0.0

    if n_accum == 1:
        batch = _move_batch_to_device(microbatches[0], device)
        with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                labels_attention_mask=batch["labels_attention_mask"],
                speaker_id=batch.get("speaker_id"),
            )
            y_slice = slice_segments(
                batch["waveform"].unsqueeze(1),
                outputs.ids_slice * hop_length,
                segment_size=wav_seg_size,
            )

        # Phase D: D(y_slice, y_hat.detach()) -> backward -> step opt_d
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
            d_real, _ = model.discriminator(y_slice)
            d_fake, _ = model.discriminator(outputs.waveform.detach())
        with torch.amp.autocast(device_type=amp_device, enabled=False):
            loss_d_raw, loss_d_real, loss_d_fake = discriminator_loss(d_real, d_fake)
            loss_d = loss_d_raw * config.c_disc

        scaler_d.scale(loss_d).backward()
        scaler_d.unscale_(opt_d)
        torch.nn.utils.clip_grad_norm_(disc_params, config.grad_clip_norm)
        scaler_d.step(opt_d)
        scaler_d.update()

        d_loss_acc = float(loss_d_raw.detach().item())
        d_real_acc = float(loss_d_real.detach().item())
        d_fake_acc = float(loss_d_fake.detach().item())

        # Phase G: freeze D -> D(y_slice, y_hat) -> backward -> step opt_g -> unfreeze D
        for p in disc_params:
            p.requires_grad_(False)
        try:
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
                with torch.no_grad():
                    _, fmaps_real = model.discriminator(y_slice)
                d_fake_for_g, fmaps_fake = model.discriminator(outputs.waveform)

            loss_g, g_metrics = _compute_generator_losses(
                model_outputs=outputs,
                batch=batch,
                d_fake_for_g=d_fake_for_g,
                fmaps_real=fmaps_real,
                fmaps_fake=fmaps_fake,
                config=config,
                latent_segment_size=latent_seg_size,
                device=device,
            )
            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(trainable_g_params, config.grad_clip_norm)
            scaler_g.step(opt_g)
            scaler_g.update()
        finally:
            for p in disc_params:
                p.requires_grad_(True)

        g_metrics["loss_d"] = d_loss_acc
        g_metrics["loss_d_real"] = d_real_acc
        g_metrics["loss_d_fake"] = d_fake_acc
        return g_metrics

    # n_accum > 1: two-phase microbatching (Phase D across microbatches, then Phase G with D frozen)
    # Phase D across all microbatches with G under torch.no_grad()
    opt_d.zero_grad(set_to_none=True)
    for raw_batch in microbatches:
        batch = _move_batch_to_device(raw_batch, device)
        with torch.no_grad():
            with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
                outputs_d = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    labels_attention_mask=batch["labels_attention_mask"],
                    speaker_id=batch.get("speaker_id"),
                )
                y_slice = slice_segments(
                    batch["waveform"].unsqueeze(1),
                    outputs_d.ids_slice * hop_length,
                    segment_size=wav_seg_size,
                )
                y_hat_detached = outputs_d.waveform.detach()

        with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
            d_real, _ = model.discriminator(y_slice)
            d_fake, _ = model.discriminator(y_hat_detached)
        with torch.amp.autocast(device_type=amp_device, enabled=False):
            loss_d_raw, loss_d_real, loss_d_fake = discriminator_loss(d_real, d_fake)
            loss_d = (loss_d_raw * config.c_disc) / float(n_accum)

        scaler_d.scale(loss_d).backward()
        d_loss_acc += float(loss_d_raw.detach().item()) / float(n_accum)
        d_real_acc += float(loss_d_real.detach().item()) / float(n_accum)
        d_fake_acc += float(loss_d_fake.detach().item()) / float(n_accum)

    scaler_d.unscale_(opt_d)
    torch.nn.utils.clip_grad_norm_(disc_params, config.grad_clip_norm)
    scaler_d.step(opt_d)
    scaler_d.update()

    # Phase G across all microbatches with D frozen (one G forward/backward per microbatch)
    g_acc: dict[str, float] = {
        "loss_g": 0.0,
        "loss_mel": 0.0,
        "loss_kl": 0.0,
        "loss_dur": 0.0,
        "loss_gen": 0.0,
        "loss_fmaps": 0.0,
    }
    for p in disc_params:
        p.requires_grad_(False)
    try:
        opt_g.zero_grad(set_to_none=True)
        for raw_batch in microbatches:
            batch = _move_batch_to_device(raw_batch, device)
            with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    labels_attention_mask=batch["labels_attention_mask"],
                    speaker_id=batch.get("speaker_id"),
                )
                y_slice = slice_segments(
                    batch["waveform"].unsqueeze(1),
                    outputs.ids_slice * hop_length,
                    segment_size=wav_seg_size,
                )
                with torch.no_grad():
                    _, fmaps_real = model.discriminator(y_slice)
                d_fake_for_g, fmaps_fake = model.discriminator(outputs.waveform)

            loss_g, g_step_metrics = _compute_generator_losses(
                model_outputs=outputs,
                batch=batch,
                d_fake_for_g=d_fake_for_g,
                fmaps_real=fmaps_real,
                fmaps_fake=fmaps_fake,
                config=config,
                latent_segment_size=latent_seg_size,
                device=device,
            )
            scaler_g.scale(loss_g / float(n_accum)).backward()
            for k, v in g_step_metrics.items():
                g_acc[k] += v / float(n_accum)

        scaler_g.unscale_(opt_g)
        torch.nn.utils.clip_grad_norm_(trainable_g_params, config.grad_clip_norm)
        scaler_g.step(opt_g)
        scaler_g.update()
    finally:
        for p in disc_params:
            p.requires_grad_(True)

    g_acc["loss_d"] = d_loss_acc
    g_acc["loss_d_real"] = d_real_acc
    g_acc["loss_d_fake"] = d_fake_acc
    return g_acc


@torch.no_grad()
def evaluate_validation_mel(
    model: VitsModelForPreTraining,
    val_loader: DataLoader[dict[str, Any]],
    config: TrainConfig,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    """Compute mean validation mel L1 loss and KL loss."""
    was_training = model.training
    model.eval()
    amp_device = "cuda" if device.type == "cuda" else "cpu"

    mel_losses: list[float] = []
    kl_losses: list[float] = []
    for raw_batch in val_loader:
        batch = _move_batch_to_device(raw_batch, device)
        with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                labels_attention_mask=batch["labels_attention_mask"],
                speaker_id=batch.get("speaker_id"),
            )
        with torch.amp.autocast(device_type=amp_device, enabled=False):
            mel_target = slice_segments(
                batch["mel_scaled_input_features"].float(),
                outputs.ids_slice,
                segment_size=model.latent_segment_size,
            )
            mel_gen = mel_spectrogram_torch(
                outputs.waveform.squeeze(1).float(),
                n_fft=config.n_fft,
                n_mel_channels=config.n_mel_channels,
                sampling_rate=config.sample_rate,
                hop_length=config.hop_length,
                win_length=config.win_length,
                f_min=config.f_min,
                f_max=config.f_max,
            )
            min_frames = min(mel_target.shape[-1], mel_gen.shape[-1])
            mel_l1 = F.l1_loss(mel_gen[..., :min_frames], mel_target[..., :min_frames])
            val_kl = kl_loss(
                outputs.prior_latents,
                outputs.posterior_log_variances,
                outputs.prior_means,
                outputs.prior_log_variances,
                outputs.labels_padding_mask,
            )
        mel_losses.append(float(mel_l1.item()))
        kl_losses.append(float(val_kl.item()))

    if was_training:
        model.train()

    if not mel_losses:
        return math.inf, math.inf
    return float(np.mean(mel_losses)), float(np.mean(kl_losses))


def _apply_warmup_lr(
    optimizer: torch.optim.Optimizer,
    base_lrs: Sequence[float],
    epoch_decay_factor: float,
    global_step: int,
    warmup_steps: int,
) -> None:
    scale = 1.0
    if warmup_steps > 0 and global_step < warmup_steps:
        scale = float(global_step + 1) / float(warmup_steps)
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group["lr"] = float(base_lr) * float(epoch_decay_factor) * scale


def _save_resume_checkpoint(
    path: Path,
    model: VitsModelForPreTraining,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    sched_g: torch.optim.lr_scheduler.LRScheduler,
    sched_d: torch.optim.lr_scheduler.LRScheduler,
    scaler_g: torch.amp.GradScaler,
    scaler_d: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_val_mel_loss: float,
    effective_batch_size: int,
    config: TrainConfig,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "opt_g": opt_g.state_dict(),
        "opt_d": opt_d.state_dict(),
        "sched_g": sched_g.state_dict(),
        "sched_d": sched_d.state_dict(),
        "scaler_g": scaler_g.state_dict(),
        "scaler_d": scaler_d.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_mel_loss": float(best_val_mel_loss),
        "effective_batch_size": int(effective_batch_size),
        "config": config.model_dump(mode="json"),
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def _resolve_resume_path(resume: Path | None) -> Path | None:
    if resume is None:
        return None
    p = Path(resume)
    if p.is_dir():
        candidate = p / "latest.pt"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Resume checkpoint latest.pt not found in directory {p}")
    if not p.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {p}")
    return p


def _build_dataloader(
    dataset: VitsTrainingDataset,
    batch_size: int,
    pad_token_id: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader[dict[str, Any]]:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=int(num_workers),
        collate_fn=lambda feats: vits_collate_fn(feats, pad_token_id=pad_token_id),
        pin_memory=torch.cuda.is_available(),
    )


def run_vits_training(
    config: TrainConfig,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run 4 GB VRAM bounded VITS GAN fine-tuning and export `best/`, `final/`, `latest.pt`."""
    from transformers import VitsTokenizer

    start_time = time.perf_counter()
    _set_seed(config.seed)

    base_train_dir = prepare_base_training_checkpoint(
        base_model_id=config.base_model_id,
        discriminator_repo_id=config.discriminator_repo_id,
        discriminator_filename=config.discriminator_filename,
        output_dir=config.base_train_dir,
        local_files_only=config.local_files_only,
        cache_dir=config.cache_dir,
    )

    tokenizer = VitsTokenizer.from_pretrained(base_train_dir, local_files_only=True)
    pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    train_manifest = Path(config.dataset_dir) / "train.jsonl"
    val_manifest = Path(config.dataset_dir) / "val.jsonl"

    train_dataset = VitsTrainingDataset(
        manifest_path=train_manifest,
        tokenizer=tokenizer,
        sample_rate=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        n_mel_channels=config.n_mel_channels,
        f_min=config.f_min,
        f_max=config.f_max,
        segment_size=config.segment_size,
    )
    val_dataset: VitsTrainingDataset | None = None
    if val_manifest.is_file():
        val_dataset = VitsTrainingDataset(
            manifest_path=val_manifest,
            tokenizer=tokenizer,
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            n_mel_channels=config.n_mel_channels,
            f_min=config.f_min,
            f_max=config.f_max,
            segment_size=config.segment_size,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.fp16 and device.type == "cuda")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "latest.pt"
    best_dir = output_dir / "best"
    final_dir = output_dir / "final"

    with VramMonitor(
        poll_interval_ms=config.poll_interval_ms,
        limit_mb=config.vram_limit_mb,
        raise_on_exceed=True,
    ) as vram_mon:
        model = VitsModelForPreTraining.from_base_train_dir(
            base_train_dir,
            segment_size=config.segment_size,
            local_files_only=True,
        )
        model.apply_weight_norm()
        model.to(device)
        model.train()

        # Disable random layerdrop on pretrained VitsEncoder so MAS alignment stays stable
        if hasattr(model.text_encoder, "encoder") and hasattr(model.text_encoder.encoder, "layerdrop"):
            model.text_encoder.encoder.layerdrop = 0.0

        freeze_text_encoder = bool(config.freeze_text_encoder or config.text_encoder_lr_scale <= 0.0)
        if freeze_text_encoder:
            for p in model.text_encoder_parameters():
                p.requires_grad_(False)
            model.text_encoder.eval()
            g_param_groups = [{"params": model.non_text_encoder_parameters(), "lr": config.learning_rate}]
            g_base_lrs = [config.learning_rate]
            trainable_g_params = model.non_text_encoder_parameters()
        else:
            te_lr = config.learning_rate * config.text_encoder_lr_scale
            g_param_groups = [
                {"params": model.non_text_encoder_parameters(), "lr": config.learning_rate},
                {"params": model.text_encoder_parameters(), "lr": te_lr},
            ]
            g_base_lrs = [config.learning_rate, te_lr]
            trainable_g_params = model.generator_parameters()

        opt_g = torch.optim.AdamW(
            g_param_groups,
            lr=config.learning_rate,
            betas=config.adam_betas,
            eps=config.adam_eps,
        )
        opt_d = torch.optim.AdamW(
            model.discriminator_parameters(),
            lr=config.learning_rate,
            betas=config.adam_betas,
            eps=config.adam_eps,
        )
        d_base_lrs = [config.learning_rate]

        sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=config.lr_decay)
        sched_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=config.lr_decay)

        scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
        scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)

        start_epoch = 0
        global_step = 0
        best_val_mel_loss = math.inf
        effective_batch_size = int(config.batch_size)

        resume_path = _resolve_resume_path(config.resume)
        if resume_path is not None:
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"], strict=True)
            opt_g.load_state_dict(ckpt["opt_g"])
            opt_d.load_state_dict(ckpt["opt_d"])
            sched_g.load_state_dict(ckpt["sched_g"])
            sched_d.load_state_dict(ckpt["sched_d"])
            scaler_g.load_state_dict(ckpt["scaler_g"])
            scaler_d.load_state_dict(ckpt["scaler_d"])
            start_epoch = int(ckpt.get("epoch", 0))
            global_step = int(ckpt.get("global_step", 0))
            best_val_mel_loss = float(ckpt.get("best_val_mel_loss", math.inf))
            if "effective_batch_size" in ckpt:
                effective_batch_size = int(ckpt["effective_batch_size"])

        train_loader = _build_dataloader(
            train_dataset,
            batch_size=effective_batch_size,
            pad_token_id=pad_token_id,
            shuffle=True,
            num_workers=config.num_workers,
        )
        val_loader = (
            _build_dataloader(
                val_dataset,
                batch_size=1,
                pad_token_id=pad_token_id,
                shuffle=False,
                num_workers=config.num_workers,
            )
            if val_dataset is not None
            else None
        )

        last_mel_loss = math.inf
        epochs_completed = start_epoch
        accum_steps = max(1, int(config.gradient_accumulation_steps))
        oom_retried = False
        stop_early = False

        for epoch in range(start_epoch, config.epochs):
            model.train()
            if freeze_text_encoder:
                model.text_encoder.eval()
            epoch_decay_factor = config.lr_decay ** epoch
            microbuffer: list[dict[str, Any]] = []

            batch_iter = iter(train_loader)
            while True:
                try:
                    raw_batch = next(batch_iter)
                except StopIteration:
                    break

                microbuffer.append(raw_batch)
                if len(microbuffer) < accum_steps:
                    continue

                _apply_warmup_lr(opt_g, g_base_lrs, epoch_decay_factor, global_step, config.warmup_steps)
                _apply_warmup_lr(opt_d, d_base_lrs, epoch_decay_factor, global_step, config.warmup_steps)

                try:
                    step_metrics = run_gan_microbatches(
                        model=model,
                        microbatches=microbuffer,
                        opt_g=opt_g,
                        opt_d=opt_d,
                        scaler_g=scaler_g,
                        scaler_d=scaler_d,
                        trainable_g_params=trainable_g_params,
                        config=config,
                        device=device,
                        use_amp=use_amp,
                    )
                except RuntimeError as exc:
                    if (
                        not oom_retried
                        and global_step == 0
                        and effective_batch_size > 1
                        and _is_cuda_oom(exc)
                    ):
                        logger.warning(
                            "CUDA OOM at batch_size=%d on first step; backing off to batch_size=1",
                            effective_batch_size,
                        )
                        oom_retried = True
                        microbuffer.clear()
                        opt_g.zero_grad(set_to_none=True)
                        opt_d.zero_grad(set_to_none=True)
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        effective_batch_size = 1
                        train_loader = _build_dataloader(
                            train_dataset,
                            batch_size=1,
                            pad_token_id=pad_token_id,
                            shuffle=True,
                            num_workers=config.num_workers,
                        )
                        batch_iter = iter(train_loader)
                        continue
                    raise

                microbuffer.clear()
                global_step += 1
                last_mel_loss = step_metrics["loss_mel"]
                if progress_callback is not None:
                    progress_callback(
                        {
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            **step_metrics,
                        }
                    )

                if config.max_steps is not None and global_step >= config.max_steps:
                    stop_early = True
                    break

            # Flush trailing partial microbuffer if epoch ended naturally without max_steps
            if microbuffer and not stop_early:
                _apply_warmup_lr(opt_g, g_base_lrs, epoch_decay_factor, global_step, config.warmup_steps)
                _apply_warmup_lr(opt_d, d_base_lrs, epoch_decay_factor, global_step, config.warmup_steps)
                step_metrics = run_gan_microbatches(
                    model=model,
                    microbatches=microbuffer,
                    opt_g=opt_g,
                    opt_d=opt_d,
                    scaler_g=scaler_g,
                    scaler_d=scaler_d,
                    trainable_g_params=trainable_g_params,
                    config=config,
                    device=device,
                    use_amp=use_amp,
                )
                microbuffer.clear()
                global_step += 1
                last_mel_loss = step_metrics["loss_mel"]
                if progress_callback is not None:
                    progress_callback(
                        {
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            **step_metrics,
                        }
                    )
                if config.max_steps is not None and global_step >= config.max_steps:
                    stop_early = True

            if global_step > 0:
                sched_g.step()
                sched_d.step()

            epochs_completed = epoch + 1

            should_eval = (
                (epochs_completed % config.eval_every_epochs == 0)
                or (epochs_completed == config.epochs)
                or stop_early
            )
            if should_eval and val_loader is not None:
                val_mel, _ = evaluate_validation_mel(
                    model=model,
                    val_loader=val_loader,
                    config=config,
                    device=device,
                    use_amp=use_amp,
                )
                if val_mel < best_val_mel_loss:
                    best_val_mel_loss = val_mel
                    model.save_generator_pretrained(best_dir, tokenizer=tokenizer)

            should_save = (
                (epochs_completed % config.save_every_epochs == 0)
                or (epochs_completed == config.epochs)
                or stop_early
            )
            if should_save:
                _save_resume_checkpoint(
                    path=latest_path,
                    model=model,
                    opt_g=opt_g,
                    opt_d=opt_d,
                    sched_g=sched_g,
                    sched_d=sched_d,
                    scaler_g=scaler_g,
                    scaler_d=scaler_d,
                    epoch=epochs_completed,
                    global_step=global_step,
                    best_val_mel_loss=best_val_mel_loss,
                    effective_batch_size=effective_batch_size,
                    config=config,
                )

            if stop_early:
                break

        model.save_generator_pretrained(final_dir, tokenizer=tokenizer)
        if not (best_dir / "config.json").is_file():
            model.save_generator_pretrained(best_dir, tokenizer=tokenizer)
            if not math.isfinite(best_val_mel_loss):
                best_val_mel_loss = last_mel_loss

        if device.type == "cuda":
            torch.cuda.synchronize()

    stats = vram_mon.stats
    peak_torch_vram_mb = stats.peak_torch_vram_mb if stats is not None else 0.0
    peak_gpu_total_vram_mb = stats.peak_gpu_total_vram_mb if stats is not None else 0.0
    duration_sec = round(time.perf_counter() - start_time, 3)

    metrics = {
        "epochs_completed": int(epochs_completed),
        "global_steps": int(global_step),
        "final_mel_loss": round(float(last_mel_loss), 6) if math.isfinite(last_mel_loss) else None,
        "best_val_mel_loss": (
            round(float(best_val_mel_loss), 6) if math.isfinite(best_val_mel_loss) else None
        ),
        "peak_torch_vram_mb": round(float(peak_torch_vram_mb), 2),
        "peak_gpu_total_vram_mb": round(float(peak_gpu_total_vram_mb), 2),
        "duration_sec": duration_sec,
        "effective_batch_size": int(effective_batch_size),
        "device": str(device),
        "best_dir": str(best_dir),
        "final_dir": str(final_dir),
        "latest_checkpoint": str(latest_path),
    }
    (output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Release CUDA memory cleanly before returning
    del model, opt_g, opt_d, sched_g, sched_d, scaler_g, scaler_d
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


__all__ = [
    "evaluate_validation_mel",
    "run_gan_microbatches",
    "run_vits_training",
]
