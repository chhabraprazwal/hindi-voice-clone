"""VITS training wrapper (`VitsModelForPreTraining`) and lightweight JSONL/WAV dataset."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from torch.utils.data import Dataset

from hindi_voice_clone.model.monotonic_align import maximum_path
from hindi_voice_clone.model.vits_discriminator import (
    VitsDiscriminator,
    apply_weight_norm_safe,
    compute_linear_spectrogram,
    mel_spectrogram_torch,
    remove_weight_norm_safe,
)
from hindi_voice_clone.text_norm import normalize_devanagari_text


@dataclass
class VitsTrainingOutput:
    """Outputs of `VitsModelForPreTraining.forward()` for GAN & VAE loss computation."""

    waveform: torch.Tensor
    loss_duration: torch.Tensor
    attn: torch.Tensor
    ids_slice: torch.Tensor
    input_padding_mask: torch.Tensor
    labels_padding_mask: torch.Tensor
    latents: torch.Tensor
    prior_latents: torch.Tensor
    prior_means: torch.Tensor
    prior_log_variances: torch.Tensor
    posterior_means: torch.Tensor
    posterior_log_variances: torch.Tensor

    @property
    def log_duration(self) -> torch.Tensor:
        return self.loss_duration


def slice_segments(
    hidden_states: torch.Tensor,
    ids_str: torch.Tensor,
    segment_size: int = 4,
) -> torch.Tensor:
    """Slice fixed-length segments along the time dimension (dim=2)."""
    batch_size, channels, seq_len = hidden_states.shape
    if seq_len < segment_size:
        hidden_states = F.pad(hidden_states, (0, segment_size - seq_len))
        seq_len = segment_size

    max_start = max(0, seq_len - segment_size)
    clamped_ids = torch.clamp(ids_str.to(device=hidden_states.device, dtype=torch.long), min=0, max=max_start)

    indices = torch.arange(segment_size, device=hidden_states.device, dtype=torch.long)
    indices = indices.view(1, 1, -1).expand(batch_size, channels, -1)
    indices = indices + clamped_ids.view(-1, 1, 1)
    return torch.gather(hidden_states, dim=2, index=indices)


def rand_slice_segments(
    hidden_states: torch.Tensor,
    sample_lengths: torch.Tensor | None = None,
    segment_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly slice `segment_size` frames from each item respecting `sample_lengths`."""
    batch_size, _, seq_len = hidden_states.shape
    if seq_len < segment_size:
        hidden_states = F.pad(hidden_states, (0, segment_size - seq_len))
        seq_len = segment_size

    if sample_lengths is None:
        lengths = torch.full((batch_size,), seq_len, device=hidden_states.device, dtype=torch.long)
    else:
        lengths = sample_lengths.to(device=hidden_states.device, dtype=torch.long)

    ids_str_max = torch.clamp(lengths - segment_size + 1, min=1, max=max(1, seq_len - segment_size + 1))
    rand_u = torch.rand((batch_size,), device=hidden_states.device, dtype=torch.float32)
    ids_str = torch.floor(rand_u * ids_str_max.float()).to(dtype=torch.long)
    sliced = slice_segments(hidden_states, ids_str, segment_size=segment_size)
    return sliced, ids_str


def _stochastic_duration_nll(
    dp: nn.Module,
    inputs: torch.Tensor,
    padding_mask: torch.Tensor,
    global_conditioning: torch.Tensor | None,
    durations: torch.Tensor,
) -> torch.Tensor:
    """Compute stochastic duration NLL matching original `jaywalnut310/vits` flow flips.

    In `transformers.VitsStochasticDurationPredictor.forward(..., reverse=False)`,
    `torch.flip(latents, [1])` is applied after every module in `post_flows` and `flows`,
    including index 0 (`VitsElementwiseAffine`), introducing a spurious extra channel flip
    that is absent in `jaywalnut310/vits`. Meanwhile, `reverse=True` skipping `flows[1]`
    (`ConvFlow0`) via `flows[:-2] + [flows[-1]]` is intentional and matches
    `jaywalnut310/vits`, so we leave `reverse=True` untouched for vanilla `transformers`
    checkpoint compatibility and only flip after `i > 0` in both `post_flows` and `flows`.
    """
    h = dp.conv_pre(inputs.detach())
    if global_conditioning is not None:
        h = h + dp.cond(global_conditioning.detach())
    h = dp.conv_dds(h, padding_mask)
    h = dp.conv_proj(h) * padding_mask

    hidden_states = dp.post_conv_pre(durations)
    hidden_states = dp.post_conv_dds(hidden_states, padding_mask)
    hidden_states = dp.post_conv_proj(hidden_states) * padding_mask

    random_posterior = (
        torch.randn(durations.size(0), 2, durations.size(2), device=h.device, dtype=h.dtype)
        * padding_mask
    )
    log_det_post_sum: torch.Tensor | float = 0.0
    latents_post = random_posterior
    for i, flow in enumerate(dp.post_flows):
        latents_post, log_det = flow(latents_post, padding_mask, global_conditioning=h + hidden_states)
        if i > 0:
            latents_post = torch.flip(latents_post, [1])
        log_det_post_sum = log_det_post_sum + log_det

    first_half, second_half = torch.split(latents_post, [1, 1], dim=1)
    log_det_post_sum = log_det_post_sum + torch.sum(
        (F.logsigmoid(first_half) + F.logsigmoid(-first_half)) * padding_mask, [1, 2]
    )
    logq = (
        torch.sum(-0.5 * (math.log(2.0 * math.pi) + (random_posterior**2)) * padding_mask, [1, 2])
        - log_det_post_sum
    )

    first_half = (durations - torch.sigmoid(first_half)) * padding_mask
    first_half = torch.log(torch.clamp_min(first_half, 1e-5)) * padding_mask
    log_det_sum = torch.sum(-first_half, [1, 2])

    latents = torch.cat([first_half, second_half], dim=1)
    for i, flow in enumerate(dp.flows):
        latents, log_det = flow(latents, padding_mask, global_conditioning=h)
        if i > 0:
            latents = torch.flip(latents, [1])
        log_det_sum = log_det_sum + log_det

    nll = torch.sum(0.5 * (math.log(2.0 * math.pi) + (latents**2)) * padding_mask, [1, 2]) - log_det_sum
    return nll + logq


def _apply_weight_norm_to_decoder(decoder: nn.Module, use_parametrization: bool = False) -> None:
    for layer in getattr(decoder, "upsampler", []):
        apply_weight_norm_safe(layer, use_parametrization=use_parametrization)
    for block in getattr(decoder, "resblocks", []):
        for layer in getattr(block, "convs1", []):
            apply_weight_norm_safe(layer, use_parametrization=use_parametrization)
        for layer in getattr(block, "convs2", []):
            apply_weight_norm_safe(layer, use_parametrization=use_parametrization)


def _remove_weight_norm_from_decoder(decoder: nn.Module) -> None:
    for layer in getattr(decoder, "upsampler", []):
        remove_weight_norm_safe(layer)
    for block in getattr(decoder, "resblocks", []):
        for layer in getattr(block, "convs1", []):
            remove_weight_norm_safe(layer)
        for layer in getattr(block, "convs2", []):
            remove_weight_norm_safe(layer)


class VitsModelForPreTraining(nn.Module):
    """Training wrapper around `transformers.VitsModel` submodules + `VitsDiscriminator`."""

    def __init__(
        self,
        config: Any,
        generator: Any | None = None,
        discriminator: VitsDiscriminator | None = None,
        segment_size: int = 8192,
    ) -> None:
        super().__init__()
        from transformers import VitsModel

        self.config = config
        if generator is None:
            generator = VitsModel(config)

        self.text_encoder = generator.text_encoder
        self.flow = generator.flow
        self.decoder = generator.decoder
        self.duration_predictor = generator.duration_predictor
        self.posterior_encoder = generator.posterior_encoder
        if getattr(config, "num_speakers", 1) > 1 and hasattr(generator, "embed_speaker"):
            self.embed_speaker = generator.embed_speaker
        else:
            self.embed_speaker = None

        self.discriminator = discriminator if discriminator is not None else VitsDiscriminator(config)

        upsample_rates = getattr(config, "upsample_rates", [8, 8, 2, 2])
        self.hop_length = int(getattr(config, "hop_length", int(np.prod(upsample_rates))))
        self.segment_size = int(getattr(config, "segment_size", segment_size))
        self.latent_segment_size = max(1, self.segment_size // self.hop_length)

    @classmethod
    def from_base_train_dir(
        cls,
        base_dir: str | Path,
        segment_size: int = 8192,
        local_files_only: bool = True,
    ) -> VitsModelForPreTraining:
        """Load prepared generator (`VitsModel`) and `VitsDiscriminator` from local directory."""
        from transformers import VitsConfig, VitsModel

        base_path = Path(base_dir)
        config = VitsConfig.from_pretrained(base_path, local_files_only=local_files_only)
        generator = VitsModel.from_pretrained(base_path, config=config, local_files_only=local_files_only)
        discriminator = VitsDiscriminator(config)

        disc_path = base_path / "discriminator.pt"
        if disc_path.is_file():
            try:
                disc_state = torch.load(disc_path, map_location="cpu", weights_only=True)
            except Exception:
                disc_state = torch.load(disc_path, map_location="cpu", weights_only=False)
            discriminator.load_state_dict(disc_state, strict=True)

        return cls(
            config=config,
            generator=generator,
            discriminator=discriminator,
            segment_size=segment_size,
        )

    def apply_weight_norm(self) -> None:
        """Apply weight norm to decoder, flow outer convs, and discriminator for training."""
        _apply_weight_norm_to_decoder(self.decoder, use_parametrization=False)
        for flow_layer in getattr(self.flow, "flows", []):
            if hasattr(flow_layer, "conv_pre"):
                apply_weight_norm_safe(flow_layer.conv_pre, use_parametrization=False)
            if hasattr(flow_layer, "conv_post"):
                apply_weight_norm_safe(flow_layer.conv_post, use_parametrization=False)
        self.discriminator.apply_weight_norm(use_parametrization=False)

    def remove_weight_norm(self) -> None:
        """Remove training-added weight norm safely."""
        _remove_weight_norm_from_decoder(self.decoder)
        for flow_layer in getattr(self.flow, "flows", []):
            if hasattr(flow_layer, "conv_pre"):
                remove_weight_norm_safe(flow_layer.conv_pre)
            if hasattr(flow_layer, "conv_post"):
                remove_weight_norm_safe(flow_layer.conv_post)
        self.discriminator.remove_weight_norm()

    def generator_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for module in (
            self.text_encoder,
            self.flow,
            self.decoder,
            self.duration_predictor,
            self.posterior_encoder,
        ):
            params.extend(module.parameters())
        if self.embed_speaker is not None:
            params.extend(self.embed_speaker.parameters())
        return params

    def text_encoder_parameters(self) -> list[nn.Parameter]:
        return list(self.text_encoder.parameters())

    def non_text_encoder_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for module in (
            self.flow,
            self.decoder,
            self.duration_predictor,
            self.posterior_encoder,
        ):
            params.extend(module.parameters())
        if self.embed_speaker is not None:
            params.extend(self.embed_speaker.parameters())
        return params

    def discriminator_parameters(self) -> list[nn.Parameter]:
        return list(self.discriminator.parameters())

    def export_generator_model(self) -> Any:
        """Build a clean standalone `transformers.VitsModel` without mutating live training weights."""
        from transformers import VitsModel

        export_cfg = copy.deepcopy(self.config)
        export_model = VitsModel(export_cfg)

        def _align_state_dict_for_target(
            src_mod: nn.Module,
            target_mod: nn.Module,
        ) -> dict[str, torch.Tensor]:
            raw_src = {k: v.detach().cpu().clone() for k, v in src_mod.state_dict().items()}
            target_keys = set(target_mod.state_dict().keys())
            if set(raw_src.keys()) == target_keys:
                return raw_src

            aligned: dict[str, torch.Tensor] = {}
            for key in target_keys:
                if key in raw_src:
                    aligned[key] = raw_src[key]
                    continue
                if key.endswith(".weight"):
                    prefix = key[: -len("weight")]
                    g_key, v_key = f"{prefix}weight_g", f"{prefix}weight_v"
                    p0_key = f"{prefix}parametrizations.weight.original0"
                    p1_key = f"{prefix}parametrizations.weight.original1"
                    if g_key in raw_src and v_key in raw_src:
                        aligned[key] = torch._weight_norm(raw_src[v_key], raw_src[g_key], dim=0)
                        continue
                    if p0_key in raw_src and p1_key in raw_src:
                        aligned[key] = torch._weight_norm(raw_src[p1_key], raw_src[p0_key], dim=0)
                        continue
                elif key.endswith(".parametrizations.weight.original0"):
                    prefix = key[: -len("parametrizations.weight.original0")]
                    g_key = f"{prefix}weight_g"
                    if g_key in raw_src:
                        aligned[key] = raw_src[g_key]
                        continue
                elif key.endswith(".parametrizations.weight.original1"):
                    prefix = key[: -len("parametrizations.weight.original1")]
                    v_key = f"{prefix}weight_v"
                    if v_key in raw_src:
                        aligned[key] = raw_src[v_key]
                        continue
                elif key.endswith(".weight_g"):
                    prefix = key[: -len("weight_g")]
                    p0_key = f"{prefix}parametrizations.weight.original0"
                    if p0_key in raw_src:
                        aligned[key] = raw_src[p0_key]
                        continue
                elif key.endswith(".weight_v"):
                    prefix = key[: -len("weight_v")]
                    p1_key = f"{prefix}parametrizations.weight.original1"
                    if p1_key in raw_src:
                        aligned[key] = raw_src[p1_key]
                        continue
                raise KeyError(f"Cannot align state_dict key {key!r} from source keys.")
            return aligned

        for target_mod, src_mod in (
            (export_model.text_encoder, self.text_encoder),
            (export_model.decoder, self.decoder),
            (export_model.duration_predictor, self.duration_predictor),
            (export_model.posterior_encoder, self.posterior_encoder),
            (export_model.flow, self.flow),
        ):
            target_mod.load_state_dict(_align_state_dict_for_target(src_mod, target_mod), strict=True)

        if self.embed_speaker is not None and hasattr(export_model, "embed_speaker"):
            export_model.embed_speaker.load_state_dict(
                {k: v.detach().cpu().clone() for k, v in self.embed_speaker.state_dict().items()},
                strict=True,
            )
        export_model.eval()
        return export_model

    def save_generator_pretrained(
        self,
        save_dir: str | Path,
        tokenizer: Any | None = None,
    ) -> Path:
        """Export standalone HF `VitsModel` (+ `VitsTokenizer` if provided) to `save_dir`."""
        out_path = Path(save_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        export_model = self.export_generator_model()
        export_model.save_pretrained(out_path)
        if tokenizer is not None:
            tokenizer.save_pretrained(out_path)
        return out_path

    def _resolve_speaker_embeddings(
        self,
        speaker_id: torch.Tensor | int | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self.embed_speaker is None or speaker_id is None:
            return None
        if isinstance(speaker_id, int):
            spk = torch.full((batch_size,), speaker_id, device=device, dtype=torch.long)
        else:
            spk = speaker_id.to(device=device, dtype=torch.long).view(-1)
        return self.embed_speaker(spk).unsqueeze(-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        labels_attention_mask: torch.Tensor | None = None,
        speaker_id: torch.Tensor | int | None = None,
        monotonic_alignment_function: Callable[..., torch.Tensor] | None = None,
    ) -> VitsTrainingOutput:
        if labels is None:
            raise ValueError("`labels` (513-bin linear STFT spectrogram) is required for training forward.")

        if monotonic_alignment_function is None:
            monotonic_alignment_function = maximum_path

        device = input_ids.device
        batch_size = input_ids.shape[0]
        model_dtype = self.text_encoder.embed_tokens.weight.dtype

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        input_padding_mask = attention_mask.unsqueeze(-1).to(dtype=model_dtype)

        if labels_attention_mask is None:
            labels_attention_mask = torch.ones((batch_size, labels.shape[2]), device=device, dtype=torch.long)
        labels_padding_mask = labels_attention_mask.unsqueeze(1).to(dtype=model_dtype)

        speaker_embeddings = self._resolve_speaker_embeddings(speaker_id, batch_size=batch_size, device=device)

        text_encoder_output = self.text_encoder(
            input_ids=input_ids,
            padding_mask=input_padding_mask,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden_states = text_encoder_output.last_hidden_state.transpose(1, 2)
        input_padding_mask_t = input_padding_mask.transpose(1, 2)
        prior_means = text_encoder_output.prior_means
        prior_log_variances = text_encoder_output.prior_log_variances

        latents, posterior_means, posterior_log_variances = self.posterior_encoder(
            labels.to(dtype=model_dtype), labels_padding_mask, speaker_embeddings
        )
        prior_latents = self.flow(latents, labels_padding_mask, speaker_embeddings, reverse=False)

        prior_means_t = prior_means.transpose(1, 2)
        prior_log_variances_t = prior_log_variances.transpose(1, 2)

        with torch.no_grad():
            logs_p_fp32 = torch.clamp(prior_log_variances_t.float(), min=-20.0, max=20.0)
            m_p_fp32 = prior_means_t.float()
            z_p_fp32 = prior_latents.float()

            prior_variances = torch.exp(-2.0 * logs_p_fp32)
            neg_cent1 = torch.sum(-0.5 * math.log(2.0 * math.pi) - logs_p_fp32, dim=1, keepdim=True)
            neg_cent2 = torch.matmul(-0.5 * (z_p_fp32**2).transpose(1, 2), prior_variances)
            neg_cent3 = torch.matmul(z_p_fp32.transpose(1, 2), m_p_fp32 * prior_variances)
            neg_cent4 = torch.sum(-0.5 * (m_p_fp32**2) * prior_variances, dim=1, keepdim=True)

            neg_cent = neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4
            attn_mask = torch.unsqueeze(input_padding_mask_t, 2) * torch.unsqueeze(labels_padding_mask, -1)
            attn = monotonic_alignment_function(neg_cent, attn_mask.squeeze(1)).unsqueeze(1).detach()

        durations = attn.sum(2)  # (B, 1, T_text)

        # Compute stochastic duration predictor flow in float32 to avoid FP16 rational-spline NaNs.
        amp_device = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=amp_device, enabled=False):
            h_fp32 = hidden_states.float()
            mask_fp32 = input_padding_mask_t.float()
            spk_fp32 = speaker_embeddings.float() if speaker_embeddings is not None else None
            denom = torch.clamp_min(torch.sum(mask_fp32), 1.0)
            if getattr(self.config, "use_stochastic_duration_prediction", True):
                dur_nll = _stochastic_duration_nll(
                    self.duration_predictor,
                    h_fp32,
                    mask_fp32,
                    spk_fp32,
                    durations.float(),
                )
                loss_duration = torch.sum(dur_nll) / denom
            else:
                log_duration_target = torch.log(durations.float() + 1e-6) * mask_fp32
                pred_log_duration = self.duration_predictor(h_fp32, mask_fp32, spk_fp32)
                loss_duration = torch.sum(((pred_log_duration - log_duration_target) ** 2) * mask_fp32) / denom

        attn_sq = attn.squeeze(1).to(dtype=prior_means.dtype)
        expanded_prior_means = torch.matmul(attn_sq, prior_means).transpose(1, 2)
        expanded_prior_log_variances = torch.matmul(attn_sq, prior_log_variances).transpose(1, 2)

        label_lengths = labels_attention_mask.sum(dim=1).long()
        latents_slice, ids_slice = rand_slice_segments(
            latents,
            sample_lengths=label_lengths,
            segment_size=self.latent_segment_size,
        )
        waveform = self.decoder(latents_slice, speaker_embeddings)

        return VitsTrainingOutput(
            waveform=waveform,
            loss_duration=loss_duration,
            attn=attn,
            ids_slice=ids_slice,
            input_padding_mask=input_padding_mask_t,
            labels_padding_mask=labels_padding_mask,
            latents=latents,
            prior_latents=prior_latents,
            prior_means=expanded_prior_means,
            prior_log_variances=expanded_prior_log_variances,
            posterior_means=posterior_means,
            posterior_log_variances=posterior_log_variances,
        )


def _resolve_manifest_audio_path(raw_path: str | Path, manifest_path: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    for base in (manifest_path.parent, manifest_path.parent.parent):
        joined = base / candidate
        if joined.is_file():
            return joined
    raise FileNotFoundError(f"Audio file {raw_path!r} referenced in {manifest_path} not found")


class VitsTrainingDataset(Dataset[dict[str, Any]]):
    """Lightweight PyTorch dataset reading `train.jsonl` / `val.jsonl` + 16 kHz WAVs directly."""

    def __init__(
        self,
        manifest_path: str | Path,
        tokenizer: Any,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        n_mel_channels: int = 80,
        f_min: float = 0.0,
        f_max: float = 8000.0,
        segment_size: int = 8192,
        max_duration_sec: float = 8.5,
        normalize_text: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {self.manifest_path}")

        self.tokenizer = tokenizer
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        self.n_mel_channels = int(n_mel_channels)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.segment_size = int(segment_size)
        self.max_samples = int(round(float(max_duration_sec) * self.sample_rate))
        self.normalize_text = bool(normalize_text)

        self.records: list[dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                item = json.loads(line)
                raw_audio = (
                    item.get("audio_path")
                    or item.get("wav_path")
                    or item.get("audio_filepath")
                    or item.get("path")
                )
                if not raw_audio:
                    raise ValueError(f"Missing audio path on line {line_num} of {self.manifest_path}")
                raw_text = item.get("normalized_text") or item.get("text") or ""
                if not isinstance(raw_text, str) or not raw_text.strip():
                    continue
                audio_path = _resolve_manifest_audio_path(raw_audio, self.manifest_path)
                self.records.append(
                    {
                        "audio_path": audio_path,
                        "text": raw_text.strip(),
                        "speaker_id": item.get("speaker_id"),
                    }
                )

        if not self.records:
            raise ValueError(f"No valid training records found in {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        audio, sr = sf.read(str(rec["audio_path"]), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        if sr != self.sample_rate:
            gcd = math.gcd(self.sample_rate, int(sr))
            audio = signal.resample_poly(audio, up=self.sample_rate // gcd, down=int(sr) // gcd).astype(
                np.float32, copy=False
            )

        if self.max_samples > 0 and audio.shape[0] > self.max_samples:
            audio = audio[: self.max_samples]

        # Ensure minimum length >= segment_size and aligned to hop_length for exact STFT frames
        min_samples = max(self.segment_size, self.hop_length * 2)
        if audio.shape[0] < min_samples:
            audio = np.pad(audio, (0, min_samples - audio.shape[0]), mode="constant")
        rem = audio.shape[0] % self.hop_length
        if rem != 0:
            audio = np.pad(audio, (0, self.hop_length - rem), mode="constant")

        text = rec["text"]
        if self.normalize_text:
            text = normalize_devanagari_text(text)

        tok = self.tokenizer(text, return_attention_mask=False)
        input_ids = list(tok["input_ids"])
        if not input_ids:
            pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
            input_ids = [int(pad_id)]

        wav_tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        with torch.no_grad():
            linear_spec = compute_linear_spectrogram(
                wav_tensor.unsqueeze(0),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
            ).squeeze(0)  # (513, T_frames)
            mel_spec = mel_spectrogram_torch(
                wav_tensor.unsqueeze(0),
                n_fft=self.n_fft,
                n_mel_channels=self.n_mel_channels,
                sampling_rate=self.sample_rate,
                hop_length=self.hop_length,
                win_length=self.win_length,
                f_min=self.f_min,
                f_max=self.f_max,
            ).squeeze(0)  # (80, T_frames)

        # Ensure T_frames >= len(input_ids) so monotonic alignment is always feasible
        num_frames = linear_spec.shape[1]
        if len(input_ids) > num_frames:
            input_ids = input_ids[:num_frames]

        out: dict[str, Any] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "waveform": wav_tensor,
            "labels": linear_spec,
            "mel_scaled_input_features": mel_spec,
        }
        if rec.get("speaker_id") is not None:
            out["speaker_id"] = int(rec["speaker_id"])
        return out


def vits_collate_fn(
    features: Sequence[dict[str, Any]],
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Collate variable-length tokenized text, waveforms, linear specs, and mel specs."""
    batch_size = len(features)
    max_text_len = max(int(f["input_ids"].shape[0]) for f in features)
    max_wav_len = max(int(f["waveform"].shape[0]) for f in features)
    max_spec_len = max(int(f["labels"].shape[1]) for f in features)
    n_spec_bins = int(features[0]["labels"].shape[0])
    n_mel_bins = int(features[0]["mel_scaled_input_features"].shape[0])

    input_ids = torch.full((batch_size, max_text_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_text_len), dtype=torch.long)
    waveform = torch.zeros((batch_size, max_wav_len), dtype=torch.float32)
    labels = torch.zeros((batch_size, n_spec_bins, max_spec_len), dtype=torch.float32)
    labels_attention_mask = torch.zeros((batch_size, max_spec_len), dtype=torch.long)
    mel_features = torch.zeros((batch_size, n_mel_bins, max_spec_len), dtype=torch.float32)

    has_speaker = all("speaker_id" in f and f["speaker_id"] is not None for f in features)
    speaker_ids = torch.zeros((batch_size,), dtype=torch.long) if has_speaker else None

    for i, feat in enumerate(features):
        t_len = int(feat["input_ids"].shape[0])
        w_len = int(feat["waveform"].shape[0])
        s_len = int(feat["labels"].shape[1])

        input_ids[i, :t_len] = feat["input_ids"]
        attention_mask[i, :t_len] = 1
        waveform[i, :w_len] = feat["waveform"]
        labels[i, :, :s_len] = feat["labels"]
        labels_attention_mask[i, :s_len] = 1
        mel_features[i, :, :s_len] = feat["mel_scaled_input_features"]
        if speaker_ids is not None:
            speaker_ids[i] = int(feat["speaker_id"])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "waveform": waveform,
        "labels": labels,
        "labels_attention_mask": labels_attention_mask,
        "mel_scaled_input_features": mel_features,
        "speaker_id": speaker_ids,
    }


__all__ = [
    "VitsModelForPreTraining",
    "VitsTrainingDataset",
    "VitsTrainingOutput",
    "rand_slice_segments",
    "slice_segments",
    "vits_collate_fn",
]
