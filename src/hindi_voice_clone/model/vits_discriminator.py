"""HiFi-GAN Multi-Period & Multi-Scale Discriminator, VITS losses, and MMS-HIN converter."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from hindi_voice_clone.config import (
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_DISCRIMINATOR_FILENAME,
    DEFAULT_DISCRIMINATOR_REPO_ID,
)

DEFAULT_DISCRIMINATOR_PERIODS: tuple[int, ...] = (2, 3, 5, 7, 11)
DEFAULT_DISCRIMINATOR_PERIOD_CHANNELS: tuple[int, ...] = (1, 32, 128, 512, 1024)
DEFAULT_DISCRIMINATOR_SCALE_CHANNELS: tuple[int, ...] = (1, 16, 64, 256, 1024)
DEFAULT_DISCRIMINATOR_KERNEL_SIZE: int = 5
DEFAULT_DISCRIMINATOR_STRIDE: int = 3
DEFAULT_LEAKY_RELU_SLOPE: float = 0.1

_DISC_KEY_MAPPING: dict[str, str] = {
    "conv_post": "final_conv",
}

_MEL_BASIS_CACHE: dict[tuple[int, int, int, float, float, str, str], torch.Tensor] = {}
_HANN_WINDOW_CACHE: dict[tuple[int, str, str], torch.Tensor] = {}


def apply_weight_norm_safe(module: nn.Module, use_parametrization: bool = False) -> None:
    """Apply weight normalization idempotently on PyTorch >= 2.5 without breaking checkpoints."""
    if hasattr(module, "weight_g") or parametrize.is_parametrized(module, "weight"):
        return
    if use_parametrization and hasattr(nn.utils.parametrizations, "weight_norm"):
        nn.utils.parametrizations.weight_norm(module, name="weight")
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", UserWarning)
        nn.utils.weight_norm(module, name="weight")


def remove_weight_norm_safe(module: nn.Module) -> None:
    """Remove either legacy `weight_norm` or `parametrizations.weight_norm` safely."""
    if hasattr(module, "weight_g"):
        nn.utils.remove_weight_norm(module, name="weight")
    elif parametrize.is_parametrized(module, "weight"):
        parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)


class VitsHifiGanDiscriminatorScaleResidualBlock(nn.Module):
    """Multi-Scale Discriminator sub-block matching MMS / `ylacombe/finetune-hf-vits`."""

    def __init__(
        self,
        discriminator_scale_channels: Sequence[int] = DEFAULT_DISCRIMINATOR_SCALE_CHANNELS,
        leaky_relu_slope: float = DEFAULT_LEAKY_RELU_SLOPE,
    ) -> None:
        super().__init__()
        self.leaky_relu_slope = float(leaky_relu_slope)
        channels = list(discriminator_scale_channels)
        if len(channels) < 2:
            raise ValueError(f"Expected >= 2 scale channels, got {channels}")

        in_ch, out_ch = channels[0], channels[1]
        self.convs = nn.ModuleList([nn.Conv1d(in_ch, out_ch, 15, 1, padding=7)])

        groups = 4
        for c_in, c_out in zip(channels[1:-1], channels[2:]):
            self.convs.append(nn.Conv1d(c_in, c_out, 41, 4, groups=groups, padding=20))
            groups *= 4

        last_ch = channels[-1]
        self.convs.append(nn.Conv1d(last_ch, last_ch, 41, 4, groups=groups, padding=20))
        self.convs.append(nn.Conv1d(last_ch, last_ch, 5, 1, padding=2))
        self.final_conv = nn.Conv1d(last_ch, 1, 3, 1, padding=1)

    def apply_weight_norm(self, use_parametrization: bool = False) -> None:
        for layer in self.convs:
            apply_weight_norm_safe(layer, use_parametrization=use_parametrization)
        apply_weight_norm_safe(self.final_conv, use_parametrization=use_parametrization)

    def remove_weight_norm(self) -> None:
        for layer in self.convs:
            remove_weight_norm_safe(layer)
        remove_weight_norm_safe(self.final_conv)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fmap: list[torch.Tensor] = []
        for conv in self.convs:
            hidden_states = conv(hidden_states)
            hidden_states = F.leaky_relu(hidden_states, self.leaky_relu_slope)
            fmap.append(hidden_states)

        hidden_states = self.final_conv(hidden_states)
        fmap.append(hidden_states)
        hidden_states = torch.flatten(hidden_states, 1, -1)
        return hidden_states, fmap


class VitsHifiGanDiscriminatorPeriodResidualBlock(nn.Module):
    """Multi-Period Discriminator sub-block matching MMS / `ylacombe/finetune-hf-vits`."""

    def __init__(
        self,
        discriminator_period_channels: Sequence[int] = DEFAULT_DISCRIMINATOR_PERIOD_CHANNELS,
        period: int = 2,
        kernel_size: int = DEFAULT_DISCRIMINATOR_KERNEL_SIZE,
        stride: int = DEFAULT_DISCRIMINATOR_STRIDE,
        leaky_relu_slope: float = DEFAULT_LEAKY_RELU_SLOPE,
    ) -> None:
        super().__init__()
        self.leaky_relu_slope = float(leaky_relu_slope)
        self.period = int(period)
        channels = list(discriminator_period_channels)
        if len(channels) < 2:
            raise ValueError(f"Expected >= 2 period channels, got {channels}")

        self.convs = nn.ModuleList()
        pad = self.get_padding(kernel_size, 1)
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            self.convs.append(
                nn.Conv2d(
                    c_in,
                    c_out,
                    (kernel_size, 1),
                    (stride, 1),
                    padding=(pad, 0),
                )
            )

        last_ch = channels[-1]
        self.convs.append(nn.Conv2d(last_ch, last_ch, (kernel_size, 1), 1, padding=(pad, 0)))
        self.final_conv = nn.Conv2d(last_ch, 1, (3, 1), 1, padding=(1, 0))

    @staticmethod
    def get_padding(kernel_size: int, dilation: int = 1) -> int:
        return (kernel_size * dilation - dilation) // 2

    def apply_weight_norm(self, use_parametrization: bool = False) -> None:
        for layer in self.convs:
            apply_weight_norm_safe(layer, use_parametrization=use_parametrization)
        apply_weight_norm_safe(self.final_conv, use_parametrization=use_parametrization)

    def remove_weight_norm(self) -> None:
        for layer in self.convs:
            remove_weight_norm_safe(layer)
        remove_weight_norm_safe(self.final_conv)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fmap: list[torch.Tensor] = []
        batch_size, channels, length = hidden_states.shape
        if length % self.period != 0:
            n_pad = self.period - (length % self.period)
            pad_mode = "reflect" if length > n_pad else "constant"
            hidden_states = F.pad(hidden_states, (0, n_pad), mode=pad_mode)
            length = length + n_pad

        hidden_states = hidden_states.view(batch_size, channels, length // self.period, self.period)

        for conv in self.convs:
            hidden_states = conv(hidden_states)
            hidden_states = F.leaky_relu(hidden_states, self.leaky_relu_slope)
            fmap.append(hidden_states)

        hidden_states = self.final_conv(hidden_states)
        fmap.append(hidden_states)
        hidden_states = torch.flatten(hidden_states, 1, -1)
        return hidden_states, fmap


class VitsDiscriminator(nn.Module):
    """Combined Multi-Scale + Multi-Period HiFi-GAN Discriminator for VITS training."""

    def __init__(self, config: Any | None = None) -> None:
        super().__init__()
        scale_channels = getattr(
            config, "discriminator_scale_channels", DEFAULT_DISCRIMINATOR_SCALE_CHANNELS
        )
        period_channels = getattr(
            config, "discriminator_period_channels", DEFAULT_DISCRIMINATOR_PERIOD_CHANNELS
        )
        periods = getattr(config, "discriminator_periods", DEFAULT_DISCRIMINATOR_PERIODS)
        kernel_size = int(getattr(config, "discriminator_kernel_size", DEFAULT_DISCRIMINATOR_KERNEL_SIZE))
        stride = int(getattr(config, "discriminator_stride", DEFAULT_DISCRIMINATOR_STRIDE))
        leaky_relu_slope = float(getattr(config, "leaky_relu_slope", DEFAULT_LEAKY_RELU_SLOPE))

        self.discriminators = nn.ModuleList()
        if scale_channels is not None:
            self.discriminators.append(
                VitsHifiGanDiscriminatorScaleResidualBlock(
                    discriminator_scale_channels=scale_channels,
                    leaky_relu_slope=leaky_relu_slope,
                )
            )
        self.discriminators.extend(
            [
                VitsHifiGanDiscriminatorPeriodResidualBlock(
                    discriminator_period_channels=period_channels,
                    period=period,
                    kernel_size=kernel_size,
                    stride=stride,
                    leaky_relu_slope=leaky_relu_slope,
                )
                for period in periods
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        if hidden_states.ndim == 2:
            hidden_states = hidden_states.unsqueeze(1)
        fmaps: list[list[torch.Tensor]] = []
        outputs: list[torch.Tensor] = []
        for disc in self.discriminators:
            out, fmap = disc(hidden_states)
            outputs.append(out)
            fmaps.append(fmap)
        return outputs, fmaps

    def apply_weight_norm(self, use_parametrization: bool = False) -> None:
        for disc in self.discriminators:
            disc.apply_weight_norm(use_parametrization=use_parametrization)

    def remove_weight_norm(self) -> None:
        for disc in self.discriminators:
            disc.remove_weight_norm()


def discriminator_loss(
    disc_real_outputs: Sequence[torch.Tensor],
    disc_generated_outputs: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Least-squares GAN discriminator loss across all sub-discriminators."""
    loss = torch.zeros((), device=disc_real_outputs[0].device, dtype=torch.float32)
    real_losses = torch.zeros((), device=disc_real_outputs[0].device, dtype=torch.float32)
    generated_losses = torch.zeros((), device=disc_real_outputs[0].device, dtype=torch.float32)

    for disc_real, disc_gen in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1.0 - disc_real.float()) ** 2)
        g_loss = torch.mean(disc_gen.float() ** 2)
        loss = loss + r_loss + g_loss
        real_losses = real_losses + r_loss
        generated_losses = generated_losses + g_loss

    return loss, real_losses, generated_losses


def generator_loss(
    disc_outputs: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Least-squares GAN generator adversarial loss."""
    total_loss = torch.zeros((), device=disc_outputs[0].device, dtype=torch.float32)
    gen_losses: list[torch.Tensor] = []
    for disc_out in disc_outputs:
        loss = torch.mean((1.0 - disc_out.float()) ** 2)
        gen_losses.append(loss)
        total_loss = total_loss + loss
    return total_loss, gen_losses


def feature_loss(
    feature_maps_real: Sequence[Sequence[torch.Tensor]],
    feature_maps_generated: Sequence[Sequence[torch.Tensor]],
) -> torch.Tensor:
    """L1 feature matching loss across discriminator intermediate feature maps."""
    device = feature_maps_generated[0][0].device
    loss = torch.zeros((), device=device, dtype=torch.float32)
    for fmap_real, fmap_gen in zip(feature_maps_real, feature_maps_generated):
        for real, gen in zip(fmap_real, fmap_gen):
            loss = loss + torch.mean(torch.abs(real.detach().float() - gen.float()))
    return loss * 2.0


def kl_loss(
    prior_latents: torch.Tensor,
    posterior_log_variance: torch.Tensor,
    prior_means: torch.Tensor,
    prior_log_variance: torch.Tensor,
    labels_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked KL divergence loss computed in float32 for numerical stability."""
    z_p = prior_latents.float()
    logs_q = posterior_log_variance.float()
    m_p = prior_means.float()
    logs_p = prior_log_variance.float()
    mask = labels_mask.float()

    kl = logs_p - logs_q - 0.5
    kl = kl + 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * torch.clamp(logs_p, min=-20.0, max=20.0))
    kl = torch.sum(kl * mask)
    denom = torch.clamp_min(torch.sum(mask), 1.0)
    return kl / denom


def _slaney_mel_filter_bank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
) -> np.ndarray:
    """Build Slaney-normalized triangular mel filterbank matching `transformers.audio_utils`."""
    from transformers.audio_utils import mel_filter_bank

    return np.asarray(
        mel_filter_bank(
            num_frequency_bins=num_frequency_bins,
            num_mel_filters=num_mel_filters,
            min_frequency=min_frequency,
            max_frequency=max_frequency,
            sampling_rate=sampling_rate,
            norm="slaney",
            mel_scale="slaney",
        ),
        dtype=np.float32,
    )


def _get_hann_window(win_length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (int(win_length), str(device), str(dtype))
    win = _HANN_WINDOW_CACHE.get(key)
    if win is None or win.device != device or win.dtype != dtype:
        win = torch.hann_window(int(win_length), device=device, dtype=dtype)
        _HANN_WINDOW_CACHE[key] = win
    return win


def _get_mel_basis(
    n_fft: int,
    n_mel_channels: int,
    sampling_rate: int,
    f_min: float,
    f_max: float,
    device: torch.device,
) -> torch.Tensor:
    key = (
        int(n_fft),
        int(n_mel_channels),
        int(sampling_rate),
        float(f_min),
        float(f_max),
        str(device),
        "float32",
    )
    basis = _MEL_BASIS_CACHE.get(key)
    if basis is None or basis.device != device:
        fb = _slaney_mel_filter_bank(
            num_frequency_bins=1 + int(n_fft) // 2,
            num_mel_filters=int(n_mel_channels),
            min_frequency=float(f_min),
            max_frequency=float(f_max),
            sampling_rate=int(sampling_rate),
        )
        # fb shape: (n_freq, n_mel) -> transpose to (n_mel, n_freq)
        basis = torch.from_numpy(fb.T.copy()).to(device=device, dtype=torch.float32)
        _MEL_BASIS_CACHE[key] = basis
    return basis


def compute_linear_spectrogram(
    waveform: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
) -> torch.Tensor:
    """Compute float32 513-bin linear STFT magnitude spectrogram matching VITS posterior encoder."""
    if waveform.ndim == 3 and waveform.shape[1] == 1:
        waveform = waveform.squeeze(1)
    elif waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2:
        raise ValueError(f"Expected 1D/2D/3D(B,1,T) waveform, got shape {tuple(waveform.shape)}")

    wav_fp32 = waveform.float()
    pad = (int(n_fft) - int(hop_length)) // 2
    if pad > 0:
        if wav_fp32.shape[-1] > pad:
            wav_fp32 = F.pad(wav_fp32, (pad, pad), mode="reflect")
        else:
            wav_fp32 = F.pad(wav_fp32, (pad, pad), mode="constant")

    window = _get_hann_window(int(win_length), wav_fp32.device, torch.float32)
    stft_complex = torch.stft(
        wav_fp32,
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        win_length=int(win_length),
        window=window,
        center=False,
        onesided=True,
        return_complex=True,
    )
    magnitudes = torch.sqrt(stft_complex.real.pow(2) + stft_complex.imag.pow(2) + 1e-6)
    return magnitudes


def mel_spectrogram_torch(
    waveform: torch.Tensor,
    n_fft: int = 1024,
    n_mel_channels: int = 80,
    sampling_rate: int = 16000,
    hop_length: int = 256,
    win_length: int = 1024,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> torch.Tensor:
    """Compute float32 80-bin log-mel spectrogram matching VITS training loss."""
    magnitudes = compute_linear_spectrogram(
        waveform=waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
    )
    mel_basis = _get_mel_basis(
        n_fft=n_fft,
        n_mel_channels=n_mel_channels,
        sampling_rate=sampling_rate,
        f_min=f_min,
        f_max=f_max,
        device=magnitudes.device,
    )
    mel = torch.matmul(mel_basis, magnitudes)
    return torch.log(torch.clamp(mel, min=1e-5))


class MelSpectrogramLoss(nn.Module):
    """L1 reconstruction loss in 80-bin log-mel domain (computed in float32)."""

    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        n_mel_channels: int = 80,
        sampling_rate: int = 16000,
        f_min: float = 0.0,
        f_max: float = 8000.0,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        self.n_mel_channels = int(n_mel_channels)
        self.sampling_rate = int(sampling_rate)
        self.f_min = float(f_min)
        self.f_max = float(f_max)

    def mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        return mel_spectrogram_torch(
            waveform=waveform,
            n_fft=self.n_fft,
            n_mel_channels=self.n_mel_channels,
            sampling_rate=self.sampling_rate,
            hop_length=self.hop_length,
            win_length=self.win_length,
            f_min=self.f_min,
            f_max=self.f_max,
        )

    def forward(
        self,
        y_real: torch.Tensor,
        y_generated: torch.Tensor,
        mel_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mel_target is None:
            mel_target = self.mel_spectrogram(y_real)
        mel_gen = self.mel_spectrogram(y_generated)
        min_frames = min(mel_target.shape[-1], mel_gen.shape[-1])
        return F.l1_loss(mel_gen[..., :min_frames].float(), mel_target[..., :min_frames].float())


def map_mms_discriminator_state_dict(raw_state_dict: dict[str, Any]) -> dict[str, Any]:
    """Map original MMS `D_100000.pth` state_dict keys (`conv_post -> final_conv`)."""
    mapped: dict[str, Any] = {}
    for k, v in raw_state_dict.items():
        new_k = k
        if new_k.startswith("module."):
            new_k = new_k[len("module.") :]
        for old_name, new_name in _DISC_KEY_MAPPING.items():
            new_k = new_k.replace(old_name, new_name)
        mapped[new_k] = v
    return mapped


def load_mms_discriminator_weights(
    discriminator: VitsDiscriminator,
    checkpoint_path: str | Path,
) -> tuple[list[str], list[str]]:
    """Load `D_100000.pth` weights into `VitsDiscriminator` via PyTorch 2.6 safe loading."""
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint and isinstance(checkpoint["model"], dict):
        raw_state = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        raw_state = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        raw_state = checkpoint
    else:
        raise ValueError(f"Unsupported discriminator checkpoint structure in {checkpoint_path}")

    mapped_state = map_mms_discriminator_state_dict(raw_state)

    discriminator.apply_weight_norm(use_parametrization=False)
    incompatible = discriminator.load_state_dict(mapped_state, strict=False)
    discriminator.remove_weight_norm()

    missing = [k for k in incompatible.missing_keys if not k.endswith(".attn.bias")]
    unexpected = [k for k in incompatible.unexpected_keys if not k.endswith(".attn.bias")]
    return missing, unexpected


def _is_prepared_base_dir(output_dir: Path) -> bool:
    if not (output_dir / "config.json").is_file():
        return False
    if not (output_dir / "discriminator.pt").is_file():
        return False
    has_weights = (output_dir / "model.safetensors").is_file() or (output_dir / "pytorch_model.bin").is_file()
    has_vocab = (output_dir / "vocab.json").is_file()
    return has_weights and has_vocab


def prepare_base_training_checkpoint(
    base_model_id: str = DEFAULT_BASE_MODEL_ID,
    discriminator_repo_id: str = DEFAULT_DISCRIMINATOR_REPO_ID,
    discriminator_filename: str = DEFAULT_DISCRIMINATOR_FILENAME,
    output_dir: str | Path = Path("artifacts/base_vits_hin_train"),
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Prepare and save local `VitsModel` + converted `VitsDiscriminator` training checkpoint."""
    out_path = Path(output_dir)
    if not overwrite and _is_prepared_base_dir(out_path):
        return out_path

    from huggingface_hub import hf_hub_download
    from transformers import VitsConfig, VitsModel, VitsTokenizer

    cache_str = str(cache_dir) if cache_dir is not None else None
    config = VitsConfig.from_pretrained(
        base_model_id,
        local_files_only=local_files_only,
        cache_dir=cache_str,
    )
    generator = VitsModel.from_pretrained(
        base_model_id,
        config=config,
        local_files_only=local_files_only,
        cache_dir=cache_str,
    )
    tokenizer = VitsTokenizer.from_pretrained(
        base_model_id,
        local_files_only=local_files_only,
        cache_dir=cache_str,
    )

    disc_ckpt_path = hf_hub_download(
        repo_id=discriminator_repo_id,
        filename=discriminator_filename,
        local_files_only=local_files_only,
        cache_dir=cache_str,
    )

    discriminator = VitsDiscriminator(config)
    missing, unexpected = load_mms_discriminator_weights(discriminator, disc_ckpt_path)
    if missing or unexpected:
        raise ValueError(
            f"Discriminator weight mismatch for {disc_ckpt_path}: "
            f"missing={missing}, unexpected={unexpected}"
        )

    out_path.mkdir(parents=True, exist_ok=True)
    generator.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    torch.save(discriminator.state_dict(), out_path / "discriminator.pt")
    (out_path / "base_checkpoint_meta.json").write_text(
        json.dumps(
            {
                "base_model_id": base_model_id,
                "discriminator_repo_id": discriminator_repo_id,
                "discriminator_filename": discriminator_filename,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


__all__ = [
    "DEFAULT_DISCRIMINATOR_KERNEL_SIZE",
    "DEFAULT_DISCRIMINATOR_PERIODS",
    "DEFAULT_DISCRIMINATOR_PERIOD_CHANNELS",
    "DEFAULT_DISCRIMINATOR_SCALE_CHANNELS",
    "DEFAULT_DISCRIMINATOR_STRIDE",
    "DEFAULT_LEAKY_RELU_SLOPE",
    "MelSpectrogramLoss",
    "VitsDiscriminator",
    "VitsHifiGanDiscriminatorPeriodResidualBlock",
    "VitsHifiGanDiscriminatorScaleResidualBlock",
    "apply_weight_norm_safe",
    "compute_linear_spectrogram",
    "discriminator_loss",
    "feature_loss",
    "generator_loss",
    "kl_loss",
    "load_mms_discriminator_weights",
    "map_mms_discriminator_state_dict",
    "mel_spectrogram_torch",
    "prepare_base_training_checkpoint",
    "remove_weight_norm_safe",
]
