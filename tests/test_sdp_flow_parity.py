"""Regression tests for VITS stochastic duration predictor flow-flip parity."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import VitsConfig, VitsModel
from transformers.models.vits.modeling_vits import VitsStochasticDurationPredictor

from hindi_voice_clone.model.vits_training import (
    VitsModelForPreTraining,
    _stochastic_duration_nll,
)

BASE_MODEL_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "base_vits_hin_train"


def _make_synthetic_sdp(
    seed: int = 42,
    *,
    ea_translate: tuple[float, float] = (0.75, -1.35),
    ea_log_scale: tuple[float, float] = (0.40, -0.55),
    post_ea_translate: tuple[float, float] = (-0.65, 1.20),
    post_ea_log_scale: tuple[float, float] = (-0.30, 0.50),
) -> VitsStochasticDurationPredictor:
    torch.manual_seed(seed)
    config = VitsConfig(
        hidden_size=32,
        duration_predictor_num_flows=4,
        duration_predictor_filter_channels=32,
        duration_predictor_kernel_size=3,
        duration_predictor_dropout=0.0,
    )
    dp = VitsStochasticDurationPredictor(config)
    dp.eval()
    with torch.no_grad():
        dp.flows[0].translate.copy_(torch.tensor(ea_translate).view_as(dp.flows[0].translate))
        dp.flows[0].log_scale.copy_(torch.tensor(ea_log_scale).view_as(dp.flows[0].log_scale))
        dp.post_flows[0].translate.copy_(torch.tensor(post_ea_translate).view_as(dp.post_flows[0].translate))
        dp.post_flows[0].log_scale.copy_(torch.tensor(post_ea_log_scale).view_as(dp.post_flows[0].log_scale))
    return dp


def _run_flows_forward(
    dp: VitsStochasticDurationPredictor,
    latents: torch.Tensor,
    padding_mask: torch.Tensor,
    h: torch.Tensor,
    *,
    flip_index_zero: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    log_det_sum: torch.Tensor | float = 0.0
    for i, flow in enumerate(dp.flows):
        latents, log_det = flow(latents, padding_mask, global_conditioning=h)
        if i > 0 or flip_index_zero:
            latents = torch.flip(latents, [1])
        log_det_sum = log_det_sum + log_det
    return latents, torch.as_tensor(log_det_sum)


def _run_flows_inverse_stock(
    dp: VitsStochasticDurationPredictor,
    latents: torch.Tensor,
    padding_mask: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """Stock `transformers` `reverse=True` flow inversion (`flows[:-2] + [flows[-1]]`)."""
    flows = list(reversed(dp.flows))
    flows = flows[:-2] + [flows[-1]]
    for flow in flows:
        latents = torch.flip(latents, [1])
        latents, _ = flow(latents, padding_mask, global_conditioning=h, reverse=True)
    return latents


def _run_flows_inverse_full(
    dp: VitsStochasticDurationPredictor,
    latents: torch.Tensor,
    padding_mask: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """Full inverse of fixed `dp.flows`: flip before each `ConvFlow⁻¹`, no flip before `EA⁻¹`."""
    for i in range(len(dp.flows) - 1, -1, -1):
        if i > 0:
            latents = torch.flip(latents, [1])
        latents, _ = dp.flows[i](latents, padding_mask, global_conditioning=h, reverse=True)
    return latents


def _run_post_flows_ref(
    dp: VitsStochasticDurationPredictor,
    latents: torch.Tensor,
    padding_mask: torch.Tensor,
    g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference `jaywalnut310/vits` chain: EA -> CF0 -> Flip -> CF1 -> Flip -> CF2 -> Flip -> CF3 -> Flip."""
    log_det_sum: torch.Tensor | float = 0.0
    latents, log_det = dp.post_flows[0](latents, padding_mask, global_conditioning=g)
    log_det_sum = log_det_sum + log_det
    for flow in dp.post_flows[1:]:
        latents, log_det = flow(latents, padding_mask, global_conditioning=g)
        latents = torch.flip(latents, [1])
        log_det_sum = log_det_sum + log_det
    return latents, torch.as_tensor(log_det_sum)


def _nll_variant(
    dp: VitsStochasticDurationPredictor,
    inputs: torch.Tensor,
    padding_mask: torch.Tensor,
    global_conditioning: torch.Tensor | None,
    durations: torch.Tensor,
    *,
    flip_index_zero: bool,
    skip_cf0: bool,
) -> torch.Tensor:
    """Compute duration NLL under a selectable flow/flip configuration."""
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
        if i > 0 or flip_index_zero:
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
    flows = [dp.flows[0], *dp.flows[2:]] if skip_cf0 else list(dp.flows)
    for i, flow in enumerate(flows):
        latents, log_det = flow(latents, padding_mask, global_conditioning=h)
        if i > 0 or flip_index_zero:
            latents = torch.flip(latents, [1])
        log_det_sum = log_det_sum + log_det

    nll = torch.sum(0.5 * (math.log(2.0 * math.pi) + (latents**2)) * padding_mask, [1, 2]) - log_det_sum
    return nll + logq


@pytest.mark.skipif(not BASE_MODEL_DIR.exists(), reason="local artifacts/base_vits_hin_train not present")
def test_pretrained_reverse_true_bit_exact() -> None:
    """Check 1: project duration_predictor reverse=True is bit-exact with stock transformers."""
    stock_model = VitsModel.from_pretrained(str(BASE_MODEL_DIR)).eval()
    proj_model = VitsModelForPreTraining.from_base_train_dir(BASE_MODEL_DIR).eval()

    torch.manual_seed(123)
    inputs = torch.randn(2, stock_model.config.hidden_size, 16)
    padding_mask = torch.ones(2, 1, 16)
    padding_mask[1, :, 12:] = 0.0

    with torch.no_grad():
        torch.manual_seed(999)
        stock_out = stock_model.duration_predictor(
            inputs, padding_mask, global_conditioning=None, reverse=True, noise_scale=0.8
        )
        torch.manual_seed(999)
        proj_out = proj_model.duration_predictor(
            inputs, padding_mask, global_conditioning=None, reverse=True, noise_scale=0.8
        )

    max_abs_diff = (proj_out - stock_out).abs().max().item()
    assert max_abs_diff == 0.0


def test_flows_z0_round_trip_invertibility_synthetic() -> None:
    """Check 2 (synthetic): asymmetric EA round-trip matches stock reverse=True for z0 and full inverse for [z0, z1]."""
    dp = _make_synthetic_sdp()
    torch.manual_seed(7)
    x = torch.randn(2, 2, 14)
    mask = torch.ones(2, 1, 14)
    mask[1, :, 10:] = 0.0
    h = torch.randn(2, dp.conv_proj.out_channels, 14)

    with torch.no_grad():
        z_fixed, _ = _run_flows_forward(dp, x * mask, mask, h * mask, flip_index_zero=False)
        x_rec_stock = _run_flows_inverse_stock(dp, z_fixed, mask, h * mask)
        x_rec_full = _run_flows_inverse_full(dp, z_fixed, mask, h * mask)

        z0_err_stock = ((x * mask)[:, 0:1, :] - x_rec_stock[:, 0:1, :]).abs().max().item()
        both_err_full = (x * mask - x_rec_full).abs().max().item()

        assert z0_err_stock < 1e-4, f"Expected z0 error < 1e-4, got {z0_err_stock}"
        assert both_err_full < 1e-4, f"Expected full [z0, z1] error < 1e-4, got {both_err_full}"

        # Confirm the old HF bug (flip after EA at index 0) fails invertibility badly.
        z_buggy, _ = _run_flows_forward(dp, x * mask, mask, h * mask, flip_index_zero=True)
        x_rec_buggy = _run_flows_inverse_stock(dp, z_buggy, mask, h * mask)
        z0_err_buggy = ((x * mask)[:, 0:1, :] - x_rec_buggy[:, 0:1, :]).abs().max().item()
        assert z0_err_buggy > 0.1


@pytest.mark.skipif(not BASE_MODEL_DIR.exists(), reason="local artifacts/base_vits_hin_train not present")
def test_flows_z0_round_trip_invertibility_pretrained() -> None:
    """Check 2 (pretrained): facebook/mms-tts-hin SDP round-trip matches stock reverse=True for z0 and full inverse for [z0, z1]."""
    dp = VitsModel.from_pretrained(str(BASE_MODEL_DIR)).duration_predictor.eval()
    torch.manual_seed(11)
    x = torch.randn(2, 2, 16)
    mask = torch.ones(2, 1, 16)
    mask[1, :, 12:] = 0.0
    h = torch.randn(2, dp.conv_proj.out_channels, 16)

    with torch.no_grad():
        z_fixed, _ = _run_flows_forward(dp, x * mask, mask, h * mask, flip_index_zero=False)
        x_rec_stock = _run_flows_inverse_stock(dp, z_fixed, mask, h * mask)
        x_rec_full = _run_flows_inverse_full(dp, z_fixed, mask, h * mask)

        z0_err_stock = ((x * mask)[:, 0:1, :] - x_rec_stock[:, 0:1, :]).abs().max().item()
        both_err_full = (x * mask - x_rec_full).abs().max().item()

        assert z0_err_stock < 1e-4, f"Expected z0 error < 1e-4, got {z0_err_stock}"
        assert both_err_full < 1e-4, f"Expected full [z0, z1] error < 1e-4, got {both_err_full}"


def test_post_flows_parity_synthetic() -> None:
    """Check 3 (synthetic): post_flows loop (flip only i > 0) matches reference jaywalnut310/vits chain exactly."""
    dp = _make_synthetic_sdp()
    torch.manual_seed(19)
    z0 = torch.randn(2, 2, 14)
    mask = torch.ones(2, 1, 14)
    mask[1, :, 10:] = 0.0
    g = torch.randn(2, dp.conv_proj.out_channels, 14) * mask

    with torch.no_grad():
        z_ref, log_det_ref = _run_post_flows_ref(dp, z0 * mask, mask, g)
        z_fixed = z0 * mask
        log_det_fixed: torch.Tensor | float = 0.0
        for i, flow in enumerate(dp.post_flows):
            z_fixed, log_det = flow(z_fixed, mask, global_conditioning=g)
            if i > 0:
                z_fixed = torch.flip(z_fixed, [1])
            log_det_fixed = log_det_fixed + log_det

        assert (z_fixed - z_ref).abs().max().item() == 0.0
        assert (torch.as_tensor(log_det_fixed) - log_det_ref).abs().max().item() == 0.0


@pytest.mark.skipif(not BASE_MODEL_DIR.exists(), reason="local artifacts/base_vits_hin_train not present")
def test_post_flows_step0_loss_comparison_pretrained() -> None:
    """Check 3 (pretrained): fixed _stochastic_duration_nll matches variant (c) and orders fixed < Case B < buggy HF."""
    dp = VitsModel.from_pretrained(str(BASE_MODEL_DIR)).duration_predictor.eval()
    torch.manual_seed(777)
    batch, seq_len = 2, 16
    inputs = torch.randn(batch, dp.conv_pre.in_channels, seq_len)
    mask = torch.ones(batch, 1, seq_len)
    durations = torch.randint(3, 12, (batch, 1, seq_len)).float() * mask
    n_tokens = mask.sum()

    with torch.no_grad():
        torch.manual_seed(777)
        loss_hf_direct = (
            dp(inputs, mask, durations=durations, global_conditioning=None, reverse=False).sum() / n_tokens
        ).item()

        torch.manual_seed(777)
        loss_buggy = (
            _nll_variant(dp, inputs, mask, None, durations, flip_index_zero=True, skip_cf0=False).sum() / n_tokens
        ).item()

        torch.manual_seed(777)
        loss_case_b = (
            _nll_variant(dp, inputs, mask, None, durations, flip_index_zero=True, skip_cf0=True).sum() / n_tokens
        ).item()

        torch.manual_seed(777)
        loss_fixed_ref = (
            _nll_variant(dp, inputs, mask, None, durations, flip_index_zero=False, skip_cf0=False).sum() / n_tokens
        ).item()

        torch.manual_seed(777)
        loss_fixed_fn = (
            _stochastic_duration_nll(dp, inputs, mask, None, durations).sum() / n_tokens
        ).item()

    assert abs(loss_hf_direct - loss_buggy) < 1e-5
    assert abs(loss_fixed_fn - loss_fixed_ref) < 1e-6
    assert loss_fixed_fn < loss_case_b < loss_buggy


def test_duration_predictor_gradients_and_convergence() -> None:
    """Check 4: 40 AdamW steps flow finite non-zero grads to all flows[0..4] & post_flows[0..4] and converge cleanly."""
    dp = _make_synthetic_sdp(seed=42)
    dp.train()
    optimizer = torch.optim.AdamW(dp.parameters(), lr=3e-3)

    torch.manual_seed(101)
    batch, seq_len = 8, 12
    inputs = torch.randn(batch, dp.conv_pre.in_channels, seq_len)
    mask = torch.ones(batch, 1, seq_len)
    durations = torch.randint(6, 11, (batch, 1, seq_len)).float()
    target_mean = float((durations - 0.5).mean().item())

    with torch.no_grad():
        dp.eval()
        torch.manual_seed(55)
        init_log_dur = dp(inputs, mask, global_conditioning=None, reverse=True, noise_scale=0.667)
        init_mean = torch.exp(init_log_dur).mean().item()
        dp.train()

    step0_loss = 0.0
    final_loss = 0.0
    for step in range(40):
        optimizer.zero_grad()
        loss = _stochastic_duration_nll(dp, inputs, mask, None, durations).sum() / mask.sum()
        loss.backward()
        if step == 0:
            step0_loss = loss.item()
            for idx, flow in enumerate(dp.flows):
                grads = [p.grad for p in flow.parameters() if p.grad is not None]
                assert grads, f"flows[{idx}] received no gradients"
                norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads)).item()
                assert math.isfinite(norm) and norm > 0.0, f"flows[{idx}] invalid grad norm: {norm}"
            for idx, flow in enumerate(dp.post_flows):
                grads = [p.grad for p in flow.parameters() if p.grad is not None]
                assert grads, f"post_flows[{idx}] received no gradients"
                norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads)).item()
                assert math.isfinite(norm) and norm > 0.0, f"post_flows[{idx}] invalid grad norm: {norm}"
        if step == 39:
            final_loss = loss.item()
        torch.nn.utils.clip_grad_norm_(dp.parameters(), 5.0)
        optimizer.step()

    with torch.no_grad():
        dp.eval()
        torch.manual_seed(55)
        final_log_dur = dp(inputs, mask, global_conditioning=None, reverse=True, noise_scale=0.667)
        final_dur = torch.exp(final_log_dur)
        final_mean = final_dur.mean().item()
        final_min = final_dur.min().item()

    assert final_loss < step0_loss
    assert abs(final_mean - target_mean) < abs(init_mean - target_mean)
    assert final_min > 1.0, f"Predicted durations collapsed: min={final_min}"
