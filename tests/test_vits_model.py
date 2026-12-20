"""Offline unit tests for M3 VITS alignment, discriminator, pretraining wrapper, and trainer."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from hindi_voice_clone.config import TrainConfig
from hindi_voice_clone.model.monotonic_align import maximum_path
from hindi_voice_clone.model.vits_discriminator import (
    MelSpectrogramLoss,
    VitsDiscriminator,
    compute_linear_spectrogram,
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
    load_mms_discriminator_weights,
    mel_spectrogram_torch,
)
from hindi_voice_clone.model.vits_trainer import run_gan_microbatches
from hindi_voice_clone.model.vits_training import (
    VitsModelForPreTraining,
    VitsTrainingDataset,
    vits_collate_fn,
)
from hindi_voice_clone.text_norm import MMS_HIN_ALLOWED_CHARS
from hindi_voice_clone.train import train_voice_model


def _brute_force_max_path_score(scores: np.ndarray, t_y: int, t_x: int) -> float:
    """Exact exhaustive search over valid monotonic paths for small (t_y, t_x)."""
    best = -1e18
    # Choose (t_x - 1) step-increase positions among (t_y - 1) transitions
    for steps in itertools.combinations(range(1, t_y), t_x - 1):
        xs = [0] * t_y
        cur = 0
        step_set = set(steps)
        for y in range(1, t_y):
            if y in step_set:
                cur += 1
            xs[y] = cur
        total = float(sum(scores[y, xs[y]] for y in range(t_y)))
        if total > best:
            best = total
    return best


def test_monotonic_align_numba_numpy_parity_and_boundaries() -> None:
    rng = np.random.default_rng(123)
    b, max_y, max_x = 4, 14, 7
    neg_cent = rng.normal(loc=-1.0, scale=2.0, size=(b, max_y, max_x)).astype(np.float32)

    t_ys = [14, 10, 5, 6]
    t_xs = [7, 4, 5, 1]  # includes diagonal (5==5) and single-token (t_x==1)
    mask = np.zeros((b, max_y, max_x), dtype=np.float32)
    for idx, (ty, tx) in enumerate(zip(t_ys, t_xs)):
        mask[idx, :ty, :tx] = 1.0

    neg_cent_t = torch.from_numpy(neg_cent.copy())
    mask_t = torch.from_numpy(mask.copy())

    path_numba = maximum_path(neg_cent_t, mask_t, use_numba=True)
    path_numpy = maximum_path(neg_cent_t, mask_t, use_numba=False)

    assert torch.equal(path_numba, path_numpy)
    assert path_numba.shape == (b, max_y, max_x)

    path_np = path_numba.numpy()
    for idx, (ty, tx) in enumerate(zip(t_ys, t_xs)):
        p = path_np[idx]
        # Masked padding must be strictly zero
        assert np.all(p[ty:, :] == 0)
        assert np.all(p[:, tx:] == 0)
        # Valid frames map to exactly one token
        assert np.all(p[:ty, :tx].sum(axis=1) == 1)
        # Every valid token receives >= 1 frame
        assert np.all(p[:ty, :tx].sum(axis=0) >= 1)
        # Path starts at (0, 0) and ends at (ty - 1, tx - 1)
        assert p[0, 0] == 1
        assert p[ty - 1, tx - 1] == 1
        # Monotonic non-decreasing token index
        chosen_x = np.argmax(p[:ty, :tx], axis=1)
        assert np.all(np.diff(chosen_x) >= 0)
        assert np.all(np.diff(chosen_x) <= 1)

        # Verify global DP optimality against exhaustive search
        if ty <= 10:
            dp_score = float(np.sum(neg_cent[idx, :ty, :tx] * p[:ty, :tx]))
            bf_score = _brute_force_max_path_score(neg_cent[idx, :ty, :tx], ty, tx)
            assert dp_score == pytest.approx(bf_score, abs=1e-4)


def test_linear_stft_and_mel_spectrogram_shapes_and_determinism() -> None:
    torch.manual_seed(7)
    wav = 0.25 * torch.randn(2, 8192, dtype=torch.float32)

    spec1 = compute_linear_spectrogram(wav, n_fft=1024, hop_length=256, win_length=1024)
    spec2 = compute_linear_spectrogram(wav, n_fft=1024, hop_length=256, win_length=1024)
    assert spec1.shape == (2, 513, 32)
    assert spec1.dtype == torch.float32
    assert torch.all(torch.isfinite(spec1))
    assert torch.all(spec1 >= 0.0)
    assert torch.allclose(spec1, spec2)

    mel1 = mel_spectrogram_torch(
        wav,
        n_fft=1024,
        n_mel_channels=80,
        sampling_rate=16000,
        hop_length=256,
        win_length=1024,
        f_min=0.0,
        f_max=8000.0,
    )
    assert mel1.shape == (2, 80, 32)
    assert mel1.dtype == torch.float32
    assert torch.all(torch.isfinite(mel1))

    mel_loss_fn = MelSpectrogramLoss()
    assert float(mel_loss_fn(wav, wav).item()) == pytest.approx(0.0, abs=1e-6)
    other = 0.25 * torch.randn(2, 8192, dtype=torch.float32)
    assert float(mel_loss_fn(wav, other).item()) > 0.0

    # Short waveform (< pad=384) should not crash reflect padding
    short_wav = torch.randn(1, 300, dtype=torch.float32)
    short_spec = compute_linear_spectrogram(short_wav, n_fft=1024, hop_length=256, win_length=1024)
    assert short_spec.shape[1] == 513


def _tiny_vits_config():
    from transformers import VitsConfig

    cfg = VitsConfig(
        vocab_size=73,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        window_size=2,
        ffn_dim=32,
        ffn_kernel_size=3,
        flow_size=16,
        spectrogram_bins=513,
        use_stochastic_duration_prediction=True,
        num_speakers=1,
        speaker_embedding_size=0,
        upsample_initial_channel=32,
        upsample_rates=[4, 4, 2, 2],  # prod = 64
        upsample_kernel_sizes=[8, 8, 4, 4],
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3]],
        depth_separable_channels=2,
        depth_separable_num_layers=2,
        duration_predictor_flow_bins=4,
        duration_predictor_num_flows=2,
        duration_predictor_filter_channels=16,
        prior_encoder_num_flows=2,
        prior_encoder_num_wavenet_layers=2,
        posterior_encoder_num_wavenet_layers=2,
        wavenet_kernel_size=3,
        sampling_rate=16000,
    )
    cfg.hop_length = 64
    cfg.segment_size = 1024  # 16 latent frames
    cfg.discriminator_periods = [2, 3]
    cfg.discriminator_period_channels = [1, 4, 8, 16]
    cfg.discriminator_scale_channels = [1, 4, 16, 64]
    return cfg


def test_vits_discriminator_forward_losses_and_conv_post_mapping(tmp_path: Path) -> None:
    cfg = _tiny_vits_config()
    disc = VitsDiscriminator(cfg)
    assert len(disc.discriminators) == 3  # 1 scale + 2 period

    real = torch.randn(2, 1, 1024)
    fake = torch.randn(2, 1, 1024)
    d_real, f_real = disc(real)
    d_fake, f_fake = disc(fake)
    assert len(d_real) == 3
    assert len(f_real) == 3

    l_d, l_r, l_f = discriminator_loss(d_real, d_fake)
    l_g, _ = generator_loss(d_fake)
    l_fm = feature_loss(f_real, f_fake)
    assert all(torch.isfinite(x) and x.item() >= 0.0 for x in (l_d, l_r, l_f, l_g, l_fm))

    # KL loss sanity
    z_p = torch.randn(2, 16, 16)
    logs_q = torch.zeros(2, 16, 16)
    m_p = torch.zeros(2, 16, 16)
    logs_p = torch.zeros(2, 16, 16)
    mask = torch.ones(2, 1, 16)
    assert torch.isfinite(kl_loss(z_p, logs_q, m_p, logs_p, mask))

    # Weight norm apply / remove idempotency + conv_post -> final_conv checkpoint mapping
    src_disc = VitsDiscriminator(cfg)
    src_disc.apply_weight_norm(use_parametrization=False)
    for param in src_disc.parameters():
        with torch.no_grad():
            param.uniform_(-0.2, 0.2)

    raw_ckpt_state = {
        f"module.{k.replace('final_conv', 'conv_post')}": v.clone()
        for k, v in src_disc.state_dict().items()
    }
    ckpt_path = tmp_path / "D_100000.pth"
    torch.save({"model": raw_ckpt_state, "iteration": 100000}, ckpt_path)

    dst_disc = VitsDiscriminator(cfg)
    missing, unexpected = load_mms_discriminator_weights(dst_disc, ckpt_path)
    assert missing == []
    assert unexpected == []

    # Verify loaded effective weights match src_disc after removing weight norm
    src_disc.remove_weight_norm()
    for (k_s, v_s), (k_d, v_d) in zip(src_disc.state_dict().items(), dst_disc.state_dict().items()):
        assert k_s == k_d
        assert torch.allclose(v_s, v_d, atol=1e-6)


def test_vits_pretraining_forward_two_phase_gan_and_export(tmp_path: Path) -> None:
    from transformers import VitsModel

    torch.manual_seed(42)
    cfg = _tiny_vits_config()
    pretrain = VitsModelForPreTraining(cfg, segment_size=1024)
    pretrain.apply_weight_norm()
    pretrain.train()

    batch_size = 2
    t_text = 10
    n_samples = 2048  # 32 frames at hop=64
    wav = 0.2 * torch.randn(batch_size, n_samples)
    linear_spec = compute_linear_spectrogram(wav, n_fft=256, hop_length=64, win_length=256)
    # Match spectrogram_bins=513 by computing standard 1024-FFT padded waveform or adjusting input:
    # Here test full 513-bin STFT with hop_length=64? Note 513 bins only needs n_fft=1024.
    wav_long = 0.2 * torch.randn(batch_size, 2048)
    linear_spec = compute_linear_spectrogram(wav_long, n_fft=1024, hop_length=64, win_length=1024)
    mel_spec = mel_spectrogram_torch(
        wav_long,
        n_fft=1024,
        n_mel_channels=80,
        sampling_rate=16000,
        hop_length=64,
        win_length=1024,
        f_min=0.0,
        f_max=8000.0,
    )
    t_spec = linear_spec.shape[-1]

    input_ids = torch.randint(1, cfg.vocab_size, (batch_size, t_text))
    attention_mask = torch.ones_like(input_ids)
    labels_mask = torch.ones((batch_size, t_spec), dtype=torch.long)

    outputs = pretrain(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=linear_spec,
        labels_attention_mask=labels_mask,
    )
    assert outputs.waveform.shape == (batch_size, 1, 1024)
    assert torch.isfinite(outputs.loss_duration)
    assert outputs.attn.shape == (batch_size, 1, t_spec, t_text)

    # Test two-phase GAN step (grad_accum=1 and grad_accum=2) with zero autograd errors
    train_cfg = TrainConfig(
        n_fft=1024,
        hop_length=64,
        win_length=1024,
        n_mel_channels=80,
        segment_size=1024,
        fp16=False,
    )
    opt_g = torch.optim.AdamW(pretrain.generator_parameters(), lr=1e-4)
    opt_d = torch.optim.AdamW(pretrain.discriminator_parameters(), lr=1e-4)
    scaler_g = torch.amp.GradScaler("cuda", enabled=False)
    scaler_d = torch.amp.GradScaler("cuda", enabled=False)

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "waveform": wav_long,
        "labels": linear_spec,
        "labels_attention_mask": labels_mask,
        "mel_scaled_input_features": mel_spec,
        "speaker_id": None,
    }
    m1 = run_gan_microbatches(
        model=pretrain,
        microbatches=[batch],
        opt_g=opt_g,
        opt_d=opt_d,
        scaler_g=scaler_g,
        scaler_d=scaler_d,
        trainable_g_params=pretrain.generator_parameters(),
        config=train_cfg,
        device=torch.device("cpu"),
        use_amp=False,
    )
    assert all(np.isfinite(v) for v in m1.values())
    assert all(p.requires_grad for p in pretrain.discriminator_parameters())

    m2 = run_gan_microbatches(
        model=pretrain,
        microbatches=[batch, batch],
        opt_g=opt_g,
        opt_d=opt_d,
        scaler_g=scaler_g,
        scaler_d=scaler_d,
        trainable_g_params=pretrain.generator_parameters(),
        config=train_cfg,
        device=torch.device("cpu"),
        use_amp=False,
    )
    assert all(np.isfinite(v) for v in m2.values())
    assert all(p.requires_grad for p in pretrain.discriminator_parameters())

    # Export clean HF VitsModel and verify reload + inference
    export_dir = tmp_path / "exported_vits"
    pretrain.save_generator_pretrained(export_dir)
    reloaded = VitsModel.from_pretrained(export_dir, local_files_only=True)
    reloaded.eval()
    with torch.no_grad():
        inf_out = reloaded(input_ids=input_ids, attention_mask=attention_mask)
    assert inf_out.waveform.ndim == 2
    assert inf_out.waveform.shape[0] == batch_size
    assert inf_out.waveform.shape[1] > 0


def _build_offline_tokenizer_and_base(base_dir: Path, cfg) -> None:
    from transformers import VitsModel, VitsTokenizer

    base_dir.mkdir(parents=True, exist_ok=True)
    ordered_chars = sorted(MMS_HIN_ALLOWED_CHARS)
    # Ensure index 0 is "फ" (matching MMS-HIN pad_token)
    if "फ" in ordered_chars:
        ordered_chars.remove("फ")
    ordered_chars = ["फ", *ordered_chars, "<unk>"]
    vocab = {ch: idx for idx, ch in enumerate(ordered_chars)}
    cfg.vocab_size = len(vocab)
    cfg.pad_token_id = 0

    vocab_file = base_dir / "vocab.json"
    vocab_file.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    tokenizer = VitsTokenizer(
        vocab_file=str(vocab_file),
        pad_token="फ",
        unk_token="<unk>",
        language="hin",
        add_blank=True,
        normalize=True,
        phonemize=False,
        is_uroman=False,
    )
    gen = VitsModel(cfg)
    disc = VitsDiscriminator(cfg)

    gen.save_pretrained(base_dir)
    tokenizer.save_pretrained(base_dir)
    torch.save(disc.state_dict(), base_dir / "discriminator.pt")


def test_vits_dataset_and_end_to_end_smoke_training_and_resume(tmp_path: Path) -> None:
    from transformers import VitsModel, VitsTokenizer

    cfg = _tiny_vits_config()
    base_dir = tmp_path / "base_train"
    _build_offline_tokenizer_and_base(base_dir, cfg)

    dataset_dir = tmp_path / "data"
    wavs_dir = dataset_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    sr = 16000
    t = np.linspace(0.0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
    texts = ["नमस्ते भारत", "सत्यमेव जयते", "शान्तिः ॐ", "धर्मक्षेत्रे"]

    train_lines = []
    val_lines = []
    for i, txt in enumerate(texts):
        wav_path = wavs_dir / f"clip_{i:04d}.wav"
        wave = (0.3 * np.sin(2.0 * np.pi * (220.0 + i * 40.0) * t)).astype(np.float32)
        sf.write(str(wav_path), wave, sr, subtype="PCM_16")
        rec = {"audio_path": f"wavs/clip_{i:04d}.wav", "text": txt}
        if i < 3:
            train_lines.append(json.dumps(rec, ensure_ascii=False))
        else:
            val_lines.append(json.dumps(rec, ensure_ascii=False))

    (dataset_dir / "train.jsonl").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (dataset_dir / "val.jsonl").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    # Verify VitsTrainingDataset + vits_collate_fn directly
    tokenizer = VitsTokenizer.from_pretrained(base_dir, local_files_only=True)
    ds = VitsTrainingDataset(
        manifest_path=dataset_dir / "train.jsonl",
        tokenizer=tokenizer,
        sample_rate=16000,
        n_fft=1024,
        hop_length=64,
        win_length=1024,
        n_mel_channels=80,
        segment_size=1024,
    )
    assert len(ds) == 3
    batch = vits_collate_fn([ds[0], ds[1]], pad_token_id=tokenizer.pad_token_id or 0)
    assert batch["labels"].shape[1] == 513
    assert batch["mel_scaled_input_features"].shape[1] == 80
    assert batch["waveform"].shape[0] == 2

    ckpt_dir = tmp_path / "checkpoints"
    train_cfg = TrainConfig(
        dataset_dir=dataset_dir,
        base_train_dir=base_dir,
        output_dir=ckpt_dir,
        sample_rate=16000,
        segment_size=1024,
        hop_length=64,
        n_fft=1024,
        win_length=1024,
        n_mel_channels=80,
        batch_size=2,
        gradient_accumulation_steps=1,
        fp16=False,
        epochs=2,
        max_steps=4,
        warmup_steps=2,
        save_every_epochs=1,
        eval_every_epochs=1,
        local_files_only=True,
    )
    metrics1 = train_voice_model(train_cfg)
    assert metrics1["global_steps"] >= 1
    assert metrics1["peak_gpu_total_vram_mb"] <= 4096.0
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "best" / "config.json").is_file()
    assert (ckpt_dir / "final" / "config.json").is_file()
    assert (ckpt_dir / "train_metrics.json").is_file()

    # Verify exported best/ loads via standard HF VitsModel + VitsTokenizer
    best_model = VitsModel.from_pretrained(ckpt_dir / "best", local_files_only=True)
    best_tok = VitsTokenizer.from_pretrained(ckpt_dir / "best", local_files_only=True)
    tok_inputs = best_tok("नमस्ते", return_tensors="pt")
    with torch.no_grad():
        gen_out = best_model(**tok_inputs)
    assert gen_out.waveform.shape[1] > 0

    # Resume from latest.pt for 1 more epoch
    resume_cfg = train_cfg.model_copy(
        update={
            "epochs": 4,
            "max_steps": 6,
            "resume": ckpt_dir / "latest.pt",
        }
    )
    metrics2 = train_voice_model(resume_cfg)
    assert metrics2["global_steps"] > metrics1["global_steps"]
