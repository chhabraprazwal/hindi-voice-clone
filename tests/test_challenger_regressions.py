"""Gate 2 Challenger adversarial boundary & regression tests."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from hindi_voice_clone.text_norm import (
    normalize_devanagari_text,
    split_into_clauses,
    validate_vocab_coverage,
)


def test_sanskrit_vedic_clusters_and_nukta_nfc_nfd_vocab_coverage() -> None:
    """Complex Sanskrit/Vedic words, chandrabindu, ZWJ/ZWNJ, and NFC/NFD nuktas must yield zero <unk>."""
    sanskrit_samples = [
        "ऋषि",
        "गङ्गा",
        "शङ्कर",
        "क्षत्रिय",
        "ज्ञानी",
        "श्रवण",
        "ॐ",
        "सोऽहम्",
        "कोऽपि",
        "अन्तःकरण",
        "दुःख",
        "प्रातः",
        "वाङ्मय",
        "षट्कोण",
        "नृप",
        "पृथ्वी",
        "हृदय",
        "ब्रह्म",
        "तत्त्वमसि",
        "हँसी हंस चाँद चंचल आँख",
        "\ufeff“नमस्ते!” ‘शान्तिः’ — ‘योगः’ – ‘धर्मः’ 🚀✨",
        "अग्नि\u0951मीळे\u200c पुरो\u0952हितम्\u1cd0 श्री\u200dराम",
        "ॐ भूर्भुवः स्वः तत्सवितुर्वरेण्यं भर्गो देवस्य धीमहि।",
    ]
    for sample in sanskrit_samples:
        norm = normalize_devanagari_text(sample)
        assert len(norm) > 0, f"Empty normalization for {sample!r}"
        ok, unknown = validate_vocab_coverage(norm)
        assert ok and unknown == [], f"Unexpected <unk> {unknown} for {sample!r} -> {norm!r}"

    # Precomposed U+0958..U+095F and decomposed <base>+U+093C must normalize identically
    precomposed = "".join(chr(cp) for cp in range(0x0958, 0x0960))
    decomposed = "क\u093cख\u093cग\u093cज\u093cड\u093cढ\u093cफ\u093cय\u093c"
    norm_pre = normalize_devanagari_text(precomposed)
    norm_dec = normalize_devanagari_text(decomposed)
    assert norm_pre == norm_dec == decomposed
    assert validate_vocab_coverage(norm_pre) == (True, [])


def test_number_expansion_preserves_following_whitespace() -> None:
    """Regression: `_NUMBER_PATTERN` must not consume trailing whitespace when `%` is absent."""
    assert normalize_devanagari_text("108 श्लोक") == "एक सौ आठ श्लोक"
    assert normalize_devanagari_text("2 मिनट") == "दो मिनट"
    assert normalize_devanagari_text("1,00,000 रुपये") == "एक लाख रुपये"
    assert normalize_devanagari_text("1,00,00,000 रुपये") == "एक करोड़ रुपये"
    assert normalize_devanagari_text("१,०८,००० मंत्र") == "एक लाख आठ हज\u093cार मंत्र"
    assert normalize_devanagari_text("3.14 और 100%") == "तीन दशमलव एक चार और एक सौ प्रतिशत"

    clauses = split_into_clauses("यह संख्या 1,00,000 है, और 108 श्लोक हैं।")
    assert len(clauses) == 2
    assert clauses[0].text == "यह संख्या एक लाख है"
    assert clauses[1].text == "और एक सौ आठ श्लोक हैं"


def test_ungrouped_four_plus_digit_numbers_expand_completely() -> None:
    """Regression: ungrouped >=4-digit numbers must not be truncated to their first 3 digits."""
    cases = [
        ("0 और 100", "शून्य और एक सौ"),
        ("1000", "एक हज\u093cार"),
        ("1000 रुपये", "एक हज\u093cार रुपये"),
        ("2026 में", "दो हज\u093cार छब्बीस में"),
        ("RTX 3050", "रतक्स तीन हज\u093cार पचास"),
        ("५६७८९", "छप्पन हज\u093cार सात सौ नवासी"),
        ("1000000000", "एक शून्य शून्य शून्य शून्य शून्य शून्य शून्य शून्य शून्य"),
    ]
    for raw, expected in cases:
        norm = normalize_devanagari_text(raw)
        assert norm == expected, f"For {raw!r}: got {norm!r}, expected {expected!r}"
        ok, unknown = validate_vocab_coverage(norm)
        assert ok and unknown == []


def test_negative_numbers_expand_and_ranges_preserve_hyphen() -> None:
    """Regression: unary negative numbers expand with 'माइनस' while ranges keep '-'."""
    assert normalize_devanagari_text("-42 डिग्री") == "माइनस बयालीस डिग्री"
    assert normalize_devanagari_text("-3.14") == "माइनस तीन दशमलव एक चार"
    assert normalize_devanagari_text("10-20 दिन") == "दस-बीस दिन"


def test_lexicon_applied_once_without_double_expansion() -> None:
    """Regression: self-referential/multi-word lexicon entries must not expand twice."""
    lexicon = {"राम": "श्री राम", "ॐ": "ओम् नमः"}
    norm = normalize_devanagari_text("राम और ॐ", lexicon=lexicon)
    assert norm == "श्री राम और ओम् नमः"


def test_infer_voice_synthesizer_propagates_prosody_to_model_instance() -> None:
    """Regression: `transformers.VitsModel` reads `self.speaking_rate`, `self.noise_scale`,
    and `self.noise_scale_duration` from the model instance rather than `self.config`."""
    torch = pytest.importorskip("torch")
    from hindi_voice_clone.infer import VoiceSynthesizer

    class _FakeVitsConfig:
        speaking_rate = 1.0
        noise_scale = 0.667
        noise_scale_duration = 0.8
        sampling_rate = 16000

    class _FakeVitsModel:
        def __init__(self) -> None:
            self.config = _FakeVitsConfig()
            self.speaking_rate = 1.0
            self.noise_scale = 0.667
            self.noise_scale_duration = 0.8
            self.observed: tuple[float, float, float] | None = None

        def forward(self, input_ids, attention_mask=None):
            self.observed = (
                self.speaking_rate,
                self.noise_scale,
                self.noise_scale_duration,
            )
            return types.SimpleNamespace(waveform=torch.zeros(1, 1600, dtype=torch.float32))

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    class _FakeTokenizer:
        unk_token_id = 999

        def __call__(self, text: str, return_tensors: str = "pt"):
            ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    fake_model = _FakeVitsModel()
    synth = VoiceSynthesizer.__new__(VoiceSynthesizer)
    synth.model_dir = "fake"
    synth.device = torch.device("cpu")
    synth.fp16 = False
    synth.local_files_only = True
    synth.cache_dir = None
    synth.tokenizer = _FakeTokenizer()
    synth.model = fake_model
    synth.sample_rate = 16000
    synth._forward_params = {"input_ids", "attention_mask"}

    synth.synthesize_clause(
        "नमस्ते",
        speaking_rate=1.25,
        noise_scale=0.33,
        noise_scale_duration=0.45,
        seed=42,
    )
    assert fake_model.observed == pytest.approx((1.25, 0.33, 0.45))


def test_eval_metrics_cuda_dll_registration_handles_namespace_packages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: `nvidia.cublas.bin` / `nvidia.cudnn.bin` are PEP 420 namespace packages
    with `__file__ is None`, so `_register_windows_cuda_dlls()` must resolve `submodule_search_locations`."""
    pytest.importorskip("torch")
    from hindi_voice_clone import eval_metrics

    cudnn_bin = tmp_path / "nvidia" / "cudnn" / "bin"
    cublas_bin = tmp_path / "nvidia" / "cublas" / "bin"
    cudnn_bin.mkdir(parents=True)
    cublas_bin.mkdir(parents=True)

    monkeypatch.syspath_prepend(str(tmp_path))
    for name in list(sys.modules):
        if name == "nvidia" or name.startswith("nvidia."):
            monkeypatch.delitem(sys.modules, name, raising=False)

    added_dirs: list[str] = []
    monkeypatch.setattr(eval_metrics.os, "name", "nt")
    monkeypatch.setattr(
        eval_metrics.os,
        "add_dll_directory",
        lambda path_str: added_dirs.append(str(Path(path_str).resolve())),
        raising=False,
    )

    eval_metrics._register_windows_cuda_dlls()
    assert str(cudnn_bin.resolve()) in added_dirs
    assert str(cublas_bin.resolve()) in added_dirs
