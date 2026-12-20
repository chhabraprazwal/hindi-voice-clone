"""Offline unit and integration tests for M4 (`infer`, `shorts`, `eval_metrics`, `cli`)."""

from __future__ import annotations

import json
import logging
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from hindi_voice_clone import eval_metrics, infer, shorts, vram_guard
from hindi_voice_clone.audio_utils import TARGET_PEAK_LINEAR, save_wav
from hindi_voice_clone.cli import app
from hindi_voice_clone.config import EvalConfig, InferConfig, ShortsConfig
from hindi_voice_clone.eval_metrics import (
    compute_cer_wer,
    normalize_for_strict_eval,
    normalize_for_tolerant_eval,
    run_evaluation,
)
from hindi_voice_clone.infer import synthesize_text, synthesize_to_file
from hindi_voice_clone.shorts import generate_shorts_narration, parse_shorts_script
from hindi_voice_clone.text_norm import split_into_clauses, validate_vocab_coverage
from hindi_voice_clone.vram_guard import GpuMemorySample

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockVoiceSynthesizer:
    """Deterministic offline synthesizer producing clean harmonic waves per clause."""

    def __init__(
        self,
        model_dir: str | Path = "mock-model",
        device: str = "cpu",
        fp16: bool = False,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
        *,
        sample_rate: int = 16000,
        amplitude: float = 0.85,
        silent: bool = False,
    ) -> None:
        self.model_dir = str(model_dir)
        self.device = device
        self.fp16 = fp16
        self.local_files_only = local_files_only
        self.cache_dir = cache_dir
        self.sample_rate = sample_rate
        self.amplitude = amplitude
        self.silent = silent
        self.spoken_clauses: list[str] = []
        self.unloaded = False

    def synthesize_clause(
        self,
        clause_text: str,
        *,
        speaking_rate: float = 1.0,
        noise_scale: float = 0.667,
        noise_scale_duration: float = 0.8,
        seed: int | None = None,
    ) -> np.ndarray:
        self.spoken_clauses.append(clause_text)
        dur_sec = max(0.25, min(1.2, len(clause_text) * 0.02 / speaking_rate))
        n_samples = int(self.sample_rate * dur_sec)
        if self.silent:
            return np.zeros(n_samples, dtype=np.float32)
        t = np.linspace(0.0, dur_sec, n_samples, endpoint=False, dtype=np.float32)
        # Mix fundamental + harmonic so signal exercises polyphase resampling cleanly
        wave = 0.7 * np.sin(2.0 * np.pi * 260.0 * t) + 0.3 * np.cos(2.0 * np.pi * 520.0 * t)
        peak = float(np.max(np.abs(wave)))
        return (self.amplitude * (wave / max(peak, 1e-6))).astype(np.float32)

    def unload(self) -> None:
        self.unloaded = True


def _mock_gpu_sample(_idx: int = 0) -> GpuMemorySample:
    return GpuMemorySample(used_mb=650.0, total_mb=4096.0, source="mock")


def test_eval_text_assets_exist_and_zero_unk() -> None:
    passage_path = REPO_ROOT / "assets" / "eval_texts" / "test_passage.txt"
    shorts_path = REPO_ROOT / "assets" / "eval_texts" / "shorts_script.md"
    assert passage_path.is_file()
    assert shorts_path.is_file()

    passage_text = passage_path.read_text(encoding="utf-8")
    for required_term in (
        "धर्मक्षेत्रे",
        "सत्यमेव जयते",
        "कर्मण्येवाधिकारस्ते",
        "योगश्चित्तवृत्तिनिरोधः",
        "शान्तिः",
        "प्रज्ञा",
        "संस्कृत",
        "ऋषि",
    ):
        assert required_term in passage_text

    passage_clauses = split_into_clauses(passage_text)
    assert len(passage_clauses) >= 4
    for clause in passage_clauses:
        ok, unknown = validate_vocab_coverage(clause.text)
        assert ok, f"Unknown vocab chars {unknown} in passage clause {clause.text!r}"

    parsed_shorts = parse_shorts_script(shorts_path)
    assert "१०८" in parsed_shorts.spoken_text
    assert "2" in parsed_shorts.spoken_text
    shorts_clauses = split_into_clauses(parsed_shorts.spoken_text)
    assert len(shorts_clauses) >= 4
    for clause in shorts_clauses:
        ok, unknown = validate_vocab_coverage(clause.text)
        assert ok, f"Unknown vocab chars {unknown} in shorts clause {clause.text!r}"


def test_parse_shorts_script_formats_and_metadata_exclusion(tmp_path: Path) -> None:
    # 1. Plain text (.txt)
    txt_file = tmp_path / "script.txt"
    txt_file.write_text("\ufeffपहला अनुच्छेद।\n\nदूसरा अनुच्छेद॥", encoding="utf-8")
    parsed_txt = parse_shorts_script(txt_file)
    assert parsed_txt.source_format == "txt"
    assert len(parsed_txt.sections) == 2
    assert "पहला अनुच्छेद" in parsed_txt.spoken_text

    # 2. Markdown (.md) stripping formatting markers
    md_file = tmp_path / "script.md"
    md_file.write_text(
        "# **मुख्य विचार**\n\n"
        "- ये *पहला* बिंदु है [अधिक जानें](https://example.com)।\n"
        "• ये `दूसरा` बिंदु है।\n\n"
        "```shloka\n"
        "योगः कर्मसु कौशलम्॥\n"
        "```\n",
        encoding="utf-8",
    )
    parsed_md = parse_shorts_script(md_file)
    assert parsed_md.source_format == "md"
    spoken_md = parsed_md.spoken_text
    assert "#" not in spoken_md
    assert "**" not in spoken_md
    assert "`" not in spoken_md
    assert "https://example.com" not in spoken_md
    assert "अधिक जानें" in spoken_md
    assert "योगः कर्मसु कौशलम्॥" in spoken_md

    # 3. Structured JSON (title + sections) — title and section names MUST NOT be spoken
    json_sections = tmp_path / "sections.json"
    json_sections.write_text(
        json.dumps(
            {
                "title": "गोपनीय शीर्षक जो नहीं बोलना है",
                "sections": [
                    {"name": "INTRO_NAME_SILENT", "text": "नमस्ते दोस्तों!", "pause_after_ms": 250},
                    {"name": "SHLOKA_NAME_SILENT", "text": "सत्यमेव जयते।", "pause_after_ms": 400},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    parsed_json = parse_shorts_script(json_sections)
    assert parsed_json.title == "गोपनीय शीर्षक जो नहीं बोलना है"
    assert [s.name for s in parsed_json.sections] == ["INTRO_NAME_SILENT", "SHLOKA_NAME_SILENT"]
    assert "गोपनीय शीर्षक" not in parsed_json.spoken_text
    assert "INTRO_NAME_SILENT" not in parsed_json.spoken_text
    assert "SHLOKA_NAME_SILENT" not in parsed_json.spoken_text
    assert "नमस्ते दोस्तों!" in parsed_json.spoken_text

    # 4. Structured JSON (hook / body / cta)
    json_hbc = tmp_path / "hbc.json"
    json_hbc.write_text(
        json.dumps(
            {
                "title": "Unspoken Metadata Title",
                "hook": "क्या आप जानते हैं?",
                "body": "शान्तिः अत्यंत आवश्यक है।",
                "cta": "चैनल सब्सक्राइब करें।",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    parsed_hbc = parse_shorts_script(json_hbc)
    assert parsed_hbc.title == "Unspoken Metadata Title"
    assert "Unspoken Metadata Title" not in parsed_hbc.spoken_text
    assert "hook" not in parsed_hbc.spoken_text
    assert "क्या आप जानते हैं?" in parsed_hbc.spoken_text
    assert parsed_hbc.sections[-1].pause_after_ms == 0

    # 4b. Hook + body with empty CTA must leave body pause_after_ms == 0
    json_no_cta = tmp_path / "no_cta.json"
    json_no_cta.write_text(
        json.dumps({"hook": "शुरू", "body": "मध्य भाग", "cta": ""}, ensure_ascii=False),
        encoding="utf-8",
    )
    parsed_no_cta = parse_shorts_script(json_no_cta)
    assert [s.name for s in parsed_no_cta.sections] == ["hook", "body"]
    assert parsed_no_cta.sections[0].pause_after_ms > 0
    assert parsed_no_cta.sections[1].pause_after_ms == 0

    # 5. Empty or invalid scripts raise ValueError
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_shorts_script(empty_txt)

    empty_json = tmp_path / "empty.json"
    empty_json.write_text(json.dumps({"hook": "  ", "body": "", "cta": ""}), encoding="utf-8")
    with pytest.raises(ValueError):
        parse_shorts_script(empty_json)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"unexpected": 123}), encoding="utf-8")
    with pytest.raises(ValueError):
        parse_shorts_script(bad_json)


def test_voice_synthesizer_sets_model_instance_attrs_inference_mode_and_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    class _DummyTokenizer:
        unk_token_id = 0

        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> _DummyTokenizer:
            return cls()

        def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            assert return_tensors == "pt"
            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            mask = torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": mask}

    class _DummyVitsModel:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(
                sampling_rate=16000,
                speaking_rate=1.0,
                noise_scale=0.667,
                noise_scale_duration=0.8,
            )
            self.speaking_rate = 1.0
            self.noise_scale = 0.667
            self.noise_scale_duration = 0.8
            self.eval_called = False
            self.device_seen: Any = None
            self.inference_mode_seen = False
            self.seen_params_on_forward: tuple[float, float, float] | None = None

        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> _DummyVitsModel:
            return cls()

        def to(self, device: Any) -> _DummyVitsModel:
            self.device_seen = device
            return self

        def eval(self) -> _DummyVitsModel:
            self.eval_called = True
            return self

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> Any:
            self.inference_mode_seen = torch.is_inference_mode_enabled()
            self.seen_params_on_forward = (
                self.speaking_rate,
                self.noise_scale,
                self.noise_scale_duration,
            )
            t = torch.linspace(0.0, 0.2, 3200, dtype=torch.float32)
            waveform = (0.4 * torch.sin(2.0 * np.pi * 220.0 * t)).unsqueeze(0)
            return types.SimpleNamespace(waveform=waveform)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.VitsModel = _DummyVitsModel
    fake_transformers.VitsTokenizer = _DummyTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    import inspect
    assert inspect.signature(infer.VoiceSynthesizer.__init__).parameters["fp16"].default is False
    assert InferConfig().fp16 is False

    synth = infer.VoiceSynthesizer(
        model_dir=tmp_path / "model",
        device="cpu",
        local_files_only=True,
    )
    assert synth.model.eval_called is True
    assert synth.fp16 is False

    audio = synth.synthesize_clause(
        "सत्यमेव जयते",
        speaking_rate=1.15,
        noise_scale=0.5,
        noise_scale_duration=0.7,
        seed=7,
    )
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert audio.size == 3200
    assert synth.model.inference_mode_seen is True
    assert synth.model.seen_params_on_forward == pytest.approx((1.15, 0.5, 0.7))
    assert synth.model.speaking_rate == pytest.approx(1.15)
    assert synth.model.noise_scale == pytest.approx(0.5)
    assert synth.model.noise_scale_duration == pytest.approx(0.7)
    assert synth.model.config.speaking_rate == pytest.approx(1.15)

    synth.unload()
    assert synth.model is None
    assert synth.tokenizer is None
    with pytest.raises(RuntimeError, match="unloaded"):
        synth.synthesize_clause("सत्यमेव जयते")


def test_infer_and_44100_clipping_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vram_guard, "query_gpu_memory_mb", _mock_gpu_sample)

    synth = _MockVoiceSynthesizer(amplitude=0.96)
    cfg = InferConfig(
        model_dir=tmp_path / "best",
        output_sample_rate=44100,
        seed=123,
    )
    out_wav = tmp_path / "out_44k.wav"
    summary = synthesize_to_file(
        text="धर्मक्षेत्रे कुरुक्षेत्रे। सत्यमेव जयते, 108 श्लोक!",
        out_path=out_wav,
        config=cfg,
        synthesizer=synth,
    )
    assert out_wav.is_file()
    info = sf.info(str(out_wav))
    assert info.samplerate == 44100
    assert info.subtype == "PCM_16"
    assert summary["duration_sec"] > 0.0
    assert summary["audio_metrics"]["clipping_ratio"] == 0.0
    assert summary["audio_metrics"]["peak_abs"] <= TARGET_PEAK_LINEAR + 1e-4
    assert summary["audio_metrics"]["peak_abs"] < 1.0
    assert summary["audio_metrics"]["has_silence_only_segments"] is False
    assert synth.unloaded is False  # caller-owned synthesizer is not unloaded

    # Silence-only synthesis must fail validation
    silent_synth = _MockVoiceSynthesizer(silent=True)
    with pytest.raises(RuntimeError, match="silence-only"):
        synthesize_text("नमस्ते।", config=cfg, synthesizer=silent_synth)


def test_shorts_generation_manifest_mp3_and_duration_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(vram_guard, "query_gpu_memory_mb", _mock_gpu_sample)

    script_path = tmp_path / "shorts.json"
    script_path.write_text(
        json.dumps(
            {
                "title": "अदृश्य शीर्षक",
                "sections": [
                    {"name": "SILENT_HOOK_KEY", "text": "स्वागत है।", "pause_after_ms": 200},
                    {"name": "SILENT_BODY_KEY", "text": "योगश्चित्तवृत्तिनिरोधः।", "pause_after_ms": 300},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    synth = _MockVoiceSynthesizer(amplitude=0.7)
    out_wav = tmp_path / "narration.wav"
    cfg = ShortsConfig(
        model_dir=tmp_path / "best",
        script_path=script_path,
        out_wav=out_wav,
        emit_mp3=True,
        max_recommended_duration_sec=0.1,  # force duration warning in short test
    )

    with caplog.at_level(logging.WARNING):
        manifest = generate_shorts_narration(cfg, synthesizer=synth)

    assert any("exceeds recommended max" in rec.message for rec in caplog.records)
    assert out_wav.is_file()
    assert out_wav.with_suffix(".mp3").is_file()
    manifest_path = out_wav.with_suffix(".manifest.json")
    assert manifest_path.is_file()

    loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded_manifest["title"] == "अदृश्य शीर्षक"
    assert [s["name"] for s in loaded_manifest["sections"]] == [
        "SILENT_HOOK_KEY",
        "SILENT_BODY_KEY",
    ]
    assert loaded_manifest["exceeds_recommended_duration"] is True
    spoken_joined = " ".join(synth.spoken_clauses)
    assert "अदृश्य शीर्षक" not in spoken_joined
    assert "SILENT_HOOK_KEY" not in spoken_joined
    assert "SILENT_BODY_KEY" not in spoken_joined
    assert len(manifest["clauses"]) >= 2
    assert all("start_ms" in c and "end_ms" in c for c in loaded_manifest["clauses"])


def test_cer_wer_strict_and_sanskrit_tolerant() -> None:
    # Nukta + NFC + punctuation stripping + ॐ->ओम् alignment in strict mode
    assert normalize_for_strict_eval("ज़िंदगी, क़दम। ॐ") == "ज\u093cिंदगी क\u093cदम ओम्"
    assert normalize_for_tolerant_eval("ॐ शान्तिः और ऋषि १०८", strip_spaces=True) == "ओमशान्तिऔररिषि108"

    ref = "ॐ धर्मक्षेत्रे कुरुक्षेत्रे। शान्तिः हैं १०८ ऋषि!"
    # Whisper splits compound, drops trailing visarga, swaps ँ/ं, outputs ओम & ASCII 108 & रिषि
    hyp = "ओम धर्म क्षेत्रे कुरु क्षेत्रे शान्ति हैँ 108 रिषि"
    scores = compute_cer_wer(ref, hyp)
    assert scores["strict_cer"] > 0.0
    assert scores["strict_wer"] > 0.0
    assert scores["tolerant_cer"] == 0.0
    assert scores["tolerant_wer"] < scores["strict_wer"]


def test_sequential_run_evaluation_with_val_manifest_and_tail_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vram_guard, "query_gpu_memory_mb", _mock_gpu_sample)

    # Prepare synthetic held-out validation clips + forbidden train.jsonl to verify no leakage
    val_dir = tmp_path / "processed"
    wavs_dir = val_dir / "wavs"
    wavs_dir.mkdir(parents=True)

    t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
    tone = (0.4 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    val_lines = []
    for idx in range(5):
        clip_path = wavs_dir / f"val_{idx}.wav"
        save_wav(clip_path, tone, sample_rate=16000)
        val_lines.append(
            json.dumps(
                {"audio_path": f"wavs/val_{idx}.wav", "text": "सत्यमेव जयते शान्तिः"},
                ensure_ascii=False,
            )
        )
    val_manifest = val_dir / "val.jsonl"
    val_manifest.write_text("\n".join(val_lines), encoding="utf-8")

    # Poison train.jsonl so any accidental read fails immediately
    train_manifest = val_dir / "train.jsonl"
    train_manifest.write_text("{CORRUPT_IF_READ", encoding="utf-8")

    passage_file = tmp_path / "passage.txt"
    passage_file.write_text("सत्यमेव जयते। शान्तिः॥", encoding="utf-8")
    shorts_file = tmp_path / "shorts.md"
    shorts_file.write_text("# योगः कर्मसु कौशलम्।\n\n१०८ बार अभ्यास करें।", encoding="utf-8")

    created_synths: list[_MockVoiceSynthesizer] = []

    def _mock_synth_factory(model_dir, **kwargs):
        s = _MockVoiceSynthesizer(model_dir=model_dir, **kwargs)
        created_synths.append(s)
        return s

    monkeypatch.setattr(eval_metrics, "VoiceSynthesizer", _mock_synth_factory)
    monkeypatch.setattr(
        eval_metrics,
        "_compute_speaker_similarities",
        lambda **_kwargs: {
            "self_consistency_sim": 0.91,
            "base_cosine_sim": 0.62,
            "passage_cosine_sim": 0.85,
            "shorts_cosine_sim": 0.83,
            "finetuned_cosine_sim": 0.84,
            "similarity_gain": 0.22,
        },
    )
    monkeypatch.setattr(
        eval_metrics,
        "_run_asr_evaluation",
        lambda **kwargs: {
            "asr_device": "cpu:int8",
            "reference": {
                "transcript_truth": kwargs["reference_truth"],
                "transcript_asr": kwargs["reference_truth"],
                "strict_cer": 0.0,
                "strict_wer": 0.0,
                "tolerant_cer": 0.0,
                "tolerant_wer": 0.0,
            },
            "passage": {
                "transcript_truth": kwargs["passage_truth"],
                "transcript_asr": "सत्यमेव जयते शान्ति",
                **compute_cer_wer(kwargs["passage_truth"], "सत्यमेव जयते शान्ति"),
            },
            "shorts": {
                "transcript_truth": kwargs["shorts_truth"],
                "transcript_asr": "योगः कर्मसु कौशलम् 108 बार अभ्यास करें",
                **compute_cer_wer(kwargs["shorts_truth"], "योगः कर्मसु कौशलम् 108 बार अभ्यास करें"),
            },
        },
    )

    eval_out = tmp_path / "eval_out"
    cfg = EvalConfig(
        model_dir=tmp_path / "best",
        reference_audio=tmp_path / "missing_fallback.wav",
        val_manifest=val_manifest,
        passage_path=passage_file,
        shorts_script_path=shorts_file,
        out_dir=eval_out,
    )
    report = run_evaluation(cfg)

    assert report["passed"] is True
    assert report["reference_selection_source"].startswith("val_manifest:")
    assert len(created_synths) == 2
    assert all(s.unloaded for s in created_synths)  # sequential unload verified!

    for expected_file in (
        "reference_sample.wav",
        "base_baseline.wav",
        "passage_eval.wav",
        "shorts_eval.wav",
        "shorts_eval.manifest.json",
        "eval_report.json",
        "judge_rubric.md",
    ):
        assert (eval_out / expected_file).is_file()

    rubric_text = (eval_out / "judge_rubric.md").read_text(encoding="utf-8")
    assert ">= 3" in rubric_text
    assert "3.8" in rubric_text
    assert "Voice & Tone Match" in rubric_text
    assert "reference_sample.wav" in rubric_text

    # Also test tail-slice fallback when val.jsonl is absent
    fallback_ref = tmp_path / "long_ref.wav"
    long_tone = (0.3 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0.0, 4.0, 64000, endpoint=False))).astype(np.float32)
    save_wav(fallback_ref, long_tone, sample_rate=16000)

    eval_out_fallback = tmp_path / "eval_fallback"
    cfg_fallback = EvalConfig(
        model_dir=tmp_path / "best",
        reference_audio=fallback_ref,
        val_manifest=tmp_path / "nonexistent_val.jsonl",
        passage_path=passage_file,
        shorts_script_path=shorts_file,
        out_dir=eval_out_fallback,
    )
    report_fallback = run_evaluation(cfg_fallback)
    assert report_fallback["reference_selection_source"].startswith("reference_audio_tail:")
    assert (eval_out_fallback / "reference_sample.wav").is_file()


def test_cli_smoke_and_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()

    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    for cmd in ("doctor", "prepare", "train", "infer", "shorts", "evaluate"):
        assert cmd in help_res.stdout

    doctor_res = runner.invoke(app, ["doctor"])
    assert doctor_res.exit_code == 0

    # Test infer, shorts, and evaluate CLI dispatch with --local-files-only and --cache-dir
    monkeypatch.setattr(vram_guard, "query_gpu_memory_mb", _mock_gpu_sample)
    monkeypatch.setattr(infer, "VoiceSynthesizer", _MockVoiceSynthesizer)
    monkeypatch.setattr(shorts, "VoiceSynthesizer", _MockVoiceSynthesizer)

    out_infer = tmp_path / "cli_infer.wav"
    cache_dir = tmp_path / "hf_cache"
    res_infer = runner.invoke(
        app,
        [
            "infer",
            "--model-dir",
            str(tmp_path / "best"),
            "--text",
            "सत्यमेव जयते।",
            "--out",
            str(out_infer),
            "--local-files-only",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert res_infer.exit_code == 0, res_infer.stdout
    assert out_infer.is_file()

    script_md = tmp_path / "cli_shorts.md"
    script_md.write_text("# योगः कर्मसु कौशलम्॥", encoding="utf-8")
    out_shorts = tmp_path / "cli_shorts.wav"
    res_shorts = runner.invoke(
        app,
        [
            "shorts",
            "--model-dir",
            str(tmp_path / "best"),
            "--script",
            str(script_md),
            "--out",
            str(out_shorts),
            "--local-files-only",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert res_shorts.exit_code == 0, res_shorts.stdout
    assert out_shorts.is_file()
    assert out_shorts.with_suffix(".manifest.json").is_file()

    # Test prepare & train CLI dispatch against decoupled M2/M3 interfaces
    captured: dict[str, Any] = {}
    fake_prep = types.ModuleType("hindi_voice_clone.dataset_prep")
    fake_prep.prepare_dataset = lambda cfg: captured.setdefault("prep", cfg) and {"clips": 10}
    fake_train = types.ModuleType("hindi_voice_clone.train")
    fake_train.train_voice_model = lambda cfg: captured.setdefault("train", cfg) and {"epochs": 1}

    monkeypatch.setitem(sys.modules, "hindi_voice_clone.dataset_prep", fake_prep)
    monkeypatch.setitem(sys.modules, "hindi_voice_clone.train", fake_train)

    res_prep = runner.invoke(
        app,
        ["prepare", "--local-files-only", "--cache-dir", str(cache_dir)],
    )
    assert res_prep.exit_code == 0, res_prep.stdout
    assert captured["prep"].local_files_only is True
    assert captured["prep"].cache_dir == cache_dir

    res_train = runner.invoke(
        app,
        ["train", "--epochs", "2", "--local-files-only", "--cache-dir", str(cache_dir)],
    )
    assert res_train.exit_code == 0, res_train.stdout
    assert captured["train"].epochs == 2
    assert captured["train"].local_files_only is True
    assert captured["train"].cache_dir == cache_dir

    from hindi_voice_clone import cli

    monkeypatch.setattr(
        cli,
        "run_evaluation",
        lambda cfg: captured.setdefault("eval", cfg)
        and {
            "passed": True,
            "vram": {"peak_gpu_total_vram_mb": 700.0, "peak_torch_vram_mb": 400.0},
            "speaker_similarity": {
                "finetuned_cosine_sim": 0.85,
                "base_cosine_sim": 0.60,
                "similarity_gain": 0.25,
            },
            "asr_metrics": {
                "passage": {"tolerant_cer": 0.05, "tolerant_wer": 0.10},
                "shorts": {"tolerant_cer": 0.06, "tolerant_wer": 0.12},
            },
            "artifacts": {
                "eval_report_json": str(tmp_path / "eval_report.json"),
                "judge_rubric_md": str(tmp_path / "judge_rubric.md"),
            },
        },
    )
    res_eval = runner.invoke(
        app,
        [
            "evaluate",
            "--model-dir",
            str(tmp_path / "best"),
            "--local-files-only",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.stdout
    assert captured["eval"].local_files_only is True
    assert captured["eval"].cache_dir == cache_dir
