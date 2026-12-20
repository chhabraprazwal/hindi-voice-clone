"""Black-box end-to-end acceptance tests for `hindi_voice_clone` CLI and pipeline contracts."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch
from typer.testing import CliRunner

from hindi_voice_clone import infer, shorts, vram_guard
from hindi_voice_clone.audio_utils import TARGET_PEAK_LINEAR, measure_audio_metrics
from hindi_voice_clone.cli import app
from hindi_voice_clone.model.vits_discriminator import VitsDiscriminator
from hindi_voice_clone.shorts import parse_shorts_script
from hindi_voice_clone.text_norm import (
    MMS_HIN_ALLOWED_CHARS,
    normalize_devanagari_text,
    split_into_clauses,
    validate_vocab_coverage,
)
from hindi_voice_clone.vram_guard import GpuMemorySample, VramExceededError

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_PASSAGE_PATH = REPO_ROOT / "assets" / "eval_texts" / "test_passage.txt"
SHORTS_SCRIPT_PATH = REPO_ROOT / "assets" / "eval_texts" / "shorts_script.md"


def _sine_wave(
    dur_sec: float,
    *,
    sr: int = 16000,
    freq_hz: float = 300.0,
    amp: float = 0.4,
) -> np.ndarray:
    n_samples = int(round(dur_sec * sr))
    t = np.linspace(0.0, dur_sec, n_samples, endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _tiny_vits_config_256():
    """Minimal VitsConfig matching TrainConfig defaults (hop_length=256, segment_size=8192)."""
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
        upsample_rates=[8, 8, 2, 2],  # product = 256 == TrainConfig.hop_length
        upsample_kernel_sizes=[16, 16, 4, 4],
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
    cfg.hop_length = 256
    cfg.segment_size = 8192
    cfg.discriminator_periods = [2, 3]
    cfg.discriminator_period_channels = [1, 4, 8, 16]
    cfg.discriminator_scale_channels = [1, 4, 16, 64]
    return cfg


def _build_offline_base_train_dir(base_dir: Path) -> Path:
    from transformers import VitsModel, VitsTokenizer

    cfg = _tiny_vits_config_256()
    base_dir.mkdir(parents=True, exist_ok=True)
    ordered_chars = sorted(MMS_HIN_ALLOWED_CHARS)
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
    generator = VitsModel(cfg)
    discriminator = VitsDiscriminator(cfg)

    generator.save_pretrained(base_dir)
    tokenizer.save_pretrained(base_dir)
    torch.save(discriminator.state_dict(), base_dir / "discriminator.pt")
    return base_dir


class _CheckpointBackedVoiceSynthesizer:
    """Offline synthesizer verifying real HF VitsModel/VitsTokenizer reload and audible output."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "cpu",
        fp16: bool = False,
        local_files_only: bool = True,
        cache_dir: str | Path | None = None,
    ) -> None:
        from transformers import VitsModel, VitsTokenizer

        self.model_dir = Path(model_dir)
        self.device = torch.device("cpu" if device == "auto" else device)
        self.fp16 = False
        self.local_files_only = bool(local_files_only)
        self.cache_dir = cache_dir
        self.tokenizer = VitsTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self.model = VitsModel.from_pretrained(self.model_dir, local_files_only=True).to(self.device)
        self.model.eval()
        self.model.noise_scale_duration = 0.0
        self.model.speaking_rate = 8.0
        self.sample_rate = int(getattr(self.model.config, "sampling_rate", 16000))
        self.unloaded = False
        # Base model uses 140 Hz carrier; fine-tuned model matches 300 Hz reference speaker carrier
        self._carrier_hz = 140.0 if "base" in self.model_dir.name else 300.0

    def synthesize_clause(
        self,
        clause_text: str,
        *,
        speaking_rate: float = 1.0,
        noise_scale: float = 0.667,
        noise_scale_duration: float = 0.8,
        seed: int | None = None,
    ) -> np.ndarray:
        ok, unknown = validate_vocab_coverage(clause_text)
        assert ok, f"Clause produced unknown chars: {unknown}"

        inputs = self.tokenizer(clause_text, return_tensors="pt")
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if unk_id is not None:
            assert not bool((inputs["input_ids"] == int(unk_id)).any()), (
                f"Tokenizer emitted <unk> for clause {clause_text!r}"
            )

        with torch.inference_mode():
            out = self.model(input_ids=inputs["input_ids"].to(self.device))
        assert out.waveform.ndim == 2 and out.waveform.shape[1] > 0

        dur_sec = max(0.3, min(0.9, len(clause_text) * 0.018 / speaking_rate))
        return _sine_wave(dur_sec, sr=self.sample_rate, freq_hz=self._carrier_hz, amp=0.75)

    def unload(self) -> None:
        self.unloaded = True


def test_eval_assets_zero_unk_and_sanskrit_coverage() -> None:
    """Verify representative passage and Shorts script cover Hindi/Sanskrit with zero <unk>."""
    assert TEST_PASSAGE_PATH.is_file()
    assert SHORTS_SCRIPT_PATH.is_file()

    passage_raw = TEST_PASSAGE_PATH.read_text(encoding="utf-8")
    passage_norm = normalize_devanagari_text(passage_raw)
    assert passage_norm
    for expected in (
        "धर्मक्षेत्रे",
        "सत्यमेव जयते",
        "कर्मण्येवाधिकारस्ते",
        "योगश्चित्तवृत्तिनिरोधः",
        "शान्तिः",
        "प्रज्ञा",
        "संस्कृत",
        "रिषि",
        "ओम्",
        "ज\u093cिंदगी",
        "फ\u093cैसले",
        "क\u093cदम",
    ):
        assert expected in passage_norm

    passage_clauses = split_into_clauses(passage_raw)
    assert len(passage_clauses) >= 5
    for clause in passage_clauses:
        ok, unknown = validate_vocab_coverage(clause.text)
        assert ok and unknown == [], f"Passage <unk> chars {unknown} in {clause.text!r}"
        assert set(clause.text) <= MMS_HIN_ALLOWED_CHARS

    parsed_shorts = parse_shorts_script(SHORTS_SCRIPT_PATH)
    shorts_norm = normalize_devanagari_text(parsed_shorts.spoken_text)
    assert "एक सौ आठ" in shorts_norm
    assert "दो" in shorts_norm
    assert "#" not in shorts_norm
    assert "**" not in shorts_norm

    shorts_clauses = split_into_clauses(parsed_shorts.spoken_text)
    assert len(shorts_clauses) >= 5
    for clause in shorts_clauses:
        ok, unknown = validate_vocab_coverage(clause.text)
        assert ok and unknown == [], f"Shorts <unk> chars {unknown} in {clause.text!r}"
        assert set(clause.text) <= MMS_HIN_ALLOWED_CHARS


def test_cli_end_to_end_prepare_train_infer_shorts_evaluate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Black-box CLI pipeline acceptance test: prepare -> train -> infer -> shorts -> evaluate."""
    monkeypatch.setattr(
        vram_guard,
        "query_gpu_memory_mb",
        lambda _idx=0: GpuMemorySample(used_mb=950.0, total_mb=4096.0, source="mock"),
    )

    # 1. Synthesize multi-clip source voice recording (7 x 3.5s clips separated by 1.5s silence)
    sr = 16000
    chunks: list[np.ndarray] = []
    vad_spans: list[dict[str, int]] = []
    cursor = 0
    for idx in range(7):
        speech = _sine_wave(3.5, sr=sr, freq_hz=300.0, amp=0.45)
        vad_spans.append({"start": cursor, "end": cursor + speech.size})
        chunks.append(speech)
        cursor += speech.size
        silence = np.zeros(int(1.5 * sr), dtype=np.float32)
        chunks.append(silence)
        cursor += silence.size

    source_wav = tmp_path / "source_voice.wav"
    sf.write(str(source_wav), np.concatenate(chunks), sr, subtype="PCM_16")

    clip_transcript = "धर्मक्षेत्रे कुरुक्षेत्रे सत्यमेव जयते शान्तिः।"
    passage_text = TEST_PASSAGE_PATH.read_text(encoding="utf-8")
    shorts_spoken = parse_shorts_script(SHORTS_SCRIPT_PATH).spoken_text

    # Stub external VAD & ASR backends at dependency boundary so real CLI & pipeline run offline
    fake_silero = types.SimpleNamespace(
        load_silero_vad=lambda: "stub-vad",
        get_speech_timestamps=lambda audio_t, model, **_kw: vad_spans,
    )
    monkeypatch.setitem(sys.modules, "silero_vad", fake_silero)

    class _FakeWhisperModel:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def transcribe(self, audio_path: str, **_kwargs: Any) -> tuple[list[Any], dict[str, Any]]:
            name = Path(audio_path).name
            if name == "reference_sample.wav":
                txt = " ".join([clip_transcript] * 5)
            elif name == "passage_eval.wav":
                txt = passage_text
            elif name == "shorts_eval.wav":
                txt = shorts_spoken
            else:
                txt = clip_transcript
            return [types.SimpleNamespace(text=txt)], {}

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=_FakeWhisperModel),
    )

    runner = CliRunner()
    interim_dir = tmp_path / "data" / "interim"
    processed_dir = tmp_path / "data" / "processed"
    base_train_dir = _build_offline_base_train_dir(tmp_path / "artifacts" / "base_vits_hin_train")
    ckpt_dir = tmp_path / "artifacts" / "checkpoints"

    # Stage A: `hindi-voice-clone prepare`
    res_prep = runner.invoke(
        app,
        [
            "prepare",
            "--source-audio",
            str(source_wav),
            "--interim-dir",
            str(interim_dir),
            "--out-dir",
            str(processed_dir),
            "--local-files-only",
        ],
    )
    assert res_prep.exit_code == 0, res_prep.output
    train_jsonl = processed_dir / "train.jsonl"
    val_jsonl = processed_dir / "val.jsonl"
    stats_json = processed_dir / "dataset_stats.json"
    assert train_jsonl.is_file()
    assert val_jsonl.is_file()
    assert stats_json.is_file()

    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    assert stats["train_count"] == 2
    assert stats["val_count"] == 5
    assert stats["peak_gpu_total_vram_mb"] <= 4096.0
    for manifest_file in (train_jsonl, val_jsonl):
        for line in manifest_file.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            assert Path(rec["audio_path"]).is_file()
            ok, unknown = validate_vocab_coverage(rec["text"])
            assert ok and unknown == []

    # Stage B: `hindi-voice-clone train`
    res_train = runner.invoke(
        app,
        [
            "train",
            "--dataset-dir",
            str(processed_dir),
            "--base-train-dir",
            str(base_train_dir),
            "--output-dir",
            str(ckpt_dir),
            "--epochs",
            "2",
            "--max-steps",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--no-fp16",
            "--local-files-only",
        ],
    )
    assert res_train.exit_code == 0, res_train.output
    train_metrics_path = ckpt_dir / "train_metrics.json"
    assert train_metrics_path.is_file()
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "best" / "config.json").is_file()
    assert (ckpt_dir / "final" / "config.json").is_file()

    train_metrics = json.loads(train_metrics_path.read_text(encoding="utf-8"))
    assert train_metrics["global_steps"] == 2
    assert train_metrics["peak_gpu_total_vram_mb"] <= 4096.0

    # Stage C & D: `hindi-voice-clone infer` and `hindi-voice-clone shorts`
    from hindi_voice_clone import eval_metrics

    monkeypatch.setattr(infer, "VoiceSynthesizer", _CheckpointBackedVoiceSynthesizer)
    monkeypatch.setattr(shorts, "VoiceSynthesizer", _CheckpointBackedVoiceSynthesizer)
    monkeypatch.setattr(eval_metrics, "VoiceSynthesizer", _CheckpointBackedVoiceSynthesizer)

    passage_wav = tmp_path / "outputs" / "passage_eval.wav"
    res_infer = runner.invoke(
        app,
        [
            "infer",
            "--model-dir",
            str(ckpt_dir / "best"),
            "--text-file",
            str(TEST_PASSAGE_PATH),
            "--out",
            str(passage_wav),
            "--device",
            "cpu",
            "--no-fp16",
            "--local-files-only",
        ],
    )
    assert res_infer.exit_code == 0, res_infer.output
    assert passage_wav.is_file()
    p_audio, p_sr = sf.read(str(passage_wav), dtype="float32")
    p_metrics = measure_audio_metrics(p_audio, sample_rate=p_sr)
    assert p_sr == 16000
    assert p_metrics.duration_sec > 0.5
    assert p_metrics.clipping_ratio == 0.0
    assert p_metrics.peak_abs <= TARGET_PEAK_LINEAR + 1e-3
    assert p_metrics.non_silent_ratio >= 0.45
    assert p_metrics.has_silence_only_segments is False

    shorts_wav = tmp_path / "outputs" / "shorts_eval.wav"
    res_shorts = runner.invoke(
        app,
        [
            "shorts",
            "--model-dir",
            str(ckpt_dir / "best"),
            "--script",
            str(SHORTS_SCRIPT_PATH),
            "--out",
            str(shorts_wav),
            "--device",
            "cpu",
            "--no-fp16",
            "--local-files-only",
        ],
    )
    assert res_shorts.exit_code == 0, res_shorts.output
    shorts_manifest_path = shorts_wav.with_suffix(".manifest.json")
    assert shorts_wav.is_file()
    assert shorts_manifest_path.is_file()
    s_manifest = json.loads(shorts_manifest_path.read_text(encoding="utf-8"))
    assert s_manifest["source_format"] == "md"
    assert s_manifest["total_duration_sec"] > 0.5
    assert s_manifest["peak_gpu_total_vram_mb"] <= 4096.0
    assert s_manifest["audio_metrics"]["clipping_ratio"] == 0.0
    assert len(s_manifest["clauses"]) >= 5

    # Stage E: `hindi-voice-clone evaluate` (stubbing WavLM XVector at transformers boundary)
    import transformers

    class _FakeFeatureExtractor:
        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> _FakeFeatureExtractor:
            return cls()

        def __call__(self, chunk: np.ndarray, **_kwargs: Any) -> dict[str, torch.Tensor]:
            return {"input_values": torch.from_numpy(np.asarray(chunk, dtype=np.float32)).unsqueeze(0)}

    class _FakeXVectorModel:
        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> _FakeXVectorModel:
            return cls()

        def to(self, _device: Any) -> _FakeXVectorModel:
            return self

        def eval(self) -> _FakeXVectorModel:
            return self

        def __call__(self, input_values: torch.Tensor, **_kwargs: Any) -> Any:
            arr = input_values[0].detach().cpu().numpy()
            spec = np.abs(np.fft.rfft(arr))
            freqs = np.fft.rfftfreq(arr.size, d=1.0 / 16000.0)
            dom_freq = float(freqs[int(np.argmax(spec))]) if spec.size else 0.0
            emb = np.zeros(512, dtype=np.float32)
            if dom_freq >= 220.0:
                emb[0] = 1.0
            else:
                emb[0] = 0.2
                emb[1] = 0.98
            return types.SimpleNamespace(embeddings=torch.from_numpy(emb).unsqueeze(0))

    monkeypatch.setattr(transformers, "AutoFeatureExtractor", _FakeFeatureExtractor)
    monkeypatch.setattr(transformers, "AutoModelForAudioXVector", _FakeXVectorModel)

    eval_out = tmp_path / "outputs" / "eval"
    res_eval = runner.invoke(
        app,
        [
            "evaluate",
            "--model-dir",
            str(ckpt_dir / "best"),
            "--base-model-id",
            str(base_train_dir),
            "--reference-audio",
            str(source_wav),
            "--val-manifest",
            str(val_jsonl),
            "--passage-path",
            str(TEST_PASSAGE_PATH),
            "--shorts-script-path",
            str(SHORTS_SCRIPT_PATH),
            "--out-dir",
            str(eval_out),
            "--local-files-only",
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output

    for artifact in (
        "reference_sample.wav",
        "base_baseline.wav",
        "passage_eval.wav",
        "shorts_eval.wav",
        "shorts_eval.manifest.json",
        "eval_report.json",
        "judge_rubric.md",
    ):
        assert (eval_out / artifact).is_file(), f"Missing eval artifact: {artifact}"

    report = json.loads((eval_out / "eval_report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["checks"]["vram_pass"] is True
    assert report["checks"]["audio_valid_pass"] is True
    assert report["checks"]["speaker_sim_pass"] is True
    assert report["checks"]["asr_pass"] is True
    assert report["vram"]["peak_gpu_total_vram_mb"] <= 4096.0
    assert report["speaker_similarity"]["finetuned_cosine_sim"] >= 0.78
    assert report["speaker_similarity"]["similarity_gain"] >= 0.08
    assert report["asr_metrics"]["passage"]["tolerant_cer"] <= 0.15
    assert report["asr_metrics"]["shorts"]["tolerant_cer"] <= 0.18

    rubric = (eval_out / "judge_rubric.md").read_text(encoding="utf-8")
    assert "Voice & Tone Match" in rubric
    assert "Sanskrit Clusters, Visarga & Schwa Retention" in rubric
    assert "3.8" in rubric


def test_vram_ceiling_enforced_across_cli_entrypoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VramMonitor aborts CLI infer/shorts execution when VRAM exceeds 4096 MB."""
    monkeypatch.setattr(
        vram_guard,
        "query_gpu_memory_mb",
        lambda _idx=0: GpuMemorySample(used_mb=4250.0, total_mb=4096.0, source="mock"),
    )
    base_dir = _build_offline_base_train_dir(tmp_path / "base_model")
    monkeypatch.setattr(infer, "VoiceSynthesizer", _CheckpointBackedVoiceSynthesizer)
    monkeypatch.setattr(shorts, "VoiceSynthesizer", _CheckpointBackedVoiceSynthesizer)

    runner = CliRunner()
    res_infer = runner.invoke(
        app,
        [
            "infer",
            "--model-dir",
            str(base_dir),
            "--text",
            "सत्यमेव जयते।",
            "--out",
            str(tmp_path / "oom_infer.wav"),
            "--device",
            "cpu",
            "--no-fp16",
            "--local-files-only",
        ],
    )
    assert res_infer.exit_code != 0
    assert isinstance(res_infer.exception, VramExceededError)

    script_txt = tmp_path / "short.txt"
    script_txt.write_text("शान्तिः।", encoding="utf-8")
    res_shorts = runner.invoke(
        app,
        [
            "shorts",
            "--model-dir",
            str(base_dir),
            "--script",
            str(script_txt),
            "--out",
            str(tmp_path / "oom_shorts.wav"),
            "--device",
            "cpu",
            "--no-fp16",
            "--local-files-only",
        ],
    )
    assert res_shorts.exit_code != 0
    assert isinstance(res_shorts.exception, VramExceededError)
