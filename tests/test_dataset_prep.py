"""Offline unit tests for dataset preparation pipeline (`dataset_prep.py`)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hindi_voice_clone import dataset_prep
from hindi_voice_clone.audio_utils import TARGET_PEAK_LINEAR, measure_audio_metrics
from hindi_voice_clone.config import PrepConfig
from hindi_voice_clone.dataset_prep import (
    decode_source_audio,
    filter_transcripts_and_split,
    merge_and_split_segments,
    prepare_dataset,
    qc_and_export_clips,
    segment_speech_vad,
    transcribe_clips,
)
from hindi_voice_clone.text_norm import validate_vocab_coverage
from hindi_voice_clone.vram_guard import GpuMemorySample


def _tone(dur_sec: float, sr: int = 16000, freq: float = 320.0, amp: float = 0.35) -> np.ndarray:
    n = int(round(dur_sec * sr))
    t = np.linspace(0.0, dur_sec, n, endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_missing_source_audio_raises_actionable_error(tmp_path: Path) -> None:
    cfg = PrepConfig(
        source_audio=tmp_path / "does_not_exist.mp3",
        interim_dir=tmp_path / "interim",
        out_dir=tmp_path / "processed",
    )
    with pytest.raises(FileNotFoundError, match="--source-audio|VOICE_SAMPLE_PATH"):
        prepare_dataset(cfg)


def test_decode_source_audio_highpass_and_16k_mono(tmp_path: Path) -> None:
    sr_in = 48000
    dur = 1.5
    t = np.linspace(0.0, dur, int(sr_in * dur), endpoint=False, dtype=np.float32)
    # Mix 20 Hz rumble + 300 Hz speech-like tone across stereo channels
    rumble = 0.2 * np.sin(2.0 * np.pi * 20.0 * t)
    speech = 0.35 * np.sin(2.0 * np.pi * 300.0 * t)
    stereo = np.stack([rumble + speech, rumble + speech], axis=1).astype(np.float32)

    src_wav = tmp_path / "source_stereo.wav"
    sf.write(str(src_wav), stereo, sr_in, subtype="PCM_16")

    cfg = PrepConfig(
        source_audio=src_wav,
        interim_dir=tmp_path / "interim",
        out_dir=tmp_path / "processed",
        sample_rate=16000,
        highpass_hz=70,
    )
    interim_wav, audio, sr_out = decode_source_audio(cfg)
    assert interim_wav == tmp_path / "interim" / "source_16k.wav"
    assert interim_wav.is_file()
    assert sr_out == 16000
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert abs(len(audio) - int(16000 * dur)) <= 32
    assert float(np.max(np.abs(audio))) <= 1.0


def test_merge_and_split_segments_enforces_max_8s_at_lowest_energy() -> None:
    sr = 16000
    # Part A: 3 short segments (2.0s + 0.5s gap + 2.0s + 0.5s gap + 2.0s = 7.0s <= 8.0s)
    # followed by another 2.5s segment after 0.5s gap (total 10.0s > 8.0s, must not merge with A)
    # Part B: 14.5s continuous speech starting at 12.0s with an intentional quiet dip at 6.8s into Part B
    total_sec = 27.0
    audio = np.full(int(total_sec * sr), 0.25, dtype=np.float32)
    # Add realistic oscillation so RMS isn't DC-only
    t = np.linspace(0.0, total_sec, audio.size, endpoint=False, dtype=np.float32)
    audio = (0.35 * np.sin(2.0 * np.pi * 280.0 * t)).astype(np.float32)

    # Create a clear low-energy dip around 12.0 + 6.8 = 18.8s (18.75s..18.85s)
    dip_start = int(18.75 * sr)
    dip_end = int(18.85 * sr)
    audio[dip_start:dip_end] *= 0.01

    raw_segments = [
        (int(0.0 * sr), int(2.0 * sr)),
        (int(2.5 * sr), int(4.5 * sr)),
        (int(5.0 * sr), int(7.0 * sr)),
        (int(7.5 * sr), int(10.0 * sr)),
        (int(12.0 * sr), int(26.5 * sr)),
    ]

    result = merge_and_split_segments(raw_segments, audio=audio, sample_rate=sr, max_clip_sec=8.0)
    assert len(result) >= 4
    # First three segments merged into (0.0s, 7.0s); fourth stays (7.5s, 10.0s)
    assert result[0] == (0, int(7.0 * sr))
    assert result[1] == (int(7.5 * sr), int(10.0 * sr))

    # Every segment must strictly be <= 8.0s
    for start, end in result:
        assert (end - start) <= int(8.0 * sr)
        assert end > start

    # First split of Part B (starts at 12.0s) must land inside the low-energy dip around 18.8s
    split_point = result[2][1]
    assert dip_start <= split_point <= dip_end


def test_qc_and_export_clips_filters_short_long_silent_and_clipped(tmp_path: Path) -> None:
    sr = 16000
    too_short = _tone(0.8, sr=sr, amp=0.3)
    too_long = _tone(8.7, sr=sr, amp=0.3)
    too_quiet = _tone(2.5, sr=sr, amp=1e-4)  # ~ -83 dBFS < -45 dBFS
    clipped = np.full(int(2.5 * sr), 1.0, dtype=np.float32)
    valid = _tone(3.0, sr=sr, amp=0.35)

    parts = [too_short, too_long, too_quiet, clipped, valid]
    audio = np.concatenate(parts)
    segments = []
    cursor = 0
    for part in parts:
        segments.append((cursor, cursor + part.size))
        cursor += part.size

    cfg = PrepConfig(
        source_audio=tmp_path / "dummy.wav",
        interim_dir=tmp_path / "interim",
        out_dir=tmp_path / "processed",
    )
    accepted, rejected = qc_and_export_clips(audio, sample_rate=sr, segments=segments, config=cfg)

    assert rejected["too_short"] == 1
    assert rejected["too_long"] == 1
    assert rejected["too_quiet"] == 1
    assert rejected["clipped"] == 1
    assert len(accepted) == 1

    clip_path = Path(accepted[0]["audio_path"])
    assert clip_path.is_file()
    saved, saved_sr = sf.read(str(clip_path), dtype="float32")
    assert saved_sr == sr
    metrics = measure_audio_metrics(saved, sample_rate=sr)
    assert metrics.peak_abs <= TARGET_PEAK_LINEAR + 1e-3
    assert metrics.peak_abs >= TARGET_PEAK_LINEAR - 0.02
    assert metrics.clipping_ratio == 0.0


def test_transcribe_clips_cuda_to_cpu_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_path = tmp_path / "clip_0000.wav"
    sf.write(str(clip_path), _tone(2.0, amp=0.4), 16000, subtype="PCM_16")
    clips = [{"audio_path": str(clip_path), "duration_sec": 2.0}]

    # Stub torch with CUDA available
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda _idx=0: (3500 * 1024 * 1024, 4096 * 1024 * 1024),
            empty_cache=lambda: None,
            reset_peak_memory_stats=lambda _idx=0: None,
            max_memory_allocated=lambda _idx=0: 0,
            max_memory_reserved=lambda _idx=0: 0,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        dataset_prep,
        "query_gpu_memory_mb",
        lambda device_index=0: GpuMemorySample(used_mb=400.0, total_mb=4096.0, source="mock"),
    )

    init_calls: list[tuple[str, str]] = []

    class _FakeSegment:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeWhisperInitFail:
        def __init__(self, _model_id: str, device: str, compute_type: str, **_kwargs) -> None:
            init_calls.append((device, compute_type))
            if device == "cuda":
                raise RuntimeError("Library cudnn_ops64_9.dll is not found")

        def transcribe(self, *_args, **_kwargs):
            return [_FakeSegment("सत्यमेव जयते")], {}

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=_FakeWhisperInitFail),
    )

    cfg = PrepConfig(source_audio=clip_path, out_dir=tmp_path / "out", local_files_only=True)
    out, chosen_device, _vram = transcribe_clips(clips, cfg)
    assert chosen_device == "cpu"
    assert init_calls == [("cuda", "int8"), ("cpu", "int8")]
    assert out[0]["raw_text"] == "सत्यमेव जयते"

    # Also test lazy transcribe failure on CUDA falling back to CPU
    init_calls.clear()

    class _FakeWhisperTranscribeFail:
        def __init__(self, _model_id: str, device: str, compute_type: str, **_kwargs) -> None:
            self.device = device
            init_calls.append((device, compute_type))

        def transcribe(self, *_args, **_kwargs):
            if self.device == "cuda":
                raise RuntimeError("cublas64_12.dll missing during inference")
            return [_FakeSegment("धर्मक्षेत्रे कुरुक्षेत्रे")], {}

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=_FakeWhisperTranscribeFail),
    )
    out2, chosen_device2, _ = transcribe_clips(clips, cfg)
    assert chosen_device2 == "cpu"
    assert init_calls == [("cuda", "int8"), ("cpu", "int8")]
    assert out2[0]["raw_text"] == "धर्मक्षेत्रे कुरुक्षेत्रे"

    # Low free VRAM (< 2800 MB) skips CUDA directly
    init_calls.clear()
    monkeypatch.setattr(
        dataset_prep,
        "query_gpu_memory_mb",
        lambda device_index=0: GpuMemorySample(used_mb=2000.0, total_mb=4096.0, source="mock"),
    )
    out3, chosen_device3, _ = transcribe_clips(clips, cfg)
    assert chosen_device3 == "cpu"
    assert init_calls == [("cpu", "int8")]
    assert len(out3) == 1


def test_filter_transcripts_and_deterministic_split(tmp_path: Path) -> None:
    wavs_dir = tmp_path / "wavs"
    wavs_dir.mkdir(parents=True)

    transcribed: list[dict] = []
    # 20 valid clips
    for idx in range(20):
        p = wavs_dir / f"valid_{idx:02d}.wav"
        p.write_bytes(b"wav")
        transcribed.append(
            {
                "audio_path": str(p),
                "duration_sec": 3.0,
                "raw_text": f"धर्मक्षेत्रे कुरुक्षेत्रे श्लोक {idx + 1}।",
            }
        )

    # 1 too few devanagari chars
    p_few = wavs_dir / "bad_few.wav"
    p_few.write_bytes(b"wav")
    transcribed.append({"audio_path": str(p_few), "duration_sec": 2.0, "raw_text": "ॐ"})

    # 1 bad chars_per_sec (too slow: 5 chars in 10s = 0.5 chars/s < 3.0)
    p_slow = wavs_dir / "bad_slow.wav"
    p_slow.write_bytes(b"wav")
    transcribed.append({"audio_path": str(p_slow), "duration_sec": 10.0, "raw_text": "नमस्ते"})

    # 1 bad chars_per_sec (too fast: > 30 chars/sec)
    p_fast = wavs_dir / "bad_fast.wav"
    p_fast.write_bytes(b"wav")
    transcribed.append(
        {
            "audio_path": str(p_fast),
            "duration_sec": 1.5,
            "raw_text": "सत्यमेव जयते नानृतम् धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः शान्तिः",
        }
    )

    cfg = PrepConfig(source_audio=tmp_path / "src.wav", out_dir=tmp_path, seed=42, min_val_clips=5)
    train_a, val_a, rej_a = filter_transcripts_and_split(transcribed, cfg)
    train_b, val_b, _ = filter_transcripts_and_split(transcribed, cfg)

    assert rej_a["too_few_devanagari_chars"] == 1
    assert rej_a["bad_chars_per_sec"] == 2
    assert len(train_a) == 15
    assert len(val_a) == 5
    assert [r["audio_path"] for r in train_a] == [r["audio_path"] for r in train_b]
    assert [r["audio_path"] for r in val_a] == [r["audio_path"] for r in val_b]

    for rec in (*train_a, *val_a):
        assert set(rec.keys()) == {"audio_path", "text", "raw_text", "duration_sec", "chars_per_sec"}
        ok, unknown = validate_vocab_coverage(rec["text"])
        assert ok and unknown == []
        assert 3.0 <= rec["chars_per_sec"] <= 30.0


def test_prepare_dataset_end_to_end_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 16000
    # Build synthetic source WAV with 6 clean 3.5s speech segments separated by 1.2s silence
    # (3.5 + 1.2 + 3.5 = 8.2s > 8.0s so segments remain 6 distinct clips)
    chunks: list[np.ndarray] = []
    vad_spans: list[dict[str, int]] = []
    cursor = 0
    for idx in range(6):
        speech = _tone(3.5, sr=sr, freq=260.0 + idx * 25.0, amp=0.35)
        vad_spans.append({"start": cursor, "end": cursor + speech.size})
        chunks.append(speech)
        cursor += speech.size
        silence = np.zeros(int(1.2 * sr), dtype=np.float32)
        chunks.append(silence)
        cursor += silence.size

    source_wav = tmp_path / "source.wav"
    sf.write(str(source_wav), np.concatenate(chunks), sr, subtype="PCM_16")

    # Mock silero_vad module & torch.from_numpy so test runs without silero_vad/torch installed
    fake_torch = types.SimpleNamespace(from_numpy=lambda arr: arr)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake_silero = types.SimpleNamespace(
        load_silero_vad=lambda: "stub-vad-model",
        get_speech_timestamps=lambda audio_t, model, **_kw: vad_spans,
    )
    monkeypatch.setitem(sys.modules, "silero_vad", fake_silero)

    # Verify segment_speech_vad directly against stubbed silero_vad
    probe_cfg = PrepConfig(source_audio=source_wav, interim_dir=tmp_path / "interim", out_dir=tmp_path / "out")
    probe_segs = segment_speech_vad(np.concatenate(chunks), sr, probe_cfg)
    assert len(probe_segs) == 6

    transcribe_calls = 0

    def _stub_transcriber(clip_path: Path) -> str:
        nonlocal transcribe_calls
        transcribe_calls += 1
        return f"सत्यमेव जयते शान्तिः {transcribe_calls}।"

    cfg = PrepConfig(
        source_audio=source_wav,
        interim_dir=tmp_path / "interim",
        out_dir=tmp_path / "processed",
        min_val_clips=2,
        seed=42,
        overwrite=False,
    )
    stats1 = prepare_dataset(cfg, transcriber=_stub_transcriber)
    assert stats1["reused"] is False
    assert stats1["train_count"] == 4
    assert stats1["val_count"] == 2
    assert stats1["total_duration_sec"] > 10.0
    assert transcribe_calls == 6

    train_jsonl = Path(stats1["train_manifest"])
    val_jsonl = Path(stats1["val_manifest"])
    stats_json = Path(cfg.out_dir) / "dataset_stats.json"
    assert train_jsonl.is_file()
    assert val_jsonl.is_file()
    assert stats_json.is_file()

    for line in [*train_jsonl.read_text(encoding="utf-8").splitlines(), *val_jsonl.read_text(encoding="utf-8").splitlines()]:
        rec = json.loads(line)
        assert Path(rec["audio_path"]).is_file()
        ok, unknown = validate_vocab_coverage(rec["text"])
        assert ok and unknown == []

    # Second run without overwrite must reuse outputs and NOT invoke transcriber
    stats2 = prepare_dataset(cfg, transcriber=_stub_transcriber)
    assert stats2["reused"] is True
    assert stats2["train_count"] == 4
    assert stats2["val_count"] == 2
    assert transcribe_calls == 6

    # Overwrite run must rebuild and invoke transcriber again
    cfg_overwrite = cfg.model_copy(update={"overwrite": True})
    stats3 = prepare_dataset(cfg_overwrite, transcriber=_stub_transcriber)
    assert stats3["reused"] is False
    assert transcribe_calls == 12
