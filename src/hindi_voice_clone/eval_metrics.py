"""Sequential 4 GB-bounded acceptance evaluation (speaker similarity, ASR CER/WER, rubric)."""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import os
import random
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hindi_voice_clone.audio_utils import (
    load_audio_mono,
    measure_audio_metrics,
    save_wav,
)
from hindi_voice_clone.config import EvalConfig, ShortsConfig
from hindi_voice_clone.infer import VoiceSynthesizer, synthesize_to_file
from hindi_voice_clone.runtime import (
    cleanup_cuda as _cleanup_cuda,
    register_windows_cuda_dlls as _register_windows_cuda_dlls,
    resolve_manifest_audio_path as _resolve_manifest_clip_path,
)
from hindi_voice_clone.shorts import generate_shorts_narration, parse_shorts_script
from hindi_voice_clone.text_norm import _DEVANAGARI_TO_ASCII_DIGITS, _NUKTA_DECOMP_MAP
from hindi_voice_clone.vram_guard import VramMonitor, query_gpu_memory_mb

logger = logging.getLogger(__name__)

_EVAL_PUNCT_PATTERN = re.compile(r"[।॥.,?!:;—–\-\"'“”‘’()\[\]{}/\\…*_`#~|]+")
_TRAILING_VISARGA_PATTERN = re.compile(r"ः(?=\s|$)")
_WAVLM_MAX_CHUNK_SAMPLES = 16000 * 12  # 12s chunks keep WavLM attention within 4GB VRAM


def normalize_for_strict_eval(text: str) -> str:
    """Strict ASR evaluation normalization: NFC + nukta decomposed + punctuation stripped."""
    if not text:
        return ""
    cleaned = text.lstrip("\ufeff")
    cleaned = unicodedata.normalize("NFC", cleaned)
    for precomposed, decomposed in _NUKTA_DECOMP_MAP.items():
        if precomposed in cleaned:
            cleaned = cleaned.replace(precomposed, decomposed)
    cleaned = cleaned.replace("ॐ", "ओम्")
    cleaned = _EVAL_PUNCT_PATTERN.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def normalize_for_tolerant_eval(text: str, *, strip_spaces: bool = False) -> str:
    """Sanskrit-ASR-tolerant normalization handling compound spacing, ं/ँ, and trailing ः."""
    cleaned = normalize_for_strict_eval(text)
    if not cleaned:
        return ""
    cleaned = cleaned.translate(_DEVANAGARI_TO_ASCII_DIGITS)
    cleaned = cleaned.replace("ँ", "ं")
    cleaned = cleaned.replace("ऋ", "रि")
    cleaned = re.sub(r"(?<!\S)ओम्(?!\S)", "ओम", cleaned)
    cleaned = _TRAILING_VISARGA_PATTERN.sub("", cleaned)
    if strip_spaces:
        cleaned = cleaned.replace("ओम्", "ओम")
        return re.sub(r"\s+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev_row = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr_row = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr_row.append(
                min(
                    curr_row[-1] + 1,
                    prev_row[j] + 1,
                    prev_row[j - 1] + cost,
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def compute_cer_wer(reference: str, hypothesis: str) -> dict[str, float]:
    """Compute both strict normalized and Sanskrit-ASR-tolerant CER/WER."""
    strict_ref = normalize_for_strict_eval(reference)
    strict_hyp = normalize_for_strict_eval(hypothesis)

    strict_ref_chars = list(strict_ref)
    strict_hyp_chars = list(strict_hyp)
    strict_cer = (
        _levenshtein_distance(strict_ref_chars, strict_hyp_chars)
        / max(1, len(strict_ref_chars))
    )

    strict_ref_words = strict_ref.split()
    strict_hyp_words = strict_hyp.split()
    strict_wer = (
        _levenshtein_distance(strict_ref_words, strict_hyp_words)
        / max(1, len(strict_ref_words))
    )

    tol_ref_chars = list(normalize_for_tolerant_eval(reference, strip_spaces=True))
    tol_hyp_chars = list(normalize_for_tolerant_eval(hypothesis, strip_spaces=True))
    tolerant_cer = (
        _levenshtein_distance(tol_ref_chars, tol_hyp_chars)
        / max(1, len(tol_ref_chars))
    )

    tol_ref_words = normalize_for_tolerant_eval(reference, strip_spaces=False).split()
    tol_hyp_words = normalize_for_tolerant_eval(hypothesis, strip_spaces=False).split()
    tolerant_wer = (
        _levenshtein_distance(tol_ref_words, tol_hyp_words)
        / max(1, len(tol_ref_words))
    )

    return {
        "strict_cer": round(float(strict_cer), 4),
        "strict_wer": round(float(strict_wer), 4),
        "tolerant_cer": round(float(tolerant_cer), 4),
        "tolerant_wer": round(float(tolerant_wer), 4),
    }


def _select_reference_clips(
    config: EvalConfig,
    out_dir: Path,
) -> tuple[list[np.ndarray], str | None, str]:
    """Select held-out validation clips (`val.jsonl` only, else tail slice of reference audio)."""
    val_manifest = Path(config.val_manifest)
    clips: list[np.ndarray] = []
    transcripts: list[str] = []

    if val_manifest.is_file():
        entries: list[dict[str, Any]] = []
        for line in val_manifest.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            entries.append(json.loads(stripped))

        if entries:
            rng = random.Random(config.seed)
            indices = list(range(len(entries)))
            rng.shuffle(indices)
            chosen_indices = sorted(indices[: min(config.num_val_clips, len(entries))])

            for idx in chosen_indices:
                item = entries[idx]
                raw_audio_ref = None
                for key in ("audio_path", "wav_path", "path", "audio", "file"):
                    if item.get(key):
                        raw_audio_ref = str(item[key])
                        break
                if not raw_audio_ref:
                    continue
                clip_path = _resolve_manifest_clip_path(raw_audio_ref, val_manifest)
                if not clip_path.is_file():
                    logger.warning("Validation clip not found: %s", clip_path)
                    continue
                audio = load_audio_mono(
                    clip_path,
                    target_sr=16000,
                    ffmpeg_bin=config.ffmpeg_bin,
                )
                clips.append(audio)
                for text_key in ("text", "transcript", "raw_text"):
                    if item.get(text_key):
                        transcripts.append(str(item[text_key]).strip())
                        break

    if clips:
        gap = np.zeros(int(16000 * 0.15), dtype=np.float32)
        joined: list[np.ndarray] = []
        for idx, clip in enumerate(clips):
            if idx > 0:
                joined.append(gap)
            joined.append(clip)
        ref_sample = np.concatenate(joined).astype(np.float32, copy=False)
        save_wav(out_dir / "reference_sample.wav", ref_sample, sample_rate=16000, clip=True)
        combined_text = " ".join(t for t in transcripts if t).strip() or None
        return clips, combined_text, f"val_manifest:{val_manifest}"

    logger.warning(
        "Validation manifest %s unavailable or empty; falling back to non-overlapping tail "
        "slice of reference audio %s.",
        val_manifest,
        config.reference_audio,
    )
    full_audio = load_audio_mono(
        config.reference_audio,
        target_sr=16000,
        ffmpeg_bin=config.ffmpeg_bin,
    )
    tail_target_samples = min(full_audio.size, 16000 * 25)
    if full_audio.size > 16000 * 30:
        tail_slice = full_audio[-tail_target_samples:]
    else:
        half = max(1, full_audio.size // 2)
        tail_slice = full_audio[half:] if full_audio.size > 16000 * 2 else full_audio

    save_wav(out_dir / "reference_sample.wav", tail_slice, sample_rate=16000, clip=True)

    num_splits = min(config.num_val_clips, max(1, tail_slice.size // 16000))
    split_segments = [
        seg.astype(np.float32, copy=False)
        for seg in np.array_split(tail_slice, num_splits)
        if seg.size > 0
    ]
    return split_segments, None, f"reference_audio_tail:{config.reference_audio}"


def _vad_trim_audio(
    audio: np.ndarray,
    sample_rate: int = 16000,
    vad_model: Any | None = None,
) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    if vad_model is not None:
        try:
            from silero_vad import get_speech_timestamps

            timestamps = get_speech_timestamps(
                torch.from_numpy(arr),
                vad_model,
                sampling_rate=sample_rate,
            )
            chunks = [arr[int(ts["start"]) : int(ts["end"])] for ts in timestamps]
            chunks = [c for c in chunks if c.size > 0]
            if chunks:
                return np.concatenate(chunks).astype(np.float32, copy=False)
        except Exception as exc:
            logger.debug("Silero VAD trim fallback to energy trim: %s", exc)

    # Energy fallback (keep samples exceeding -45 dBFS in 20 ms frames)
    frame_len = max(1, int(round(sample_rate * 0.02)))
    threshold = 10.0 ** (-45.0 / 20.0)
    active_chunks: list[np.ndarray] = []
    for start in range(0, arr.size, frame_len):
        frame = arr[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
        if rms > threshold:
            active_chunks.append(frame)
    if active_chunks:
        return np.concatenate(active_chunks).astype(np.float32, copy=False)
    return arr


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return (vec / norm).astype(np.float32, copy=False)


def _extract_wavlm_embedding(
    audio: np.ndarray,
    feature_extractor: Any,
    sv_model: Any,
    device: torch.device,
) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Cannot extract speaker embedding from empty audio.")

    chunks: list[np.ndarray] = []
    if arr.size <= _WAVLM_MAX_CHUNK_SAMPLES:
        chunks.append(arr)
    else:
        for start in range(0, arr.size, _WAVLM_MAX_CHUNK_SAMPLES):
            piece = arr[start : start + _WAVLM_MAX_CHUNK_SAMPLES]
            if piece.size >= 3200:  # >= 200ms
                chunks.append(piece)
        if not chunks:
            chunks.append(arr[:_WAVLM_MAX_CHUNK_SAMPLES])

    chunk_embs: list[np.ndarray] = []
    with torch.inference_mode():
        for chunk in chunks:
            inputs = feature_extractor(
                chunk,
                sampling_rate=16000,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = sv_model(**inputs)
            emb = outputs.embeddings.detach().float().cpu().numpy().reshape(-1)
            chunk_embs.append(_l2_normalize(emb))

    mean_emb = np.mean(np.stack(chunk_embs, axis=0), axis=0)
    return _l2_normalize(mean_emb)


def _compute_speaker_similarities(
    config: EvalConfig,
    val_clips: list[np.ndarray],
    base_audio: np.ndarray,
    passage_audio: np.ndarray,
    shorts_audio: np.ndarray,
) -> dict[str, float]:
    """Stage 3: Compute WavLM XVector speaker similarities on VAD-trimmed 16 kHz audio."""
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    vad_model: Any | None = None
    try:
        from silero_vad import load_silero_vad

        vad_model = load_silero_vad()
    except Exception as exc:
        logger.warning("Could not load Silero VAD for eval trimming (%s); using energy trim.", exc)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_str = str(config.cache_dir) if config.cache_dir is not None else None
    feature_extractor: Any = None
    sv_model: Any = None

    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained(
            config.speaker_sim_model_id,
            local_files_only=config.local_files_only,
            cache_dir=cache_str,
        )
        sv_model = AutoModelForAudioXVector.from_pretrained(
            config.speaker_sim_model_id,
            local_files_only=config.local_files_only,
            cache_dir=cache_str,
        )
        sv_model.to(device)
        sv_model.eval()

        val_embs = [
            _extract_wavlm_embedding(
                _vad_trim_audio(clip, sample_rate=16000, vad_model=vad_model),
                feature_extractor=feature_extractor,
                sv_model=sv_model,
                device=device,
            )
            for clip in val_clips
        ]
        base_emb = _extract_wavlm_embedding(
            _vad_trim_audio(base_audio, sample_rate=16000, vad_model=vad_model),
            feature_extractor=feature_extractor,
            sv_model=sv_model,
            device=device,
        )
        passage_emb = _extract_wavlm_embedding(
            _vad_trim_audio(passage_audio, sample_rate=16000, vad_model=vad_model),
            feature_extractor=feature_extractor,
            sv_model=sv_model,
            device=device,
        )
        shorts_emb = _extract_wavlm_embedding(
            _vad_trim_audio(shorts_audio, sample_rate=16000, vad_model=vad_model),
            feature_extractor=feature_extractor,
            sv_model=sv_model,
            device=device,
        )
    finally:
        if sv_model is not None:
            del sv_model
        if feature_extractor is not None:
            del feature_extractor
        if vad_model is not None:
            del vad_model
        _cleanup_cuda()

    if len(val_embs) >= 2:
        pair_sims = [
            float(np.dot(val_embs[i], val_embs[j]))
            for i in range(len(val_embs))
            for j in range(i + 1, len(val_embs))
        ]
        self_consistency_sim = float(np.mean(pair_sims))
    else:
        self_consistency_sim = 1.0

    base_cosine_sim = float(np.mean([float(np.dot(base_emb, v)) for v in val_embs]))
    passage_cosine_sim = float(np.mean([float(np.dot(passage_emb, v)) for v in val_embs]))
    shorts_cosine_sim = float(np.mean([float(np.dot(shorts_emb, v)) for v in val_embs]))
    finetuned_cosine_sim = 0.5 * (passage_cosine_sim + shorts_cosine_sim)

    return {
        "self_consistency_sim": round(self_consistency_sim, 4),
        "base_cosine_sim": round(base_cosine_sim, 4),
        "passage_cosine_sim": round(passage_cosine_sim, 4),
        "shorts_cosine_sim": round(shorts_cosine_sim, 4),
        "finetuned_cosine_sim": round(finetuned_cosine_sim, 4),
        "similarity_gain": round(finetuned_cosine_sim - base_cosine_sim, 4),
    }


def _load_faster_whisper_model(config: EvalConfig) -> tuple[Any, str]:
    from faster_whisper import WhisperModel

    download_root = str(config.cache_dir) if config.cache_dir is not None else None
    use_cuda = False
    if torch.cuda.is_available():
        sample = query_gpu_memory_mb()
        free_mb = (
            (sample.total_mb - sample.used_mb)
            if sample.total_mb is not None
            else 4096.0
        )
        use_cuda = free_mb >= 2800.0

    if use_cuda:
        _register_windows_cuda_dlls()
        try:
            model = WhisperModel(
                config.asr_model_id,
                device="cuda",
                compute_type="int8",
                download_root=download_root,
                local_files_only=config.local_files_only,
            )
            return model, "cuda:int8"
        except Exception as exc:
            logger.warning(
                "faster-whisper CUDA int8 init failed (%s); falling back to CPU int8.",
                exc,
            )

    model = WhisperModel(
        config.asr_model_id,
        device="cpu",
        compute_type="int8",
        download_root=download_root,
        local_files_only=config.local_files_only,
    )
    return model, "cpu:int8"


def _run_asr_evaluation(
    config: EvalConfig,
    reference_wav: Path,
    passage_wav: Path,
    shorts_wav: Path,
    reference_truth: str | None,
    passage_truth: str,
    shorts_truth: str,
) -> dict[str, Any]:
    """Stage 4: Local `faster-whisper` ASR calibration & pronunciation CER/WER check."""
    asr_model: Any = None
    try:
        asr_model, asr_device = _load_faster_whisper_model(config)

        def _transcribe(path: Path) -> str:
            audio_arg: str | np.ndarray = (
                load_audio_mono(path, target_sr=16000, ffmpeg_bin=config.ffmpeg_bin)
                if type(asr_model).__module__.startswith("faster_whisper")
                else str(path)
            )
            segments, _ = asr_model.transcribe(
                audio_arg,
                language="hi",
                beam_size=5,
                condition_on_previous_text=False,
            )
            return " ".join(s.text.strip() for s in segments if s.text and s.text.strip()).strip()

        ref_hyp = _transcribe(reference_wav)
        passage_hyp = _transcribe(passage_wav)
        shorts_hyp = _transcribe(shorts_wav)
    finally:
        if asr_model is not None:
            del asr_model
        _cleanup_cuda()

    ref_metrics = (
        compute_cer_wer(reference_truth, ref_hyp)
        if reference_truth
        else {
            "strict_cer": None,
            "strict_wer": None,
            "tolerant_cer": None,
            "tolerant_wer": None,
        }
    )
    passage_metrics = compute_cer_wer(passage_truth, passage_hyp)
    shorts_metrics = compute_cer_wer(shorts_truth, shorts_hyp)

    return {
        "asr_device": asr_device,
        "reference": {
            "transcript_truth": reference_truth,
            "transcript_asr": ref_hyp,
            **ref_metrics,
        },
        "passage": {
            "transcript_truth": passage_truth,
            "transcript_asr": passage_hyp,
            **passage_metrics,
        },
        "shorts": {
            "transcript_truth": shorts_truth,
            "transcript_asr": shorts_hyp,
            **shorts_metrics,
        },
    }


def _render_judge_rubric(report: dict[str, Any], out_dir: Path) -> str:
    artifacts = report["artifacts"]
    sim = report["speaker_similarity"]
    asr = report["asr_metrics"]
    vram = report["vram"]
    checks = report["checks"]

    ref_cer = asr["reference"].get("tolerant_cer")
    ref_cer_str = f"{ref_cer:.4f}" if isinstance(ref_cer, (int, float)) else "N/A (tail fallback)"

    return f"""# Independent Agent-as-Judge Listening & Pronunciation Rubric

## 1. Evaluation Artifacts (Listen & Compare Directly)
- **Held-out Reference Voice**: `{artifacts["reference_sample_wav"]}`
- **Un-finetuned Base Baseline (`facebook/mms-tts-hin`)**: `{artifacts["base_baseline_wav"]}`
- **Fine-Tuned Passage Narration**: `{artifacts["passage_eval_wav"]}`
- **Fine-Tuned YouTube Shorts Narration**: `{artifacts["shorts_eval_wav"]}`
- **Machine-Readable Metrics Report**: `{artifacts["eval_report_json"]}`

## 2. Automated Pre-Check Summary
- **VRAM Guard (`<= {vram["limit_mb"]:.0f} MB`)**: peak total `{vram["peak_gpu_total_vram_mb"]:.1f} MB` (PyTorch `{vram["peak_torch_vram_mb"]:.1f} MB`) -> `{"PASS" if checks["vram_pass"] else "FAIL"}`
- **Audio Validity**: `{"PASS" if checks["audio_valid_pass"] else "FAIL"}`
- **Speaker Similarity (`microsoft/wavlm-base-plus-sv`)**:
  - Fine-tuned cosine similarity: `{sim["finetuned_cosine_sim"]:.4f}` (Base: `{sim["base_cosine_sim"]:.4f}`, Gain: `{sim["similarity_gain"]:+.4f}`, Self-consistency: `{sim["self_consistency_sim"]:.4f}`) -> `{"PASS" if checks["speaker_sim_pass"] else "FAIL"}`
- **ASR Intelligibility (`faster-whisper`, `language="hi"`)**:
  - Reference calibration tolerant CER: `{ref_cer_str}`
  - Passage tolerant CER / WER: `{asr["passage"]["tolerant_cer"]:.4f}` / `{asr["passage"]["tolerant_wer"]:.4f}` (Strict CER: `{asr["passage"]["strict_cer"]:.4f}`)
  - Shorts tolerant CER / WER: `{asr["shorts"]["tolerant_cer"]:.4f}` / `{asr["shorts"]["tolerant_wer"]:.4f}` (Strict CER: `{asr["shorts"]["strict_cer"]:.4f}`)
  - ASR Pass: `{"PASS" if checks["asr_pass"] else "FAIL"}`

## 3. Scoring Dimensions (1–5 Scale)
**Pass Threshold**: Each individual dimension **>= 3** AND overall mean **>= 3.8 / 5.0**.

| # | Dimension | Evaluation Focus | Score (1–5) | Notes |
|---|---|---|---|---|
| 1 | **Voice & Tone Match** | Timbre, female vocal register, warmth, and cadence match against `{Path(artifacts["reference_sample_wav"]).name}` with clear improvement over `{Path(artifacts["base_baseline_wav"]).name}` | _ / 5 | |
| 2 | **Vowel Length Accuracy** | Clear distinction between short and long vowels (`अ/आ, इ/ई, उ/ऊ, ए/ऐ, ओ/औ`) and vocalic `ऋ` (`रि`) | _ / 5 | |
| 3 | **Consonant Articulation** | Crisp aspirated vs. unaspirated stops (`क/ख, ग/घ, त/थ, द/ध, प/फ, ब/भ`), retroflex vs. dental (`ट/त, ड/द, ण/न, श/ष/स`), and nukta (`ज़, फ़, क़`) | _ / 5 | |
| 4 | **Sanskrit Clusters, Visarga & Schwa Retention** | Accurate clusters (`क्ष, त्र, ज्ञ, श्र`), visarga (`ः`), anusvara (`ं`), and schwa retention in `धर्मक्षेत्रे`, `सत्यमेव जयते`, `कर्मण्येवाधिकारस्ते`, `योगश्चित्तवृत्तिनिरोधः`, `शान्तिः`, `प्रज्ञा` | _ / 5 | |
| 5 | **Naturalness & Audio Cleanliness** | Natural clause/section pauses, clean transitions, and absence of metallic buzz, clicks, clipping, or robotic artifacts | _ / 5 | |

**Overall Mean Score**: `_ / 5.0`
**Final Judge Verdict**: `PASS / FAIL`
"""


def run_evaluation(config: EvalConfig) -> dict[str, Any]:
    """Run sequential 4-stage acceptance evaluation within <= 4096 MB GPU VRAM."""
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    passage_path = Path(config.passage_path)
    if not passage_path.is_file():
        raise FileNotFoundError(f"Evaluation passage file not found: {passage_path}")
    passage_text = passage_path.read_text(encoding="utf-8")

    shorts_script = parse_shorts_script(config.shorts_script_path)
    shorts_spoken_text = shorts_script.spoken_text

    base_wav_path = out_dir / "base_baseline.wav"
    passage_wav_path = out_dir / "passage_eval.wav"
    shorts_wav_path = out_dir / "shorts_eval.wav"
    ref_wav_path = out_dir / "reference_sample.wav"
    report_path = out_dir / "eval_report.json"
    rubric_path = out_dir / "judge_rubric.md"

    val_clips, ref_truth_text, ref_source = _select_reference_clips(config, out_dir=out_dir)

    with VramMonitor(
        poll_interval_ms=config.poll_interval_ms,
        limit_mb=config.vram_limit_mb,
        raise_on_exceed=True,
    ) as mon:
        # Stage 1: Base facebook/mms-tts-hin baseline synthesis -> unload
        synth_base: VoiceSynthesizer | None = None
        try:
            synth_base = VoiceSynthesizer(
                model_dir=config.base_model_id,
                device="auto",
                fp16=False,
                local_files_only=config.local_files_only,
                cache_dir=config.cache_dir,
            )
            from hindi_voice_clone.config import InferConfig

            base_infer_cfg = InferConfig(
                model_dir=Path(config.model_dir),
                seed=config.seed,
                vram_limit_mb=config.vram_limit_mb,
                poll_interval_ms=config.poll_interval_ms,
                local_files_only=config.local_files_only,
                cache_dir=config.cache_dir,
            )
            synthesize_to_file(
                text=passage_text,
                out_path=base_wav_path,
                config=base_infer_cfg,
                synthesizer=synth_base,
                monitor_vram=False,
            )
        finally:
            if synth_base is not None:
                synth_base.unload()
                del synth_base
            _cleanup_cuda()

        # Stage 2: Fine-tuned model synthesis (passage_eval.wav + shorts_eval.wav) -> unload
        synth_ft: VoiceSynthesizer | None = None
        try:
            synth_ft = VoiceSynthesizer(
                model_dir=config.model_dir,
                device="auto",
                fp16=False,
                local_files_only=config.local_files_only,
                cache_dir=config.cache_dir,
            )
            ft_infer_cfg = InferConfig(
                model_dir=Path(config.model_dir),
                seed=config.seed,
                vram_limit_mb=config.vram_limit_mb,
                poll_interval_ms=config.poll_interval_ms,
                local_files_only=config.local_files_only,
                cache_dir=config.cache_dir,
            )
            passage_summary = synthesize_to_file(
                text=passage_text,
                out_path=passage_wav_path,
                config=ft_infer_cfg,
                synthesizer=synth_ft,
                monitor_vram=False,
            )
            shorts_cfg = ShortsConfig(
                model_dir=Path(config.model_dir),
                script_path=Path(config.shorts_script_path),
                out_wav=shorts_wav_path,
                seed=config.seed,
                vram_limit_mb=config.vram_limit_mb,
                poll_interval_ms=config.poll_interval_ms,
                local_files_only=config.local_files_only,
                cache_dir=config.cache_dir,
                ffmpeg_bin=config.ffmpeg_bin,
                ffprobe_bin=config.ffprobe_bin,
            )
            shorts_summary = generate_shorts_narration(
                config=shorts_cfg,
                synthesizer=synth_ft,
                monitor_vram=False,
            )
        finally:
            if synth_ft is not None:
                synth_ft.unload()
                del synth_ft
            _cleanup_cuda()

        # Load generated 16 kHz mono waveforms for Stage 3 speaker similarity
        base_audio = load_audio_mono(base_wav_path, target_sr=16000, ffmpeg_bin=config.ffmpeg_bin)
        passage_audio = load_audio_mono(
            passage_wav_path, target_sr=16000, ffmpeg_bin=config.ffmpeg_bin
        )
        shorts_audio = load_audio_mono(shorts_wav_path, target_sr=16000, ffmpeg_bin=config.ffmpeg_bin)

        # Stage 3: microsoft/wavlm-base-plus-sv speaker similarity -> unload
        speaker_sim = _compute_speaker_similarities(
            config=config,
            val_clips=val_clips,
            base_audio=base_audio,
            passage_audio=passage_audio,
            shorts_audio=shorts_audio,
        )

        # Stage 4: faster-whisper ASR calibration & CER/WER -> unload
        asr_metrics = _run_asr_evaluation(
            config=config,
            reference_wav=ref_wav_path,
            passage_wav=passage_wav_path,
            shorts_wav=shorts_wav_path,
            reference_truth=ref_truth_text,
            passage_truth=passage_text,
            shorts_truth=shorts_spoken_text,
        )

    assert mon.stats is not None
    vram_stats = {
        "limit_mb": mon.stats.limit_mb,
        "peak_gpu_total_vram_mb": mon.stats.peak_gpu_total_vram_mb,
        "peak_torch_vram_mb": mon.stats.peak_torch_vram_mb,
        "peak_torch_reserved_mb": mon.stats.peak_torch_reserved_mb,
        "exceeded": mon.stats.exceeded,
        "query_source": mon.stats.query_source,
    }

    passage_audio_metrics = measure_audio_metrics(passage_audio, sample_rate=16000)
    shorts_audio_metrics = measure_audio_metrics(shorts_audio, sample_rate=16000)

    def _is_valid_audio(m: Any) -> bool:
        return (
            m.duration_sec > 0.0
            and m.peak_abs < 1.0
            and m.clipping_ratio == 0.0
            and m.non_silent_ratio >= 0.45
            and not m.has_silence_only_segments
        )

    vram_pass = not vram_stats["exceeded"] and vram_stats["peak_gpu_total_vram_mb"] <= config.vram_limit_mb
    audio_valid_pass = _is_valid_audio(passage_audio_metrics) and _is_valid_audio(shorts_audio_metrics)
    speaker_sim_pass = (
        speaker_sim["finetuned_cosine_sim"] >= config.min_finetuned_sim
        and speaker_sim["similarity_gain"] >= config.min_sim_improvement
    )

    ref_tol_cer = asr_metrics["reference"].get("tolerant_cer")
    passage_cer_ceiling = max(
        config.max_passage_tolerant_cer,
        (float(ref_tol_cer) + 0.08) if ref_tol_cer is not None else 0.0,
    )
    asr_pass = (
        asr_metrics["passage"]["tolerant_cer"] <= passage_cer_ceiling
        and asr_metrics["shorts"]["tolerant_cer"] <= config.max_shorts_tolerant_cer
    )
    overall_pass = bool(vram_pass and audio_valid_pass and speaker_sim_pass and asr_pass)

    report: dict[str, Any] = {
        "passed": overall_pass,
        "model_dir": str(config.model_dir),
        "base_model_id": config.base_model_id,
        "reference_selection_source": ref_source,
        "num_reference_clips": len(val_clips),
        "voxceleb_reference_note": (
            "microsoft/wavlm-base-plus-sv reports ~0.86 VoxCeleb1-O verification reference "
            "similarity; local fine-tuning passes when finetuned_cosine_sim >= "
            f"{config.min_finetuned_sim:.2f} and improvement over base >= "
            f"{config.min_sim_improvement:.2f}."
        ),
        "thresholds": {
            "vram_limit_mb": config.vram_limit_mb,
            "min_finetuned_sim": config.min_finetuned_sim,
            "min_sim_improvement": config.min_sim_improvement,
            "max_passage_tolerant_cer": round(passage_cer_ceiling, 4),
            "max_shorts_tolerant_cer": config.max_shorts_tolerant_cer,
        },
        "checks": {
            "vram_pass": vram_pass,
            "audio_valid_pass": audio_valid_pass,
            "speaker_sim_pass": speaker_sim_pass,
            "asr_pass": asr_pass,
        },
        "vram": vram_stats,
        "speaker_similarity": speaker_sim,
        "asr_metrics": asr_metrics,
        "audio_metrics": {
            "passage": passage_summary["audio_metrics"],
            "shorts": shorts_summary["audio_metrics"],
        },
        "artifacts": {
            "reference_sample_wav": str(ref_wav_path.resolve()),
            "base_baseline_wav": str(base_wav_path.resolve()),
            "passage_eval_wav": str(passage_wav_path.resolve()),
            "shorts_eval_wav": str(shorts_wav_path.resolve()),
            "shorts_manifest_json": str(shorts_summary["manifest_path"]),
            "eval_report_json": str(report_path.resolve()),
            "judge_rubric_md": str(rubric_path.resolve()),
        },
    }

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rubric_path.write_text(_render_judge_rubric(report, out_dir=out_dir), encoding="utf-8")
    return report


__all__ = [
    "compute_cer_wer",
    "normalize_for_strict_eval",
    "normalize_for_tolerant_eval",
    "run_evaluation",
]
