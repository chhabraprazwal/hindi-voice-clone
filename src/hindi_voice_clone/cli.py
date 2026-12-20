"""Typer CLI entrypoint for `hindi-voice-clone`."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from hindi_voice_clone.audio_utils import discover_ffmpeg
from hindi_voice_clone.config import (
    DEFAULT_ASR_MODEL_ID,
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_SPEAKER_SIM_MODEL_ID,
    DEFAULT_VRAM_LIMIT_MB,
    EvalConfig,
    InferConfig,
    PrepConfig,
    ShortsConfig,
    TrainConfig,
    resolve_default_source_audio,
)
from hindi_voice_clone.eval_metrics import run_evaluation
from hindi_voice_clone.infer import synthesize_to_file
from hindi_voice_clone.shorts import generate_shorts_narration
from hindi_voice_clone.vram_guard import check_gpu_readiness

app = typer.Typer(
    name="hindi-voice-clone",
    help="Local Hindi & Sanskrit voice-cloning TTS training and YouTube Shorts narration.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _render_kv_table(title: str, rows: list[tuple[str, str]], style: str = "cyan") -> None:
    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_column("Key", style="bold")
    table.add_column("Value")
    for key, val in rows:
        table.add_row(key, val)
    console.print(Panel(table, title=title, border_style=style))


@app.command()
def doctor(
    limit_mb: Annotated[float, typer.Option(help="Hard total GPU VRAM ceiling in MiB.")] = DEFAULT_VRAM_LIMIT_MB,
    source_audio: Annotated[Path | None, typer.Option(help="Voice sample path to check.")] = None,
    ffmpeg_bin: Annotated[str | None, typer.Option(help="Explicit ffmpeg executable path.")] = None,
    ffprobe_bin: Annotated[str | None, typer.Option(help="Explicit ffprobe executable path.")] = None,
) -> None:
    """Verify local GPU VRAM, CUDA/PyTorch, FFmpeg, dependencies, and voice sample."""
    readiness = check_gpu_readiness(limit_mb=limit_mb)
    sample_path = source_audio or resolve_default_source_audio()

    ffmpeg_status = "MISSING"
    try:
        ff_bin, fp_bin = discover_ffmpeg(ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
        ffmpeg_status = f"OK ({ff_bin}, {fp_bin})"
        ffmpeg_ok = True
    except FileNotFoundError as exc:
        ffmpeg_status = f"MISSING ({exc})"
        ffmpeg_ok = False

    pkg_checks = {}
    for pkg in ("torch", "torchaudio", "transformers", "silero_vad", "faster_whisper", "numba", "soundfile"):
        pkg_checks[pkg] = importlib.util.find_spec(pkg) is not None

    vram_line = (
        f"{readiness.used_vram_mb:.1f} / {readiness.total_vram_mb:.1f} MiB "
        f"(free {readiness.free_vram_mb:.1f} MiB, via {readiness.query_source})"
        if readiness.used_vram_mb is not None and readiness.total_vram_mb is not None
        else f"unavailable ({readiness.query_source})"
    )

    rows = [
        ("PyTorch / CUDA", f"{readiness.torch_version} (CUDA {readiness.cuda_version or 'N/A'})"),
        ("GPU Available", f"{readiness.cuda_available} ({readiness.device_name or 'CPU only'})"),
        ("GPU VRAM", vram_line),
        ("VRAM Within Limit", f"{readiness.within_limit} (<= {readiness.limit_mb:.0f} MiB)"),
        ("FFmpeg / FFprobe", ffmpeg_status),
        ("Voice Sample", f"{sample_path} ({'FOUND' if sample_path.is_file() else 'MISSING'})"),
        (
            "Core Packages",
            ", ".join(f"{k}:{'ok' if v else 'missing'}" for k, v in pkg_checks.items()),
        ),
    ]
    all_ok = readiness.within_limit and ffmpeg_ok and all(pkg_checks.values())
    _render_kv_table("Environment Doctor", rows, style="green" if all_ok else "yellow")


@app.command()
def prepare(
    source_audio: Annotated[Path, typer.Option(help="Input voice recording path.")] = resolve_default_source_audio(),
    interim_dir: Annotated[Path, typer.Option(help="Interim 16kHz decoded directory.")] = Path("data/interim"),
    out_dir: Annotated[Path, typer.Option(help="Processed dataset directory.")] = Path("data/processed"),
    asr_model: Annotated[str, typer.Option(help="faster-whisper model ID or local path.")] = DEFAULT_ASR_MODEL_ID,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Rebuild existing dataset artifacts.")] = False,
    local_files_only: Annotated[bool, typer.Option("--local-files-only", help="Use cached/local models only.")] = False,
    cache_dir: Annotated[Path | None, typer.Option(help="Local Hugging Face / ASR cache directory.")] = None,
    ffmpeg_bin: Annotated[str | None, typer.Option(help="Explicit ffmpeg executable path.")] = None,
    ffprobe_bin: Annotated[str | None, typer.Option(help="Explicit ffprobe executable path.")] = None,
) -> None:
    """Decode voice sample, run Silero VAD segmentation, QC, local ASR, and train/val split."""
    from hindi_voice_clone.dataset_prep import prepare_dataset

    config = PrepConfig(
        source_audio=source_audio,
        interim_dir=interim_dir,
        out_dir=out_dir,
        asr_model_id=asr_model,
        overwrite=overwrite,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    summary: dict[str, Any] = prepare_dataset(config)
    rows = [(str(k), str(v)) for k, v in summary.items()]
    _render_kv_table("Dataset Preparation Complete", rows, style="green")


@app.command()
def train(
    dataset_dir: Annotated[Path, typer.Option(help="Processed dataset directory with train.jsonl/val.jsonl.")] = Path("data/processed"),
    base_train_dir: Annotated[Path, typer.Option(help="Assembled MMS-HIN + discriminator training dir.")] = Path("artifacts/base_vits_hin_train"),
    output_dir: Annotated[Path, typer.Option(help="Checkpoint and exported model output directory.")] = Path("artifacts/checkpoints"),
    epochs: Annotated[int, typer.Option(min=1, help="Number of fine-tuning epochs.")] = 100,
    max_steps: Annotated[int | None, typer.Option(min=1, help="Optional maximum optimizer steps.")] = None,
    batch_size: Annotated[int, typer.Option(min=1, help="Training microbatch size.")] = 2,
    grad_accum: Annotated[int, typer.Option(min=1, help="Gradient accumulation steps.")] = 1,
    lr: Annotated[float, typer.Option(help="Base generator/discriminator learning rate.")] = 5e-5,
    text_encoder_lr_scale: Annotated[float, typer.Option(min=0.0, max=1.0, help="LR scale for text_encoder.")] = 0.2,
    freeze_text_encoder: Annotated[bool, typer.Option("--freeze-text-encoder/--no-freeze-text-encoder", help="Freeze text_encoder weights.")] = True,
    fp16: Annotated[bool, typer.Option("--fp16/--no-fp16", help="Use AMP FP16 mixed precision.")] = True,
    resume: Annotated[Path | None, typer.Option(help="Resume from checkpoint (.pt).")] = None,
    vram_limit_mb: Annotated[float, typer.Option(help="Hard GPU total VRAM limit in MiB.")] = DEFAULT_VRAM_LIMIT_MB,
    local_files_only: Annotated[bool, typer.Option("--local-files-only", help="Use cached/local models only.")] = False,
    cache_dir: Annotated[Path | None, typer.Option(help="Local Hugging Face cache directory.")] = None,
) -> None:
    """Fine-tune `facebook/mms-tts-hin` VITS locally within the 4 GB VRAM limit."""
    from hindi_voice_clone.train import train_voice_model

    config = TrainConfig(
        dataset_dir=dataset_dir,
        base_train_dir=base_train_dir,
        output_dir=output_dir,
        epochs=epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        text_encoder_lr_scale=text_encoder_lr_scale,
        freeze_text_encoder=freeze_text_encoder,
        fp16=fp16,
        resume=resume,
        vram_limit_mb=vram_limit_mb,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    )
    metrics: dict[str, Any] = train_voice_model(config)
    rows = [(str(k), str(v)) for k, v in metrics.items()]
    _render_kv_table("Training Complete", rows, style="green")


@app.command()
def infer(
    model_dir: Annotated[Path, typer.Option(help="Fine-tuned VitsModel directory or HF model ID.")] = Path("artifacts/checkpoints/best"),
    text: Annotated[str | None, typer.Option(help="Direct Hindi/Sanskrit Devanagari text to synthesize.")] = None,
    text_file: Annotated[Path | None, typer.Option(help="Path to UTF-8 text file to synthesize.")] = None,
    out: Annotated[Path, typer.Option(help="Output 16-bit PCM WAV path.")] = Path("outputs/passage_eval.wav"),
    device: Annotated[str, typer.Option(help="Target device ('auto', 'cuda', or 'cpu').")] = "auto",
    fp16: Annotated[bool, typer.Option("--fp16/--no-fp16", help="Enable FP16 autocast on CUDA.")] = False,
    speaking_rate: Annotated[float, typer.Option(min=0.75, max=1.35, help="Speaking rate multiplier.")] = 1.0,
    noise_scale: Annotated[float, typer.Option(min=0.0, max=2.0, help="VITS latent noise scale.")] = 0.667,
    noise_scale_duration: Annotated[float, typer.Option(min=0.0, max=2.0, help="VITS duration predictor noise scale.")] = 0.8,
    seed: Annotated[int, typer.Option(help="Deterministic RNG seed.")] = 42,
    output_sample_rate: Annotated[int | None, typer.Option(help="Optional output sample rate (e.g. 44100).")] = None,
    lexicon_path: Annotated[Path | None, typer.Option(help="Optional JSON pronunciation override lexicon.")] = None,
    local_files_only: Annotated[bool, typer.Option("--local-files-only", help="Use cached/local models only.")] = False,
    cache_dir: Annotated[Path | None, typer.Option(help="Local Hugging Face cache directory.")] = None,
) -> None:
    """Synthesize Hindi/Sanskrit text locally into a 16-bit PCM WAV file."""
    if text is None and text_file is None:
        raise typer.BadParameter("Provide either --text or --text-file.")
    if text is not None and text_file is not None:
        raise typer.BadParameter("Provide only one of --text or --text-file, not both.")

    if text_file is not None:
        if not text_file.is_file():
            raise typer.BadParameter(f"Text file not found: {text_file}")
        resolved_text = text_file.read_text(encoding="utf-8")
    else:
        resolved_text = text or ""

    config = InferConfig(
        model_dir=model_dir,
        device=device,
        fp16=fp16,
        speaking_rate=speaking_rate,
        noise_scale=noise_scale,
        noise_scale_duration=noise_scale_duration,
        seed=seed,
        output_sample_rate=output_sample_rate,
        lexicon_path=lexicon_path,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    )
    result = synthesize_to_file(resolved_text, out_path=out, config=config)
    rows = [
        ("Output WAV", str(result["out_wav"])),
        ("Sample Rate", f"{result['sample_rate']} Hz"),
        ("Duration", f"{result['duration_sec']:.2f} s"),
        ("Clauses", str(result["num_clauses"])),
        ("Peak Abs / Clipping", f"{result['audio_metrics']['peak_abs']:.4f} / {result['audio_metrics']['clipping_ratio']:.6f}"),
        ("Peak VRAM (Total / Torch)", f"{result['peak_gpu_total_vram_mb']:.1f} / {result['peak_torch_vram_mb']:.1f} MiB"),
    ]
    _render_kv_table("Inference Complete", rows, style="green")


@app.command()
def shorts(
    model_dir: Annotated[Path, typer.Option(help="Fine-tuned VitsModel directory or HF model ID.")] = Path("artifacts/checkpoints/best"),
    script: Annotated[Path, typer.Option(help="Shorts script path (.txt, .md, or .json).")] = Path("assets/eval_texts/shorts_script.md"),
    out: Annotated[Path, typer.Option(help="Output WAV path.")] = Path("outputs/shorts_eval.wav"),
    mp3: Annotated[bool, typer.Option("--mp3/--no-mp3", help="Also encode an MP3 alongside WAV.")] = False,
    mp3_bitrate: Annotated[str, typer.Option(help="MP3 encoding bitrate if --mp3 is enabled.")] = "192k",
    device: Annotated[str, typer.Option(help="Target device ('auto', 'cuda', or 'cpu').")] = "auto",
    fp16: Annotated[bool, typer.Option("--fp16/--no-fp16", help="Enable FP16 autocast on CUDA.")] = False,
    speaking_rate: Annotated[float, typer.Option(min=0.75, max=1.35, help="Speaking rate multiplier.")] = 1.0,
    noise_scale: Annotated[float, typer.Option(min=0.0, max=2.0, help="VITS latent noise scale.")] = 0.667,
    noise_scale_duration: Annotated[float, typer.Option(min=0.0, max=2.0, help="VITS duration predictor noise scale.")] = 0.8,
    seed: Annotated[int, typer.Option(help="Deterministic RNG seed.")] = 42,
    output_sample_rate: Annotated[int | None, typer.Option(help="Optional output sample rate (e.g. 44100).")] = None,
    lexicon_path: Annotated[Path | None, typer.Option(help="Optional JSON pronunciation override lexicon.")] = None,
    local_files_only: Annotated[bool, typer.Option("--local-files-only", help="Use cached/local models only.")] = False,
    cache_dir: Annotated[Path | None, typer.Option(help="Local Hugging Face cache directory.")] = None,
    ffmpeg_bin: Annotated[str | None, typer.Option(help="Explicit ffmpeg executable path.")] = None,
    ffprobe_bin: Annotated[str | None, typer.Option(help="Explicit ffprobe executable path.")] = None,
) -> None:
    """Generate YouTube Shorts narration WAV (+ optional MP3) and timing manifest JSON."""
    config = ShortsConfig(
        model_dir=model_dir,
        script_path=script,
        out_wav=out,
        emit_mp3=mp3,
        mp3_bitrate=mp3_bitrate,
        device=device,
        fp16=fp16,
        speaking_rate=speaking_rate,
        noise_scale=noise_scale,
        noise_scale_duration=noise_scale_duration,
        seed=seed,
        output_sample_rate=output_sample_rate,
        lexicon_path=lexicon_path,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    manifest = generate_shorts_narration(config)
    rows = [
        ("Output WAV", str(manifest["out_wav"])),
        ("Output MP3", str(manifest["out_mp3"] or "N/A")),
        ("Manifest JSON", str(manifest["manifest_path"])),
        ("Duration", f"{manifest['total_duration_sec']:.2f} s"),
        ("Sections / Clauses", f"{len(manifest['sections'])} / {len(manifest['clauses'])}"),
        ("Peak VRAM (Total / Torch)", f"{manifest['peak_gpu_total_vram_mb']:.1f} / {manifest['peak_torch_vram_mb']:.1f} MiB"),
    ]
    _render_kv_table("YouTube Shorts Narration Complete", rows, style="green")


@app.command()
def evaluate(
    model_dir: Annotated[Path, typer.Option(help="Fine-tuned VitsModel directory.")] = Path("artifacts/checkpoints/best"),
    base_model_id: Annotated[str, typer.Option(help="Un-finetuned base TTS model ID.")] = DEFAULT_BASE_MODEL_ID,
    reference_audio: Annotated[Path, typer.Option(help="Fallback reference audio path if val.jsonl absent.")] = resolve_default_source_audio(),
    val_manifest: Annotated[Path, typer.Option(help="Held-out validation manifest JSONL.")] = Path("data/processed/val.jsonl"),
    passage_path: Annotated[Path, typer.Option(help="Representative Hindi/Sanskrit passage text file.")] = Path("assets/eval_texts/test_passage.txt"),
    shorts_script_path: Annotated[Path, typer.Option(help="Representative Shorts script path.")] = Path("assets/eval_texts/shorts_script.md"),
    out_dir: Annotated[Path, typer.Option(help="Directory for eval WAVs, report JSON, and judge rubric.")] = Path("outputs/eval"),
    speaker_sim_model_id: Annotated[str, typer.Option(help="Speaker verification model ID.")] = DEFAULT_SPEAKER_SIM_MODEL_ID,
    asr_model_id: Annotated[str, typer.Option(help="faster-whisper ASR calibration model ID.")] = DEFAULT_ASR_MODEL_ID,
    num_val_clips: Annotated[int, typer.Option(min=1, help="Number of held-out validation clips to sample.")] = 5,
    local_files_only: Annotated[bool, typer.Option("--local-files-only", help="Use cached/local models only.")] = False,
    cache_dir: Annotated[Path | None, typer.Option(help="Local Hugging Face / ASR cache directory.")] = None,
    ffmpeg_bin: Annotated[str | None, typer.Option(help="Explicit ffmpeg executable path.")] = None,
    ffprobe_bin: Annotated[str | None, typer.Option(help="Explicit ffprobe executable path.")] = None,
) -> None:
    """Run sequential 4-stage speaker similarity, ASR pronunciation, and rubric evaluation."""
    config = EvalConfig(
        model_dir=model_dir,
        base_model_id=base_model_id,
        reference_audio=reference_audio,
        val_manifest=val_manifest,
        passage_path=passage_path,
        shorts_script_path=shorts_script_path,
        out_dir=out_dir,
        speaker_sim_model_id=speaker_sim_model_id,
        asr_model_id=asr_model_id,
        num_val_clips=num_val_clips,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    report = run_evaluation(config)
    sim = report["speaker_similarity"]
    asr = report["asr_metrics"]
    rows = [
        ("Overall Automated Pass", "PASS" if report["passed"] else "FAIL"),
        ("Peak VRAM (Total / Torch)", f"{report['vram']['peak_gpu_total_vram_mb']:.1f} / {report['vram']['peak_torch_vram_mb']:.1f} MiB"),
        ("Fine-tuned vs Base Sim", f"{sim['finetuned_cosine_sim']:.4f} vs {sim['base_cosine_sim']:.4f} (gain {sim['similarity_gain']:+.4f})"),
        ("Passage Tolerant CER / WER", f"{asr['passage']['tolerant_cer']:.4f} / {asr['passage']['tolerant_wer']:.4f}"),
        ("Shorts Tolerant CER / WER", f"{asr['shorts']['tolerant_cer']:.4f} / {asr['shorts']['tolerant_wer']:.4f}"),
        ("Report JSON", str(report["artifacts"]["eval_report_json"])),
        ("Judge Rubric", str(report["artifacts"]["judge_rubric_md"])),
    ]
    _render_kv_table(
        "Evaluation Summary",
        rows,
        style="green" if report["passed"] else "red",
    )


if __name__ == "__main__":
    app()
