"""YouTube Shorts script parsing and automated narration pipeline."""

from __future__ import annotations

import json
import logging
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hindi_voice_clone.audio_utils import save_wav, write_mp3
from hindi_voice_clone.config import ShortsConfig
from hindi_voice_clone.infer import VoiceSynthesizer, synthesize_clauses_with_synthesizer
from hindi_voice_clone.text_norm import (
    TextClause,
    load_pronunciation_lexicon,
    split_into_clauses,
)
from hindi_voice_clone.vram_guard import VramMonitor

logger = logging.getLogger(__name__)

DEFAULT_SECTION_PAUSE_MS = 350


class ShortsSection(BaseModel):
    """Single narration section; `name` is metadata only and never spoken."""

    model_config = ConfigDict(extra="ignore")

    name: str
    text: str
    pause_after_ms: int | None = Field(default=None, ge=0)


class ShortsScript(BaseModel):
    """Parsed YouTube Shorts script; `title` and section `name`s are never spoken."""

    title: str | None = None
    sections: list[ShortsSection]
    source_format: Literal["txt", "md", "json"]
    source_path: str | None = None

    @property
    def spoken_text(self) -> str:
        """Combined spoken text across all sections (excludes title and section names)."""
        return "\n\n".join(s.text.strip() for s in self.sections if s.text.strip())


class _JsonSectionsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    sections: list[ShortsSection] = Field(min_length=1)


class _JsonHookBodyCtaPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    hook: str = ""
    body: str = ""
    cta: str = ""


_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_CODE_FENCE_LINE_RE = re.compile(r"^\s*(?:```|~~~).*$")
_HR_LINE_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_HEADING_PREFIX_RE = re.compile(r"^\s{0,3}#{1,6}\s*")
_HEADING_SUFFIX_RE = re.compile(r"\s+#+\s*$")
_BLOCKQUOTE_RE = re.compile(r"^\s{0,3}>\s?")
_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_REF_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_EMPHASIS_RE = re.compile(r"(\*\*|__|~~|\*|_)(.*?)\1")


def _clean_markdown_text(raw: str) -> str:
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    text = _HTML_COMMENT_RE.sub("", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        if _CODE_FENCE_LINE_RE.match(line):
            continue
        if _HR_LINE_RE.match(line):
            cleaned_lines.append("")
            continue
        line = _HEADING_PREFIX_RE.sub("", line)
        line = _HEADING_SUFFIX_RE.sub("", line)
        line = _BLOCKQUOTE_RE.sub("", line)
        line = _BULLET_RE.sub("", line)
        line = _IMAGE_RE.sub(r"\1", line)
        line = _LINK_RE.sub(r"\1", line)
        line = _REF_LINK_RE.sub(r"\1", line)
        # Apply emphasis stripping repeatedly to handle nested markers like **_text_**
        for _ in range(3):
            updated = _EMPHASIS_RE.sub(r"\2", line)
            if updated == line:
                break
            line = updated
        # Remove residual standalone formatting characters (`*`, `_`, `` ` ``)
        line = line.replace("`", "").replace("*", "").replace("_", "")
        cleaned_lines.append(line.strip())

    return "\n".join(cleaned_lines)


def _split_paragraphs_to_sections(text: str) -> list[ShortsSection]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    sections: list[ShortsSection] = []
    for idx, para in enumerate(paragraphs):
        sections.append(
            ShortsSection(
                name=f"section_{idx + 1}",
                text=para,
                pause_after_ms=520 if idx < len(paragraphs) - 1 else 0,
            )
        )
    return sections


def parse_shorts_script(script_path: str | Path) -> ShortsScript:
    """Parse `.txt`, `.md`, or Pydantic-validated `.json` Shorts script."""
    path = Path(script_path)
    if not path.is_file():
        raise FileNotFoundError(f"Shorts script not found: {path}")

    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8").lstrip("\ufeff")

    if suffix == ".txt":
        sections = _split_paragraphs_to_sections(raw.replace("\r\n", "\n").replace("\r", "\n"))
        script = ShortsScript(
            title=None,
            sections=sections,
            source_format="txt",
            source_path=str(path),
        )
    elif suffix == ".md":
        cleaned = _clean_markdown_text(raw)
        sections = _split_paragraphs_to_sections(cleaned)
        script = ShortsScript(
            title=None,
            sections=sections,
            source_format="md",
            source_path=str(path),
        )
    elif suffix == ".json":
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in Shorts script {path}: {exc}") from exc

        if not isinstance(payload, dict):
            raise ValueError(f"Shorts JSON script must be a JSON object: {path}")

        if "sections" in payload:
            try:
                parsed = _JsonSectionsPayload.model_validate(payload)
            except ValidationError as exc:
                raise ValueError(f"Invalid Shorts JSON sections schema in {path}: {exc}") from exc
            script = ShortsScript(
                title=parsed.title,
                sections=parsed.sections,
                source_format="json",
                source_path=str(path),
            )
        else:
            try:
                parsed_hbc = _JsonHookBodyCtaPayload.model_validate(payload)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid Shorts JSON hook/body/cta schema in {path}: {exc}"
                ) from exc
            non_empty_hbc = [
                (sec_name, sec_text.strip())
                for sec_name, sec_text in (
                    ("hook", parsed_hbc.hook),
                    ("body", parsed_hbc.body),
                    ("cta", parsed_hbc.cta),
                )
                if sec_text.strip()
            ]
            sections = [
                ShortsSection(
                    name=sec_name,
                    text=sec_text,
                    pause_after_ms=(
                        DEFAULT_SECTION_PAUSE_MS if idx < len(non_empty_hbc) - 1 else 0
                    ),
                )
                for idx, (sec_name, sec_text) in enumerate(non_empty_hbc)
            ]
            script = ShortsScript(
                title=parsed_hbc.title,
                sections=sections,
                source_format="json",
                source_path=str(path),
            )
    else:
        raise ValueError(
            f"Unsupported Shorts script extension {suffix!r}; expected .txt, .md, or .json"
        )

    if not script.spoken_text.strip():
        raise ValueError(f"Shorts script contains no spoken text: {path}")
    return script


def generate_shorts_narration(
    config: ShortsConfig,
    synthesizer: VoiceSynthesizer | Any | None = None,
    monitor_vram: bool = True,
) -> dict[str, Any]:
    """Generate YouTube Shorts WAV (+ optional MP3) narration and manifest JSON."""
    if config.script_path is None:
        raise ValueError("ShortsConfig.script_path must be specified.")

    script = parse_shorts_script(config.script_path)
    lexicon = (
        load_pronunciation_lexicon(config.lexicon_path)
        if config.lexicon_path is not None
        else None
    )

    flat_clauses: list[TextClause] = []
    clause_sections: list[str] = []
    section_summaries: list[dict[str, Any]] = []

    for sec_idx, section in enumerate(script.sections):
        sec_text = section.text.strip()
        if not sec_text:
            section_summaries.append(
                {
                    "name": section.name,
                    "clause_count": 0,
                    "pause_after_ms": section.pause_after_ms or 0,
                }
            )
            continue

        sec_clauses = split_into_clauses(
            sec_text,
            max_chars=config.max_clause_chars,
            lexicon=lexicon,
            on_unknown_latin=config.on_unknown_latin,
        )
        if not sec_clauses:
            section_summaries.append(
                {
                    "name": section.name,
                    "clause_count": 0,
                    "pause_after_ms": section.pause_after_ms or 0,
                }
            )
            continue

        is_last_section = sec_idx == len(script.sections) - 1
        if section.pause_after_ms is not None:
            applied_pause = int(section.pause_after_ms)
            sec_clauses[-1].pause_after_ms = applied_pause
        elif not is_last_section:
            applied_pause = max(sec_clauses[-1].pause_after_ms, DEFAULT_SECTION_PAUSE_MS)
            sec_clauses[-1].pause_after_ms = applied_pause
        else:
            applied_pause = sec_clauses[-1].pause_after_ms

        for clause in sec_clauses:
            flat_clauses.append(clause)
            clause_sections.append(section.name)

        section_summaries.append(
            {
                "name": section.name,
                "clause_count": len(sec_clauses),
                "pause_after_ms": applied_pause,
            }
        )

    if not flat_clauses:
        raise ValueError(
            f"Shorts script produced no speakable Devanagari clauses: {config.script_path}"
        )

    owns_synthesizer = synthesizer is None
    vram_ctx: Any = (
        VramMonitor(
            poll_interval_ms=config.poll_interval_ms,
            limit_mb=config.vram_limit_mb,
            raise_on_exceed=True,
        )
        if monitor_vram
        else nullcontext()
    )

    active_synth = synthesizer
    with vram_ctx as mon:
        try:
            if active_synth is None:
                active_synth = VoiceSynthesizer(
                    model_dir=config.model_dir,
                    device=config.device,
                    fp16=config.fp16,
                    local_files_only=config.local_files_only,
                    cache_dir=config.cache_dir,
                )
            stitched, timings, metrics, out_sr = synthesize_clauses_with_synthesizer(
                clauses=flat_clauses,
                synthesizer=active_synth,
                config=config,
            )
        finally:
            if owns_synthesizer and active_synth is not None:
                active_synth.unload()

    wav_path = save_wav(config.out_wav, stitched, sample_rate=out_sr, clip=False)
    mp3_path: Path | None = None
    if config.emit_mp3:
        mp3_path = write_mp3(
            wav_path,
            wav_path.with_suffix(".mp3"),
            bitrate=config.mp3_bitrate,
            ffmpeg_bin=config.ffmpeg_bin,
        )

    exceeds_duration = metrics.duration_sec > config.max_recommended_duration_sec
    if exceeds_duration:
        logger.warning(
            "Shorts narration duration %.2fs exceeds recommended max %.2fs.",
            metrics.duration_sec,
            config.max_recommended_duration_sec,
        )

    peak_torch_vram_mb = mon.stats.peak_torch_vram_mb if mon is not None and mon.stats else 0.0
    peak_gpu_total_vram_mb = (
        mon.stats.peak_gpu_total_vram_mb if mon is not None and mon.stats else 0.0
    )

    manifest_path = wav_path.with_suffix(".manifest.json")
    manifest: dict[str, Any] = {
        "title": script.title,
        "source_format": script.source_format,
        "source_path": str(config.script_path),
        "out_wav": str(wav_path),
        "out_mp3": str(mp3_path) if mp3_path is not None else None,
        "manifest_path": str(manifest_path),
        "sample_rate": out_sr,
        "sections": section_summaries,
        "clauses": [
            {
                "index": timing.index,
                "section": sec_name,
                "start_ms": timing.start_ms,
                "end_ms": timing.end_ms,
                "pause_after_ms": timing.pause_after_ms,
                "text": clause.text,
            }
            for clause, sec_name, timing in zip(flat_clauses, clause_sections, timings)
        ],
        "total_duration_sec": round(metrics.duration_sec, 4),
        "audio_metrics": metrics.to_dict(),
        "peak_torch_vram_mb": peak_torch_vram_mb,
        "peak_gpu_total_vram_mb": peak_gpu_total_vram_mb,
        "exceeds_recommended_duration": exceeds_duration,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


__all__ = [
    "ShortsScript",
    "ShortsSection",
    "generate_shorts_narration",
    "parse_shorts_script",
]
