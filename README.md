# Hindi & Sanskrit Local Voice Cloning (4 GB VRAM)

Imagine running an automated daily Hindi spiritual YouTube Shorts channel on a standard gaming laptop — an NVIDIA GeForce RTX 3050 with only **4 GB of VRAM** (Video RAM, the dedicated memory on a graphics card) — where every 60-second video narrates classical Sanskrit phrases like *धर्मक्षेत्रे कुरुक्षेत्रे* (*dharmakshetre kurukshetre*), *कर्मण्येवाधिकारस्ते* (*karmanyevadhikaraste*), and *योगश्चित्तवृत्तिनिरोधः* (*yogashchittavrittinirodhah*) in a calm, familiar human voice. Cloud text-to-speech (TTS) APIs either lock you into generic stock voices or bill per character, while most open-source voice-cloning tutorials assume a 24 GB cloud GPU and silently break on Devanagari (Hindi/Sanskrit script) spelling and Unicode edge cases.

This repository is a complete, local **Hindi & Sanskrit voice-cloning pipeline** engineered to prepare data, fine-tune, evaluate, and synthesize speech strictly within **≤ 4,096 MiB of GPU VRAM** on Windows. Beyond the code, it documents our full ML experimentation journey — from diagnosing a hidden duration-collapse bug in [Hugging Face Transformers](https://github.com/huggingface/transformers) VITS to pivoting from 16 kHz VITS to 24 kHz flow-matching diffusion ([SPRINGLab/F5-Hindi-24KHz](https://huggingface.co/SPRINGLab/F5-Hindi-24KHz)) for natural, non-robotic narration.

Read the complete experiment log, ablations, and Devanagari linguistic fixes in [ARCHITECTURE_REPORT.md](ARCHITECTURE_REPORT.md).

---

## How the System Works

The pipeline runs in three stages, each guarded against exceeding 4,096 MiB of GPU memory:

1. **Audio Preparation & Human Transcript Review (`prepare`)**: [FFmpeg](https://ffmpeg.org/) (an open-source audio/video converter) decodes your recording to 16 kHz mono WAV with a 70 Hz high-pass filter (stripping low-frequency hum). [Silero VAD](https://github.com/snakers4/silero-vad) (**Voice Activity Detection**, which separates speech from silence) slices it into 1.5–8.5 s clips, and [deepdml/faster-whisper-large-v3-turbo-ct2](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2) (an INT8-quantized [Whisper](https://arxiv.org/abs/2212.04356) **ASR** — Automatic Speech Recognition, or speech-to-text — model) generates draft Hindi transcripts for quick human review.
2. **4 GB VRAM-Bounded Fine-Tuning (`train`)**: Fine-tunes Meta's 36M-parameter [facebook/mms-tts-hin](https://huggingface.co/facebook/mms-tts-hin) ([MMS paper](https://arxiv.org/abs/2305.13516), based on [VITS](https://arxiv.org/abs/2106.06103) — Variational Inference with adversarial learning for end-to-end Text-to-Speech) with the official discriminator (`full_models/hin/D_100000.pth` from [facebook/mms-tts](https://huggingface.co/facebook/mms-tts)), using a 75 ms [NVIDIA NVML](https://developer.nvidia.com/management-library-nvml) VRAM monitor and a [Numba](https://numba.pydata.org/)-JIT Monotonic Alignment Search (so no C++ compiler is needed on Windows). Our [ARCHITECTURE_REPORT.md](ARCHITECTURE_REPORT.md) also documents our 24 kHz upgrade using [SPRINGLab/F5-Hindi-24KHz](https://huggingface.co/SPRINGLab/F5-Hindi-24KHz) ([F5-TTS](https://arxiv.org/abs/2410.06885) + [Vocos](https://arxiv.org/abs/2306.00814) vocoder) with [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) 8-bit AdamW in just **2.02 GB VRAM**.
3. **Synthesis & Automated Evaluation (`infer`, `shorts`, `evaluate`)**: Normalizes Devanagari Unicode, expands numbers (`१०८` → `एक सौ आठ`), applies an optional phonetic pronunciation lexicon (`assets/lexicon.example.json`) for tricky Sanskrit compounds and **nukta** (`़`, subscript dot) words, synthesizes clause-by-clause WAV/MP3 audio, and evaluates voice similarity via [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv) ([WavLM paper](https://arxiv.org/abs/2110.13900)) plus **CER** (**Character Error Rate** — the percentage of characters misheard when ASR transcribes the generated audio back to text) via `faster-whisper`.

```mermaid
flowchart LR
    A["Voice Recording (.mp3 / .wav)"] --> B["prepare: FFmpeg 16 kHz + Silero VAD + faster-whisper ASR"]
    B --> C["Human Transcript Review (UTF-8 JSONL)"]
    C --> D["train: 4 GB VRAM Fine-Tuning (VITS / F5-Hindi-24KHz)"]
    D --> E["infer / shorts: Devanagari Normalizer + Lexicon + Stitching"]
    E --> F["Outputs (.wav, .mp3, timing manifest)"]
    E --> G["evaluate: WavLM Speaker Sim + Whisper CER/WER"]
```

### Two-Phase 4 GB VRAM Training Loop

```mermaid
sequenceDiagram
    participant CLI as hindi-voice-clone CLI
    participant VG as VramMonitor (pynvml, 75 ms poll)
    participant GPU as RTX 3050 (4096 MiB)

    CLI->>VG: Enter VramMonitor(limit_mb=4096)
    CLI->>GPU: Phase D (Discriminator) -> backward -> step -> free grads
    CLI->>GPU: Freeze D -> Phase G (Generator + Mel/KL/Dur) -> backward -> step
    VG-->>CLI: Continuous total GPU VRAM check (raises VramExceededError if > 4096 MiB)
    CLI->>CLI: Export standalone HF model (detached CPU state_dict weight_norm fold)
```

---

## Key Engineering Highlights & Results

| Model | Sample Rate | Peak Train VRAM | Peak Infer VRAM | WavLM Speaker Sim | Passage CER | Shorts CER | License |
|---|---|---|---|---|---|---|---|
| `facebook/mms-tts-hin` (untrained base) | 16 kHz | — | `~1.8 GB` | `0.6680` | `0.4971` | — | CC-BY-NC 4.0 |
| `mms-tts-hin` VITS (fixed, 304 clips, 100 ep) | 16 kHz | `4,078 MiB` | `1,888 MiB` | `0.9658` | `0.3442` | `0.3769` | CC-BY-NC 4.0 |
| **`SPRINGLab/F5-Hindi-24KHz` (692 clips, 15 ep)** | **24 kHz** | **`2,019 MiB`** | **`995 MiB`** | **`0.9671`** | `0.3786`* | **`0.1699`** | **CC-BY-4.0** |

- **Fixed Upstream `transformers` VITS Duration-Flow Flip Bug**: Replaced `VitsStochasticDurationPredictor`'s `reverse=False` training forward pass with `_stochastic_duration_nll()`, running all `post_flows` and `flows` while only flipping channels for `i > 0` (removing the spurious flip after `VitsElementwiseAffine` at index 0 to match `jaywalnut310/vits`, while leaving stock `reverse=True` untouched for checkpoint compatibility).
- **Solved 6 Hindi & Sanskrit Pronunciation Nuances**: Documented and fixed `facebook/mms-tts-hin`'s `id 0 == 'फ'` blank-token collision (`फ़ैसले`), nukta distortion (`क़दम`), long Sanskrit *sandhi* compounds (`कर्मण्येवाधिकारस्ते`), vowel coalescence in `१०८` (`एक सौ, आठ`), out-of-vocab symbols in `F5-Hindi-24KHz` (`ॐ`/`॥`/`—`), and short-utterance boundary trimming (`"ओम शांति, शांति, शांति।"`). See [ARCHITECTURE_REPORT.md](ARCHITECTURE_REPORT.md) for full details.

---

## Local Setup Guide

### Prerequisites
- **OS:** Windows 10/11 (PowerShell 5.1+) or Linux
- **GPU:** NVIDIA GPU with ≥ 4 GB VRAM and CUDA 12.4-compatible driver (tested on RTX 3050 Laptop GPU, 4,096 MiB)
- **Python & Package Manager:** [uv](https://docs.astral.sh/uv/) `>= 0.5` (automatically manages Python `3.12`)
- **FFmpeg:** System `ffmpeg` on `PATH` (or automatically falls back to [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) bundled via `uv sync`)

### 1. Clone & Install
```powershell
git clone <your-repo-url>
cd hindi_voice_clone
uv sync --managed-python --extra dev
```

Verify PyTorch detects your CUDA GPU:
```powershell
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 2. Run Automated Tests
```powershell
uv run pytest -q
```
Expected output: `44 passed` (0 failed, 0 errors).

### 3. Reproduce the End-to-End Pipeline

1. **Check environment & GPU readiness**
   ```powershell
   uv run hindi-voice-clone doctor --source-audio "path/to/voice_sample.mp3"
   ```
2. **Prepare dataset (FFmpeg decode + Silero VAD + faster-whisper ASR)**
   ```powershell
   uv run hindi-voice-clone prepare --source-audio "path/to/voice_sample.mp3" --out-dir data/processed
   ```
   Review and correct Hindi/Sanskrit words in `data/processed/train.jsonl` and `data/processed/val.jsonl` (save as UTF-8 without BOM).
3. **Smoke-test & full VITS fine-tuning (≤ 4,096 MiB VRAM)**
   ```powershell
   uv run hindi-voice-clone train --dataset-dir data/processed --output-dir artifacts/smoke --max-steps 20
   uv run hindi-voice-clone train --dataset-dir data/processed --output-dir artifacts/checkpoints --epochs 100
   ```
   *Tip:* If background apps use > 600 MiB VRAM, add `--batch-size 1 --grad-accum 2`.
4. **Synthesize test passage & YouTube Shorts narration**
   ```powershell
   uv run hindi-voice-clone infer --model-dir artifacts/checkpoints/best --text-file assets/eval_texts/test_passage.txt --out outputs/passage_eval.wav --lexicon-path assets/lexicon.example.json
   uv run hindi-voice-clone shorts --model-dir artifacts/checkpoints/best --script assets/eval_texts/shorts_script.md --out outputs/shorts_eval.wav --mp3 --lexicon-path assets/lexicon.example.json
   ```
5. **Run automated evaluation (WavLM speaker similarity + Whisper CER/WER)**
   ```powershell
   uv run hindi-voice-clone evaluate --model-dir artifacts/checkpoints/best --reference-audio "path/to/voice_sample.mp3" --val-manifest data/processed/val.jsonl --out-dir outputs/eval
   ```

---

## Licensing & Responsible Use
- **Repository code:** Licensed under the [MIT License](LICENSE).
- **Pretrained model weights:**
  - [facebook/mms-tts-hin](https://huggingface.co/facebook/mms-tts-hin) and [facebook/mms-tts](https://huggingface.co/facebook/mms-tts) are licensed **CC-BY-NC 4.0 (non-commercial only)**.
  - [SPRINGLab/F5-Hindi-24KHz](https://huggingface.co/SPRINGLab/F5-Hindi-24KHz) is licensed **CC-BY-4.0**.
  - [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv) and [deepdml/faster-whisper-large-v3-turbo-ct2](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2) are used only for offline evaluation and transcription.
- **Speaker Consent:** Always obtain explicit permission from the recorded speaker before training on their voice or publishing synthesized audio.
