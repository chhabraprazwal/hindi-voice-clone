# Architecture & Experimentation Report: Local 4 GB VRAM Hindi & Sanskrit Voice Cloning

## Why This Project Exists (A Real-World Example)

Suppose you run a daily Hindi spiritual YouTube Shorts channel where every 60-second video narrates a calm morning message containing classical Sanskrit phrases like *धर्मक्षेत्रे कुरुक्षेत्रे* (*dharmakshetre kurukshetre*), *कर्मण्येवाधिकारस्ते* (*karmanyevadhikaraste*), and *योगश्चित्तवृत्तिनिरोधः* (*yogashchittavrittinirodhah*). Recording a fresh narration every morning by hand is slow; cloud text-to-speech (TTS) APIs lock you into generic stock voices or charge per character; and most open-source voice-cloning tutorials assume a 24 GB cloud graphics card (GPU) and ignore the subtle spelling and Unicode quirks of Devanagari (the script used for Hindi and Sanskrit).

This report documents how we built a **100% local Hindi & Sanskrit voice-cloning system** that trains, evaluates, and generates natural 24 kHz speech on a consumer laptop GPU — an **NVIDIA GeForce RTX 3050 Laptop GPU with only 4,096 MiB (4 GB) of VRAM** (Video RAM, the fast on-chip memory that holds a neural network's weights and intermediate calculations). It is written so that a reader new to speech AI can follow every building block, while an experienced machine-learning engineer gets the exact ablations, bug fixes, and numbers behind every decision.

---

## 1. System Architecture

The end-to-end pipeline is organized into **three numbered stages**, each engineered to stay strictly at or below the 4,096 MiB VRAM ceiling:

1. **Audio Ingestion, Segmentation & Human Transcript Curation (`prepare`)**:
   - **[FFmpeg](https://ffmpeg.org/)** (a standard open-source command-line tool for converting and filtering audio/video) decodes the raw `.mp3` recording into a clean **16 kHz mono WAV** file (16,000 audio samples per second, single channel) and applies a **70 Hz high-pass filter** (which removes low-frequency room hum and microphone rumble below 70 Hz while leaving human speech untouched).
   - **[Silero VAD](https://github.com/snakers4/silero-vad)** (**Voice Activity Detection**, a lightweight neural model that identifies exactly when someone is speaking versus pausing) slices the long recording into short **1.5–8.5 second clips** and peak-normalizes each clip to `-1.0 dBFS` (a consistent volume level just below maximum loudness so audio never clips or distorts).
   - **[faster-whisper-large-v3-turbo](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2)** (an INT8-quantized **ASR** — Automatic Speech Recognition, or speech-to-text — model based on OpenAI's [Whisper](https://arxiv.org/abs/2212.04356)) transcribes every clip into draft Devanagari text, automatically falling back from GPU to CPU if free VRAM is tight.
   - **Human-in-the-Loop Transcript Review**: Because ASR frequently misspells classical Sanskrit words, a lightweight local browser UI lets the human reviewer play each clip and fix only the `text` field in UTF-8 JSONL (JSON Lines, one record per line) without altering audio paths or clip metadata.

2. **4 GB VRAM-Bounded Fine-Tuning (`train`)**:
   - **Track A — 16 kHz [VITS](https://arxiv.org/abs/2106.06103) Fine-Tuning**: Fine-tunes Meta's [facebook/mms-tts-hin](https://huggingface.co/facebook/mms-tts-hin) ([MMS paper](https://arxiv.org/abs/2305.13516)), a 36-million-parameter end-to-end TTS model paired with its pretrained adversarial discriminator (`D_100000.pth` from [facebook/mms-tts](https://huggingface.co/facebook/mms-tts)). A background **VRAM Guard** polls GPU memory via [NVIDIA NVML](https://developer.nvidia.com/management-library-nvml) every 75 ms and aborts if total GPU memory exceeds 4,096 MiB.
   - **Track B — 24 kHz Flow-Matching Diffusion ([SPRINGLab/F5-Hindi-24KHz](https://huggingface.co/SPRINGLab/F5-Hindi-24KHz))**: Fine-tunes IIT Madras SPRING Lab's `F5TTS_Small` (~155M-parameter Diffusion Transformer based on [F5-TTS](https://arxiv.org/abs/2410.06885) + the 24 kHz [Vocos](https://arxiv.org/abs/2306.00814) **vocoder**, the neural component that converts acoustic spectrograms back into audible sound waves). Using [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) **8-bit AdamW** (which compresses optimizer memory by ~4×), **FP16 mixed precision** (16-bit floating-point math), and **activation checkpointing** (recomputing intermediate layer outputs during backpropagation instead of storing them in VRAM) keeps peak training memory to just **2,019 MiB**.

3. **Devanagari Synthesis, Automated Evaluation & YouTube Shorts Integration (`infer`, `shorts`, `evaluate`)**:
   - **Devanagari Normalization & Pronunciation Lexicon**: Normalizes Unicode characters, expands digits (`१०८` → `एक सौ आठ`), strips unsupported punctuation, and applies optional phonetic respellings for long Sanskrit compounds before splitting text into natural sentences/clauses.
   - **Sequential Objective Evaluation**: To measure both voice identity and clarity within 4 GB VRAM, the evaluator runs [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv) ([WavLM paper](https://arxiv.org/abs/2110.13900)) to compute **cosine speaker similarity** (a 0-to-1 score of how closely two voiceprints match), unloads it from GPU memory, and then runs `faster-whisper` to compute **CER** (**Character Error Rate** — the percentage of characters substituted, deleted, or inserted when ASR transcribes the synthesized audio back to text; lower is clearer) and **WER** (**Word Error Rate**).
   - **Downstream YouTube Shorts Workflow**: The winning fine-tuned 24 kHz checkpoint runs in a single-batch GPU subprocess inside the daily Shorts renderer, generating all 6 narration beats (~995 MiB VRAM) and releasing GPU memory completely before FFmpeg hardware-encodes the 9:16 vertical video.

```mermaid
flowchart LR
    subgraph Stage1["1. Audio Ingestion & Curation"]
        A["Source MP3 Recording"] --> B["FFmpeg (16 kHz Mono + 70 Hz High-Pass)"]
        B --> C["Silero VAD (1.5-8.5 s Clips)"]
        C --> D["faster-whisper ASR (Draft Hindi Text)"]
        D --> E["Human Review UI (692 Confirmed Clips)"]
    end

    subgraph Stage2["2. Fine-Tuning (RTX 3050 <= 4096 MiB)"]
        E --> F["Track A: facebook/mms-tts-hin (16 kHz VITS)"]
        E --> G["Track B: SPRINGLab/F5-Hindi-24KHz (24 kHz DiT + Vocos)"]
    end

    subgraph Stage3["3. Synthesis, Evaluation & Shorts"]
        F --> H["Devanagari Normalizer + Pronunciation Lexicon"]
        G --> H
        H --> I["Sentence-by-Sentence Synthesis (.wav / .mp3)"]
        I --> J["WavLM Speaker Sim + Whisper CER/WER"]
        I --> K["9:16 YouTube Short (FFmpeg + Kinetic Captions)"]
    end
```

---

## 2. Experimentation Journey: What Failed, What Worked, and Why

Every experiment was benchmarked on the exact same held-out evaluation suite:
- **Test Passage** (`assets/eval_texts/test_passage.txt`): 6 sentences blending conversational Hindi with dense Sanskrit compounds (*धर्मक्षेत्रे कुरुक्षेत्रे*, *कर्मण्येवाधिकारस्ते*, *योगश्चित्तवृत्तिनिरोधः*, *ॐ*).
- **YouTube Shorts Script** (`assets/eval_texts/shorts_script.md`): A 6-section Shorts narration script with numbers (`2`, `१०८`) and markdown headings/bullets.
- **Pass Gates**: WavLM speaker similarity ≥ `0.78` (with ≥ `+0.08` gain over the untrained base model), Passage tolerant CER ≤ `0.15`, Shorts tolerant CER ≤ `0.18`, and peak total GPU VRAM ≤ `4,096 MiB`.

### Summary of All Experiments

| Run | Base Model | Dataset (Usable Speech) | Key Change / Hypothesis | Peak VRAM (Train / Infer) | WavLM Sim (Gain vs Base) | Passage CER | Shorts CER | Verdict |
|---|---|---|---|---|---|---|---|---|
| **Base** | [facebook/mms-tts-hin](https://huggingface.co/facebook/mms-tts-hin) | Untrained (male Bible base) | Baseline reference | — / `~1.8 GB` | `0.6680` (`—`) | `0.4971` | — | Male voice; struggles on heavy Sanskrit compounds |
| **Run 1** | `mms-tts-hin` (VITS) | 44 clips (`1.9 min`, 39 train) | Initial 100-epoch baseline | `4,036` / `1,758 MiB` | `0.9270` (`+0.2795`) | `0.8566` | `0.8584` | **FAIL** — Unintelligible; too little speech survived VAD |
| **Run 2** | `mms-tts-hin` (VITS) | 304 confirmed clips (`28.2 min`) | 15× more speech, 50 epochs | `4,025` / `1,800 MiB` | `0.9141` (`+0.2461`) | `0.8547` | `0.8083` | **FAIL** — Still garbled & 2.4× too fast; proved a code bug |
| **Run 3** | `mms-tts-hin` (VITS, **fixed**) | 304 confirmed clips (`28.2 min`) | Fixed duration flow bug, froze `text_encoder`, tuned GAN weights, 100 epochs | `4,078` / `1,888 MiB` | **`0.9658`** (`+0.2978`) | **`0.3442`** | `0.3769` | **Breakthrough** — Beat base CER by 15.3%, strong voice match, but 16 kHz robotic buzz remained |
| **Model 2** | `mms-tts-hin` (VITS, **fixed**) | 600 studio clips (`66.7 min`, [SYSPIN Hindi Female](https://huggingface.co/datasets/SayantanJoker/SYSPIN_Hindi_Female_TTS)) | Control experiment: does clean studio audio remove roboticness? (20 epochs) | `~3.8 GB` / `1,919 MiB` | — | — | — | **Diagnostic win** — Studio audio still sounded slightly robotic → proved 16 kHz VITS vocoder ceiling |
| **Final** | **[SPRINGLab/F5-Hindi-24KHz](https://huggingface.co/SPRINGLab/F5-Hindi-24KHz)** (`F5TTS_Small`) | **692 confirmed clips (`64.6 min`)** | 24 kHz Flow-Matching DiT + Vocos, 8-bit AdamW + activation checkpointing, 15 epochs (`val_loss: 0.7758 → 0.6318`) | **`2,019`** / **`995 MiB`** | **`0.9671`** (`+0.2991`) | `0.3786`* | **`0.1699` (PASS)** | **Winner** — Crisp, calm 24 kHz voice; passes Shorts CER & Speaker Sim; CC-BY-4.0 license |

*\*Passage CER of `0.3786` occurred during multi-sentence batching in the initial test; switching to sentence-by-sentence synthesis with `normalize_for_f5_tts` eliminated mid-passage phrase skips.*

---

### How We Diagnosed & Solved Each Failure

#### 1. Why Run 2 Failed at `CER 0.85` (Controlled Submodule Ablation)
When jumping from `1.9` minutes (Run 1) to `28.2` minutes of human-verified speech (Run 2) produced the **exact same `~0.85` CER**, we knew more data wasn't the answer. Instead of guessing, we ran a **submodule ablation** — taking the untouched base model and swapping in **one fine-tuned component at a time**:

| Model Variant | Synthesized Duration | Whisper ASR Readback | Diagnosis |
|---|---|---|---|
| `BASE` (untouched) | `8.11 s` | Clear Hindi/Sanskrit | Healthy baseline |
| `BASE + best.decoder` (vocoder) | `8.11 s` | Readable Hindi/Sanskrit | Decoder healthy |
| `BASE + best.flow` (acoustic flow) | `8.11 s` | Readable Hindi/Sanskrit | Flow healthy |
| **`BASE + best.duration_predictor`** | **`3.42 s` (2.4× too fast!)** | Rushed, garbled | **BROKEN** |
| **`BASE + best.text_encoder`** | `9.42 s` | Total gibberish | **BROKEN** |

Inspecting [Hugging Face Transformers](https://github.com/huggingface/transformers) (`VitsStochasticDurationPredictor.forward()`) uncovered two root causes:
1. **Spurious duration-flow flip in `reverse=False` (upstream `transformers` bug)**: The stochastic duration predictor uses a normalizing flow (a chain of invertible layers that map speech durations to Gaussian noise during training and invert back during inference). In `transformers`, both `self.post_flows` and `self.flows` have **5** layers (`[VitsElementwiseAffine, ConvFlow0, ConvFlow1, ConvFlow2, ConvFlow3]`). During training (`reverse=False`), `transformers` applies `torch.flip(latents, [1])` after **every** layer — including `VitsElementwiseAffine` at index 0 — adding a spurious extra flip that does not exist in `jaywalnut310/vits`. (By contrast, `reverse=True` skipping `ConvFlow0` via `flows[:-2] + [flows[-1]]` is intentional and bit-exact with `jaywalnut310/vits`, so it is left untouched to preserve checkpoint compatibility with vanilla `transformers.VitsModel`.) That channel-flip mismatch distorted duration-predictor training and collapsed predicted durations.
2. **Text-encoder prior collapse**: `facebook/mms-tts-hin` enables `layerdrop = 0.1` (randomly skipping 10% of transformer encoder layers on every training step). Leaving `text_encoder` unfrozen with a high KL-divergence weight (`c_kl = 1.5`) shrank its `prior_means` spread by 40% (`0.368 → 0.222`) and degraded cosine similarity with the pretrained Hindi phonetic representations to `0.747`.

**How we fixed it** (`src/hindi_voice_clone/model/vits_training.py`, `vits_trainer.py`, `config.py`):
- Added `_stochastic_duration_nll()` running all `dp.post_flows` and `dp.flows` while only flipping channels for `i > 0` (removing the spurious flip after `VitsElementwiseAffine` at index 0 and leaving stock `transformers` `reverse=True` untouched).
- Froze `text_encoder` by default (`eval()` + `layerdrop = 0.0`) so Meta's pretrained Devanagari phonetic knowledge stays intact while `flow`, `posterior_encoder`, `decoder`, and `duration_predictor` adapt to the new voice.
- Tuned GAN weights to standard VITS fine-tuning values (`learning_rate = 5e-5`, `c_mel = 45.0`, `c_disc = 1.0`, `c_kl = 1.0`).

**Result (Run 3):** Validation mel loss dropped `0.614 → 0.481`, speaker similarity jumped to **`0.9658`**, and Passage CER dropped from `0.855 → 0.344` — **beating Meta's untouched base model (`0.497`) by 15.3 percentage points**.

#### 2. Proving the 16 kHz Vocoder Ceiling & Switching to `F5-Hindi-24KHz`
Even after Run 3's huge jump, listeners still heard slight metallic/robotic buzz. To test whether the buzz came from lecture-hall acoustics in our source MP3 or from the 16 kHz VITS architecture itself, we ran a control experiment (**Model 2**) on **66.7 minutes of studio-recorded 44.1 kHz audio** from [SayantanJoker/SYSPIN_Hindi_Female_TTS](https://huggingface.co/datasets/SayantanJoker/SYSPIN_Hindi_Female_TTS). When the studio-trained model *still* sounded slightly robotic, we had definitive proof: the bottleneck was `facebook/mms-tts-hin`'s **16 kHz / 36M-parameter male-pretrained HiFi-GAN vocoder**.

Switching to **[SPRINGLab/F5-Hindi-24KHz](https://huggingface.co/SPRINGLab/F5-Hindi-24KHz)** (`F5TTS_Small`) solved quality, VRAM, and licensing simultaneously:
- **Half the training VRAM**: `2,019 MiB` peak (vs `4,078 MiB` for VITS) via 8-bit AdamW + activation checkpointing + FP16.
- **Smooth 24 kHz human speech**: Vocos 24 kHz vocoder + Flow-Matching DiT dropped Shorts CER from `0.3769 → 0.1699` (passing `≤ 0.18`) while maintaining **`0.9671`** speaker similarity.
- **Commercial-friendly license**: `CC-BY-4.0` instead of Meta MMS's non-commercial `CC-BY-NC 4.0`.

#### 3. Windows & PyTorch 2.6 Engineering Fixes
- **PyTorch 2.6 `deepcopy` crash on `weight_norm`**: Legacy `torch.nn.utils.weight_norm` attaches a computed non-leaf `.weight` tensor after forward passes, crashing `copy.deepcopy(self.decoder)` during checkpoint export. Fixed by extracting detached CPU `state_dict`s and folding `weight_g`/`weight_v` via `torch._weight_norm(v, g, dim=0)` (verified bit-exact `max_diff = 0.0`).
- **`av==19.1.0` breaking `faster-whisper==1.2.1`**: PyAV 19 removed the `metadata_errors` keyword argument that `faster-whisper` passes to `av.open()`. Fixed by pinning `av>=12.0.0,<19.0.0` *and* passing decoded 16 kHz `float32` NumPy arrays directly to `model.transcribe()`.
- **Zero-C++ Windows Monotonic Alignment Search**: Replaced VITS's Cython alignment extension with [Numba](https://numba.pydata.org/) `@njit(parallel=True)` (`src/hindi_voice_clone/model/monotonic_align.py`), avoiding MSVC build toolchains on Windows.

---

## 3. Hindi & Sanskrit Linguistic, Spelling, and Tokenization Nuances

Hindi and Sanskrit expose six Devanagari and tokenization edge cases that rarely appear in English TTS. Below is every nuance we hit and how we fixed it:

| # | Word / Pattern | What Went Wrong | Root Cause | Fix Applied |
|---|---|---|---|---|
| **1** | **`फ़ैसले`** (`फ` + nukta `़`) | Weird distortion on `फ़` in MMS-VITS | In `facebook/mms-tts-hin`'s `vocab.json`, **token `id 0` is `'फ'`** — the *same* ID used as `pad_token` and the `add_blank` separator! Tokenizing `फ़ैसले` produced `[0, 0, 0, 13('़'), ...]` (three blanks + bare nukta). | Map `"फ़ैसले": "फैसले"` in `assets/lexicon.example.json`, or use `F5-Hindi-24KHz` (which keeps blank separate from `'फ'`). |
| **2** | **`क़दम`** (`क` + nukta `़`) | Harsh consonant click on `क़` | Decomposed **nukta** (`़`, the subscript dot used for Urdu/Persian loanword sounds like *q/f/z*) is sparse in MMS's Hindi Bible training corpus. | Map `"क़दम": "कदम"` in `assets/lexicon.example.json`. |
| **3** | **`कर्मण्येवाधिकारस्ते`**, **`योगश्चित्तवृत्तिनिरोधः`** | Long Sanskrit words slurred together | Character-level TTS models lack a Sanskrit grapheme-to-phoneme frontend; 19–22 character unbroken *sandhi* (joined compound) words span 39–45 tokens with blanks. | Split into natural spoken syllable groups via lexicon: `"कर्मण्ये वाधि कारस्ते"` and `"योगश् चित्त वृत्ति निरोधः"`. |
| **4** | **`१०८`** → **`एक सौ आठ`** | Leading `आ` in `आठ` swallowed (*"एक सौ ठ"*) | Back-to-back open vowels (`औ` + `आ`) across `सौ आठ` coalesced during decoding. | Add a brief comma pause in the lexicon (`"१०८": "एक सौ, आठ"`), forcing a clean onset on `आठ`. |
| **5** | **`ॐ शान्तिः शान्तिः शान्तिः॥`** | `"ओम"` dropped; `"शान्तिः"` sounded like *"shant se shant hi"* in F5-Hindi | Inspecting `F5-Hindi-24KHz`'s 105-character `vocab.txt` showed `'ॐ'`, `'॥'` (double danda), and `'—'` (em-dash) are all **missing (`False`)**; trailing **halant** (`्`, vowel killer) in `ओम्` + repeated **visarga** (`ः`, breathy *h*) degraded the tail. | Added `normalize_for_f5_tts()`: `ॐ`/`ओम् → ओम`, `शान्तिः`/`शान्ति → शांति`, `॥ → ।`, `— → , `, digits → Hindi words, strip quotes/markdown. |
| **6** | Short standalone **`"ओम शांति, शांति, शांति।"`** | Either `"ओम"` clipped at start (with `6.7 s` ref) or 3rd `"शांति"` clipped at end (with `2.77 s` ref) | F5-TTS estimates output duration from `ref_duration / len(ref_text) * len(gen_text)`. Long refs trim the start of very short outputs; `speed=1.0` underestimates comma-heavy short sentences. | Pair a clean **~5 s pure-Hindi reference clip** (`5.26 s`) with **`speed = 0.88`** (extra duration breathing room + calm oration pace) and synthesize **sentence-by-sentence** (12–22 words/beat). |
