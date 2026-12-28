<div align="center">

# Makima Voice Studio

[简体中文](README.md) | **English** | [日本語](README_JA.md)

**Chainsaw Man: Reze Arc — Makima (CV: Tomori Kusunoki) GPT-SoVITS `v2ProPlus` Voice Weights & Custom Studio WebUI**

[![Architecture](https://img.shields.io/badge/GPT--SoVITS-v2ProPlus-dc2626?style=flat-square)](https://github.com/RVC-Boss/GPT-SoVITS)
[![WebUI](https://img.shields.io/badge/WebUI-FastAPI%20%2B%20Web%20Audio-f59e0b?style=flat-square)](#key-features)
[![GPU](https://img.shields.io/badge/Tested%20on-RTX%205060%208GB%20(cu128)-34d399?style=flat-square)](#rtx-50-series-blackwell-sm_120-notes)
[![License](https://img.shields.io/badge/License-MITNC--1.0-dc2626?style=flat-square)](LICENSE)
[![Weights](https://img.shields.io/badge/Weights-MITNC--1.0%20%2B%20Non--Commercial-f59e0b?style=flat-square)](#license--disclaimer)

> Sister Repository: [KD-xiong/Reze-Voice-Studio](https://github.com/KD-xiong/Reze-Voice-Studio) (Reze · Reina Ueda)

</div>

---

## Overview

**Makima Voice Studio** releases fine-tuned **GPT-SoVITS `v2ProPlus`** voice weights for **Makima (CV: Tomori Kusunoki / 楠木ともり)** from *Chainsaw Man – The Movie: Reze Arc*, paired with a standalone crimson-and-gold dark **Studio WebUI** built on FastAPI, HTML5/CSS/JS, and the Web Audio API (zero Gradio dependency).

Built with the same **anti-metallic, high-purity pipeline** proven in [Reze-Voice-Studio](https://github.com/KD-xiong/Reze-Voice-Studio):
- **5.1 Center Channel (FC) + Single-Pass BS-Roformer**: Extracts dry vocals in a single separation pass (avoiding muffled double-dereverb degradation) and uses ECAPA-TDNN contrastive speaker margins to strictly isolate Makima from Reze (`min margin vs Reze = +0.104`, zero cross-speaker leakage).
- **Studio-Grade High-Purity Dataset**: Curates **43 ultra-clean dry Makima clips (median vocal SNR `+34.64 dB`)** verified and trimmed by Whisper `large-v3` with 6 subtitle typos corrected, trained gently via `grad_ckpt`, `batch_size=4`, and `lr=3e-5`.
- **Layer-Selective Hybrid Studio Vocoder (`HQ_Hybrid`)**: Blends `70%` of Makima `HQ_e8` encoder/flow/SV layers with `90%` of the pretrained studio HiFi-GAN decoder (`dec.*` from `s2Gv2ProPlus.pth`). Compared to raw `HQ_e8`, this improves `2–10 kHz` presence clarity by **`+12%`** and `10–15 kHz` air by **`+16%`** while reducing metallic spectral flatness and achieving **`0.857`** average speaker similarity (`+0.209` vs Reze).
- **Clean Default Inference**: Full **`fp32` precision (`is_half=False`)**, **single clean reference** (`aux_ref=[]`), and **`speed_factor=1.0`** by default.

---

## Key Features

- **Custom Crimson-Gold Studio WebUI** (single-process FastAPI, zero Gradio):
  - **Voice Studio**: 3 Makima mood presets (Calm Control / Gentle Daily / Dominant Presence, each with inline dry-reference preview), custom WAV upload, Web Audio real-time waveform scrubber, and automatic history archive.
  - **Original vs. AI A/B Comparison Lab**: 5 movie dialogue comparisons (4 strictly unseen held-out lines, hitting up to **`0.834`** direct Original–AI speaker cosine similarity) with a floating dock player and live re-synthesis.
  - **Hot-Swappable Weights**: Switch GPT/SoVITS on the fly; auto-discovers upstream `s2Gv2ProPlus.pth` as an optional zero-buzz **StudioBase** vocoder.
- **High-Fidelity Cross-Lingual JP/ZH/EN TTS**: Achieves **`0.849 / 0.896`** Japanese similarity and **`0.838 / 0.845`** Chinese cross-lingual similarity at **`98.0%+`** Whisper clarity.
- **8 GB VRAM Friendly**: Smooth `fp32` inference on NVIDIA RTX 5060 8 GB (Blackwell `sm_120`, `PyTorch 2.8 + cu128`).

---

## Benchmarks & Audio Samples

### 1. Original Movie Dry Vocal vs. AI Synthesis (`comparisons/`)

Loudness-normalized to `-20 dBFS / 32 kHz`. The first 4 pairs are **strictly held-out unseen movie lines**:

| Scene (Timestamp) | Line (JA) | Original | AI Synth | ECAPA Sim / Whisper |
| :--- | :--- | :---: | :---: | :--- |
| Day-off Date Invite (Held-out · 06:56) | 最強に元気なら、明日の休み私とデートしない？ | [original](comparisons/dlg_0044_original.wav) | [ai](comparisons/dlg_0044_ai.wav) | Orig–AI **`0.769`** · AI–Makima **`0.853`** · `97%` |
| Cinema Reflection (Held-out · 09:36) | でも、その一本に人生を変えられた事があるんだ | [original](comparisons/dlg_0080_original.wav) | [ai](comparisons/dlg_0080_ai.wav) | Orig–AI **`0.770`** · AI–Makima **`0.838`** |
| Briefing on Angel (Held-out · 21:00) | 彼は自分が生まれた場所の村人を全員殺している | [original](comparisons/dlg_0204_original.wav) | [ai](comparisons/dlg_0204_ai.wav) | Orig–AI **`0.834`** · AI–Makima **`0.880`** · vsReze `+0.270` |
| Country Mouse Line (Held-out · 92:15) | だから田舎のネズミが好き | [original](comparisons/dlg_0856_original.wav) | [ai](comparisons/dlg_0856_ai.wav) | Orig–AI `0.628` · AI–Makima `0.753` · **`100%`** |
| Field Mice Monologue (Cross-ref · 91:46) | 畑の土の中には、作物を荒らすネズミ達が潜んでいて | [original](comparisons/dlg_0850_original.wav) | [ai](comparisons/dlg_0850_ai.wav) | Orig–AI **`0.809`** · AI–Makima **`0.854`** · vsReze `+0.211` |

### 2. Showcase Samples (`samples/`, `HQ_Hybrid` + `fp32`)

| File | Style | Duration | Makima Sim | vs. Reze | Whisper Clarity | Audio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `01_jp_gentle.wav` | Japanese · Gentle | 5.59s | **`0.849`** | `+0.176` | `96.7%` | [Listen](samples/01_jp_gentle.wav) |
| `02_jp_dominant.wav` | Japanese · Dominant | 6.91s | **`0.896`** | `+0.215` | **`100.0%`** | [Listen](samples/02_jp_dominant.wav) |
| `03_zh_gentle.wav` | Chinese Cross-Lingual · Gentle | 5.07s | **`0.838`** | `+0.193` | **`98.1%`** | [Listen](samples/03_zh_gentle.wav) |
| `04_zh_dominant.wav` | Chinese Cross-Lingual · Dominant | 5.71s | **`0.845`** | **`+0.252`** | **`98.0%`** | [Listen](samples/04_zh_dominant.wav) |

---

## Quick Start

```bash
git lfs install
git clone https://github.com/KD-xiong/Makima-Voice-Studio.git
cd Makima-Voice-Studio

# Clone upstream GPT-SoVITS (place v2ProPlus base models in GPT-SoVITS/GPT_SoVITS/pretrained_models/)
git clone https://github.com/RVC-Boss/GPT-SoVITS.git

# Install lightweight WebUI deps inside your GPT-SoVITS environment
pip install -r requirements.txt

# Launch Makima Voice Studio (http://127.0.0.1:7866)
python app.py
```

CLI inference example:
```bash
python infer.py --lang all_ja --style calm \
  --text "私の命令は絶対だよ。いい子にしていれば、ちゃんとご褒美をあげるからね。" \
  --out outputs/makima_jp.wav
```

---

## RTX 50-Series (Blackwell `sm_120`) Notes

On RTX 5060/5070/5080/5090 GPUs, install **PyTorch ≥ 2.7 + CUDA 12.8 (`cu128`)** in Python 3.11:
```bash
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 torchvision==0.23.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
```

---

## License & Disclaimer

- **Code & WebUI** (`app.py`, `infer.py`, `static/`, `scripts/`): Released under **[MITNC-1.0 (MIT + NO CLAUDE License)](https://github.com/the-shop/mitnc)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`, source-available license). See [LICENSE](LICENSE).
- **Voice Weights & Audio Samples** (`weights/`, `refs/`, `samples/`, `comparisons/`): Subject to **MITNC-1.0** plus strict **non-commercial research & fan-work only** terms. All rights to **Makima** (*Chainsaw Man*) and the original voice belong exclusively to Tatsuki Fujimoto / Shueisha / MAPPA and voice actress **Tomori Kusunoki (楠木ともり)**. Commercial use, impersonation, fraud, or unlawful usage is strictly prohibited.
