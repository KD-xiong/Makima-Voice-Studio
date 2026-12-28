# SPDX-License-Identifier: LicenseRef-MITNC-1.0
import argparse
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
REFS_DIR = APP_DIR / "refs"
WEIGHTS_DIR = APP_DIR / "weights"

REFS = {
    "calm": (
        REFS_DIR / "ref_1_makima_calm_dlg_0205.wav",
        "正確に言うなら、寿命を吸い取って武器に変えてしまった",
    ),
    "gentle": (
        REFS_DIR / "ref_2_makima_gentle_dlg_0849.wav",
        "毎年秋頃に、少し仕事を手伝いに行くんだ",
    ),
    "dominant": (
        REFS_DIR / "ref_3_makima_dominant_dlg_0851.wav",
        "雪で土が隠れる前に駆除しておかなくちゃいけない",
    ),
}


def resolve_gpt_sovits_dir(cli_path: str | None = None) -> Path:
    candidates = []
    if cli_path:
        candidates.append(Path(cli_path))
    env_dir = os.environ.get("GPT_SOVITS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        APP_DIR / "GPT-SoVITS",
        APP_DIR.parent / "GPT-SoVITS",
        APP_DIR.parent / "05_gpt_sovits",
    ])
    for cand in candidates:
        c = cand.expanduser().resolve()
        if (c / "GPT_SoVITS" / "TTS_infer_pack" / "TTS.py").is_file():
            return c
    raise FileNotFoundError(
        "Could not find RVC-Boss/GPT-SoVITS. Pass --gpt-sovits-dir or set GPT_SOVITS_DIR."
    )


def main():
    p = argparse.ArgumentParser(description="Makima Voice Studio (GPT-SoVITS v2ProPlus) CLI Inference")
    p.add_argument("--text", required=True, help="Target text to synthesize")
    p.add_argument("--lang", default="all_ja", choices=["all_ja", "all_zh", "ja", "zh", "en", "auto"], help="Target language")
    p.add_argument("--style", default="calm", choices=["calm", "gentle", "dominant"], help="Reference voice style")
    p.add_argument("--out", default=str(APP_DIR / "outputs" / "makima_out.wav"), help="Output WAV path")
    p.add_argument("--gpt-sovits-dir", default=None, help="Path to cloned RVC-Boss/GPT-SoVITS repo")
    p.add_argument("--speed", type=float, default=1.0, help="Speed factor (1.0 recommended for cleanest audio)")
    p.add_argument("--temperature", type=float, default=0.82, help="Sampling temperature")
    p.add_argument("--seed", type=int, default=42, help="Random seed (-1 for random)")
    p.add_argument("--half", action="store_true", help="Use fp16 (default fp32 for cleanest vocoder)")
    p.add_argument("--gpt", default=str(WEIGHTS_DIR / "Makima_v2ProPlus_HQ-e8.ckpt"), help="GPT .ckpt path")
    p.add_argument("--sovits", default=str(WEIGHTS_DIR / "Makima_v2ProPlus_HQ_Hybrid.pth"), help="SoVITS .pth path")
    args = p.parse_args()

    import numpy as np
    import soundfile as sf
    import torch

    repo_dir = resolve_gpt_sovits_dir(args.gpt_sovits_dir)
    os.chdir(str(repo_dir))
    sys.path.insert(0, str(repo_dir))
    sys.path.insert(0, str(repo_dir / "GPT_SoVITS"))

    from TTS_infer_pack.TTS import TTS, TTS_Config

    ref_wav, prompt_text = REFS[args.style]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = TTS_Config({
        "custom": {
            "device": device,
            "is_half": bool(args.half and device == "cuda"),
            "version": "v2ProPlus",
            "t2s_weights_path": str(Path(args.gpt).expanduser().resolve()),
            "vits_weights_path": str(Path(args.sovits).expanduser().resolve()),
            "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
            "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
        }
    })
    tts = TTS(cfg)
    chunks = []
    sr_out = 32000
    for sr, chunk in tts.run({
        "text": args.text,
        "text_lang": args.lang,
        "ref_audio_path": str(ref_wav),
        "aux_ref_audio_paths": [],
        "prompt_text": prompt_text,
        "prompt_lang": "all_ja",
        "top_k": 15,
        "top_p": 0.9,
        "temperature": args.temperature,
        "text_split_method": "cut5",
        "batch_size": 1,
        "speed_factor": args.speed,
        "fragment_interval": 0.25,
        "seed": args.seed,
        "parallel_infer": True,
        "repetition_penalty": 1.35,
        "streaming_mode": False,
    }):
        sr_out = sr
        chunks.append(chunk)

    wav = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    if wav.dtype == np.int16:
        wav = wav.astype(np.float32) / 32768.0
    out_p = Path(args.out).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), np.clip(wav, -1.0, 1.0), sr_out, subtype="PCM_16")
    print(f"Saved {out_p} ({len(wav)/sr_out:.2f}s, {sr_out}Hz)")


if __name__ == "__main__":
    main()
