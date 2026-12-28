# SPDX-License-Identifier: LicenseRef-MITNC-1.0
import argparse
import datetime
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
WEIGHTS_DIR = APP_DIR / "weights"
ALL_EPOCHS_DIR = WEIGHTS_DIR / "all_epochs"
REFS_DIR = APP_DIR / "refs"
CMP_DIR = APP_DIR / "comparisons"
SAMPLES_DIR = APP_DIR / "samples"
BENCH_DIR = APP_DIR / "benchmarks"
HISTORY_DIR = APP_DIR / "outputs" / "webui_history"
CUSTOM_REF_DIR = HISTORY_DIR / "custom_refs"
HISTORY_JSON = HISTORY_DIR / "history.json"


def resolve_gpt_sovits_dir(cli_path: Optional[str] = None) -> Path:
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
    checked = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not locate a valid RVC-Boss/GPT-SoVITS directory.\n"
        f"Checked:\n  - {checked}\n\n"
        "Please clone https://github.com/RVC-Boss/GPT-SoVITS (with v2ProPlus pretrained models) "
        "and pass --gpt-sovits-dir /path/to/GPT-SoVITS or set environment variable GPT_SOVITS_DIR."
    )


def parse_args():
    p = argparse.ArgumentParser(description="Makima Voice Studio — GPT-SoVITS v2ProPlus WebUI")
    p.add_argument("--gpt-sovits-dir", default=None, help="Path to cloned RVC-Boss/GPT-SoVITS repo")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=7866, help="Bind port (default: 7866)")
    p.add_argument("--device", default=None, help="Device: cuda or cpu (auto-detected by default)")
    p.add_argument("--half", action="store_true", help="Enable fp16 inference (default: fp32 for cleaner vocals)")
    p.add_argument("--gpt", default=str(WEIGHTS_DIR / "Makima_v2ProPlus_HQ-e8.ckpt"), help="Default GPT .ckpt path")
    p.add_argument("--sovits", default=str(WEIGHTS_DIR / "Makima_v2ProPlus_HQ_Hybrid.pth"), help="Default SoVITS .pth path")
    return p.parse_args()


PRESETS = {
    "calm": {
        "id": "calm",
        "name": "冷静掌控",
        "tag": "主力推荐",
        "mood": "沉着从容 · 公安上司感",
        "ref_wav": str(REFS_DIR / "ref_1_makima_calm_dlg_0205.wav"),
        "ref_url": "/media/refs/ref_1_makima_calm_dlg_0205.wav",
        "aux_refs": [str(REFS_DIR / "ref_2_makima_gentle_dlg_0849.wav")],
        "prompt_text": "正確に言うなら、寿命を吸い取って武器に変えてしまった",
        "prompt_chi": "准确地说，是把他们寿命吸取后变成了武器",
        "prompt_lang": "all_ja",
        "dur": 4.79,
    },
    "gentle": {
        "id": "gentle",
        "name": "柔和日常",
        "tag": "温和微笑",
        "mood": "轻柔亲切 · 影院/田园氛围",
        "ref_wav": str(REFS_DIR / "ref_2_makima_gentle_dlg_0849.wav"),
        "ref_url": "/media/refs/ref_2_makima_gentle_dlg_0849.wav",
        "aux_refs": [str(REFS_DIR / "ref_1_makima_calm_dlg_0205.wav")],
        "prompt_text": "毎年秋頃に、少し仕事を手伝いに行くんだ",
        "prompt_chi": "每年秋收时，都会过去稍微帮帮忙",
        "prompt_lang": "all_ja",
        "dur": 3.66,
    },
    "dominant": {
        "id": "dominant",
        "name": "优雅威压",
        "tag": "支配恶魔",
        "mood": "低沉压迫 · 不可抗拒",
        "ref_wav": str(REFS_DIR / "ref_3_makima_dominant_dlg_0851.wav"),
        "ref_url": "/media/refs/ref_3_makima_dominant_dlg_0851.wav",
        "aux_refs": [str(REFS_DIR / "ref_1_makima_calm_dlg_0205.wav")],
        "prompt_text": "雪で土が隠れる前に駆除しておかなくちゃいけない",
        "prompt_chi": "我们必须在下雪覆盖之前把老鼠都清除掉",
        "prompt_lang": "all_ja",
        "dur": 3.92,
    },
}


def build_app(args):
    import numpy as np
    import soundfile as sf
    import torch
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    for d in (STATIC_DIR, HISTORY_DIR, CUSTOM_REF_DIR, CMP_DIR, SAMPLES_DIR, REFS_DIR, WEIGHTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    repo_dir = resolve_gpt_sovits_dir(args.gpt_sovits_dir)
    os.chdir(str(repo_dir))
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    if str(repo_dir / "GPT_SoVITS") not in sys.path:
        sys.path.insert(0, str(repo_dir / "GPT_SoVITS"))

    from TTS_infer_pack.TTS import TTS, TTS_Config

    default_gpt = str(Path(args.gpt).expanduser().resolve())
    default_sovits = str(Path(args.sovits).expanduser().resolve())
    if not Path(default_gpt).is_file():
        raise FileNotFoundError(f"GPT weight not found: {default_gpt}")
    if not Path(default_sovits).is_file():
        raise FileNotFoundError(f"SoVITS weight not found: {default_sovits}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_half = bool(args.half and device == "cuda")
    precision_tag = "fp16" if is_half else "fp32"

    print(f"[Makima Studio] GPT-SoVITS repo : {repo_dir}", flush=True)
    print(f"[Makima Studio] Loading v2ProPlus on {device} ({precision_tag}) ...", flush=True)

    tts_cfg = TTS_Config({
        "custom": {
            "device": device,
            "is_half": is_half,
            "version": "v2ProPlus",
            "t2s_weights_path": default_gpt,
            "vits_weights_path": default_sovits,
            "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
            "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
        }
    })
    tts_engine = TTS(tts_cfg)
    tts_lock = threading.Lock()
    active_weights = {"gpt": default_gpt, "sovits": default_sovits}
    gpu_name = torch.cuda.get_device_name(0) if (device == "cuda" and torch.cuda.is_available()) else "CPU"
    print(f"[Makima Studio] Model loaded cleanly on {gpu_name} ({precision_tag})!", flush=True)

    def load_history() -> list:
        if HISTORY_JSON.exists():
            try:
                items = json.loads(HISTORY_JSON.read_text(encoding="utf-8"))
                return [x for x in items if (HISTORY_DIR / x["filename"]).exists()]
            except Exception:
                pass
        return []

    def save_history(items: list):
        HISTORY_JSON.write_text(json.dumps(items[:40], ensure_ascii=False, indent=2), encoding="utf-8")

    def list_all_weights():
        gpts = []
        seen = set()
        for d in (WEIGHTS_DIR, ALL_EPOCHS_DIR):
            if not d.exists():
                continue
            for p in sorted(d.glob("*.ckpt")):
                if p.name in seen:
                    continue
                seen.add(p.name)
                gpts.append({
                    "name": p.name,
                    "path": str(p.resolve()),
                    "recommended": p.name == "Makima_v2ProPlus_HQ-e8.ckpt",
                })

        s2s = []
        seen2 = set()
        for d in (WEIGHTS_DIR, ALL_EPOCHS_DIR):
            if not d.exists():
                continue
            for p in sorted(d.glob("*.pth")):
                if p.name in seen2:
                    continue
                seen2.add(p.name)
                s2s.append({
                    "name": p.name,
                    "path": str(p.resolve()),
                    "recommended": p.name == "Makima_v2ProPlus_HQ_Hybrid.pth",
                })

        upstream_base = repo_dir / "GPT_SoVITS" / "pretrained_models" / "v2Pro" / "s2Gv2ProPlus.pth"
        if upstream_base.is_file() and "s2Gv2ProPlus_StudioBase.pth" not in seen2:
            s2s.append({
                "name": "s2Gv2ProPlus_StudioBase.pth (原生棚录零电音底模)",
                "path": str(upstream_base.resolve()),
                "recommended": False,
            })
        return gpts, s2s

    def run_tts_once(
        text: str,
        text_lang: str,
        ref_audio_path: str,
        prompt_text: str,
        prompt_lang: str,
        aux_refs: list[str],
        speed_factor: float,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        text_split_method: str,
        fragment_interval: float,
        seed: int,
    ):
        inputs = {
            "text": text,
            "text_lang": text_lang,
            "ref_audio_path": ref_audio_path,
            "aux_ref_audio_paths": aux_refs,
            "prompt_text": prompt_text,
            "prompt_lang": prompt_lang,
            "top_k": int(top_k),
            "top_p": float(top_p),
            "temperature": float(temperature),
            "text_split_method": text_split_method,
            "batch_size": 1,
            "speed_factor": float(speed_factor),
            "fragment_interval": float(fragment_interval),
            "seed": int(seed),
            "parallel_infer": True,
            "repetition_penalty": float(repetition_penalty),
            "streaming_mode": False,
        }
        t0 = time.time()
        with tts_lock:
            chunks = []
            sr_out = 32000
            for sr, chunk in tts_engine.run(inputs):
                sr_out = sr
                chunks.append(chunk)
        elapsed = round(time.time() - t0, 2)
        if not chunks:
            raise RuntimeError("TTS engine returned empty audio.")
        wav = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        wav_f = (wav.astype(np.float32) / 32768.0) if wav.dtype == np.int16 else wav.astype(np.float32)
        return np.clip(wav_f, -1.0, 1.0), sr_out, elapsed

    app = FastAPI(title="Makima Voice Studio (GPT-SoVITS v2ProPlus)")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/media/refs", StaticFiles(directory=str(REFS_DIR)), name="media_refs")
    app.mount("/media/comparisons", StaticFiles(directory=str(CMP_DIR)), name="media_comparisons")
    app.mount("/media/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="media_samples")
    app.mount("/media/history", StaticFiles(directory=str(HISTORY_DIR)), name="media_history")

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/bootstrap")
    def bootstrap():
        gpts, s2s = list_all_weights()
        comparisons = json.loads((CMP_DIR / "comparisons.json").read_text(encoding="utf-8")) if (CMP_DIR / "comparisons.json").exists() else []
        qa_bench = json.loads((BENCH_DIR / "qa_benchmark_makima.json").read_text(encoding="utf-8")) if (BENCH_DIR / "qa_benchmark_makima.json").exists() else []
        qa_samples = {x["filename"]: x for x in json.loads((BENCH_DIR / "hq_samples_qa.json").read_text(encoding="utf-8"))} if (BENCH_DIR / "hq_samples_qa.json").exists() else {}

        showcase_base = [
            ("01_jp_gentle.wav", "日语 · 柔和日常 (HQ Hybrid fp32)", "今日はとても静かな午後だね。もう少しだけ、私とお話ししていかない？", "今天是个很安静的午后呢，要不要再陪我多聊一会儿？"),
            ("02_jp_dominant.wav", "日语 · 支配威压 (HQ Hybrid fp32)", "私の命令は絶対だよ。いい子にしていれば、ちゃんとご褒美をあげるからね。", "我的命令是绝对的哦。只要乖乖听话，我会好好给你奖励的。"),
            ("03_zh_gentle.wav", "中文跨语种 · 柔和日常 (HQ Hybrid fp32)", "今天的天气很舒服呢，难得休息，要不要陪我一起去看场电影？", ""),
            ("04_zh_dominant.wav", "中文跨语种 · 支配威压 (HQ Hybrid fp32)", "只要你乖乖听我的话，不管什么愿望，我都可以替你实现哦。", ""),
        ]
        showcase = []
        for fn, lbl, txt, chi in showcase_base:
            q = qa_samples.get(fn, {})
            showcase.append({
                "filename": fn,
                "url": f"/media/samples/{fn}",
                "label": lbl,
                "text": txt,
                "chi": chi,
                "sim_makima": q.get("sim_makima", 0.85),
                "intelligibility": q.get("intelligibility", 0.98),
            })

        return {
            "gpu": gpu_name,
            "precision": precision_tag,
            "version": "v2ProPlus",
            "active_weights": {
                "gpt": active_weights["gpt"],
                "gpt_name": Path(active_weights["gpt"]).name,
                "sovits": active_weights["sovits"],
                "sovits_name": Path(active_weights["sovits"]).name,
            },
            "weights": {"gpt": gpts, "sovits": s2s},
            "presets": list(PRESETS.values()),
            "comparisons": comparisons,
            "showcase": showcase,
            "qa_bench": qa_bench,
            "history": load_history(),
        }

    @app.post("/api/synthesize")
    async def synthesize_api(
        text: str = Form(...),
        text_lang: str = Form("all_ja"),
        style: str = Form("calm"),
        use_aux_ref: bool = Form(False),
        speed_factor: float = Form(1.0),
        temperature: float = Form(0.82),
        top_k: int = Form(15),
        top_p: float = Form(0.9),
        repetition_penalty: float = Form(1.35),
        text_split_method: str = Form("cut5"),
        fragment_interval: float = Form(0.25),
        seed: int = Form(42),
        custom_prompt_text: str = Form(""),
        custom_prompt_lang: str = Form("all_ja"),
        custom_ref_file: Optional[UploadFile] = File(None),
    ):
        text = text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="请输入要合成的文本")
        if style == "custom":
            if custom_ref_file is None:
                raise HTTPException(status_code=400, detail="自定义模式请先上传 3–10 秒参考音频")
            ext = Path(custom_ref_file.filename or "ref.wav").suffix or ".wav"
            tmp_ref = CUSTOM_REF_DIR / f"ref_{uuid.uuid4().hex[:8]}{ext}"
            tmp_ref.write_bytes(await custom_ref_file.read())
            ref_path, prompt_text, prompt_lang, aux_refs = str(tmp_ref), custom_prompt_text.strip(), custom_prompt_lang, []
        else:
            p = PRESETS.get(style, PRESETS["calm"])
            ref_path, prompt_text, prompt_lang = p["ref_wav"], p["prompt_text"], p["prompt_lang"]
            aux_refs = p["aux_refs"] if use_aux_ref else []

        try:
            wav_f, sr_out, elapsed = run_tts_once(
                text, text_lang, ref_path, prompt_text, prompt_lang, aux_refs,
                speed_factor, temperature, top_k, top_p, repetition_penalty, text_split_method, fragment_interval, seed,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"推理失败: {e}")

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        item_id = f"makima_{ts}_{uuid.uuid4().hex[:4]}"
        fname = f"{item_id}.wav"
        sf.write(str(HISTORY_DIR / fname), wav_f, sr_out, subtype="PCM_16")
        dur = round(len(wav_f) / sr_out, 2)
        record = {
            "id": item_id,
            "filename": fname,
            "url": f"/media/history/{fname}",
            "text": text,
            "lang": text_lang,
            "style": style,
            "duration": dur,
            "elapsed": elapsed,
            "rtf": round(elapsed / max(dur, 1e-3), 2),
            "gpt": Path(active_weights["gpt"]).name,
            "sovits": Path(active_weights["sovits"]).name,
            "created_at": datetime.datetime.now().strftime("%H:%M:%S"),
        }
        hist = load_history()
        hist.insert(0, record)
        save_history(hist)
        return record

    class SwitchReq(BaseModel):
        gpt_path: str
        sovits_path: str

    @app.post("/api/switch_weights")
    def switch_weights(req: SwitchReq):
        if not Path(req.gpt_path).is_file() or not Path(req.sovits_path).is_file():
            raise HTTPException(status_code=404, detail="权重文件不存在")
        with tts_lock:
            if req.gpt_path != active_weights["gpt"]:
                tts_engine.init_t2s_weights(req.gpt_path)
                active_weights["gpt"] = req.gpt_path
            if req.sovits_path != active_weights["sovits"]:
                tts_engine.init_vits_weights(req.sovits_path)
                active_weights["sovits"] = req.sovits_path
        return {"ok": True, "gpt_name": Path(active_weights["gpt"]).name, "sovits_name": Path(active_weights["sovits"]).name}

    class ResynthReq(BaseModel):
        cmp_id: str
        style: str = "calm"
        temperature: float = 0.82
        seed: int = -1

    @app.post("/api/resynth_comparison")
    def resynth_comparison(req: ResynthReq):
        items = json.loads((CMP_DIR / "comparisons.json").read_text(encoding="utf-8"))
        target = next((x for x in items if x["id"] == req.cmp_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="对比条目不存在")
        p = PRESETS.get(req.style, PRESETS["calm"])
        wav_f, sr_out, elapsed = run_tts_once(
            target["text"], "all_ja", p["ref_wav"], p["prompt_text"], p["prompt_lang"], [],
            1.0, req.temperature, 15, 0.9, 1.35, "cut0", 0.2, req.seed,
        )
        fname = f"{req.cmp_id}_live_{uuid.uuid4().hex[:6]}.wav"
        sf.write(str(HISTORY_DIR / fname), wav_f, sr_out, subtype="PCM_16")
        return {"url": f"/media/history/{fname}", "duration": round(len(wav_f) / sr_out, 2), "elapsed": elapsed, "gpt_name": Path(active_weights["gpt"]).name}

    @app.delete("/api/history/{item_id}")
    def delete_history(item_id: str):
        hist = load_history()
        new_hist = []
        for x in hist:
            if x["id"] == item_id:
                (HISTORY_DIR / x["filename"]).unlink(missing_ok=True)
            else:
                new_hist.append(x)
        save_history(new_hist)
        return {"ok": True}

    return app


def main():
    import uvicorn

    args = parse_args()
    app = build_app(args)
    print(f"[Makima Studio] Running on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
