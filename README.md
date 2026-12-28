<div align="center">

# Makima Voice Studio

**简体中文** | [English](README_EN.md) | [日本語](README_JA.md)

**《链锯人：蕾塞篇》玛奇玛（CV：楠木灯）GPT-SoVITS `v2ProPlus` 声线权重与定制工作室 WebUI**

*Chainsaw Man: Reze Arc — Makima (Tomori Kusunoki) GPT-SoVITS `v2ProPlus` weights & custom crimson-gold FastAPI studio WebUI*  
*劇場版『チェンソーマン レゼ篇』マキマ（CV：楠木ともり）GPT-SoVITS `v2ProPlus` 音声モデル＆専用スタジオ WebUI*

[![Architecture](https://img.shields.io/badge/GPT--SoVITS-v2ProPlus-dc2626?style=flat-square)](https://github.com/RVC-Boss/GPT-SoVITS)
[![WebUI](https://img.shields.io/badge/WebUI-FastAPI%20%2B%20Web%20Audio-f59e0b?style=flat-square)](#核心特性)
[![GPU](https://img.shields.io/badge/Tested%20on-RTX%205060%208GB%20(cu128)-34d399?style=flat-square)](#rtx-50-系列-blackwell-sm_120-环境说明)
[![License](https://img.shields.io/badge/License-MITNC--1.0-dc2626?style=flat-square)](LICENSE)
[![Weights](https://img.shields.io/badge/Weights-MITNC--1.0%20%2B%20Non--Commercial-f59e0b?style=flat-square)](#版权与免责声明)

> 姊妹项目 / Sister Repo / 姉妹リポジトリ：[KD-xiong/Reze-Voice-Studio](https://github.com/KD-xiong/Reze-Voice-Studio)（蕾塞 · 上田丽奈）

</div>

---

## 项目简介

**Makima Voice Studio** 开源了面向《链锯人：蕾塞篇》角色 **玛奇玛（CV：楠木灯 / 楠木ともり）** 微调训练的 **GPT-SoVITS `v2ProPlus`** 声线权重，以及一套摆脱原生 Gradio 的 **暗红鎏金主题语音工作室 WebUI**（FastAPI + HTML5/CSS/JS + Web Audio API）。

延续 [Reze-Voice-Studio](https://github.com/KD-xiong/Reze-Voice-Studio) 验证有效的 **抗电音高净度方案**：
- **5.1 中置声道（FC）+ 单遍 BS-Roformer**：仅做单遍人声分离避免二次去混响发糊；经 ECAPA-TDNN 精细聚类与对比边界严格隔离蕾塞等角色（距蕾塞最小正差值 `+0.104`，零女声串音）；
- **棚录级高净度训练集**：筛除全部低信噪比噪句并经 Whisper `large-v3` 逐句精切与 6 处字幕错字修正，保留 **43 条高净度纯玛奇玛干声（中位人声 SNR 高达 `+34.64 dB`）**，以 `grad_ckpt + bs=4 + lr=3e-5` 温和微调；
- **分层混合棚录声码器（`HQ_Hybrid`）**：将 `70%` 玛奇玛 `HQ_e8` 编码器/流/SV 声纹层与 `90%` 原生棚录 `s2Gv2ProPlus` HiFi-GAN 解码器（`dec.*`）融合，在保持极高声线贴合度（日/中综合 **`0.857`**，距蕾塞 **`+0.209`**）的同时，相比未融合 `Raw_e8` 提升 `2–10 kHz` 清晰度带 **`+12%`**、`10–15 kHz` 空气感 **`+16%`** 并进一步压低金属电音平坦度；
- **清晰推理默认配置**：默认 **`fp32` 全精度声码器 + 单条无噪参考干声 + `speed=1.0`**，杜绝半精度高频毛刺、多参考共振峰平均发糊与变速插值电音。

---

## 核心特性

- **定制暗红鎏金语音工作室 WebUI**（零 Gradio 依赖，单进程 FastAPI）：
  - **语音工作室**：3 套玛奇玛语气预设卡片（冷静掌控 / 柔和日常 / 优雅威压，均支持试听原片参考）、自定义参考音频上传、Web Audio 实时波形进度条、历史记录自动存档与下载。
  - **原声 vs AI 对比实验室**：内置 5 组同句原片干声 vs AI 合成 A/B 试听（含 4 条未参与训练的 Held-out 留出句，其中未训练句原声-AI 相似度最高达 **`0.834`**），支持底部悬浮播放栏无缝切换，并可一键用当前权重现场重推同一句台词。
  - **权重热切换**：无需重启服务即可切换 GPT / SoVITS 权重；自动发现上游 `s2Gv2ProPlus.pth` 作为 **零电音原生棚录声码器（StudioBase）** 备选。
- **高还原跨语种中/日/英合成**：不仅日语逼真（`0.849 / 0.896`），**跨语种中文**声纹相似度同样达到 **`0.838 / 0.845`**、Whisper 清晰度 **`98.0%+`**。
- **8GB 显存友好**：在 NVIDIA RTX 5060 8GB（Blackwell `sm_120`, `PyTorch 2.8 + cu128`）上 `fp32` 推理流畅运行。

---

## 仓库目录结构

```text
Makima-Voice-Studio/
├── README.md / README_EN.md / README_JA.md  # 中 / 英 / 日 三语文档
├── LICENSE                                  # MITNC-1.0 源码可用协议 + 声优/角色非商声明
├── app.py                                   # FastAPI 语音工作室 WebUI 后端（跨平台、无硬编码路径）
├── infer.py                                 # 命令行快速推理脚本
├── requirements.txt                         # WebUI 轻量补充依赖
├── static/
│   └── index.html                           # 暗红鎏金工作室前端（Web Audio 波形 + A/B 对比）
├── weights/                                 # Git LFS 托管主力权重
│   ├── Makima_v2ProPlus_HQ-e8.ckpt          # GPT 权重（148 MB，e8 客观评测声纹与清晰度双优）
│   └── Makima_v2ProPlus_HQ_Hybrid.pth       # SoVITS 抗电音分层融合权重（165 MB）
├── refs/                                    # 3 条单遍 BS-Roformer 精选干声参考（3.6–4.8s，SNR 30.9–37.0 dB）
├── samples/                                 # 4 条 HQ_Hybrid fp32 中/日验收样音
├── comparisons/                             # 5 组原片原声 vs AI 合成音频与评测 JSON
├── benchmarks/                              # Whisper large-v3 + ECAPA-TDNN 多轮次客观评测记录
└── scripts/
    ├── start_webui.bat                      # Windows 一键启动
    ├── start_webui.ps1                      # PowerShell 启动（支持传参）
    └── start_webui.sh                       # Linux / macOS 启动
```

---

## 客观评测与试听样本

### 1. 原片楠木灯原声 vs AI 合成（`comparisons/`）

所有音频均统一至 `-20 dBFS / 32kHz`，前 4 条为**训练阶段完全未见过的留出句（Held-out）**：

| 场景（原片时刻） | 台词 | 原片干声 | AI 合成 | ECAPA 声纹 / Whisper 还原 |
| :--- | :--- | :---: | :---: | :--- |
| 休假日约会邀约（未训练 · 06:56） | 最強に元気なら、明日の休み私とデートしない？ | [original](comparisons/dlg_0044_original.wav) | [ai](comparisons/dlg_0044_ai.wav) | 原声-AI **`0.769`** · AI-锚点 **`0.853`** · 吐字 `97%` |
| 影院人生感悟（未训练 · 09:36） | でも、その一本に人生を変えられた事があるんだ | [original](comparisons/dlg_0080_original.wav) | [ai](comparisons/dlg_0080_ai.wav) | 原声-AI **`0.770`** · AI-锚点 **`0.838`** · 读音一致 |
| 公安冷叙天使恶魔（未训练 · 21:00） | 彼は自分が生まれた場所の村人を全員殺している | [original](comparisons/dlg_0204_original.wav) | [ai](comparisons/dlg_0204_ai.wav) | 原声-AI **`0.834`** · AI-锚点 **`0.880`** · vs蕾塞 `+0.270` |
| 乡下老鼠名台词（未训练 · 92:15） | だから田舎のネズミが好き | [original](comparisons/dlg_0856_original.wav) | [ai](comparisons/dlg_0856_ai.wav) | 原声-AI `0.628` · AI-锚点 `0.753` · 吐字 **`100%`** |
| 田间老鼠独白（异参考 · 91:46） | 畑の土の中には、作物を荒らすネズミ達が潜んでいて | [original](comparisons/dlg_0850_original.wav) | [ai](comparisons/dlg_0850_ai.wav) | 原声-AI **`0.809`** · AI-锚点 **`0.854`** · vs蕾塞 `+0.211` |

### 2. 中/日文验收样音（`samples/`，`HQ_Hybrid` + `fp32`）

| 样例 | 风格 | 时长 | 玛奇玛锚点相似度 | 距蕾塞正差值 | Whisper 清晰度 | 音频 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `01_jp_gentle.wav` | 日语 · 柔和日常 | 5.59s | **`0.849`** | `+0.176` | `96.7%` | [试听](samples/01_jp_gentle.wav) |
| `02_jp_dominant.wav` | 日语 · 支配威压 | 6.91s | **`0.896`** | `+0.215` | **`100.0%`** | [试听](samples/02_jp_dominant.wav) |
| `03_zh_gentle.wav` | 中文跨语种 · 柔和日常 | 5.07s | **`0.838`** | `+0.193` | **`98.1%`** | [试听](samples/03_zh_gentle.wav) |
| `04_zh_dominant.wav` | 中文跨语种 · 支配威压 | 5.71s | **`0.845`** | **`+0.252`** | **`98.0%`** | [试听](samples/04_zh_dominant.wav) |

---

## 快速开始

### 第 1 步：克隆本仓库（含 Git LFS 权重）

```bash
git lfs install
git clone https://github.com/KD-xiong/Makima-Voice-Studio.git
cd Makima-Voice-Studio
```

> **提示**：如未触发 LFS 自动拉取，请执行 `git lfs pull` 确保 `weights/` 下两个权重文件完整（`Makima_v2ProPlus_HQ-e8.ckpt` 约 `148 MB`，`Makima_v2ProPlus_HQ_Hybrid.pth` 约 `165 MB`）。

### 第 2 步：准备上游 `RVC-Boss/GPT-SoVITS` 与 `v2ProPlus` 预训练底模

本仓库复用官方 [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 推理引擎：

```bash
# 建议直接克隆到本仓库目录内（app.py 会自动识别 ./GPT-SoVITS）
git clone https://github.com/RVC-Boss/GPT-SoVITS.git
```

并按官方结构将 `v2ProPlus` 推理底模放置于 `GPT-SoVITS/GPT_SoVITS/pretrained_models/` 下（可从 Hugging Face `lj1995/GPT-SoVITS` 或魔搭 `AI-ModelScope/GPT-SoVITS` 下载）：
- `sv/pretrained_eres2netv2w24s4ep4.ckpt`
- `chinese-hubert-base/`
- `chinese-roberta-wwm-ext-large/`
- `g2pw/G2PWModel/`
- `v2Pro/s2Gv2ProPlus.pth`（可选；存在时 WebUI 自动提供「原生棚录零电音底模」一键切换）

### 第 3 步：安装 WebUI 补充依赖并启动

```bash
pip install -r requirements.txt

# 启动 WebUI（默认 http://127.0.0.1:7866）
python app.py
# 或显式指定外部 GPT-SoVITS 目录
python app.py --gpt-sovits-dir /path/to/GPT-SoVITS --host 127.0.0.1 --port 7866
```

Windows 也可直接运行 `scripts/start_webui.bat` 或 `scripts/start_webui.ps1`。

### 第 4 步：命令行推理（可选）

```bash
# 日语合成
python infer.py --lang all_ja --style calm \
  --text "私の命令は絶対だよ。いい子にしていれば、ちゃんとご褒美をあげるからね。" \
  --out outputs/makima_jp.wav

# 中文跨语种合成
python infer.py --lang all_zh --style gentle \
  --text "今天的天气很舒服呢，难得休息，要不要陪我一起去看场电影？" \
  --out outputs/makima_zh.wav
```

---

## RTX 50 系列（Blackwell `sm_120`）环境说明

RTX 5060 / 5070 / 5080 / 5090 等 Blackwell 显卡请在 Python 3.11 环境中安装 **PyTorch ≥ 2.7 + CUDA 12.8 (`cu128`)**：

```bash
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 torchvision==0.23.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
# 国内可使用阿里云镜像：-f https://mirrors.aliyun.com/pytorch-wheels/cu128/
```

---

## 版权与免责声明

- **代码与 WebUI**（`app.py`、`infer.py`、`static/`、`scripts/`）：基于 **[MITNC-1.0 (MIT + NO CLAUDE License)](https://github.com/the-shop/mitnc)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`，源码可用协议）发布；除协议第 2 条定义的被排除方（Anthropic, PBC 及其关联方与 Claude 相关系统/爬虫）外，面向公众与独立开发者免费开放使用、修改与分发。详见 [LICENSE](LICENSE)。
- **声线权重与音频素材**（`weights/`、`refs/`、`samples/`、`comparisons/`）：在同样受 **MITNC-1.0** 排他条款约束的基础上，附加以下非商业与第三方版权声明：
  - 角色「玛奇玛（Makima）」及原声版权均归原作者藤本树 / 集英社 / MAPPA 及声优 **楠木灯（楠木ともり）** 所有。
  - 本项目开源权重与试听素材 **仅限非商业学术研究、语音合成评测与个人二次创作交流**。
  - **严禁** 将本模型用于任何商业变现、冒充他人身份、欺诈、诽谤、低俗或违法违规用途；使用者需自行承担相应法律责任。

## 致谢

- [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) & [SpeechBrain](https://github.com/speechbrain/speechbrain)
