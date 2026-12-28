<div align="center">

# Makima Voice Studio

[简体中文](README.md) | [English](README_EN.md) | **日本語**

**劇場版『チェンソーマン レゼ篇』マキマ（CV：楠木ともり）GPT-SoVITS `v2ProPlus` 音声モデル＆専用スタジオ WebUI**

[![Architecture](https://img.shields.io/badge/GPT--SoVITS-v2ProPlus-dc2626?style=flat-square)](https://github.com/RVC-Boss/GPT-SoVITS)
[![WebUI](https://img.shields.io/badge/WebUI-FastAPI%20%2B%20Web%20Audio-f59e0b?style=flat-square)](#主な特徴)
[![GPU](https://img.shields.io/badge/Tested%20on-RTX%205060%208GB%20(cu128)-34d399?style=flat-square)](#rtx-50-シリーズblackwell-sm_120の環境構築について)
[![License](https://img.shields.io/badge/License-MITNC--1.0-dc2626?style=flat-square)](LICENSE)
[![Weights](https://img.shields.io/badge/Weights-MITNC--1.0%20%2B%20Non--Commercial-f59e0b?style=flat-square)](#ライセンスと免責事項)

> 姉妹リポジトリ：[KD-xiong/Reze-Voice-Studio](https://github.com/KD-xiong/Reze-Voice-Studio)（レゼ・上田麗奈）

</div>

---

## 概要

**Makima Voice Studio** は、劇場版『チェンソーマン レゼ篇』の **マキマ（CV：楠木ともり）** の声を **GPT-SoVITS `v2ProPlus`** で学習したモデル重みと、Gradio 非依存の **クリムゾン＆ゴールド専用スタジオ WebUI**（FastAPI + HTML5/CSS/JS + Web Audio API）を公開するリポジトリです。

姉妹リポジトリ [Reze-Voice-Studio](https://github.com/KD-xiong/Reze-Voice-Studio) で確立した **高純度・金属音対策パイプライン** をそのまま適用しています。

- **5.1ch センターチャンネル（FC）＋単一パス BS-Roformer**：二次デバーブによる声のこもりを避け、ECAPA-TDNN の対照マージンでレゼなど他話者を厳格に排除（レゼとの最小マージン `+0.104`、混入ゼロ）。
- **スタジオ級の高純度データセット**：Whisper `large-v3` で精密トリミング＆字幕誤字 6 箇所を修正した **厳選 43 発話（中央値 SNR `+34.64 dB`）** を使用し、`grad_ckpt + batch_size=4 + lr=3e-5` で丁寧にファインチューニング。
- **層別ハイブリッド・スタジオボコーダー（`HQ_Hybrid`）**：マキマ `HQ_e8` のエンコーダー／フロー／話者埋め込み層（`70%`）と純正スタジオ品質 `s2Gv2ProPlus` HiFi-GAN デコーダー（`dec.*`、`90%`）をマージ。未マージの `Raw_e8` に比べて `2–10 kHz` 明瞭度 **`+12%`**・`10–15 kHz` 空気感 **`+16%`** を向上させつつ、金属音を抑えて高い再現度（日・中平均 **`0.857`**、レゼ差 **`+0.209`**）を達成。
- **クリア音質デフォルト**：**`fp32` フル精度・単一リファレンス・等倍話速 `1.00x`** を標準設定。

---

## 主な特徴

- **専用クリムゾン＆ゴールド WebUI**（単一プロセス FastAPI・Gradio 不使用）：
  - **音声スタジオ**：3 種類のマキマ演技プリセット（冷静な掌握／穏やかな日常／優雅な威圧、各リファレンス試聴対応）、カスタム WAV アップロード、Web Audio リアルタイム波形プレイヤー、履歴自動保存。
  - **原音 vs AI 比較ラボ**：映画本編のドライボーカルと AI 合成を聴き比べられる 5 組の A/B 比較（うち 4 文は学習に一切使用していない未知の Held-out セリフ、原音-AI 類似度最高 **`0.834`**）。
  - **重みホットスワップ**：再起動不要で重みを切替可能。上流の `s2Gv2ProPlus.pth` があれば純正ボコーダー `StudioBase` として自動検出。
- **高精度クロスリンガル合成（日・中・英）**：日本語（`0.849 / 0.896`）だけでなく、中国語クロスリンガルでも類似度 **`0.838 / 0.845`**・Whisper 明瞭度 **`98.0%+`** を記録。

---

## 客観評価＆試聴サンプル

### 1. 本編ドライボーカル（楠木ともり）vs AI 合成比較（`comparisons/`）

| シーン（タイムコード） | セリフ | 原音ドライ | AI 合成 | ECAPA 類似度 / Whisper |
| :--- | :--- | :---: | :---: | :--- |
| 休日のデート誘い（未学習・06:56） | 最強に元気なら、明日の休み私とデートしない？ | [original](comparisons/dlg_0044_original.wav) | [ai](comparisons/dlg_0044_ai.wav) | 原音-AI **`0.769`**・AI-アンカー **`0.853`**・`97%` |
| 映画館の感想（未学習・09:36） | でも、その一本に人生を変えられた事があるんだ | [original](comparisons/dlg_0080_original.wav) | [ai](comparisons/dlg_0080_ai.wav) | 原音-AI **`0.770`**・AI-アンカー **`0.838`** |
| 天使の悪魔の説明（未学習・21:00） | 彼は自分が生まれた場所の村人を全員殺している | [original](comparisons/dlg_0204_original.wav) | [ai](comparisons/dlg_0204_ai.wav) | 原音-AI **`0.834`**・AI-アンカー **`0.880`**・vsレゼ `+0.270` |
| 田舎のネズミ（未学習・92:15） | だから田舎のネズミが好き | [original](comparisons/dlg_0856_original.wav) | [ai](comparisons/dlg_0856_ai.wav) | 原音-AI `0.628`・AI-アンカー `0.753`・**`100%`** |
| 畑のネズミの独白（別参照・91:46） | 畑の土の中には、作物を荒らすネズミ達が潜んでいて | [original](comparisons/dlg_0850_original.wav) | [ai](comparisons/dlg_0850_ai.wav) | 原音-AI **`0.809`**・AI-アンカー **`0.854`**・vsレゼ `+0.211` |

### 2. 日本語／中国語 デモサンプル（`samples/`、`HQ_Hybrid` + `fp32`）

| ファイル名 | スタイル | 長さ | マキマ類似度 | 対レゼ差 | Whisper 明瞭度 | 試聴 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `01_jp_gentle.wav` | 日本語・穏やかな日常 | 5.59秒 | **`0.849`** | `+0.176` | `96.7%` | [再生](samples/01_jp_gentle.wav) |
| `02_jp_dominant.wav` | 日本語・支配／威圧 | 6.91秒 | **`0.896`** | `+0.215` | **`100.0%`** | [再生](samples/02_jp_dominant.wav) |
| `03_zh_gentle.wav` | 中国語クロスリンガル・穏やか | 5.07秒 | **`0.838`** | `+0.193` | **`98.1%`** | [再生](samples/03_zh_gentle.wav) |
| `04_zh_dominant.wav` | 中国語クロスリンガル・威圧 | 5.71秒 | **`0.845`** | **`+0.252`** | **`98.0%`** | [再生](samples/04_zh_dominant.wav) |

---

## クイックスタート

```bash
git lfs install
git clone https://github.com/KD-xiong/Makima-Voice-Studio.git
cd Makima-Voice-Studio

# 公式 GPT-SoVITS を配置し、v2ProPlus 用事前学習モデルを pretrained_models/ に配置
git clone https://github.com/RVC-Boss/GPT-SoVITS.git

# WebUI 用軽量依存パッケージを導入して起動（http://127.0.0.1:7866）
pip install -r requirements.txt
python app.py
```

---

## RTX 50 シリーズ（Blackwell `sm_120`）の環境構築について

RTX 5060 / 5070 / 5080 / 5090 では Python 3.11 環境に **PyTorch 2.7 以上 + CUDA 12.8（`cu128`）** を導入してください：
```bash
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 torchvision==0.23.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
```

---

## ライセンスと免責事項

- **コードおよび WebUI**（`app.py`、`infer.py`、`static/`、`scripts/`）：**[MITNC-1.0（MIT + NO CLAUDE License）](https://github.com/the-shop/mitnc)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`、ソースアベイラブル規約）の下で公開されます。全文は [LICENSE](LICENSE) をご確認ください。
- **音声モデル重みおよびサンプル音声**（`weights/`、`refs/`、`samples/`、`comparisons/`）：**MITNC-1.0** に加え、**非商用の学術研究・技術検証・個人ファン活動のみ** に限定されます。キャラクター「マキマ」および元音声の権利は藤本タツキ氏／集英社／MAPPA および声優の **楠木ともり** 氏に帰属します。商用利用・なりすまし・詐欺・違法行為は固く禁じます。
