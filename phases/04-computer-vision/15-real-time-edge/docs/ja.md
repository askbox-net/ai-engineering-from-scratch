---
title: "リアルタイム視覚 — エッジ配備"
subtitle: "エッジ推論は「精度 90 のモデルを 2 GB RAM デバイスで 30 fps で動かす」規律。精度 1 ポイントごとに数 ms のレイテンシと交換される"
author: "AI Engineering from Scratch — Phase 4 / Lesson 15"
lang: ja
---

# はじめに — エッジ配備の制約

訓練時のビジョンモデルは**浮動小数点の怪物**：1 億パラメータ、forward あたり 10 GFLOPs、2 GB VRAM。**スマホ・車のインフォテイメント・産業カメラ・ドローンには 1 つも収まりません**。ビジョンシステムを出荷するには、**同じ予測を 100 分の 1 の予算に収める**必要があります。

3 つのツマミがほとんどの仕事をします：

1. **モデル選択**：同じレシピでより小さなアーキテクチャ
2. **量子化**：FP32 の代わりに INT8
3. **推論ランタイム**：ONNX Runtime・TensorRT・Core ML・TFLite

正しく使えば、**ワークステーション専用デモ**が**$30 のカメラモジュールで出荷可能な製品**になります。

ゴールは次の4つです。

- 任意の PyTorch モデルの**推論レイテンシ・ピークメモリ・スループット**を測定、FLOPs / params / latency のトレードオフを読む
- PyTorch の **post-training quantisation** で INT8 へ量子化、精度損失 1% 未満を検証
- **ONNX** にエクスポートして ONNX Runtime / TensorRT でコンパイル、3 つの主要なエクスポート失敗とその修正
- エッジ制約に対する MobileNetV3 / EfficientNet-Lite / ConvNeXt-Tiny / MobileViT の選択

---

# 1. 3 つの予算

エッジ判断は以下 3 軸の表で決まります：

- **レイテンシ**：p50・p95・p99。平均だけ見るとリアルタイム系で重要な「裾」が隠れる
- **ピークメモリ**：定常平均ではなく**最大値**。組み込みでは OOM = 致命
- **電力/エネルギー**：バッテリーデバイスでの推論 1 回あたりミリジュール。CPU/GPU 使用率 × 時間で代用

**全数値はターゲット端末で測る**——ワークステーションではない。

---

# 2. 測定の規律

エッジプロファイルで必ず守る 3 ルール：

1. **ウォームアップ**：5〜10 回ダミー forward。コールドキャッシュと JIT コンパイルが最初の数値を非代表的にする
2. **同期**：GPU では計測ブロックの前後で `torch.cuda.synchronize()`。これなしではカーネル実行ではなく**dispatch を測る**
3. **入力サイズを固定**：本番解像度で測る。224×224 のレイテンシは 512×512 のレイテンシではない

---

# 3. FLOPs はプロキシ

FLOPs = forward あたり浮動小数演算数。**安価でデバイス非依存**だが、絶対 wall-clock としては誤解を招く。10% 多い FLOPs のモデルが、ハードウェアフレンドリーな演算（depthwise Conv はコンパイル良好、7×7 Conv はそうでない）を使えば**実測 2 倍速い**こともある。

**規則**：FLOPs はアーキテクチャ探索に、on-device latency は配備判断に。

---

# 4. 量子化 — INT8 で 4 倍小さく、2〜4 倍速く

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.7, font=\scriptsize,
  box/.style={draw, rounded corners=2pt, minimum height=8mm, minimum width=22mm, align=center, font=\scriptsize}
]
  % ===== 上部タイトル =====
  \node[font=\bfseries] at (-3.5, 6.5) {FP32（訓練時）};
  \node[font=\tiny, gray] at (-3.5, 6.0) {32 ビット浮動小数};

  \node[font=\bfseries] at (5.5, 6.5) {INT8（配備時）};
  \node[font=\tiny, gray] at (5.5, 6.0) {8 ビット整数};

  % ===== 1 重みの表現サイズ =====
  \node[font=\bfseries, anchor=east] at (-7, 5.0) {1 重み};

  % FP32: 32 ビット長いボックス
  \draw[fill=red!20] (-6, 4.7) rectangle (-1, 5.3);
  \foreach \i in {0,...,31} {
    \draw[red!50] (-6 + \i*0.156, 4.7) -- (-6 + \i*0.156, 5.3);
  }
  \node[font=\tiny] at (-3.5, 5.0) {32 ビット};

  % INT8: 8 ビット短いボックス
  \draw[fill=blue!20] (3, 4.7) rectangle (4.25, 5.3);
  \foreach \i in {0,...,7} {
    \draw[blue!50] (3 + \i*0.156, 4.7) -- (3 + \i*0.156, 5.3);
  }
  \node[font=\tiny] at (3.625, 5.0) {8 ビット};
  \node[font=\tiny, blue!70!black, anchor=west] at (4.5, 5.0) {$\boxed{4\times}$ 小};

  % ===== 2 ResNet-50 のモデルサイズ =====
  \node[font=\bfseries, anchor=east] at (-7, 3.7) {ResNet-50};

  \draw[fill=red!20] (-6, 3.4) rectangle (-1, 4.0);
  \node[font=\tiny] at (-3.5, 3.7) {$\sim$ 100 MB};

  \draw[fill=blue!20] (3, 3.4) rectangle (4.25, 4.0);
  \node[font=\tiny] at (3.625, 3.7) {$\sim$ 25 MB};
  \node[font=\tiny, blue!70!black, anchor=west] at (4.5, 3.7) {$\boxed{4\times}$ 小};

  % ===== 3 メモリ帯域 =====
  \node[font=\bfseries, anchor=east] at (-7, 2.4) {帯域};

  \draw[fill=red!20] (-6, 2.1) rectangle (-1, 2.7);
  \node[font=\tiny] at (-3.5, 2.4) {1.0x};

  \draw[fill=blue!20] (3, 2.1) rectangle (4.25, 2.7);
  \node[font=\tiny] at (3.625, 2.4) {0.25x};
  \node[font=\tiny, blue!70!black, anchor=west] at (4.5, 2.4) {$\boxed{4\times}$ 削減};

  % ===== 4 計算速度 =====
  \node[font=\bfseries, anchor=east] at (-7, 1.1) {計算速度};

  \draw[fill=red!20] (-6, 0.8) rectangle (-1, 1.4);
  \node[font=\tiny] at (-3.5, 1.1) {1.0x};

  \draw[fill=blue!20] (3, 0.8) rectangle (5.5, 1.4);
  \node[font=\tiny] at (4.25, 1.1) {2--4x 速い};
  \node[font=\tiny, blue!70!black, anchor=west] at (5.8, 1.1) {INT8 カーネル};

  % ===== 5 精度損失 =====
  \node[font=\bfseries, anchor=east] at (-7, -0.2) {精度損失};

  \node[font=\tiny] at (-3.5, -0.2) {0\%};

  \node[font=\tiny] at (3.625, -0.2) {0.1\%--1\%};
  \node[font=\tiny, blue!70!black, anchor=west] at (4.5, -0.2) {Vision で実用上無視可};

  % 区切り線
  \draw[gray!50] (-7.5, 4.3) -- (8.5, 4.3);
  \draw[gray!50] (-7.5, 3.0) -- (8.5, 3.0);
  \draw[gray!50] (-7.5, 1.7) -- (8.5, 1.7);
  \draw[gray!50] (-7.5, 0.4) -- (8.5, 0.4);

  % キャプション
  \node[font=\tiny, gray, align=center] at (0, -1.5)
    {Post-Training Static Quantisation で 95\% の効果が小規模手間で得られる\\
     Vision タスクでは精度損失 0.1\%--1\%、ほとんど無視可能};
\end{tikzpicture}
\end{center}
```

**読み方**（5 行の比較）：

- **1 重みの表現**：32 ビット → 8 ビット、**4 倍小**
- **モデルサイズ**：ResNet-50 で 100 MB → 25 MB
- **メモリ帯域**：4 倍削減 → 帯域律速のシステムで直接 4 倍高速
- **計算速度**：INT8 カーネル対応 HW（最新モバイル SoC、NVIDIA Tensor Cores）で **2〜4 倍速**
- **精度損失**：Vision で 0.1〜1%、**実用上ほぼ無視可能**

## 量子化の種類

| 種類 | 特徴 |
|---|---|
| **Dynamic** | 重みだけ INT8、活性化は FP で計算。簡単だが速度小 |
| **Static (PTQ)** | 重み + キャリブレーションで活性化範囲も量子化。Dynamic より高速 |
| **QAT** | 訓練中に量子化をシミュレート、モデルが慣れる。精度最良、ラベル必要 |

**Vision では PTQ で 95% のメリット**を 5% の労力で得る。QAT は PTQ の精度損失が許容不可なときだけ。

---

# 5. Pruning と蒸留

| 技術 | 特徴 |
|---|---|
| **Pruning** | 重要でない重みやチャンネルを削除。**過パラメータ化モデルに有効**、既に小さいアーキでは限定的 |
| **蒸留** | 大教師の logits を小学生に模倣させる。**小モデルに失われた精度を回復**。本番エッジモデルの標準 |

---

# 6. 推論ランタイム

| ランタイム | 用途 |
|---|---|
| **PyTorch eager** | 遅い、配備不向き、開発のみ |
| **TorchScript** | レガシー、`torch.compile` と ONNX に置換 |
| **ONNX Runtime** | 中立ランタイム。CPU・CUDA・CoreML・TensorRT・OpenVINO 全てサポート。**ここから始める** |
| **TensorRT** | NVIDIA コンパイラ、NVIDIA GPU で最良レイテンシ（Workstation・Jetson） |
| **Core ML** | iOS/macOS、`.mlmodel`/`.mlpackage` |
| **TFLite** | Android/ARM、`.tflite` |
| **OpenVINO** | Intel CPU/VPU、`.xml + .bin` |

**実用フロー**：PyTorch → ONNX → ターゲット用ランタイム。**ONNX が共通語**。

---

# 7. エッジアーキテクチャ選び

| 予算 | モデル | 理由 |
|---|---|---|
| < 3M params | **MobileNetV3-Small** | どこでもコンパイル、良いベースライン |
| 3-10M | **EfficientNet-Lite-B0** | TFLite で param あたり最良の精度 |
| 10-20M | **ConvNeXt-Tiny** | param あたり最良、CPU フレンドリー |
| 20-30M | **MobileViT-S / EfficientViT** | ImageNet 精度の Transformer |
| 30-80M | **Swin-V2-Tiny** | スタックが窓 attention をサポートするなら |

**特別な理由なくこれらを全て INT8 量子化**。

---

# Build It — 実装

## レイテンシを正しく測る

```python
import time, torch

def measure_latency(model, input_shape, device="cpu", warmup=10, iters=50):
    model = model.to(device).eval()
    x = torch.randn(input_shape, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "p50_ms":  times[len(times) // 2],
        "p95_ms":  times[int(len(times) * 0.95)],
        "p99_ms":  times[int(len(times) * 0.99)],
        "mean_ms": sum(times) / len(times),
    }
```

**ウォームアップ・同期・`time.perf_counter()`・パーセンタイル**——平均だけ報告しない。

## パラメータ数と FLOPs 推定

```python
def parameter_count(model):
    return sum(p.numel() for p in model.parameters())

def flops_estimate(model, input_shape):
    """Conv/Linear のみの粗い FLOP カウント。本番は fvcore / ptflops を使う"""
    total = 0
    def conv_hook(m, inp, out):
        nonlocal total
        c_out, c_in, kh, kw = m.weight.shape
        h, w = out.shape[-2:]
        total += 2 * c_in * c_out * kh * kw * h * w
    def linear_hook(m, inp, out):
        nonlocal total
        total += 2 * m.in_features * m.out_features
    hooks = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    model.eval()
    with torch.no_grad():
        model(torch.randn(input_shape))
    for h in hooks:
        h.remove()
    return total
```

本番は `fvcore.nn.FlopCountAnalysis` か `ptflops` を。全モジュール正しく扱う。

## Post-Training Static Quantisation

```python
def quantise_ptq(model, calibration_loader, backend="x86"):
    import torch.ao.quantization as tq
    model = model.eval().cpu()
    model.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(model, inplace=True)                                       # observers 挿入
    with torch.no_grad():
        for x, _ in calibration_loader:                                   # キャリブレーション
            model(x)
    tq.convert(model, inplace=True)                                       # fuse + 量子化
    return model
```

3 ステップ：configure → prepare → calibrate → convert。事前に `Conv→BN→ReLU` の融合が必要（`torch.ao.quantization.fuse_modules` で）。

## ONNX エクスポート

```python
def export_onnx(model, sample_input, path="model.onnx"):
    model = model.eval()
    torch.onnx.export(
        model, sample_input, path,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    return path
```

`opset_version=17` が 2026 年の安全デフォルト。`dynamic_axes` で任意バッチサイズ可能に。

## 比較スクリプト

```python
import torch.nn as nn
from torchvision.models import mobilenet_v3_small

def compare_regimes():
    model = mobilenet_v3_small(weights=None, num_classes=10)
    params = parameter_count(model)
    flops  = flops_estimate(model, (1, 3, 224, 224))
    lat = measure_latency(model, (1, 3, 224, 224), device="cpu")
    print(f"FP32 MobileNetV3-Small: {params:,} params  {flops/1e9:.2f} GFLOPs  "
          f"p50={lat['p50_ms']:.2f}ms  p95={lat['p95_ms']:.2f}ms")
```

`resnet50`・`efficientnet_v2_s`・`convnext_tiny` で同じ関数を回せば配備判断用の比較表が得られる。

---

# Use It — 本番スタック

本番フローは 3 つに収束：

| ターゲット | フロー |
|---|---|
| Web / serverless | PyTorch → ONNX → **ONNX Runtime**（CPU or CUDA Provider）。最簡、ほとんどに十分 |
| NVIDIA エッジ（Jetson・GPU サーバ） | PyTorch → ONNX → **TensorRT**。最良レイテンシ、最大エンジニアリング |
| モバイル | PyTorch → ONNX → **Core ML**（iOS）/ **TFLite**（Android）。エクスポート前に量子化 |

**測定ツール**：`torch-tb-profiler`・`nvprof`/`nsys`・Instruments（macOS）が層別内訳。`benchmark_app`（OpenVINO）・`trtexec`（TensorRT）が CLI 単独計測。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| INT8 量子化 | 全モバイル AI（iOS・Android）、エッジ Jetson 配備 |
| ONNX | フレームワーク間モデル交換の事実上標準 |
| TensorRT | NVIDIA GPU 配備、自動運転・産業ビジョン |
| Core ML | iOS / Vision Pro 上の全 AI |
| TFLite | Android・組み込み Linux・MCU |
| MobileNet / EfficientNet | スマホ全 vision AI のバックボーン |
| ConvNeXt | エッジでの CNN 復権、Apple Neural Engine 親和性 |
| 蒸留 | 本番エッジモデルの標準訓練レシピ |

---

# 演習

1. **(易)** `resnet18`・`mobilenet_v3_small`・`efficientnet_v2_s`・`convnext_tiny` の p50 レイテンシを CPU/224×224 で測定。表を作り、**ms あたり精度が最高のアーキテクチャ**を特定。
2. **(中)** `mobilenet_v3_small` に PTQ を適用。FP32 vs INT8 のレイテンシと CIFAR-10 等の保留集合での精度損失を報告。
3. **(難)** `convnext_tiny` を ONNX にエクスポートし `onnxruntime` の CPUExecutionProvider で走らせ、PyTorch eager と比較。**最初に ONNX Runtime が速くなる層**を特定し理由を説明。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| レイテンシ | 「速さ」 | 入力 → 出力の時間。p50/p95/p99 パーセンタイル、平均ではない |
| FLOPs | 「モデルサイズ」 | forward あたり浮動小数演算数、計算コストの粗いプロキシ |
| INT8 量子化 | 「8 ビット」 | FP32 重み/活性化を 8 ビット整数に。約 4 倍小、2〜4 倍速 |
| PTQ | 「Post-Training Quantisation」 | 訓練済みモデルを再訓練なしで量子化。簡単、通常十分 |
| QAT | 「Quantisation-Aware Training」 | 訓練中に量子化シミュレート、最良精度、ラベル必要 |
| ONNX | 「中立フォーマット」 | あらゆる主要推論ランタイムがサポートするモデル交換形式 |
| TensorRT | 「NVIDIA コンパイラ」 | ONNX を NVIDIA GPU 最適化エンジンへコンパイル |
| 蒸留 | 「教師 → 学生」 | 大モデルの logits を小モデルに模倣させ、失われた精度を回復 |

---

# さらに学ぶ

- Tan & Le (2019): [EfficientNet](https://arxiv.org/abs/1905.11946) — 効率的アーキテクチャのための複合スケーリング
- Howard et al. (2019): [MobileNetV3](https://arxiv.org/abs/1905.02244) — h-swish + Squeeze-Excite のモバイル特化
- [NVIDIA: A Practical Guide to TensorRT Optimization](https://developer.nvidia.com/blog/accelerating-model-inference-with-tensorrt-tips-and-best-practices-for-pytorch-users/) — 論文のスループット数値を実際に出すには
- [ONNX Runtime docs](https://onnxruntime.ai/docs/) — 量子化・グラフ最適化・プロバイダ選択
