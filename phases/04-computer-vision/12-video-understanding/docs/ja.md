---
title: "動画理解 — 時間モデリング"
subtitle: "動画 = 画像系列 + それを繋ぐ物理。あらゆる動画モデルは、時間を「追加軸」(3D Conv)・「attend する系列」(Transformer)・「1 度抽出してプールする特徴」(2D+pool) のいずれかで扱う"
author: "AI Engineering from Scratch — Phase 4 / Lesson 12"
lang: ja
---

# はじめに — なぜ「画像 N 回」では不足か

30 秒・30 fps の動画は 900 枚の画像。**素朴な動画分類は画像分類を 900 回回して何らかの集約**——スポーツ・料理・運動動画のように動作が**ほぼ全フレームで見える**ときは動きますが、**動作が動き自体で定義されるとき**は破綻します：

「左から右へ何かを押す」は、各フレーム単独では**ただの静物 2 つ**にしか見えない。

**動画アーキテクチャの中心的問い**：時間構造をいつ・どうモデル化するか？ この答えが計算コスト・事前学習戦略・ImageNet 重み再利用可否・訓練データセットを決めます。

ゴールは次の4つです。

- 3 つの動画モデリング方式（2D+pool・3D Conv・時空 Transformer）の区別とコスト・精度トレードオフ
- フレームサンプリング・時間プーリング・2D+pool ベースライン分類器を PyTorch で実装
- I3D の「inflated 3D カーネル」が ImageNet 重みからよく転移する理由、(2+1)D Conv の違い
- 標準 action recognition データセット（Kinetics・UCF101・SSv2）と clip/video レベル精度

---

# 1. 3 つのアーキテクチャ族

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.7, font=\scriptsize,
  frm/.style={draw, fill=blue!10, minimum height=10mm, minimum width=8mm, font=\tiny},
  op/.style={draw, rounded corners=2pt, minimum height=8mm, minimum width=24mm, font=\scriptsize, align=center},
  outnode/.style={draw, fill=green!15, rounded corners=2pt, minimum height=7mm, minimum width=14mm, font=\scriptsize}
]
  % ===== 入力動画クリップ =====
  \node[font=\bfseries] at (-7, 5.5) {入力 (T フレーム)};
  \foreach \i in {0,1,2,3} {
    \pgfmathsetmacro{\x}{-8 + \i * 0.9}
    \node[frm] at (\x, 4) {\i};
  }
  \node[font=\tiny] at (-6.4, 4) {…};

  % ===== (a) 2D+pool =====
  \node[font=\bfseries, blue!70!black] at (0, 5.5) {(a) 2D + pool};
  \node[font=\tiny, gray] at (0, 5.0) {フレームごと 2D CNN、時間平均};

  \foreach \i in {0,1,2,3} {
    \pgfmathsetmacro{\x}{-2 + \i * 1.0}
    \node[op, fill=blue!15, minimum width=8mm, minimum height=8mm] at (\x, 3.8) {\tiny 2D CNN};
    \draw[->, blue!50] (-8 + \i*0.9, 3.5) to[bend right=10] (\x, 4.2);
  }
  \node[op, fill=blue!20, minimum width=22mm] (pool) at (0, 2.0) {平均プール};
  \foreach \i in {0,1,2,3} {
    \pgfmathsetmacro{\x}{-2 + \i * 1.0}
    \draw[->, blue!50] (\x, 3.4) -- (pool);
  }
  \node[outnode] (out_a) at (0, 0.5) {Logits};
  \draw[->, thick] (pool) -- (out_a);
  \node[font=\tiny, red!70!black, align=center] at (0, -0.6) {× 動きを\\モデル不可};

  % ===== (b) 3D Conv =====
  \node[font=\bfseries, orange!80!black] at (5.5, 5.5) {(b) 3D Conv};
  \node[font=\tiny, gray] at (5.5, 5.0) {$T \times H \times W$ を 1 つのカーネル};

  \node[op, fill=orange!20, minimum width=30mm, minimum height=18mm] (cube) at (5.5, 3.0)
    {3D Conv\\$k_t \times k_h \times k_w$};
  \draw[->, thick] (-5.5, 3.5) to[bend right=10] (cube);
  \node[outnode] (out_b) at (5.5, 0.5) {Logits};
  \draw[->, thick] (cube) -- (out_b);
  \node[font=\tiny, orange!80!black, align=center] at (5.5, -0.6) {○ 動き直接\\$\sim$ T/8 倍 FLOPs};

  % ===== (c) 時空 Transformer =====
  \node[font=\bfseries, green!50!black] at (11, 5.5) {(c) 時空 Transformer};
  \node[font=\tiny, gray] at (11, 5.0) {$(t, h, w)$ トークンに attention};

  \node[op, fill=green!20, minimum width=30mm, minimum height=18mm] (trans) at (11, 3.0)
    {Self-Attention\\全 $(t, h, w)$ トークン};
  \draw[->, thick] (-5.0, 3.5) to[bend right=8] (trans);
  \node[outnode] (out_c) at (11, 0.5) {Logits};
  \draw[->, thick] (trans) -- (out_c);
  \node[font=\tiny, green!50!black, align=center] at (11, -0.6) {○ SOTA 精度\\計算重い};

  % 下部キャプション
  \node[font=\tiny, gray, align=center] at (3, -2.0)
    {2D+pool は ImageNet pretraining が直接転移、最も安価\quad
     3D Conv はネイティブに動きをモデル、I3D で 2D 重みを inflate\\
     時空 Transformer は SOTA 精度（TimeSformer・ViViT・VideoMAE）};
\end{tikzpicture}
\end{center}
```

**読み方**（左から右へ）：

- **(a) 2D + pool**（青）：T 枚にそれぞれ 2D CNN を独立に適用 → 時間平均プール → 分類。**ImageNet 重みが直接転移、最も安価**。だが動きはモデル不可（時間プーリングは**順序不変**——「ドアを開ける」と「閉める」が同じに見える）
- **(b) 3D Conv**（橙）：$(T, H, W)$ ボリュームを 3D カーネルで畳む。**動きを直接モデル**。コストは 2D の $\sim T/8$ 倍
- **(c) 時空 Transformer**（緑）：動画を空間時間パッチのグリッドにトークン化、全パッチ間に attention。**全主要ベンチマークで SOTA**、計算重い

---

# 2. 各方式の詳細

## 2D + pool

- 2D CNN（ResNet・EfficientNet・ViT）を各サンプルフレームに独立適用
- 各フレーム埋め込みを平均（または max・attention）プール
- プール済みベクトルを分類器に
- **長所**：ImageNet pretraining 直接転移、実装最簡、安価（T × 単画像推論コスト）
- **短所**：動きをモデル不可。動作 = 外観の集約。**「ドアを開ける」「閉める」が区別不能**
- **いつ使うか**：外観重視タスク、小規模動画データセットの転移学習、初期ベースライン

## 3D 畳み込み

2D カーネル $(H, W)$ を **3D カーネル $(T, H, W)$ に置換**。ネットが空間と時間の両方で畳む。古典：C3D・I3D・SlowFast。

**I3D トリック**：事前学習 2D ImageNet モデルを取り、**各 2D カーネルを新しい時間軸方向にコピー**して inflate。3×3 の 2D Conv が 3×3×3 の 3D Conv に。**3D モデルが強い事前学習重みを獲得**、ゼロから訓練する必要なし。

- **長所**：動きを直接モデル、I3D inflation で無料の転移学習
- **短所**：2D の T/8 倍 FLOPs、時間カーネルが小さく長距離動きにはピラミッド・dual-stream 必要

## 時空 Transformer

動画を空間時間パッチグリッドにトークン化し、attend。**TimeSformer・ViViT・Video Swin・VideoMAE**。

| Attention パターン | 計算量 |
|---|---|
| **Joint** | $(t, h, w)$ 全体に 1 つの巨大 attention。$T \cdot H \cdot W$ に二次、高価 |
| **Divided** | ブロックごと時間 attention と空間 attention の 2 つ。線形に近い |
| **Factorised** | 時間 attention と空間 attention がブロック間で交互 |

- **長所**：全主要ベンチマークで SOTA、画像 Transformer (ViT) からパッチ inflation で転移、sparse attention で長文脈動画対応
- **短所**：計算貪欲、attention パターンを慎重に選ばないと実行時間が膨張

---

# 3. フレームサンプリング

10 秒 × 30 fps = 300 フレーム。**全部を渡すのは無駄**。標準戦略：

- **Uniform sampling**：クリップ全体から T フレームを等間隔に。2D+pool のデフォルト
- **Dense sampling**：ランダムな連続 T フレームウィンドウ。3D Conv では隣接フレームが必要なので一般的
- **Multi-clip**：同じ動画から複数の T フレームウィンドウをサンプル、各クリップで分類して**テスト時に予測平均**

T は通常 **8・16・32・64**。高 T = より多い時間信号 + より多い計算。

---

# 4. 評価 — Clip vs Video 精度

2 つのレベル：

- **Clip-level 精度**：モデルが 1 つの T フレームクリップを見て top-k を出す
- **Video-level 精度**：同一動画から複数クリップを平均、より高く安定

**両方を必ず報告**。「78% clip / 82% video」のモデルは**テスト時平均に強く依存**、「80% / 81%」のモデルは**クリップ単体で頑健**。

## データセット

| データセット | 内容 |
|---|---|
| **Kinetics-400 / 600 / 700** | 汎用 action データセット、40 万クリップ、YouTube URL（多数リンク切れ） |
| **Something-Something V2** | 動きで定義された動作（「X を左から右へ動かす」）。**2D+pool では解けない** |
| **UCF-101 / HMDB-51** | 旧、小規模、今も報告される |
| **AVA** | 空間時間での action **局在化**、分類より難しい |

---

# Build It — 実装

## フレームサンプラ

```python
import numpy as np

def sample_uniform(num_frames_total, T):
    if num_frames_total <= T:
        return list(range(num_frames_total)) + [num_frames_total - 1] * (T - num_frames_total)
    step = num_frames_total / T
    return [int(i * step) for i in range(T)]

def sample_dense(num_frames_total, T, rng=None):
    rng = rng or np.random.default_rng()
    if num_frames_total <= T:
        return list(range(num_frames_total)) + [num_frames_total - 1] * (T - num_frames_total)
    start = int(rng.integers(0, num_frames_total - T + 1))
    return list(range(start, start + T))
```

`T` 個のインデックスを返し、動画テンソルのスライスに使う。

## 2D+pool ベースライン

```python
import torch, torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class FramePool(nn.Module):
    def __init__(self, num_classes=400, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # global avg pool 維持
        self.head = nn.Linear(512, num_classes)

    def forward(self, x):                                                # x: (N, T, 3, H, W)
        N, T = x.shape[:2]
        x = x.view(N * T, *x.shape[2:])                                   # フレームをバッチに展開
        feats = self.features(x).view(N, T, -1)                           # (N, T, 512)
        pooled = feats.mean(dim=1)                                        # 時間プール
        return self.head(pooled)
```

1,100 万パラメータ、ImageNet pretrained、フレームごと実行、平均、分類。**外観重視タスクでは proper 3D モデルから 5〜10 ポイント以内**——時に上回る、より強い ImageNet バックボーンを再利用するから。

## I3D 風 inflated 3D Conv

```python
def inflate_2d_to_3d(conv2d, time_kernel=3):
    out_c, in_c, kh, kw = conv2d.weight.shape
    weight_3d = conv2d.weight.data.unsqueeze(2)                           # (out, in, 1, kh, kw)
    weight_3d = weight_3d.repeat(1, 1, time_kernel, 1, 1) / time_kernel   # ← 時間方向にコピー + 正規化
    conv3d = nn.Conv3d(in_c, out_c,
                        kernel_size=(time_kernel, kh, kw),
                        padding=(time_kernel // 2, conv2d.padding[0], conv2d.padding[1]),
                        stride=(1, conv2d.stride[0], conv2d.stride[1]),
                        bias=False)
    conv3d.weight.data = weight_3d
    return conv3d
```

`time_kernel` で割るのは**活性化規模を保つため**——BN 統計が最初のパスで壊れないように。

## (2+1)D Conv — 分解された 3D

3D を空間 2D + 時間 1D に分割。同じ受容野、少ないパラメータ、間に追加の非線形性：

```python
class Conv2Plus1D(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3):
        super().__init__()
        mid = (in_c * out_c * kernel_size**3) \
            // (in_c * kernel_size**2 + out_c * kernel_size)
        self.spatial = nn.Conv3d(in_c, mid, (1, kernel_size, kernel_size),
                                 padding=(0, kernel_size//2, kernel_size//2), bias=False)
        self.bn = nn.BatchNorm3d(mid)
        self.act = nn.ReLU(inplace=True)
        self.temporal = nn.Conv3d(mid, out_c, (kernel_size, 1, 1),
                                  padding=(kernel_size//2, 0, 0), bias=False)

    def forward(self, x):
        return self.temporal(self.act(self.bn(self.spatial(x))))
```

ResNet-18 の全 `Conv2d` を `Conv2Plus1D` に置き換えれば **R(2+1)D-18** になる。

---

# Use It — 本番ライブラリ

| ライブラリ | 用途 |
|---|---|
| `torchvision.models.video` | R(2+1)D・MViT・Swin3D、Kinetics 事前学習重み込み。画像モデルと同じ API |
| `pytorchvideo`（Meta） | モデル zoo、Kinetics/SSv2/AVA のデータローダ、標準変換 |
| `transformers` | VideoMAE・VideoLLaMA・InternVideo（Vision-Language 動画モデル） |

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 2D + pool | 動画分類のベースライン、低リソース推論 |
| I3D inflation | Kinetics 事前学習モデル、行動認識の標準 |
| (2+1)D Conv | R(2+1)D、SlowFast の構成要素 |
| TimeSformer / ViViT | 動画 Transformer の現代主流 |
| VideoMAE | 自己教師あり動画事前学習、現代のデファクト |
| Divided / Factorised attention | 長時間動画モデル、効率的 Transformer |
| Multi-clip 評価 | Kinetics・SSv2 の公式評価プロトコル |

---

# 演習

1. **(易)** FramePool（T=8）と I3D 風 3D ResNet（T=8）の FLOPs を概算比較。なぜ 2D+pool が 3〜5 倍安いか説明せよ。
2. **(中)** **合成動画データセット**を生成：ランダムな方向に動くボール、ラベル = 動きの方向（「左から右」「右から左」「斜め上」）。FramePool を訓練し、**chance 精度に近づくこと**を示せ——外観だけでは動きタスクに不十分。
3. **(難)** ResNet-18 の全 Conv2d を `Conv2Plus1D` に置き換えた **R(2+1)D-18** を構築。最初の Conv の重みを ImageNet pretrained ResNet-18 から inflate。演習 2 の動きデータセットで訓練し、FramePool を**上回る**ことを示せ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 2D + pool | 「フレームごと分類器」 | 各サンプルフレームに 2D CNN、時間で平均プール、分類 |
| 3D 畳み込み | 「時空カーネル」 | $(T, H, W)$ を畳むカーネル、ネイティブに動きをモデル可能 |
| Inflation | 「2D 重みを 3D へ持ち上げ」 | 3D Conv 重みを 2D Conv 重みの時間軸コピーで初期化、`kernel_T` で割って活性化規模を保持 |
| (2+1)D | 「分解 Conv」 | 3D を空間 2D + 時間 1D に分割、パラメータ削減 + 間に非線形性 |
| Divided attention | 「時間→空間」 | Transformer ブロックに 2 つの attention：同フレーム内、同位置間 |
| Clip | 「T フレームウィンドウ」 | T フレームのサンプル系列、動画モデルが消費する単位 |
| Clip vs Video 精度 | 「2 つの評価設定」 | Clip = 1 動画 1 サンプル、Video = 複数クリップ平均 |
| Kinetics | 「動画の ImageNet」 | 400〜700 行動クラス、30 万 YouTube クリップ、動画事前学習の標準コーパス |

---

# さらに学ぶ

- Carreira & Zisserman (2017): [I3D: Quo Vadis, Action Recognition](https://arxiv.org/abs/1705.07750) — inflation と Kinetics データセットを導入
- Tran et al. (2018): [R(2+1)D: A Closer Look at Spatiotemporal Convolutions](https://arxiv.org/abs/1711.11248) — 分解 Conv、今も強いベースライン
- Bertasius et al. (2021): [TimeSformer: Is Space-Time Attention All You Need?](https://arxiv.org/abs/2102.05095) — 最初の強い動画 Transformer
- Tong et al. (2022): [VideoMAE](https://arxiv.org/abs/2203.12602) — 動画用 masked autoencoder 事前学習、現代支配的レシピ
