---
title: "畳み込みをゼロから"
subtitle: "畳み込みとは、画像の上を滑らせる小さな全結合層——同じ重みをあらゆる位置で共有する"
author: "AI Engineering from Scratch — Phase 4 / Lesson 02"
lang: ja
---

# はじめに — なぜ全結合層では画像を扱えないか

224×224 RGB 画像を全結合層に入れると、ニューロン 1 個あたり入力重みは $224 \times 224 \times 3 = 150{,}528$ 個。
1,000 ニューロンの隠れ層が **1 億 5,000 万パラメータ**——まだ何も学習していない時点でこれです。
さらに悪いことに、その層は「左上の犬と右下の犬が同じパターン」という認識を持ちません。**すべてのピクセル位置を独立扱い**——これは画像にとって致命的に間違った仮定。猫が 3 ピクセル平行移動しただけで、ネットワークは「猫」を一から再学習させられる。

画像モデルに必要な 2 つの性質：

- **平行移動同変性**（translation equivariance）：入力がシフトすれば出力もシフトする
- **パラメータ共有**：同じ特徴検出器をあらゆる位置で動かす

全結合層はどちらも与えません。**畳み込みは両方を無料でくれます**。

畳み込みは深層学習のために生まれたわけではありません。JPEG 圧縮・Photoshop のぼかし・産業ビジョンのエッジ検出・あらゆる音響フィルタの背後にある同じ演算です。CNN が 2012〜2020 年に ImageNet を支配した理由：**畳み込みは「近接値が関係し、同じパターンがどこにでも現れる」データに対する正しい事前分布**だから。

ゴールは次の4つです。

- 2D 畳み込みを NumPy だけで実装する（ネストループ版 + `im2col` のベクトル化版）
- 入力サイズ・カーネル・パディング・ストライドから出力空間サイズを計算し、$(H - K + 2P)/S + 1$ の式を導出する
- 手設計カーネル（エッジ・ぼかし・シャープ・Sobel）を作り、なぜそのパターンが出るか説明する
- 畳み込みを積み重ねた特徴抽出器の **受容野** と深さの関係を理解する

---

# 1. カーネルが滑る、それだけ

2D 畳み込みは、**カーネル**（フィルタ）と呼ばれる小さな重み行列を入力にスライドし、各位置で要素積の総和を計算する——その総和が出力ピクセル 1 個になる演算です。

具体例：5×5 入力に 3×3 カーネル（パディングなし・ストライド 1）を適用すると、出力は 3×3 になります。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.5, font=\scriptsize]
  % ===== 入力 5×5 =====
  \node[font=\bfseries] at (2.5, 6.0) {入力 $X$ (5×5)};
  \foreach \r in {0,1,2,3,4} {
    \foreach \c in {0,1,2,3,4} {
      \pgfmathsetmacro{\x}{\c}
      \pgfmathsetmacro{\y}{4 - \r}
      \draw[gray!60] (\x, \y) rectangle (\x+1, \y+1);
    }
  }
  % 入力データ
  \foreach \r/\c/\v in {0/0/1, 0/1/2, 0/2/0, 0/3/1, 0/4/2,
                       1/0/0, 1/1/1, 1/2/3, 1/3/1, 1/4/0,
                       2/0/2, 2/1/1, 2/2/0, 2/3/2, 2/4/1,
                       3/0/1, 3/1/0, 3/2/2, 3/3/1, 3/4/3,
                       4/0/2, 4/1/1, 4/2/1, 4/3/0, 4/4/1} {
    \pgfmathsetmacro{\x}{\c + 0.5}
    \pgfmathsetmacro{\y}{4 - \r + 0.5}
    \node[font=\tiny] at (\x, \y) {\v};
  }
  % 左上 3×3 ハイライト
  \draw[red, very thick] (0, 2) rectangle (3, 5);

  % ===== カーネル 3×3 =====
  \node[font=\bfseries] at (8.5, 6.0) {カーネル $W$ (3×3)};
  \foreach \r in {0,1,2} {
    \foreach \c in {0,1,2} {
      \pgfmathsetmacro{\x}{7 + \c}
      \pgfmathsetmacro{\y}{4 - \r}
      \fill[yellow!30] (\x, \y) rectangle (\x+1, \y+1);
      \draw[gray!60] (\x, \y) rectangle (\x+1, \y+1);
    }
  }
  \foreach \r/\c/\v in {0/0/1, 0/1/0, 0/2/-1,
                       1/0/2, 1/1/0, 1/2/-2,
                       2/0/1, 2/1/0, 2/2/-1} {
    \pgfmathsetmacro{\x}{7 + \c + 0.5}
    \pgfmathsetmacro{\y}{4 - \r + 0.5}
    \node[font=\tiny] at (\x, \y) {\v};
  }
  \draw[red, very thick] (7, 2) rectangle (10, 5);

  % ===== 出力 3×3 =====
  \node[font=\bfseries] at (14.5, 6.0) {出力 $Y$ (3×3)};
  \foreach \r in {0,1,2} {
    \foreach \c in {0,1,2} {
      \pgfmathsetmacro{\x}{13 + \c}
      \pgfmathsetmacro{\y}{4 - \r}
      \draw[gray!60] (\x, \y) rectangle (\x+1, \y+1);
    }
  }
  % Y[0,0] のみ強調
  \fill[red!20] (13, 4) rectangle (14, 5);
  \draw[red, very thick] (13, 4) rectangle (14, 5);
  \node[font=\tiny] at (13.5, 4.5) {?};

  % 矢印（赤いウィンドウから出力 Y[0,0] へ）
  \draw[->, red!70, thick] (3.0, 3.5) to[bend left=15]
    node[above, font=\tiny, sloped]{$\sum W \odot X_{0:3, 0:3}$} (13.0, 4.5);

  % 説明
  \node[font=\tiny, gray, align=center] at (7.5, -1.0)
    {カーネルを入力の上で 1 ピクセルずつスライド\\
     各位置で要素積の総和 $\to$ 出力 1 ピクセル\\
     ストライド 1・パディング 0 なら、5×5 $\to$ 3×3};

  % 下のスライド説明（3 つのスナップショット）
  \node[font=\bfseries] at (7.5, -2.5) {スライドの 3 スナップショット};
  \foreach \c/\label/\out in {0/{左上 $(0,0)$}/{$Y_{00}$},
                              5/{中央 $(0,1)$}/{$Y_{01}$},
                              10/{右 $(0,2)$}/{$Y_{02}$}} {
    \begin{scope}[xshift=\c cm, yshift=-7cm]
      \foreach \r in {0,1,2,3,4} {
        \foreach \cc in {0,1,2,3,4} {
          \pgfmathsetmacro{\x}{\cc * 0.5}
          \pgfmathsetmacro{\y}{2 - \r * 0.5}
          \draw[gray!50, very thin] (\x, \y) rectangle (\x+0.5, \y+0.5);
        }
      }
    \end{scope}
  }
  \begin{scope}[xshift=0cm, yshift=-7cm]
    \draw[red, very thick] (0, 1) rectangle (1.5, 2.5);
    \node[font=\tiny] at (1.25, 0.7) {左上 $\to Y_{0,0}$};
  \end{scope}
  \begin{scope}[xshift=5cm, yshift=-7cm]
    \draw[red, very thick] (0.5, 1) rectangle (2.0, 2.5);
    \node[font=\tiny] at (1.25, 0.7) {1 ピクセル右 $\to Y_{0,1}$};
  \end{scope}
  \begin{scope}[xshift=10cm, yshift=-7cm]
    \draw[red, very thick] (1.0, 1) rectangle (2.5, 2.5);
    \node[font=\tiny] at (1.75, 0.7) {さらに右 $\to Y_{0,2}$};
  \end{scope}
\end{tikzpicture}
\end{center}
```

**読み方**：

- 上段：5×5 入力（左）に 3×3 カーネル（中央）を被せ、要素積の総和を取って 3×3 出力（右）の 1 ピクセル $Y_{00}$ を生成。
- 下段：カーネルをスライドさせる 3 つのスナップショット。位置ごとに別の出力ピクセル $Y_{0,0}, Y_{0,1}, Y_{0,2}, \ldots$ を作る。

これが**重み共有・局所性・スライディング窓**——畳み込みのすべて。あとは記法と計算ルールの整理です。

---

# 2. 出力サイズの公式

入力空間サイズ $H$、カーネル $K$、パディング $P$、ストライド $S$ に対し：

$$
H_{\text{out}} = \left\lfloor \frac{H - K + 2P}{S} \right\rfloor + 1
$$

**暗記必須**。アーキテクチャ設計のたびに何十回も使います。

| シナリオ | $H$ | $K$ | $P$ | $S$ | $H_{\text{out}}$ |
|---|---|---|---|---|---|
| Valid conv（パディングなし） | 32 | 3 | 0 | 1 | 30 |
| Same conv（サイズ保持） | 32 | 3 | 1 | 1 | 32 |
| 2 倍ダウンサンプル | 32 | 3 | 1 | 2 | 16 |
| Pool 2×2 | 32 | 2 | 0 | 2 | 16 |
| 大きな受容野 | 32 | 7 | 3 | 2 | 16 |

**「Same padding」とは、$S = 1$ で $H_{\text{out}} = H$ になる $P$ を選ぶこと**。奇数 $K$ なら $P = (K-1)/2$。これが **3×3 が支配的な理由**——中心を持ち、Same padding が綺麗に書ける最小の奇数カーネル。

---

# 3. パディングとストライド

## パディング

パディングなしだと畳み込みごとに特徴マップが縮みます。20 層積めば 224×224 が 184×184 に——縁の計算が無駄で、形状を揃える必要のある残差接続も複雑化。

**実用で出会うパディングモード**：

- `zero`：最も一般的
- `reflect`：縁を鏡映、生成モデルでハードな境界を避ける
- `replicate`：縁をコピー
- `circular`：周期境界（トロイダル問題）

## ストライド

ストライドはスライドの歩幅。`stride=1` がデフォルト、`stride=2` で空間次元を半分にダウンサンプル。
**現代のあらゆる主要アーキテクチャ**（ResNet、ConvNeXt、MobileNet）は max-pool の代わりにストライド付き Conv で空間縮小を行います。

---

# 4. 複数入力チャンネル

実画像は 3 チャンネル。**RGB 入力に対する 3×3 畳み込みは実は 3×3×3 の立方体**——入力チャンネルごとに 3×3 スライスがあり、各空間位置で全 3 スライス分の積和にバイアスを加える。

```
入力:   (C_in,  H,  W)        例: 3 × 5 × 5
カーネル: (C_in,  K,  K)        例: 3 × 3 × 3 （カーネル 1 個分）
出力:   (1,     H', W')       2D マップ

C_out 個の出力チャンネルを作るには、C_out 個のカーネルを積む:

Weight: (C_out, C_in, K, K)   例: 64 × 3 × 3 × 3
出力:   (C_out, H', W')        例: 64 × 3 × 3

パラメータ数: C_out × C_in × K × K + C_out      （+ C_out はバイアス）
```

64 チャンネル 3×3 Conv を 3 チャンネル入力に適用 → $64 \times 3 \times 3 \times 3 + 64 = 1{,}792$ パラメータ。**かなり安い**。

---

# 5. im2col トリック

ネストループは読みやすいが遅い。**GPU は大きな行列積を好む**——だからすべての高速 Conv 実装は次のトリックを使います：

入力の各受容窓をベクトル化して大行列の 1 列にし、カーネルを 1 行に展開すれば、**畳み込みが単一の行列積になります**。

```
入力 (C_in, H, W) → im2col → cols 行列 (C_in × K × K, H_out × W_out)
カーネル (C_out, C_in, K, K) → flatten → (C_out, C_in × K × K)

cols × カーネル行列 = 出力 (C_out, H_out × W_out)
                     → reshape → (C_out, H_out, W_out)
```

本番の Conv 実装はすべてこれ＋キャッシュタイリング、Winograd、大カーネル向け FFT-conv などの変種です。**im2col が分かれば中核が分かる**。

---

# 6. 受容野

1 層の 3×3 Conv が見るのは 9 ピクセル。**2 層積めば 5×5、3 層で 7×7**。一般化：

$$
\text{受容野}_L = 1 + L \cdot (K - 1) \qquad (\text{ストライド 1 で } L \text{ 層})
$$

ストライド付きならストライドが層方向に乗算されて受容野が成長する。

**「3×3 ばかり積む」（VGG、ResNet、ConvNeXt）が動く理由**：2 つの 3×3 Conv は 1 つの 5×5 Conv と同じ領域を見るが、パラメータが少なく、間に追加の非線形性が入る。

---

# Build It — 自分の手で作る

## パディング関数

```python
import numpy as np

def pad2d(x, p):
    if p == 0:
        return x
    h, w = x.shape[-2:]
    out = np.zeros(x.shape[:-2] + (h + 2 * p, w + 2 * p), dtype=x.dtype)
    out[..., p:p + h, p:p + w] = x
    return out
```

`x.shape[:-2]` のトリックで `(H, W)` も `(C, H, W)` も `(N, C, H, W)` も同じ関数で扱えます。

## ネストループ版 — 不明瞭ゼロの基準実装

```python
def conv2d_naive(x, w, b=None, stride=1, padding=0):
    c_in, h, w_in = x.shape
    c_out, _, kh, kw = w.shape
    x_pad = pad2d(x, padding)
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w_in + 2 * padding - kw) // stride + 1

    out = np.zeros((c_out, h_out, w_out), dtype=np.float32)
    for oc in range(c_out):
        for i in range(h_out):
            for j in range(w_out):
                hs, ws = i * stride, j * stride
                patch = x_pad[:, hs:hs + kh, ws:ws + kw]
                out[oc, i, j] = np.sum(patch * w[oc])
        if b is not None:
            out[oc] += b[oc]
    return out
```

遅いが**正解の基準**。後述の高速実装はすべてこれと比較して検証。

## 動作確認 — Sobel-x で垂直エッジ検出

```python
def synthetic_step_image():
    img = np.zeros((1, 16, 16), dtype=np.float32)
    img[:, :, 8:] = 1.0                          # 左半分黒、右半分白
    return img

sobel_x = np.array([
    [[-1, 0, 1],
     [-2, 0, 2],
     [-1, 0, 1]]
], dtype=np.float32)[None]                       # shape: (1, 1, 3, 3)

x = synthetic_step_image()
y = conv2d_naive(x, sobel_x, padding=1)
print(y[0].round(1))
# 列 7 で大きな正値、他はほぼ 0 → 垂直エッジを検出
```

## im2col + matmul で高速化

```python
def im2col(x, kh, kw, stride=1, padding=0):
    c_in, h, w = x.shape
    x_pad = pad2d(x, padding)
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w + 2 * padding - kw) // stride + 1
    cols = np.zeros((c_in * kh * kw, h_out * w_out), dtype=x.dtype)
    col = 0
    for i in range(h_out):
        for j in range(w_out):
            hs, ws = i * stride, j * stride
            cols[:, col] = x_pad[:, hs:hs + kh, ws:ws + kw].reshape(-1)
            col += 1
    return cols, h_out, w_out

def conv2d_im2col(x, w, b=None, stride=1, padding=0):
    c_out, c_in, kh, kw = w.shape
    cols, h_out, w_out = im2col(x, kh, kw, stride, padding)
    out = w.reshape(c_out, -1) @ cols            # ← 1 行で畳み込み完了
    if b is not None:
        out += b[:, None]
    return out.reshape(c_out, h_out, w_out)
```

ネストループ版と `im2col` 版を**乱数で照合**：

```python
rng = np.random.default_rng(0)
x = rng.normal(0, 1, (3, 16, 16)).astype(np.float32)
w = rng.normal(0, 1, (8, 3, 3, 3)).astype(np.float32)
b = rng.normal(0, 1, (8,)).astype(np.float32)

y_naive  = conv2d_naive(x, w, b, padding=1)
y_im2col = conv2d_im2col(x, w, b, padding=1)
print(f"max abs diff: {np.max(np.abs(y_naive - y_im2col)):.2e}")
# 1e-5 程度（浮動小数点累積順序の差）
```

## 手設計カーネル集 — 訓練なしで何ができるか

```python
KERNELS = {
    "identity":  np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32),
    "blur_3x3":  np.ones((3, 3), dtype=np.float32) / 9.0,
    "sharpen":   np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
    "sobel_x":   np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),
    "sobel_y":   np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
}
```

- **blur**：周囲 9 ピクセルの平均 → 滑らかになる
- **sharpen**：中心を強調＋周囲を引く → エッジが立つ
- **Sobel-x**：垂直エッジ検出
- **Sobel-y**：水平エッジ検出

**AlexNet や VGG の最初の Conv 層を訓練すると、ほぼこれと同じパターンが学習されます**。良い画像モデルは、タスクが何であれ最初にエッジとブロブの検出器が必要だから。

---

# Use It — PyTorch の `nn.Conv2d`

```python
import torch
import torch.nn as nn

conv = nn.Conv2d(in_channels=3, out_channels=64,
                 kernel_size=3, stride=1, padding=1)

print(conv)
print(f"weight shape: {tuple(conv.weight.shape)}")   # (64, 3, 3, 3)
print(f"bias shape:   {tuple(conv.bias.shape)}")     # (64,)
print(f"param count:  {sum(p.numel() for p in conv.parameters())}")   # 1792

x = torch.randn(8, 3, 224, 224)
y = conv(x)
print(f"input  shape: {tuple(x.shape)}")    # (8, 3, 224, 224)
print(f"output shape: {tuple(y.shape)}")    # (8, 64, 224, 224)
```

`padding=1` を `padding=0` に → 出力は 222×222。`stride=1` を `stride=2` に → 112×112。**暗記した公式通り**。

`nn.Conv2d` は内部で autograd + CUDA カーネル + cuDNN 最適化を使いますが、**意味は手書き `conv2d_im2col` と同じ**。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 2D Conv | あらゆる画像 CNN（LeNet〜ConvNeXt）の中核 |
| im2col + GEMM | cuDNN・PyTorch・JAX の Conv 実装の基礎 |
| 受容野 | アーキテクチャ設計、検出ヘッドの選択 |
| 3×3 スタック | VGG・ResNet・ConvNeXt の哲学 |
| Stride で downsample | ResNet・MobileNet の標準（max-pool 廃止） |
| Depthwise Conv | MobileNet・ConvNeXt・EfficientNet |
| 手設計カーネル（Sobel） | 古典 CV、エッジ検出、データ拡張 |

---

# 演習

1. **(易)** 128×128 グレースケール入力に `[Conv3x3(s=1,p=1), Conv3x3(s=2,p=1), Conv3x3(s=1,p=1), Conv3x3(s=2,p=1)]` を適用。各層の出力空間サイズと**受容野**を手計算し、PyTorch の `nn.Sequential` で検証。
2. **(中)** `conv2d_naive` と `conv2d_im2col` に `groups` 引数を追加。`groups=C_in=C_out` で**depthwise convolution** を再現し、パラメータ数が $C \times C \times K \times K$ から $C \times K \times K$ に減ることを示せ。
3. **(難)** `conv2d_im2col` の **backward pass** を手書きで実装：出力勾配から `x` と `w` の勾配を計算。`torch.autograd.grad` の結果と一致するか検証。**ヒント**：im2col の勾配は `col2im`、重なる窓を累積する必要がある。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 畳み込み | 「フィルタをスライド」 | 各位置で重み共有された学習可能な内積。数学的には相関だが業界では convolution と呼ぶ |
| カーネル / フィルタ | 「特徴検出器」 | shape $(C_{\text{in}}, K, K)$ の小さな重みテンソル。入力窓との内積で出力 1 ピクセル |
| ストライド | 「歩幅」 | 連続するカーネル配置間のステップ。stride 2 で各空間次元が半分 |
| パディング | 「縁にゼロ」 | 縁ピクセルを中心にカーネルが置けるよう加える値。Same padding で入出力同サイズ |
| 受容野 | 「ニューロンが見る範囲」 | 出力 1 活性が依存する元入力のパッチ。深さとストライドで成長 |
| im2col | 「GEMM トリック」 | 受容窓を列に並べ替えて畳み込みを行列積に。すべての高速 Conv の核 |
| Depthwise Conv | 「チャンネル毎にカーネル 1 つ」 | `groups == C_in` の Conv。MobileNet・ConvNeXt の支柱 |
| 平行移動同変性 | 「入力シフト = 出力シフト」 | 重み共有から自動で得られる性質 |

---

# さらに学ぶ

- Dumoulin & Visin (2016): ["A guide to convolution arithmetic for deep learning"](https://arxiv.org/abs/1603.07285) — padding/stride/dilation の図解定本
- [CS231n: Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/) — 古典的講義ノート、im2col の原典説明
- [The Annotated ConvNet (fast.ai)](https://nbviewer.org/github/fastai/fastbook/blob/master/13_convolutions.ipynb) — 手書き Conv → 訓練済み数字分類器までのノートブック
- [Computing Receptive Fields of CNNs (Distill)](https://distill.pub/2019/computing-receptive-fields/) — 論文品質のインタラクティブ解説
