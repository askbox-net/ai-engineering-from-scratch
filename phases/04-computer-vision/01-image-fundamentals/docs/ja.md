---
title: "画像の基礎 — ピクセル・チャンネル・色空間"
subtitle: "画像は「光のサンプルのテンソル」である。あらゆる画像モデルはこの 1 つの事実から始まる"
author: "AI Engineering from Scratch — Phase 4 / Lesson 01"
lang: ja
---

# はじめに — 「画像」は誰の定義で語るか

これから読む論文も、ダウンロードする事前学習済み重みも、呼ぶ vision API も、すべて**入力の特定のエンコーディング**を仮定しています。
`uint8` の画像を `float32` を期待するモデルに渡す——**それでもエラーは出ず、静かにゴミ予測を返します**。BGR を RGB で訓練されたネットに渡す——精度が 10 ポイント落ちる。channels-last の入力を channels-first 期待のモデルに渡す——最初の Conv 層が「高さ」を特徴チャンネルとして扱う。**どれもエラーになりません**。指標だけが壊れ、デバッグに 1 週間溶ける。

畳み込み自体は何が滑っているかさえ分かれば簡単です。**難しいのは「画像」がカメラ・JPEG デコーダ・PIL・OpenCV・torchvision・CUDA カーネルでそれぞれ別の意味を持つこと**。各スタックが独自の軸順、バイト範囲、チャンネル規約を持ちます。これを整理できない vision エンジニアは壊れたパイプラインを世に出します。

このレッスンは Phase 4 の土台。終わるころには、ピクセルとは何か・なぜ 1 ピクセルに数値が 3 つあるか・「ImageNet 統計で normalize」とは具体的に何をしているか・Phase 4 の以降のレッスンが前提とする 2〜3 の軸レイアウト間をどう移るか——を分かるようになります。

ゴールは次の4つです。

- 連続シーンがどうピクセルに離散化されるかを説明し、サンプリングと量子化の選択が下流のモデルの天井を決めることを理解する
- 画像を NumPy 配列として読み、スライスし、検査し、**HWC と CHW** のレイアウト間を自在に切り替える
- RGB / グレースケール / HSV / YCbCr の変換と、それぞれが存在する理由を答えられるようにする
- torchvision の期待通りに、ピクセルレベルの前処理（normalize, standardize, resize, channels-first）を組み立てる

---

# 1. ピクセルは「四角」ではなく「サンプル」

カメラセンサーは光子を計数する小さな検出器のグリッド。各検出器が一定時間の光を積分して、ヒット数に比例する電圧を出す。
その電圧を整数に離散化したものが**ピクセル 1 個**です。

ここで 2 つの選択が、下流すべての精度の天井を決めます：

- **空間サンプリング**：シーンの 1 度あたり検出器を何個置くか。少なすぎるとエッジがガタつく（エイリアシング）、多すぎると保存と計算が爆発。
- **強度量子化**：電圧を何段階に切るか。8 ビット = 256 段階が表示用標準。10/12/16 ビットは医療画像・HDR・RAW で意味を持つ。

**ピクセルは面積を持つ色付き四角ではなく、1 点の測定値**。リサイズや回転はその測定グリッドを再サンプリングする操作です。

---

# 2. なぜチャンネルが 3 つあるか

1 つの検出器は可視光全域の光子を数える——これが**グレースケール**。
色を得るには、グリッドに赤・緑・青のフィルタをモザイク状に被せ、デモザイキング後に各空間位置で 3 つの整数（R 検出器・G 検出器・B 検出器の応答）を得る。それが**ピクセルの RGB triplet**。

```
1 ピクセルのメモリ表現:
    (R, G, B) = (210, 140, 30)        ← 赤橙色

H×W の RGB 画像:
    shape (H, W, 3)、uint8 なら各値 [0, 255]、H 行 × W 列 × 3 値
```

3 は魔法の数字ではありません。深度カメラは Z チャンネル追加、衛星は赤外・紫外を追加、医療は 1 チャンネル（X 線・CT）または多数（ハイパースペクトル）。**チャンネル数は最後の軸、Conv 層がその軸方向に混ぜることを学ぶ**。

---

# 3. HWC と CHW — 同じテンソル、2 つの並べ方

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.6, font=\scriptsize]
  % ===== HWC: ピクセルがインターリーブ =====
  \begin{scope}[xshift=0cm]
    \node[font=\bfseries] at (3.5, 5.7) {HWC（インターリーブ）};
    \node[font=\tiny, gray] at (3.5, 5.2) {PIL, OpenCV, ディスク上の JPEG};

    % 3 行 × 3 ピクセル、各ピクセルが [R|G|B] の 3 色塗り
    \foreach \r in {0,1,2} {
      \foreach \c in {0,1,2} {
        \pgfmathsetmacro{\x}{\c * 2.2}
        \pgfmathsetmacro{\y}{4.5 - \r * 1.4}
        \fill[red!50]   (\x, \y) rectangle (\x+0.7, \y+1.1);
        \fill[green!50] (\x+0.7, \y) rectangle (\x+1.4, \y+1.1);
        \fill[blue!50]  (\x+1.4, \y) rectangle (\x+2.1, \y+1.1);
        \draw[gray] (\x, \y) rectangle (\x+2.1, \y+1.1);
        \node[font=\tiny] at (\x+0.35, \y+0.55) {R};
        \node[font=\tiny] at (\x+1.05, \y+0.55) {G};
        \node[font=\tiny] at (\x+1.75, \y+0.55) {B};
      }
    }
    \node[font=\tiny] at (3.5, -0.2) {shape = (H, W, 3)};
    \node[font=\tiny, gray, align=center] at (3.5, -0.9)
      {1 ピクセルの RGB が\\隣接メモリに置かれる};
  \end{scope}

  % ===== CHW: プレーン =====
  \begin{scope}[xshift=10cm]
    \node[font=\bfseries] at (3.5, 5.7) {CHW（チャンネル別プレーン）};
    \node[font=\tiny, gray] at (3.5, 5.2) {PyTorch, cuDNN カーネル};

    % R プレーン
    \foreach \r in {0,1,2} {
      \foreach \c in {0,1,2} {
        \pgfmathsetmacro{\x}{\c * 0.7}
        \pgfmathsetmacro{\y}{4.5 - \r * 0.7}
        \fill[red!50] (\x, \y) rectangle (\x+0.7, \y+0.7);
        \draw[gray] (\x, \y) rectangle (\x+0.7, \y+0.7);
      }
    }
    \node[font=\tiny] at (1.05, 6.4) {R プレーン};

    % G プレーン
    \foreach \r in {0,1,2} {
      \foreach \c in {0,1,2} {
        \pgfmathsetmacro{\x}{2.5 + \c * 0.7}
        \pgfmathsetmacro{\y}{4.5 - \r * 0.7}
        \fill[green!50] (\x, \y) rectangle (\x+0.7, \y+0.7);
        \draw[gray] (\x, \y) rectangle (\x+0.7, \y+0.7);
      }
    }
    \node[font=\tiny] at (3.55, 6.4) {G プレーン};

    % B プレーン
    \foreach \r in {0,1,2} {
      \foreach \c in {0,1,2} {
        \pgfmathsetmacro{\x}{5.0 + \c * 0.7}
        \pgfmathsetmacro{\y}{4.5 - \r * 0.7}
        \fill[blue!50] (\x, \y) rectangle (\x+0.7, \y+0.7);
        \draw[gray] (\x, \y) rectangle (\x+0.7, \y+0.7);
      }
    }
    \node[font=\tiny] at (6.05, 6.4) {B プレーン};

    \node[font=\tiny] at (3.5, -0.2) {shape = (3, H, W)};
    \node[font=\tiny, gray, align=center] at (3.5, -0.9)
      {Conv カーネルが\\チャンネル別の 2D 平面をスライド};
  \end{scope}

  % 変換矢印
  \draw[->, gray!70, very thick] (7.0, 2.5) -- node[above, font=\tiny]{\texttt{transpose(2,0,1)}} (9.5, 2.5);
  \draw[<-, gray!70, very thick] (7.0, 1.5) -- node[below, font=\tiny]{\texttt{transpose(1,2,0)}} (9.5, 1.5);
\end{tikzpicture}
\end{center}
```

**読み方**：

- **HWC**：R/G/B がピクセル単位で**インターリーブ**してメモリに並ぶ。これはスキャンライン形式と一致するためディスク・PIL・OpenCV の自然な形式。
- **CHW**：チャンネルごとに**独立した 2D 平面**として並ぶ。Conv カーネルが H/W 方向にスライドするため、チャンネル軸を先頭にすると各カーネルが連続した 2D 平面を見られて vectorize がきれい。

1 行で書く変換：

```python
img_chw = img_hwc.transpose(2, 0, 1)    # NumPy
img_chw = img_hwc.permute(2, 0, 1)      # PyTorch tensor
```

---

# 4. バイト範囲と dtype

| 規約 | dtype | 範囲 | 出現場所 |
|---|---|---|---|
| Raw | `uint8` | `[0, 255]` | ディスク、PIL、OpenCV 出力 |
| Normalized | `float32` | `[0.0, 1.0]` | `img.astype('float32') / 255` の後 |
| Standardized | `float32` | ほぼ `[-2, +2]` | mean を引き std で割った後 |

**Conv ネットは standardized で訓練されています**。ImageNet 統計 `mean = [0.485, 0.456, 0.406]`、`std = [0.229, 0.224, 0.225]` は `[0, 1]` に正規化された全 ImageNet 訓練データのチャンネル別の算術平均・標準偏差。
**raw `uint8` を standardized float を期待するモデルに与えるのは、応用 vision で最も多いサイレント失敗**。

---

# 5. 色空間 — それぞれが存在する理由

```
RGB              HSV                       YCbCr / YUV

R 赤              H 色相（0-360 度）         Y 輝度（明るさ）
G 緑              S 彩度（0-1）              Cb 青-黄 クロマ
B 青              V 明度（0-1）              Cr 赤-緑 クロマ

センサー出力に    色と明るさを分離。色しき   明るさと色を分離。JPEG・
線形              い処理、UI スライダ、       動画コーデックがクロマを
                  古典的フィルタに有用。     人間の眼の鈍さに合わせて
                                             強く圧縮する
```

現代の CNN には RGB を入れます。他の空間に出会うとき：

- **HSV** — 古典 CV、色ベースのセグメンテーション、ホワイトバランス
- **YCbCr** — JPEG 内部、動画パイプライン、Y のみで動く超解像モデル
- **グレースケール** — OCR、文書モデル、色がノイズ変数のケース

RGB → グレースケールは**重み付き和**（単純平均ではない）：

$$
Y = 0.299\,R + 0.587\,G + 0.114\,B \qquad (\text{ITU-R BT.601})
$$

緑への感度が高い人間の眼の特性に合わせています。

---

# 6. アスペクト比・リサイズ・補間

モデルは固定入力サイズを持ちます（ImageNet 分類器 224×224、現代検出器 384〜512）。画像が一致することは稀。リサイズ戦略：

- **短辺リサイズ + 中央クロップ**：ImageNet 標準。アスペクト比保持、端を捨てる
- **リサイズ + パディング**：アスペクト比と全ピクセル保持、黒帯追加。検出と OCR の標準
- **直接リサイズ**：歪むが安価、分類タスクなら多くで OK

補間方法：

| 方法 | 特徴 |
|---|---|
| Nearest | 最速、ブロッキー、**マスクとラベルはこれ一択** |
| Bilinear | 速い、滑らか、訓練のデフォルト |
| Bicubic | 遅め、拡大時にシャープ |
| Lanczos | 最遅、最高品質、表示用資産に |

**経験則**：訓練は bilinear、表示用は bicubic か Lanczos、整数クラス ID を含むものは必ず nearest。

---

# Build It — 実装で確認する

## 画像をロードして形を表示

```python
import numpy as np
from PIL import Image

arr = np.asarray(Image.open("your_image.jpg").convert("RGB"))

print(f"dtype:  {arr.dtype}")           # uint8
print(f"shape:  {arr.shape}")           # (H, W, 3)
print(f"range:  [{arr.min()}, {arr.max()}]")  # [0, 255]
print(f"pixel (0,0): {arr[0, 0]}")      # 例: [210 140  30]
```

## HWC → CHW 変換とチャンネル分離

```python
R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
print(f"R mean: {R.mean():.1f}, G mean: {G.mean():.1f}, B mean: {B.mean():.1f}")

arr_chw = arr.transpose(2, 0, 1)
print(f"HWC: {arr.shape}  →  CHW: {arr_chw.shape}")
```

## グレースケール変換（重み付き和）

```python
def rgb_to_grayscale(rgb):
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return (rgb.astype(np.float32) @ weights).astype(np.uint8)
```

## ImageNet 正規化と逆変換

```python
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess_imagenet(rgb_uint8):
    x = rgb_uint8.astype(np.float32) / 255.0
    x = (x - mean) / std                                # standardize
    return x.transpose(2, 0, 1)                         # HWC → CHW

def deprocess_imagenet(chw_float32):
    x = chw_float32.transpose(1, 2, 0)
    x = x * std + mean
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)
```

`preprocess → deprocess` のラウンドトリップでピクセル差が 0 か 1 になることを確認すれば、変換が正しい証拠です。

## 3 つの補間方法を比較

```python
target_size = (arr.shape[1] * 3, arr.shape[0] * 3)
nearest  = np.asarray(Image.fromarray(arr).resize(target_size, Image.NEAREST))
bilinear = np.asarray(Image.fromarray(arr).resize(target_size, Image.BILINEAR))
bicubic  = np.asarray(Image.fromarray(arr).resize(target_size, Image.BICUBIC))
```

Nearest が最もガタつき、bilinear が最も滑らか、bicubic が中間でシャープさを保つ。

---

# Use It — torchvision で前処理を一発

```python
import torch
from torchvision import transforms
from PIL import Image

pipeline = transforms.Compose([
    transforms.Resize(256),                # 短辺を 256 に
    transforms.CenterCrop(224),            # 中央 224×224 を切り出し
    transforms.ToTensor(),                 # /255 + HWC→CHW
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

img = Image.open("your_image.jpg")
x = pipeline(img)                          # shape: (3, 224, 224), float32
batch = x.unsqueeze(0)                     # shape: (1, 3, 224, 224)
```

**この 4 ステップは順序が固定**：Resize → CenterCrop → ToTensor → Normalize。順序を変えるとモデルへの入力がサイレントに変わり、精度が崩れます。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| HWC / CHW 変換 | あらゆる画像モデルの前処理の冒頭 |
| ImageNet 統計 | ResNet・ViT・CLIP——すべての画像系事前学習モデル |
| グレースケール変換 | OCR、文書解析、医療画像 |
| HSV 変換 | 古典 CV、色しきい処理、データ拡張 |
| YCbCr | JPEG 内部、超解像、動画コーデック |
| 補間 | データ拡張、可視化、マスクのリサイズ |
| `transforms.Compose` | torchvision・HuggingFace データセットの標準 |

---

# 演習

1. **(易)** OpenCV (`cv2.imread`) と Pillow で同じ JPEG をロードし、形状と `(0,0)` のピクセル値を表示。**チャンネル順の違い**を説明し、1 行で OpenCV を Pillow と同じに変換せよ。
2. **(中)** `standardize(img, mean, std)` と逆変換を書き、`uint8` 画像でラウンドトリップ差が 1 以下になることを確認。**単一画像 HWC とバッチ NCHW** 両方で同じ呼び出しが動くようにせよ。
3. **(難)** 3 チャンネル standardized テンソルを、`1×1 Conv` で RGB → 単一グレースケールに変換するモデルを作れ。重みを `[0.299, 0.587, 0.114]` で初期化＋固定し、手書き `rgb_to_grayscale` と floating-point 誤差内で一致するか検証。他にどんな古典的色空間変換が `1×1 Conv` で書けるか？

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| ピクセル | 「色付き四角」 | 1 つのグリッド位置での光強度サンプル。カラーで 3 数値、グレーで 1 数値 |
| チャンネル | 「色」 | 画像テンソルに積み重なる並列空間グリッドのひとつ。HWC で最後、CHW で先頭 |
| HWC / CHW | 「形」 | 画像テンソルの軸順。ディスク・PIL は HWC、PyTorch・cuDNN は CHW |
| Normalize | 「画像をスケール」 | `/255` で `[0, 1]` に。必要条件だが十分条件ではない |
| Standardize | 「ゼロ中心化」 | チャンネルごとに mean を引き std で割る。訓練時の分布と一致させる |
| グレースケール変換 | 「チャンネル平均」 | 重み 0.299/0.587/0.114 の加重和。人間の輝度知覚に対応 |
| 補間 | 「リサイズで値を決める方法」 | 新旧グリッド非整合時の規則。ラベルは nearest、訓練は bilinear、表示は bicubic |
| アスペクト比 | 「幅 ÷ 高さ」 | 「resize + pad」と「resize + stretch」を分ける比率 |

---

# さらに学ぶ

- Charles Poynton: ["A Guided Tour of Color Space"](https://poynton.ca/PDFs/Guided_tour.pdf) — 色空間が多数ある理由と各使い分けの定本
- [PyTorch Vision Transforms 公式ドキュメント](https://pytorch.org/vision/stable/transforms.html) — 実運用で組むパイプライン
- Colt McAnlis: ["How JPEG Works"](https://www.youtube.com/watch?v=F1kYBnY6mwg) — chroma サブサンプリング・DCT・YCbCr 採用理由の視覚的解説
- [ImageNet Preprocessing Conventions (torchvision)](https://pytorch.org/vision/stable/models.html) — `mean=[0.485, 0.456, 0.406]` の出処
