---
title: "キーポイント検出と姿勢推定"
subtitle: "姿勢は順序付きキーポイント集合。キーポイント検出器はヒートマップ回帰器。残りは記簿管理"
author: "AI Engineering from Scratch — Phase 4 / Lesson 21"
lang: ja
---

# はじめに — 多くの名前を持つ同じ問題

キーポイントタスクは多くの名前で現れます：人体姿勢（17 関節）・顔ランドマーク（68 または 478 点）・手（21 点）・動物姿勢・ロボット物体姿勢・医療解剖学ランドマーク。**全て同じ構造**：物体上の K 個の離散点を検出し、その $(x, y)$ 座標を出力。

姿勢推定は**モーションキャプチャ・フィットネスアプリ・スポーツ分析・ジェスチャ制御・アニメーション・AR 試着・ロボット把持**の基盤。2D は成熟、**3D 姿勢**（単一カメラから世界座標の関節位置を推定）は現在の研究フロンティア。

エンジニアリングの問いは**スケール**：単一画像・単一人物姿勢は 20ms 問題、群衆 30fps マルチ人物姿勢は別問題。

ゴールは次の4つです。

- **Top-down と Bottom-up** 姿勢推定を区別、各々の用途
- K キーポイントのヒートマップを**ガウシアンターゲット**で回帰、推論時に座標抽出
- **Part Affinity Fields (PAFs)** の動作と、bottom-up パイプラインでのキーポイント→インスタンス対応付け
- MediaPipe Pose / MMPose を本番キーポイント推定で使用、出力形式の理解

---

# 1. Top-down vs Bottom-up

| 方式 | 説明 | 強み |
|---|---|---|
| **Top-down** | 人物ボックス検出 → クロップ → 各クロップで姿勢モデル（HRNet・ViTPose） | **精度最高**、人物数に線形 |
| **Bottom-up** | 1 パスで全キーポイントヒートマップ + 対応付けフィールドを予測、グループ化 | **群衆サイズに依らず一定時間** |

- **Top-down**（HRNet・ViTPose）：精度リーダー
- **Bottom-up**（OpenPose・HigherHRNet）：混雑シーンでのスループットリーダー

---

# 2. ヒートマップ回帰 — 直接 (x,y) より良い理由

直接 $(x, y)$ を回帰する代わりに、**キーポイントごとに $H \times W$ ヒートマップ**を予測し、真の位置を中心としたガウシアンを目標に：

$$
\text{target}[k, y, x] = \exp\!\left(-\frac{(x - cx_k)^2 + (y - cy_k)^2}{2 \sigma^2}\right)
$$

推論：各ヒートマップの **argmax がキーポイント位置**。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.7, font=\scriptsize]
  % ===== 左：直接 (x, y) 回帰 =====
  \node[font=\bfseries, red!70!black] at (-4, 5.5) {(a) 直接 $(x, y)$ 回帰};
  \node[font=\tiny, gray] at (-4, 5.0) {不安定・空間構造を捨てる};

  \draw[fill=gray!10] (-6, 0) rectangle (-2, 4);
  \foreach \i in {0,...,3} {
    \draw[gray!50] (-6 + \i, 0) -- (-6 + \i, 4);
    \draw[gray!50] (-6, \i) -- (-2, \i);
  }
  \draw[gray!50] (-2, 0) -- (-2, 4);
  \draw[gray!50] (-6, 4) -- (-2, 4);

  % 真の位置
  \fill[red] (-3.5, 2.7) circle (4pt);
  \node[font=\tiny, red, anchor=west] at (-3.3, 2.7) {真値 $(x^*, y^*)$};

  % ネット出力
  \node[font=\small, fill=yellow!20, draw=gray!50, rounded corners=2pt, inner sep=3pt]
    at (-4, -0.8) {ネット出力 = $(x, y) \in \mathbb{R}^2$};

  \node[font=\tiny, red!70!black, align=center] at (-4, -2.0)
    {× MSE 損失は鋭く、小誤差で勾配大\\
     × Conv 特徴マップの空間構造を活用しない};

  % ===== 右：ヒートマップ回帰 =====
  \node[font=\bfseries, green!50!black] at (3.5, 5.5) {(b) ヒートマップ回帰};
  \node[font=\tiny, gray] at (3.5, 5.0) {空間構造に沿う、正則化効果};

  \draw[fill=gray!10] (1.5, 0) rectangle (5.5, 4);

  % ガウシアンヒートマップを点群で表現
  \foreach \dx in {-1.6, -1.2, -0.8, -0.4, 0, 0.4, 0.8, 1.2, 1.6} {
    \foreach \dy in {-1.6, -1.2, -0.8, -0.4, 0, 0.4, 0.8, 1.2, 1.6} {
      \pgfmathsetmacro{\cx}{4 + \dx}
      \pgfmathsetmacro{\cy}{2.7 + \dy}
      \pgfmathsetmacro{\r}{exp(-(\dx*\dx + \dy*\dy) / (2 * 0.5))}
      \ifdim \r pt > 0.05pt
        \fill[red, opacity=\r] (\cx, \cy) circle (3pt);
      \fi
    }
  }

  % 真の位置（中心）
  \fill[red!80!black] (4, 2.7) circle (4pt);
  \node[font=\tiny, red!70!black, anchor=west] at (4.2, 3.4) {ガウシアン中心};

  % ネット出力
  \node[font=\small, fill=yellow!20, draw=gray!50, rounded corners=2pt, inner sep=3pt]
    at (3.5, -0.8) {ネット出力 = $H \times W$ ヒートマップ};

  \node[font=\tiny, green!50!black, align=center] at (3.5, -2.0)
    {○ 小ズレで小損失（正則化効果）\\
     ○ Conv 特徴の空間構造を直接活用\\
     ○ 推論時 argmax で座標復元};

  % 中央比較
  \node[font=\tiny, gray, align=center] at (-0.3, -3.2)
    {数式：$\text{target}[k, y, x] = \exp\!\left(-\dfrac{(x - cx_k)^2 + (y - cy_k)^2}{2\sigma^2}\right)$ \quad
     損失：ピクセル単位 MSE};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **左（赤、直接回帰）**：ネットが $(x, y)$ 数値を直接出す。**MSE 損失は鋭く、Conv の空間構造を活かさない**
- **右（緑、ヒートマップ）**：ネットが各キーポイントの **$H \times W$ ガウシアンマップ**を出す。**小ズレで小損失 → 正則化、空間構造を直接活用、argmax で座標復元**

---

# 3. サブピクセル位置決め

argmax は整数座標。**サブピクセル精度**には：

- argmax 近傍にパラボラを当てはめ
- オフセット公式：$(dx, dy) = 0.25 \cdot (\text{heatmap}[y, x+1] - \text{heatmap}[y, x-1], \ldots)$

---

# 4. Part Affinity Fields (PAFs)

**OpenPose** が bottom-up 対応付けのために導入。連結キーポイントペア（例：左肩 → 左肘）ごとに、**一方から他方への単位ベクトルを符号化する 2 チャンネルフィールド**を予測。

対応付け：候補ペア間の直線に沿って PAF を**積分**、最大積分のペアがマッチ。

```
各接続（肢）について：
  PAF チャンネル: 2（単位ベクトル x, y）
  線積分: サンプル点上の (PAF · 線方向) の和
  高積分 = 強いマッチ
```

**任意の群衆サイズに、人物別クロップなしでスケール**——優雅。

---

# 5. COCO キーポイント評価

標準身体姿勢データセット：**人物あたり 17 キーポイント**、メトリクスは：

- **PCK（Percentage of Correct Keypoints）**
- **OKS（Object Keypoint Similarity）**：キーポイント版 IoU、COCO mAP@OKS の基礎

---

# 6. 2D vs 3D

| 種類 | 状態 |
|---|---|
| **2D 姿勢** | 画像座標、本番品質で解決（MediaPipe・HRNet・ViTPose） |
| **3D 姿勢** | 世界 / カメラ座標、活発な研究領域 |

3D アプローチ：

- 2D 予測を小 MLP で 3D にリフト（VideoPose3D）
- 画像から直接 3D 回帰（PyMAF・MHFormer）
- 多視点セットアップ（CMU Panoptic）で真値生成

---

# Build It — 実装

## ガウシアンヒートマップターゲット

```python
import numpy as np, torch

def gaussian_heatmap(size, cx, cy, sigma=2.0):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)).astype(np.float32)

hm = gaussian_heatmap(64, 32, 32, sigma=2.0)
print(f"peak: {hm.max():.3f} at ({hm.argmax() % 64}, {hm.argmax() // 64})")
```

キーポイント別ヒートマップをチャンネル軸でスタック → 全ターゲットテンソル。

## 最小 Keypoint Head

U-Net 風で $K$ ヒートマップチャンネルを出力：

```python
import torch.nn as nn, torch.nn.functional as F

class TinyKeypointNet(nn.Module):
    def __init__(self, num_keypoints=4, base=16):
        super().__init__()
        self.down1 = nn.Sequential(nn.Conv2d(3, base, 3, 2, 1), nn.ReLU(inplace=True))
        self.down2 = nn.Sequential(nn.Conv2d(base, base*2, 3, 2, 1), nn.ReLU(inplace=True))
        self.mid   = nn.Sequential(nn.Conv2d(base*2, base*2, 3, 1, 1), nn.ReLU(inplace=True))
        self.up1   = nn.ConvTranspose2d(base*2, base, 2, 2)
        self.up2   = nn.ConvTranspose2d(base, num_keypoints, 2, 2)

    def forward(self, x):
        h1 = self.down1(x); h2 = self.down2(h1); h3 = self.mid(h2)
        return self.up2(self.up1(h3))
```

入力 `(N, 3, H, W)`、出力 `(N, K, H, W)`。**損失はガウシアンターゲットとのピクセル単位 MSE**。

## 推論 — 座標抽出

```python
def heatmap_to_coords(heatmaps):
    """heatmaps: (N, K, H, W) → coords: (N, K, 2)"""
    N, K, H, W = heatmaps.shape
    hm = heatmaps.reshape(N, K, -1)
    idx = hm.argmax(dim=-1)
    ys = (idx // W).float()
    xs = (idx % W).float()
    return torch.stack([xs, ys], dim=-1)
```

推論時 1 行。サブピクセル精度には argmax 近傍を補間。

## 合成キーポイントデータ + 訓練

```python
def make_synthetic_sample(size=64):
    img = np.ones((3, size, size), dtype=np.float32)
    rng = np.random.default_rng()
    kps = rng.integers(8, size - 8, size=(4, 2))
    for cx, cy in kps:
        img[:, cy-2:cy+2, cx-2:cx+2] = 0.0
    hms = np.stack([gaussian_heatmap(size, cx, cy) for cx, cy in kps])
    return img, hms, kps

model = TinyKeypointNet(num_keypoints=4)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)

for step in range(200):
    batch = [make_synthetic_sample() for _ in range(16)]
    imgs = torch.from_numpy(np.stack([b[0] for b in batch]))
    hms  = torch.from_numpy(np.stack([b[1] for b in batch]))
    pred = model(imgs)
    pred = F.interpolate(pred, size=hms.shape[-2:], mode="bilinear", align_corners=False)
    loss = F.mse_loss(pred, hms)
    opt.zero_grad(); loss.backward(); opt.step()
```

数分で 4 点を確実に検出するように。

---

# Use It — 本番ライブラリ

| ライブラリ | 用途 |
|---|---|
| **MediaPipe Pose** | Google 製、本番姿勢推定。WebGL + モバイル、サブ 10ms |
| **MMPose**（OpenMMLab） | 研究向け包括コードベース、全 SOTA + 事前学習重み |
| **YOLOv8-pose** | 最速の実時間マルチ人物姿勢、1 forward pass |
| **transformers HumanDPT / PoseAnything** | VL アプローチによる**オープン語彙姿勢**（任意物体・任意キーポイント集合） |

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| ヒートマップ回帰 | 全現代姿勢推定器 |
| Top-down 設計 | HRNet・ViTPose、高精度モーションキャプチャ |
| Bottom-up + PAF | OpenPose、群衆シーン |
| MediaPipe Pose | Fitbit・Apple Vision Pro のフィットネスアプリ |
| サブピクセル refinement | 顔ランドマーク・医療解剖学 |
| 3D 姿勢推定 | アバター制作、AR/VR、SMPL ベースの体型推定 |
| オープン語彙姿勢 | ロボティクス、任意物体の姿勢 |

---

# 演習

1. **(易)** 合成 4 点データセットで tiny キーポイントモデルを訓練、200 ステップ後の平均 L2 誤差を報告。
2. **(中)** **サブピクセル refinement** を追加：argmax 位置から $x, y$ それぞれに 1D 放物線を当てはめ。整数 argmax との精度向上を報告。
3. **(難)** 2 人物合成データセットを構築、各画像に 4-keypoint パターンを 2 つ。**PAF を予測する bottom-up パイプライン**を訓練して OKS を評価。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| キーポイント | 「ランドマーク」 | 物体上の特定の順序付き点（関節・コーナー・特徴） |
| 姿勢 | 「骨格」 | 1 インスタンスに属する順序付きキーポイント集合 |
| Top-down | 「検出 → 姿勢」 | 2 段階：人物検出器 + クロップ別姿勢モデル、最高精度 |
| Bottom-up | 「姿勢先、後でグループ化」 | 1 パス全キーポイント予測 + グループ化、群衆で一定時間 |
| ヒートマップ | 「ガウシアンターゲット」 | キーポイント別 $H \times W$ テンソル、真位置にピーク |
| PAF | 「Part Affinity Field」 | 肢方向を符号化する 2 チャンネル単位ベクトルフィールド |
| OKS | 「キーポイント IoU」 | Object Keypoint Similarity、姿勢の COCO メトリック |
| HRNet | 「High-Resolution Net」 | 支配的な top-down キーポイントアーキテクチャ、高解像度特徴を保持 |

---

# さらに学ぶ

- Cao et al. (2017): [OpenPose](https://arxiv.org/abs/1812.08008) — PAF 付き bottom-up、依然最良の解説
- Sun et al. (2019): [HRNet](https://arxiv.org/abs/1902.09212) — top-down リファレンスアーキテクチャ
- Xu et al. (2022): [ViTPose](https://arxiv.org/abs/2204.12484) — プレーン ViT 姿勢バックボーン、多ベンチマーク SOTA
- [MediaPipe Pose](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker) — 2026 年最速の本番姿勢スタック
