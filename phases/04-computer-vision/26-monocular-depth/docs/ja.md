---
title: "単眼深度と幾何推定"
subtitle: "深度マップは「各ピクセルがカメラからの距離」の単チャンネル画像。1 枚の RGB から予測するのは、かつてステレオや LiDAR なしでは不可能だった。2026 年は凍結 ViT エンコーダ + 軽量ヘッドが真値の数 % 以内"
author: "AI Engineering from Scratch — Phase 4 / Lesson 26"
lang: ja
---

# はじめに — 2D 視覚に欠ける軸

**深度は 2D コンピュータビジョンに欠ける軸**。RGB が与えられれば物体が画像平面のどこにあるかは分かりますが、**どれだけ遠いかは分かりません**。深度センサ（ステレオリグ・LiDAR・ToF）はこれを直接解きますが、**高価で壊れやすく、距離が限られる**。

**単眼深度推定**——単一 RGB フレームから深度を予測——はかつてぼやけた信頼性の低い出力を生んでいました。**2026 年に大規模事前学習エンコーダがこれを変えました**：

- **Depth Anything V3** が **凍結 DINOv2 バックボーン**を使い、屋内・屋外・医療・衛星ドメインに一般化する深度マップを生成
- **Marigold** は深度を条件付き拡散問題として再定式化
- **ZoeDepth** は真の**メートル距離**を回帰

深度は**2D 検出と 3D 理解の橋**でもあります：**検出ボックスのピクセルに深度を掛ければ 3D 点群にリフト**できる。**AR 遮蔽・障害物回避・「カップを取って」ロボット**のすべての核心。

ゴールは次の4つです。

- **相対深度と絶対メートル深度**を区別、各本番モデル（MiDaS・Marigold・Depth Anything V3・ZoeDepth）がどちらか
- **Depth Anything V3**（DINOv2 バックボーン）で任意の単一画像に対しキャリブレーションなしで深度予測
- 単眼深度が**なぜ単一画像から機能するか**（透視キュー・テクスチャ勾配・学習済み事前知識）と**何が復元できないか**（絶対スケール・遮蔽幾何）
- 深度マップとピンホールカメラ内部パラメータを使って **2D 検出を 3D 点にリフト**

---

# 1. ピクセル + 深度 → 3D 点 — ピンホール幾何

深度の真の価値は、**2D を 3D に橋渡しすること**。1 ピクセル $(u, v)$ と深度 $d$ をカメラ座標 3D 点 $(X, Y, Z)$ にリフトする変換：

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % ===== カメラ =====
  \draw[thick] (-7, 0) -- (-5.5, 0.8) -- (-5.5, -0.8) -- cycle;
  \fill[gray!30] (-7, 0) -- (-5.5, 0.8) -- (-5.5, -0.8) -- cycle;
  \node[font=\bfseries] at (-6.5, 1.3) {カメラ};
  \fill[red] (-6.8, 0) circle (2pt);
  \node[font=\tiny, anchor=east] at (-6.9, 0) {光学中心 $O$};

  % ===== 画像平面 =====
  \draw[blue!50, fill=blue!10, opacity=0.7] (-4.5, 1.2) -- (-4.5, -1.2) -- (-3, -1.6) -- (-3, 1.6) -- cycle;
  \node[font=\bfseries, blue!70!black] at (-3.7, 2.0) {画像平面};
  \node[font=\tiny, gray] at (-3.7, -2.0) {焦点距離 $f$};

  % ピクセル (u, v)
  \fill[red] (-3.7, 0.5) circle (3pt);
  \node[font=\tiny, red, anchor=west] at (-3.5, 0.5) {ピクセル $(u, v)$};

  % ===== 光線（カメラ → 画像 → 3D 点）=====
  \draw[->, red, very thick] (-6.8, 0) -- (-3.7, 0.5) -- (3, 1.8);

  % 深度 d で 3D 点
  \fill[green!60!black] (3, 1.8) circle (4pt);
  \node[font=\tiny, green!50!black, anchor=west] at (3.2, 1.8) {3D 点 $(X, Y, Z)$};

  % 深度距離マーカー
  \draw[<->, gray!70, dashed] (-6.8, -2.5) -- (3, -2.5);
  \node[font=\tiny, gray, anchor=north] at (-2, -2.5) {深度 $d = Z$};

  % ===== 式 =====
  \node[font=\small, align=center, fill=yellow!20, draw=gray!50, rounded corners=2pt, inner sep=5pt]
    at (-1.5, -4.0)
    {$Z = d$ \qquad
     $X = \dfrac{(u - c_x) \cdot d}{f_x}$ \qquad
     $Y = \dfrac{(v - c_y) \cdot d}{f_y}$};

  % 内部パラメータ
  \node[font=\tiny, gray, align=left] at (4.5, -4.0)
    {内部パラメータ:\\
     $f_x, f_y$: 焦点距離\\
     $c_x, c_y$: 主点};

  % キャプション
  \node[font=\tiny, gray, align=center] at (-1.5, -5.2)
    {2D ピクセル $(u, v)$ にカメラからの光線を引き、深度 $d$ の位置で 3D 点を取得\\
     全 H × W ピクセル × 深度マップを一括変換 → \textbf{点群}};
\end{tikzpicture}
\end{center}
```

**ピンホールカメラモデル**：

$$
Z = d, \qquad X = \frac{(u - c_x) \cdot d}{f_x}, \qquad Y = \frac{(v - c_y) \cdot d}{f_y}
$$

- $(f_x, f_y)$：**焦点距離**（ピクセル単位）
- $(c_x, c_y)$：**主点**（光軸が画像平面と交わる位置）

**内部パラメータの入手元**：EXIF メタデータ・キャリブレーションパターン・単眼内部パラメータ推定器（Perspective Fields・UniDepth）。

内部パラメータなしでも、**60〜70° FOV + 中央主点**と仮定すれば点群を視覚化できる——測定不可、可視化のみ。

---

# 2. 相対深度 vs 絶対メートル深度

| 種類 | 内容 | モデル |
|---|---|---|
| **相対深度** | 順序付き $z$、実世界単位なし。「A は B より近い、比率は不明」 | MiDaS・Marigold・Depth Anything V3 |
| **絶対メートル深度** | カメラからの**メートル単位**距離。画像キューと実距離の統計関係を学習 | ZoeDepth・UniDepth・Metric3D |

**メートルモデルは内部パラメータに敏感**、相対モデルは不要。

---

# 3. Encoder-Decoder パターン

```
画像 (H × W × 3)
  → 凍結 ViT Encoder（DINOv2 / DINOv3）→ 密特徴 (H/14, W/14, d)
  → 深度 Decoder（DPT 風 Conv upsampler）→ 深度マップ (H, W, 1)
```

**Depth Anything V3 はエンコーダを凍結、DPT 風 Decoder のみ訓練**。エンコーダが豊富な特徴を提供、Decoder が画像解像度まで補間して深度を回帰。

---

# 4. なぜ単一画像から深度が得られるか

2D 画像は深度と相関する**単眼キュー**を多数含む：

- **透視**：3D で平行な線が 2D で収束
- **テクスチャ勾配**：遠い表面ほどテクスチャが小さく密
- **遮蔽順序**：近い物体が遠い物体を隠す
- **サイズ恒常性**：既知物体（車・人）が近似スケールを与える
- **大気透視**：屋外シーンで遠い物体が霞み青みを帯びる

**数十億画像で訓練された ViT がこれらのキューを内部化**。十分なデータと強いバックボーンで、明示的な 3D 監督なしに単眼深度が妥当な精度に達する。

---

# 5. 単眼深度ができないこと

- **絶対メートルスケール**：内部パラメータか既知物体がない場合、ネットは「カップはスプーンの 2 倍遠い」と予測できるが「カップが 1m なのか 10m なのか」は分からない
- **遮蔽幾何**：椅子の裏は見えず、信頼できる推論不可
- **テクスチャなし / 反射面**：鏡・ガラス・均一壁。ネットはもっともらしいが間違った深度を報告

---

# 6. Depth Anything V3（2026 年デフォルト）

- **バックボーン**：素の DINOv2 ViT-L/14（凍結）
- **Decoder**：DPT
- **訓練**：多様なソースの姿勢付き画像ペア（明示的深度監督不要、photometric 一貫性で十分）
- **能力**：**任意数の視覚入力、カメラ姿勢の有無に関わらず**、空間的に一貫した幾何を予測
- **SOTA**：単眼深度・any-view 幾何・視覚レンダリング・カメラ姿勢推定

**2026 年に深度が必要なら、まずこれを呼ぶ**。

---

# 7. Marigold — 深度のための拡散

**Marigold (Ke ら、CVPR 2024)** は深度推定を**条件付き画像→画像拡散**として再定式化：

- 条件付け：RGB
- ターゲット：深度マップ
- バックボーン：事前学習 Stable Diffusion 2 U-Net

出力深度マップは**物体境界が例外的にシャープ**。トレードオフ：feed-forward モデルより推論が遅い（10〜50 デノイズステップ）。

---

# 8. 評価メトリック

| メトリック | 意味 | 本番目標 |
|---|---|---|
| **AbsRel**（絶対相対誤差） | $\text{mean}(|d_{\text{pred}} - d_{\text{gt}}| / d_{\text{gt}})$ | 0.05〜0.1 |
| **delta < 1.25**（しきい値精度） | $\max(d_{\text{pred}}/d_{\text{gt}}, d_{\text{gt}}/d_{\text{pred}}) < 1.25$ となるピクセル割合 | 0.9+ |

**相対深度**（Depth Anything V3・MiDaS）の評価には、両メトリックの**scale-and-shift invariant 版**を使う。

---

# Build It — 実装

## 深度メトリック

```python
import torch

def abs_rel_error(pred, target, mask=None):
    if mask is not None:
        pred = pred[mask]; target = target[mask]
    return (torch.abs(pred - target) / target.clamp(min=1e-6)).mean().item()

def delta_accuracy(pred, target, threshold=1.25, mask=None):
    if mask is not None:
        pred = pred[mask]; target = target[mask]
    ratio = torch.maximum(pred / target.clamp(min=1e-6),
                           target / pred.clamp(min=1e-6))
    return (ratio < threshold).float().mean().item()
```

**評価前に必ず無効深度ピクセル**（ゼロ・NaN・飽和）をマスク。

## Scale-and-Shift アラインメント

相対深度モデルでは、真値と比較する前に**最小二乗で $a \cdot \text{pred} + b = \text{target}$ をフィット**：

```python
def align_scale_shift(pred, target, mask=None):
    if mask is not None:
        p = pred[mask]; t = target[mask]
    else:
        p = pred.flatten(); t = target.flatten()
    A = torch.stack([p, torch.ones_like(p)], dim=1)
    coeffs, *_ = torch.linalg.lstsq(A, t.unsqueeze(-1))
    a, b = coeffs[:2, 0]
    return a * pred + b
```

**MiDaS / Depth Anything 評価時は `abs_rel_error` の前に `align_scale_shift` を実行**。

## 深度を点群にリフト

```python
import numpy as np

def depth_to_point_cloud(depth, intrinsics):
    H, W = depth.shape
    fx, fy, cx, cy = intrinsics
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x, y, z], axis=-1)

depth = np.random.uniform(0.5, 4.0, (240, 320))
intr = (320.0, 320.0, 160.0, 120.0)
pc = depth_to_point_cloud(depth, intr)
print(f"point cloud shape: {pc.shape}")              # (H, W, 3)
```

**1 関数、3D リフトを使う全アプリケーション**。`.ply` にエクスポートして MeshLab か CloudCompare で開く。

## 合成深度シーンでスモークテスト

```python
def synthetic_depth(size=96):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    depth = 1.0 + (yy / size) * 4.0                                       # 床：上=近、下=遠
    mask = (np.abs(xx - size/2) < size/6) & (np.abs(yy - size*0.6) < size/6)
    depth[mask] = 2.0                                                     # 中央のボックス：近い
    return depth.astype(np.float32)

gt = torch.from_numpy(synthetic_depth(96))
pred = gt + 0.3 * torch.randn_like(gt)                                    # 予測をシミュレート
aligned = align_scale_shift(pred, gt)
print(f"アラインメント前 absRel = {abs_rel_error(pred,   gt):.3f}")
print(f"アラインメント後 absRel = {abs_rel_error(aligned, gt):.3f}")
```

## Depth Anything V3 利用（参考）

```python
import torch, numpy as np
from transformers import pipeline
from PIL import Image

pipe = pipeline(task="depth-estimation", model="LiheYoung/depth-anything-v2-large")

image = Image.open("street.jpg").convert("RGB")
out = pipe(image)
depth_np = np.array(out["depth"])                                         # PIL grayscale → numpy
```

**3 行**。Depth Anything V3 がリリースされたらモデル ID を入れ替えるだけ、API は同じ。

---

# Use It — 本番ライブラリ

| ライブラリ | 用途 |
|---|---|
| **Depth Anything V3** (Meta AI / ByteDance) | 相対深度のデフォルト、最速 ViT-large バックボーン本番モデル |
| **Marigold** (ETH) | 最高視覚品質、推論遅め |
| **UniDepth** (ETH) | メートル深度 + 内部パラメータ推定 |
| **ZoeDepth** (Intel) | メートル深度、古いが安定 |
| **MiDaS v3.1** | 遺産モデル、比較ベースライン |

## 典型的統合パターン

1. RGB フレーム到着
2. 深度モデルが深度マップ生成
3. 検出器がボックス生成
4. ボックス重心を深度経由で 3D にリフト、点群と統合
5. 下流：**AR 遮蔽・パスプランニング・物体サイズ推定・ステレオ代替**

**実時間用**：Depth Anything V2 Small（INT8 量子化）は コンシューマ GPU で **518×518 入力 ~30 fps**。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| ピンホールカメラ投影 | あらゆる 3D ビジョンの基礎、SfM・SLAM・NeRF |
| 相対 vs メートル深度 | AR vs ロボティクスの設計選択 |
| DINOv2 バックボーン | 自己教師あり特徴が深度を解いた理由 |
| DPT デコーダ | あらゆる密予測タスク（深度・法線・セグ） |
| Marigold 風拡散 | 任意密予測の生成的アプローチ |
| Scale-and-Shift アラインメント | 相対深度評価の標準プロトコル |
| AR 遮蔽 | Apple Vision Pro・Quest 3 が依存する技術 |

---

# 演習

1. **(易)** 自分の机の 10 画像で Depth Anything V2 を実行。深度をグレースケール PNG として保存して観察。**予測深度が間違って見える 1 物体を特定し、単眼キューが失敗した理由を説明**。
2. **(中)** Depth Anything V2 の RGB + 深度から点群にリフト、`open3d` でレンダリング。**屋内 / 屋外の 2 シーン**を比較、どちらがより信じられるか観察。
3. **(難)** 既知物体の位置だけが違う画像ペア 5 組（例：ボトルを 30 cm 近づけた）。UniDepth で両方のメートル深度を予測。**予測距離差 vs 真の 30 cm** を報告。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 単眼深度 | 「単一画像深度」 | 1 RGB フレームからの深度推定、ステレオや LiDAR なし |
| 相対深度 | 「順序付き深度」 | 実世界単位なしの順序付き z 値 |
| メートル深度 | 「絶対距離」 | メートル単位深度、キャリブレーションかメートル監督訓練が必要 |
| AbsRel | 「絶対相対誤差」 | $\|d_{\text{pred}} - d_{\text{gt}}\| / d_{\text{gt}}$ の平均、標準深度メトリック |
| Delta 精度 | 「delta < 1.25」 | 予測が真値の 25% 以内のピクセル割合 |
| ピンホールカメラ | 「$f_x, f_y, c_x, c_y$」 | $(u, v, d) \to (X, Y, Z)$ にリフトするカメラモデル |
| DPT | 「Dense Prediction Transformer」 | 凍結 ViT エンコーダ上に乗る Conv 系深度 Decoder |
| DINOv2 バックボーン | 「機能する理由」 | 深度ラベルなしでドメイン間に一般化する自己教師あり特徴 |

---

# さらに学ぶ

- [Depth Anything V3 page](https://depth-anything.github.io/) — DINOv2 エンコーダの SOTA 単眼深度
- Ke et al. (CVPR 2024): [Marigold](https://marigoldmonodepth.github.io/) — 拡散ベース深度推定
- Piccinelli et al. (2024): [UniDepth](https://arxiv.org/abs/2403.18913) — 内部パラメータ付きメートル深度
- [MiDaS v3.1（Intel ISL）](https://github.com/isl-org/MiDaS) — 古典的相対深度ベースライン
- [DINOv3 ブログ記事（Meta）](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) — 深度精度を上げたエンコーダファミリー
