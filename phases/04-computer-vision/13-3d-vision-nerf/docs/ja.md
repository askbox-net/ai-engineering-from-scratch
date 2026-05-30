---
title: "3D 視覚 — 点群と NeRF"
subtitle: "3D 視覚には 2 つの種類がある。点群はセンサーの生出力、NeRF は学習された体積場。両者とも「空間の何がどこにあるか」を答える"
author: "AI Engineering from Scratch — Phase 4 / Lesson 13"
lang: ja
---

# はじめに — なぜ 3D 視覚か

カメラは 2D 画像を、**LIDAR は順序なしの 3D 点の集合**を出します。Structure-from-Motion パイプラインは疎な 3D キーポイント群、**NeRF は数枚の姿勢付き画像から 3D シーン全体**を再構成。どれも「視覚」ですが、**どれも CNN が望む密なテンソルには見えません**。

3D 視覚が重要なのは、**高価値ロボットタスクのほぼ全てが 3D で動く**から：把持・障害物回避・ナビゲーション・AR オクルージョン・3D コンテンツキャプチャ。2D 画像しか分からない vision エンジニアは、最速成長分野（AR/VR、ロボティクス、自動運転、不動産/建設の NeRF 再構成）から締め出されます。

**2 つの表現が異なる理由で支配的**：

- **点群**：センサーが無料でくれる
- **NeRF とその後継**（3D Gaussian Splatting、Neural SDF）：ニューラルネットにシーンを学ばせると得られる

ゴールは次の4つです。

- **明示的表現**（点群・メッシュ・voxel）と**暗黙的表現**（SDF・NeRF）の区別と用途
- **PointNet** の対称関数トリック——順序なし点集合に対する順列不変性
- **NeRF** の forward：レイキャスト・ボリュメトリックレンダリング・位置エンコーディング・MLP 密度+色ヘッド
- `nerfstudio` / `instant-ngp` で姿勢付き画像から 3D 再構成

---

# 1. 点群と PointNet

点群は $\mathbb{R}^3$ の **順序なし** $N$ 点集合、点ごとに色・強度・法線などの特徴を持つことも：

```
cloud = [
  (x1, y1, z1, r1, g1, b1),
  (x2, y2, z2, r2, g2, b2),
  ...
]
```

格子なし、接続なし。ニューラルネットには 2 つの困難：

- **順列不変性**：出力が点順序に依存してはいけない
- **可変 $N$**：単一モデルで異なるサイズの点群を扱う

**PointNet（Qi ら 2017）の一発解決**：各点に**共有 MLP** を適用、**対称関数（max pool）で集約**：

$$
f(P) = \max_{p \in P} \text{MLP}(p)
$$

固定サイズベクトルが得られ、**順序に依らない**。PointNet++・Point Transformer の上位版も階層サンプリング・局所集約を加えただけで、**対称関数トリックは不変**。

```
入力: (N, 3, num_points)
共有 MLP (Conv1d): (N, 1024, num_points)
max pool over points: (N, 1024)
分類器 MLP: (N, num_classes)
```

「共有 MLP」= 各点に同じ MLP を独立実行。**1×1 Conv1d で効率実装**。

---

# 2. NeRF — シーンそのものを MLP に

NeRF（Mildenhall ら 2020）が立てた問い：「$N$ 枚の写真から 3D シーンを再構成できるか？」答え：**ネットワークがシーンになる**。

ネットは $(x, y, z, \theta, \phi) \to (\sigma, r, g, b)$ を写像。新しい視点の描画は**ネットへのレイキャストループ**：

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.65, font=\scriptsize]
  % カメラ
  \node[font=\bfseries] at (-1, 6.5) {カメラ};
  \draw[thick] (-2, 5.5) -- (0, 6) -- (0, 5) -- cycle;
  \fill[gray!30] (-2, 5.5) -- (0, 6) -- (0, 5) -- cycle;
  \node[font=\tiny] at (-1.3, 5.5) {O};

  % 画像平面（ピクセルグリッド）
  \node[font=\tiny] at (1.5, 6.8) {画像平面};
  \draw[gray] (1, 4.5) rectangle (2, 6.5);
  \foreach \i in {0, 1, 2, 3} {
    \draw[gray!50] (1, 4.5 + \i * 0.5) -- (2, 4.5 + \i * 0.5);
    \draw[gray!50] (1 + \i * 0.25, 4.5) -- (1 + \i * 0.25, 6.5);
  }
  % 目標ピクセル (u,v)
  \fill[red] (1.5, 5.5) rectangle (1.75, 5.75);
  \node[red, font=\tiny] at (2.3, 5.6) {$(u, v)$};

  % 光線（カメラ → 画像 → 3D 空間へ）
  \draw[->, red, very thick] (-1.3, 5.5) -- (1.62, 5.62) -- (10, 4.5);

  % サンプル点 t_1, ..., t_N（光線上の座標を事前計算）
  \foreach \cx/\cy in {3.5/5.28, 4.7/5.07, 5.9/4.85, 7.1/4.63, 8.3/4.42}
    \fill[red!80] (\cx, \cy) circle (3pt);
  \node[font=\tiny] at (3.5, 4.5) {$t_1$};
  \node[font=\tiny] at (4.7, 4.4) {$t_2$};
  \node[font=\tiny] at (5.9, 4.3) {$t_3$};
  \node[font=\tiny] at (7.1, 4.15) {$\cdots$};
  \node[font=\tiny] at (8.3, 4.0) {$t_N$};

  % シーン物体（参考に半透明の球）
  \fill[blue!20, opacity=0.4] (6, 3.5) circle (1.2);
  \node[font=\tiny, blue!70!black] at (6, 2.0) {シーン中の物体};

  % NeRF MLP（下に）
  \node[font=\bfseries, draw, rounded corners=2pt, fill=yellow!20,
        minimum height=12mm, minimum width=40mm, align=center]
    (nerf) at (5, 0.5)
    {NeRF MLP\\$(x, y, z, \theta, \phi) \to (\sigma, c)$};

  \draw[->, gray!70, thick] (3.5, 4.5) to[bend right=15] (nerf);
  \draw[->, gray!70, thick] (5.9, 4.0) -- (nerf);
  \draw[->, gray!70, thick] (8.3, 3.7) to[bend left=15] (nerf);

  % 出力：密度σとカラー c
  \node[font=\tiny, draw, rounded corners=1pt, fill=orange!20] (sigma)
    at (10, 1.5) {密度 $\sigma_i$};
  \node[font=\tiny, draw, rounded corners=1pt, fill=green!20] (rgb)
    at (10, 0.5) {色 $c_i$};
  \draw[->] (nerf) -- (sigma);
  \draw[->] (nerf) -- (rgb);

  % 体積レンダリング合成
  \node[font=\bfseries, draw, rounded corners=2pt, fill=red!15,
        minimum height=10mm, minimum width=42mm, align=center]
    (render) at (10, -1.2)
    {ボリュームレンダリング\\$C(r) = \sum_i T_i (1 - e^{-\sigma_i \delta_i}) c_i$};
  \draw[->] (sigma) -- (render);
  \draw[->] (rgb) -- (render);

  % 最終ピクセル
  \fill[red] (12.5, -1.2) rectangle (13.2, -0.5);
  \draw[->] (render) -- (12.5, -1.2);
  \node[red, font=\tiny] at (13.8, -0.85) {ピクセル色};

  % キャプション
  \node[font=\tiny, gray, align=center] at (5, -3.0)
    {1. ピクセル $(u, v)$ にカメラから光線を放つ \quad
     2. 距離 $t_1, \ldots, t_N$ でサンプル点を取る \\
     3. 各点で NeRF MLP に問合せ \quad
     4. 体積レンダリングで $(\sigma_i, c_i)$ を 1 ピクセル色に合成};
\end{tikzpicture}
\end{center}
```

**読み方**：

1. ピクセル $(u, v)$ ごとにカメラから光線を放つ
2. 光線上の距離 $t_1, t_2, \ldots, t_N$ にサンプル点
3. 各点で NeRF MLP に $(x, y, z, \theta, \phi) \to (\sigma_i, c_i)$ を問合せ
4. ボリュームレンダリング式で $N$ 個のサンプルを 1 つのピクセル色に合成

訓練：レンダリング色と訓練写真の真ピクセルの差を MSE で最小化。**レンダリングを backprop して MLP を更新**。3D 真値も明示的幾何もなし——**シーンは MLP 重みに蓄積**される。

---

# 3. 位置エンコーディング

素朴な MLP は $(x, y, z)$ から**高周波詳細を表現できません**——MLP は本質的に低周波バイアスがある。NeRF はこれを**Fourier 特徴**で解決：

$$
\gamma(p) = \big(\sin(2^0 \pi p), \cos(2^0 \pi p), \sin(2^1 \pi p), \cos(2^1 \pi p), \ldots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p)\big)
$$

$L = 10$ 周波数レベル。**これがないと NeRF はぼやけたまま**。同じトリックを Transformer の位置符号化（Phase 7）と拡散の時刻条件付け（Lesson 10）でも見ました。

---

# 4. ボリュームレンダリング式

$$
C(r) = \sum_{i=1}^{N} T_i \cdot (1 - e^{-\sigma_i \delta_i}) \cdot c_i, \qquad
T_i = e^{-\sum_{j < i} \sigma_j \delta_j}, \qquad
\delta_i = t_{i+1} - t_i
$$

- **$T_i$**：透過率——点 $i$ までに残っている光の割合
- **$1 - e^{-\sigma_i \delta_i}$**：点 $i$ の不透明度
- **$c_i$**：点 $i$ の色
- 最終ピクセル = 光線に沿った加重和

---

# 5. NeRF の後継

純粋 NeRF は**訓練に数時間、レンダリングに数秒**。系譜：

- **Instant-NGP**（2022）：ハッシュグリッド符号化が MLP の位置入力を置換、**数秒で訓練**
- **Mip-NeRF 360**：無限シーンとアンチエイリアシング対応
- **3D Gaussian Splatting**（2023）：体積場を**数百万個の 3D ガウス**で置換、**数分で訓練、実時間レンダリング**。現在の本番デフォルト

**2026 年の実 NeRF 製品はほぼ全て 3D Gaussian Splatting**。メンタルモデルは NeRF のまま。

---

# 6. データセットとベンチマーク

| データセット | 用途 |
|---|---|
| **ShapeNet** | 3D CAD モデルの点群、分類とセグメンテーション |
| **ScanNet** | 室内実スキャン、セグメンテーション |
| **KITTI** | 屋外 LIDAR、自動運転 |
| **NeRF Synthetic / Blended MVS** | 姿勢付き画像、視点合成 |
| **Mip-NeRF 360** | 無限の実シーン |

---

# Build It — 実装

## PointNet 分類器

```python
import torch, torch.nn as nn

class PointNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):                            # x: (N, 3, num_points)
        x = self.mlp1(x)
        x = self.mlp2(x)
        x = torch.max(x, dim=-1)[0]                  # ← 対称関数（max pool over points）
        return self.head(x)

pts = torch.randn(4, 3, 1024)
net = PointNet(num_classes=10)
print(f"output: {net(pts).shape}")                   # (4, 10)
```

約 160 万パラメータ、1 雲あたり 1,024 点。

## 位置エンコーディング

```python
def positional_encoding(x, L=10):
    """x: (..., D) → (..., D * 2 * L)"""
    freqs = 2.0 ** torch.arange(L, dtype=x.dtype, device=x.device)
    args  = x.unsqueeze(-1) * freqs * 3.141592653589793
    sinc  = torch.cat([args.sin(), args.cos()], dim=-1)
    return sinc.reshape(*x.shape[:-1], -1)

x = torch.randn(5, 3)
y = positional_encoding(x, L=10)
print(y.shape)                                       # (5, 60)
```

$2^l \pi$ 倍で**指数的に増加する周波数**。

## Tiny NeRF MLP

```python
class TinyNeRF(nn.Module):
    def __init__(self, L_pos=10, L_dir=4, hidden=128):
        super().__init__()
        self.L_pos, self.L_dir = L_pos, L_dir
        pos_dim, dir_dim = 3 * 2 * L_pos, 3 * 2 * L_dir
        self.trunk = nn.Sequential(
            nn.Linear(pos_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden,   hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden,   hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden,   hidden), nn.ReLU(inplace=True),
        )
        self.sigma = nn.Linear(hidden, 1)
        self.color = nn.Sequential(
            nn.Linear(hidden + dir_dim, hidden // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 3), nn.Sigmoid(),
        )

    def forward(self, x, d):
        x_enc = positional_encoding(x, self.L_pos)
        d_enc = positional_encoding(d, self.L_dir)
        h = self.trunk(x_enc)
        sigma = torch.relu(self.sigma(h)).squeeze(-1)
        rgb   = self.color(torch.cat([h, d_enc], dim=-1))
        return sigma, rgb
```

オリジナル NeRF（深さ 8 の MLP × 2）より小さいが、アーキテクチャを示すには十分。

## ボリュームレンダリング

```python
def volumetric_render(sigma, rgb, t_vals):
    """sigma: (..., N), rgb: (..., N, 3), t_vals: (N,) 光線上の距離"""
    delta = torch.cat([t_vals[1:] - t_vals[:-1], torch.full_like(t_vals[:1], 1e10)])
    alpha = 1.0 - torch.exp(-sigma * delta)
    trans = torch.cumprod(
        torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], dim=-1),
        dim=-1
    )[..., :-1]
    weights = alpha * trans
    rendered = (weights.unsqueeze(-1) * rgb).sum(dim=-2)
    depth    = (weights * t_vals).sum(dim=-1)
    return rendered, depth, weights
```

1 光線、64 サンプル、合成して **1 RGB ピクセルと深さ**を得る。

---

# Use It — 実運用ライブラリ

| ライブラリ | 用途 |
|---|---|
| `nerfstudio`（Tancik ら）| NeRF・Instant-NGP・Gaussian Splatting の現在標準。CLI + Web ビューア |
| `pytorch3d`（Meta）| 微分可能レンダリング、点群ユーティリティ、メッシュ演算 |
| `open3d` | 点群処理、レジストレーション、可視化 |

**本番では 3D Gaussian Splatting が純 NeRF をほぼ置換**——100 倍速いレンダリング、品質は同等。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| PointNet | LIDAR セグメンテーション、自動運転、ロボティクス |
| NeRF / 3DGS | AR/VR コンテンツ、不動産・建設の 3D キャプチャ |
| 位置エンコーディング | NeRF・Transformer・拡散モデル共通の Fourier トリック |
| ボリュメトリックレンダリング | 微分可能レンダリング、新視点合成全般 |
| Instant-NGP | NeRF を実時間訓練に押し上げた技術、商用化の鍵 |
| SDF（Signed Distance Field）| 別の暗黙的 3D 表現、メッシュ抽出に強い |

---

# 演習

1. **(易)** PointNet の**順列不変性**を実証：同じ点群を 2 回入れる（うち 1 回は点をシャッフル）。出力が浮動小数誤差以内で同一であることを確認。
2. **(中)** カメラ内部・姿勢から H×W 画像の全ピクセルの光線（原点・方向）を生成する関数を実装。
3. **(難)** 微分可能レンダラ（または簡易レイトレーサ）で生成した「色付き立方体」の合成データセットで TinyNeRF を訓練。エポック 1/10/100 のレンダリング損失を報告。**何エポックで認識可能なビューを生成**できるか？

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 点群 | 「LIDAR の 3D 点」 | 順序なし $(x, y, z)$ + オプション特徴の点集合 |
| PointNet | 「点群初の NN」 | 点ごと共有 MLP + 対称（max）プール、構造的に順列不変 |
| NeRF | 「シーンを MLP に」 | $(x, y, z, \text{dir}) \to (\sigma, c)$ ネット。レイキャストで描画 |
| 位置エンコーディング | 「Fourier 特徴」 | 各座標を複数周波数の sin/cos に。MLP の低周波バイアスを克服 |
| ボリュームレンダリング | 「光線積分」 | 光線上のサンプルを transmittance とアルファで 1 ピクセルに合成 |
| Instant-NGP | 「ハッシュグリッド NeRF」 | 座標 MLP をマルチ解像度ハッシュグリッドに置換、100〜1000 倍速 |
| 3D Gaussian Splatting | 「数百万のガウス」 | シーン = 3D ガウス集合、実時間レンダリング、数分で訓練 |
| SDF | 「符号付き距離場」 | 最近接表面への符号付き距離を返す関数、別の暗黙的表現 |

---

# さらに学ぶ

- Qi et al. (2017): [PointNet](https://arxiv.org/abs/1612.00593) — 順列不変分類器
- Mildenhall et al. (2020): [NeRF](https://arxiv.org/abs/2003.08934) — 写真からの 3D 再構成を NN 問題にした論文
- Müller et al. (2022): [Instant-NGP](https://arxiv.org/abs/2201.05989) — ハッシュグリッドで 1000 倍加速
- Kerbl et al. (2023): [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) — NeRF を本番で置換したアーキテクチャ
