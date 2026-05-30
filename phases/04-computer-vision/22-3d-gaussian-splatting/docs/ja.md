---
title: "3D Gaussian Splatting をゼロから"
subtitle: "シーンは数百万の 3D ガウシアンの雲。各々が位置・向き・スケール・不透明度・視線方向依存色を持つ。ラスタライズし、ラスタライズを backprop すれば完成"
author: "AI Engineering from Scratch — Phase 4 / Lesson 22"
lang: ja
---

# はじめに — なぜ NeRF を置換したか

NeRF はシーンを **MLP の重みに格納**します。レンダリングされる各ピクセルは光線に沿った数百回の MLP クエリ。訓練は数時間、レンダリングは秒、**重みは編集不可**——シーン内の椅子を動かしたければ再訓練。

**3D Gaussian Splatting（Kerbl・Kopanas・Leimkühler・Drettakis、SIGGRAPH 2023）**がこれをすべて置換しました：

- シーンは**明示的な 3D ガウシアンの集合**
- レンダリングは **GPU ラスタライズで 100+ fps**
- 訓練は**数分**
- **編集が直接**：ガウシアンの部分集合を平行移動 = 椅子を動かした

2026 年には **Khronos Group が glTF 拡張を批准**し、OpenUSD 26.03 が Gaussian splat スキーマを搭載、Zillow と Apartments.com が不動産を 3DGS でレンダリング。新しい 3D 再構成論文のほとんどが 3DGS のバリアント。

メンタルモデルは単純、数学にはピースが多いので、ほとんどの入門はラスタライズから始めて投影と SH を飛ばします。本レッスンは**全てを構築**——まず 2D 版、次に 3D 拡張。

ゴールは次の4つです。

- 2026 年に 3DGS が NeRF を本番デフォルトとして置換した理由
- **ガウシアンあたり 6 パラメータ**（位置・回転 quaternion・スケール・不透明度・SH 色・オプション特徴）と各々の浮動小数点数
- **2D Gaussian Splatting ラスタライザ**をゼロから実装（アルファ合成）、3D は同じループへの投影で帰着
- `nerfstudio` / `gsplat` / `SuperSplat` で 20〜50 枚の写真からシーンを再構成、glTF または OpenUSD にエクスポート

---

# 1. ガウシアン 1 個が持つもの

3D ガウシアン 1 個 = 空間内のパラメトリックブロブ：

| 属性 | 記号 | 次元 | 意味 |
|---|---|---|---|
| 位置 | $\mu$ | (3,) | 世界座標中心 |
| 回転 | $q$ | (4,) | 向きを符号化する単位 quaternion |
| スケール | $s$ | (3,) | 軸別 log-scale（描画時に exp） |
| 不透明度 | $\alpha$ | (1,) | post-sigmoid 不透明度 $[0, 1]$ |
| SH 係数 | $c_{lm}$ | $(3 \cdot (L+1)^2,)$ | 視線依存色 |

回転 + スケール → **$3 \times 3$ 共分散**：$\Sigma = R S S^T R^T$。これが 3D でのガウシアンの形状。

**球面調和関数（SH）**は、視線方向に応じて色を変える——specular highlight・微妙な光沢・視線依存 glow——を、視点別テクスチャを保存せずに表現。SH 次数 3 で**色チャンネルあたり 16 係数 = 全色で 48 float**。

シーンは典型的に **100 万〜500 万ガウシアン**。各 ~60 float（3 + 4 + 3 + 1 + 48 + misc）。**500 万ガウシアンで 240 MB**——NeRF の高解像度再レンダリングより 1 桁小さい。

---

# 2. ラスタライズパイプライン

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize,
  stagebox/.style={draw, rounded corners=2pt, minimum height=14mm, minimum width=24mm, font=\scriptsize\bfseries, align=center},
  desc/.style={font=\tiny, gray, align=center}
]
  % ステージ 1: 3D ガウシアン
  \node[stagebox, fill=blue!15] (s1) at (0, 0) {3D ガウシアン\\\tiny (位置・回転・\\\tiny スケール・SH 色)};
  \node[desc] at (0, -1.4) {数百万の\\明示的プリミティブ};

  % ステージ 2: 投影
  \node[stagebox, fill=purple!15] (s2) at (3.5, 0) {2D 投影\\\tiny カメラ extrinsics\\\tiny + Jacobian};
  \node[desc] at (3.5, -1.4) {$\mu \to \mu'$\\$\Sigma \to \Sigma'$};

  % ステージ 3: タイル分割
  \node[stagebox, fill=orange!15] (s3) at (7, 0) {タイル分割\\\tiny 16×16\\\tiny スクリーン空間};
  \node[desc] at (7, -1.4) {GPU 並列性\\の鍵};

  % ステージ 4: 深さソート
  \node[stagebox, fill=red!15] (s4) at (10.5, 0) {深さソート\\\tiny タイル別\\\tiny camera-space z};
  \node[desc] at (10.5, -1.4) {合成順序};

  % ステージ 5: アルファ合成
  \node[stagebox, fill=yellow!20] (s5) at (3.5, -3) {アルファ合成\\\tiny 前→後\\\tiny $\alpha_i \cdot T_i \cdot c_i$};
  \node[desc] at (3.5, -4.4) {NeRF と\\同じ式};

  % ステージ 6: ピクセル
  \node[stagebox, fill=green!20] (s6) at (8, -3) {ピクセル色\\\tiny $C_{\text{pixel}}$};
  \node[desc] at (8, -4.4) {GPU で 100+ fps};

  % 矢印
  \draw[->, thick] (s1) -- (s2);
  \draw[->, thick] (s2) -- (s3);
  \draw[->, thick] (s3) -- (s4);
  \draw[->, thick] (s4) -- (10.5, -1.0) -- (5.0, -1.0) -- (s5);
  \draw[->, thick] (s5) -- (s6);

  % キャプション
  \node[font=\tiny, gray, align=center] at (5.5, -5.5)
    {5 ステップすべて GPU フレンドリー \quad ピクセルあたり MLP クエリなし\\
     RTX 3080 Ti で 600 万 splat を \textbf{147 fps}};

  % 合成式
  \node[font=\scriptsize, align=center, fill=yellow!20, draw=gray!50, rounded corners=2pt, inner sep=3pt]
    at (5.5, -6.8)
    {$C_{\text{pixel}} = \displaystyle\sum_i T_i (1 - e^{-\sigma_i \delta_i}) c_i$, \quad
     $T_i = \prod_{j < i} (1 - \alpha_j)$ \\
     \tiny NeRF の体積レンダリングと同じ式、明示的疎集合上で評価};
\end{tikzpicture}
\end{center}
```

**読み方**（5 ステップ）：

1. **3D ガウシアン**（青）：数百万の明示的プリミティブ
2. **2D 投影**（紫）：カメラ extrinsics + Jacobian で $\mu \to \mu'$、$\Sigma \to \Sigma'$
3. **タイル分割**（橙）：16×16 スクリーン空間タイル、GPU 並列性の鍵
4. **深さソート**（赤）：タイル別、camera-space z で合成順序
5. **アルファ合成**（黄）：前→後で $\alpha_i \cdot T_i \cdot c_i$ → **ピクセル色**（緑）

**NeRF と同じ式**——両者とも同じ放射場方程式を積分。違いは「明示的疎集合 vs 密サンプル」。

---

# 3. 投影ステップ

世界位置 $\mu$・3D 共分散 $\Sigma$ の 3D ガウシアンは、スクリーン位置 $\mu'$・2D 共分散 $\Sigma'$ の 2D ガウシアンに投影：

$$
\mu' = \text{project}(\mu), \qquad \Sigma' = J W \Sigma W^T J^T \quad (2 \times 2)
$$

- $W$：viewing 変換（カメラの回転 + 平行移動）
- $J$：$\mu$ での透視投影 Jacobian

2D ガウシアンのフットプリントは $\Sigma'$ の固有ベクトルを軸とする**楕円**。楕円内の各ピクセルが $\exp(-0.5 (p - \mu')^T \Sigma'^{-1} (p - \mu'))$ で重み付けされたガウシアン寄与を受ける。

---

# 4. アルファ合成 — NeRF と同じ式

1 ピクセルを覆うガウシアンを**前→後にソート**して合成：

$$
C_{\text{pixel}} = \sum_i \alpha_i T_i c_i, \qquad T_i = \prod_{j < i} (1 - \alpha_j)
$$

$$
\alpha_i = \text{opacity}_i \cdot \exp(-0.5 d^T \Sigma'^{-1} d), \qquad c_i = \text{eval\_SH}(\text{SH}_i, \text{view\_dir})
$$

- $T_i$：点 $i$ までの transmittance
- $\alpha_i$：局所寄与
- $c_i$：視線方向で評価された色

**1980 年代以降のあらゆる半透明ラスタライザと同じ式**——ガウシアン版。

---

# 5. なぜ微分可能か

**全ステップ**（投影・タイル割当・アルファ合成・SH 評価）が**ガウシアンパラメータに対して微分可能**。真値画像が与えられれば、ピクセル損失を計算 → ラスタライザを backprop → 全 $(\mu, q, s, \alpha, c_{lm})$ を勾配降下で更新。**~30,000 反復**で正しい位置・スケール・色に到達。

---

# 6. Densification と Pruning

固定集合では複雑シーンを覆えない。訓練は**適応的機構 3 つ**を含む：

- **Clone**：勾配大・スケール小のガウシアンを現位置で複製——詳細が必要
- **Split**：勾配大の大スケールガウシアンを 2 つの小さいものに分割——1 個が滑らかすぎる
- **Prune**：不透明度がしきい値以下のガウシアンを削除——寄与なし

**N 反復ごとに densification を実行**。シーンは典型的に **~10 万（SfM 点からシード）→ 100〜500 万**へ成長。

---

# 7. 球面調和関数 — 1 段落で

視線依存色は単位球上の関数 $c(\text{direction})$。**SH は球の Fourier 基底**。次数 $L$ で打ち切り → チャンネルあたり $(L+1)^2$ 基底関数。新視点での色評価は、学習済み SH 係数と視線方向で評価した基底との内積。

- 次数 0：定数色（1 係数）
- 次数 3：**16 係数 = Lambertian シェーディング、specular、軽い反射**を捕捉

3DGS 論文では**次数 3 がデフォルト**。

---

# 8. 2026 年の本番スタック

```
1. キャプチャ    スマホ / DJI ドローン / 手持ちスキャナ
2. SfM / MVS    COLMAP / GLOMAP がカメラ姿勢 + 疎点群を導出
3. 3DGS 訓練    nerfstudio / gsplat / inria / PostShot
                （RTX 4090 で 10〜30 分）
4. 編集         SuperSplat / SplatForge（フローター掃除、セグメント）
5. エクスポート  .ply → glTF KHR_gaussian_splatting / .usd（OpenUSD 26.03）
6. 視覚化       Cesium / Unreal / Babylon.js / Three.js / Vision Pro
```

---

# 9. 4D とジェネレーティブ変種

- **4D Gaussian Splatting**：ガウシアンが時間関数、**体積映像**（Superman 2026・A$AP Rocky "Helicopter"）
- **Generative splats**：text-to-splat（World Labs の Marble）がシーン全体を幻覚
- **3D Gaussian Unscented Transform**：NVIDIA NuRec の自動運転シミュレーション変種

---

# Build It — 2D Gaussian Splatting

3D 版は投影後に同じループに帰着するので、まず**2D ラスタライザ**を作ります。

## 2D ガウシアン評価

```python
import torch, torch.nn as nn, torch.nn.functional as F

def eval_2d_gaussian(means, covs, points):
    """
    means:  (G, 2)      中心
    covs:   (G, 2, 2)   共分散
    points: (H, W, 2)   ピクセル座標
    returns: (G, H, W)  全ピクセル × 全ガウシアンの密度
    """
    G = means.size(0)
    H, W, _ = points.shape
    flat = points.view(-1, 2)
    inv = torch.linalg.inv(covs)
    diff = flat[None, :, :] - means[:, None, :]
    d = torch.einsum("gpi,gij,gpj->gp", diff, inv, diff)
    return torch.exp(-0.5 * d).view(G, H, W)
```

`einsum` で $\text{diff}^T \Sigma^{-1} \text{diff}$ の二次形式を全 (ガウシアン, ピクセル) ペアで計算。

## 2D ラスタライザ — アルファ合成

```python
def rasterise_2d(means, covs, colours, opacities, depths, image_size):
    H, W = image_size
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=means.device),
        torch.arange(W, dtype=torch.float32, device=means.device),
        indexing="ij",
    )
    points = torch.stack([xx, yy], dim=-1)

    densities = eval_2d_gaussian(means, covs, points)
    alphas = (opacities[:, None, None] * densities).clamp(0.0, 0.99)

    order = torch.argsort(depths)                                         # 前→後ソート
    alphas = alphas[order]
    colours_sorted = colours[order]

    T = torch.ones(H, W, device=means.device)
    out = torch.zeros(H, W, 3, device=means.device)
    for i in range(means.size(0)):
        a = alphas[i]
        out += (T * a)[..., None] * colours_sorted[i][None, None, :]
        T = T * (1.0 - a)
    return out
```

実装は**高速ではない**——本物はタイルベース CUDA カーネル——が、**数学的に正確で完全微分可能**。

## 訓練可能 2D Splat シーン

```python
import math

class Splats2D(nn.Module):
    def __init__(self, num_splats=128, image_size=64, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        H, W = image_size, image_size
        self.means     = nn.Parameter(torch.rand(num_splats, 2, generator=g) * torch.tensor([W, H]))
        self.log_scale = nn.Parameter(torch.ones(num_splats, 2) * math.log(2.0))
        self.rot       = nn.Parameter(torch.zeros(num_splats))             # 2D は単一角度
        self.colour_logits  = nn.Parameter(torch.randn(num_splats, 3, generator=g) * 0.5)
        self.opacity_logit = nn.Parameter(torch.zeros(num_splats))
        self.depth         = nn.Parameter(torch.rand(num_splats, generator=g))

    def covs(self):
        s = torch.exp(self.log_scale)
        c, si = torch.cos(self.rot), torch.sin(self.rot)
        R = torch.stack([
            torch.stack([c, -si], dim=-1),
            torch.stack([si, c],  dim=-1),
        ], dim=-2)
        S = torch.diag_embed(s ** 2)
        return R @ S @ R.transpose(-1, -2)

    def forward(self, image_size):
        covs = self.covs()
        colours = torch.sigmoid(self.colour_logits)
        opacities = torch.sigmoid(self.opacity_logit)
        return rasterise_2d(self.means, covs, colours, opacities, self.depth, image_size)
```

`log_scale`・`opacity_logit`・`colour_logits` は**制約なしパラメータ + 描画時の活性化**——全 3DGS 実装の標準パターン。

## ターゲット画像に当てはめる

```python
import numpy as np

def make_target(size=64):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[(xx - 20)**2 + (yy - 20)**2 < 100] = [1.0, 0.2, 0.2]               # 赤円
    img[(np.abs(xx - 45) < 8) & (np.abs(yy - 40) < 8)] = [0.2, 0.3, 1.0]   # 青四角
    return torch.from_numpy(img)

target = make_target(64)
model = Splats2D(num_splats=64, image_size=64)
opt = torch.optim.Adam(model.parameters(), lr=0.05)

for step in range(200):
    pred = model((64, 64))
    loss = F.mse_loss(pred, target)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 40 == 0:
        print(f"step {step:3d}  mse {loss.item():.4f}")
```

200 ステップで 64 ガウシアンが 2 形状に収まる。**明示的幾何プリミティブへの勾配降下**——3DGS のアイデアそのもの。

## 2D から 3D へ

3D 拡張は**同じループ**を維持。追加点：

1. ガウシアン別回転は**単一角度ではなく quaternion**
2. 共分散は $R S S^T R^T$、$R$ は quaternion から、$S = \text{diag}(\exp(\text{log\_scale}))$
3. 投影 $(\mu, \Sigma) \to (\mu', \Sigma')$ はカメラ extrinsics + 透視投影 Jacobian
4. 色は**球面調和展開**、視線方向で評価
5. 深さソートは**学習スカラーでなく実カメラ空間 z**

全本番実装（`gsplat`・`inria/gaussian-splatting`・`nerfstudio`）は GPU 上の**タイルベース CUDA カーネル**で正確にこれを実行。

## 球面調和関数評価

次数 3 SH 基底は**チャンネルあたり 16 項**。評価：

```python
def eval_sh_degree_3(sh_coeffs, dirs):
    """sh_coeffs: (..., 16, 3) RGB、dirs: (..., 3) 単位ベクトル → (..., 3) 色"""
    C0 = 0.282094791773878
    C1 = 0.488602511902920
    C2 = [1.092548430592079, 1.092548430592079, 0.315391565252520,
          1.092548430592079, 0.546274215296039]
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    x2, y2, z2 = x*x, y*y, z*z
    xy, yz, xz = x*y, y*z, x*z

    result = C0 * sh_coeffs[..., 0, :]
    result = result - C1 * y[..., None] * sh_coeffs[..., 1, :]
    result = result + C1 * z[..., None] * sh_coeffs[..., 2, :]
    result = result - C1 * x[..., None] * sh_coeffs[..., 3, :]

    result = result + C2[0] * xy[..., None] * sh_coeffs[..., 4, :]
    result = result + C2[1] * yz[..., None] * sh_coeffs[..., 5, :]
    result = result + C2[2] * (2.0*z2 - x2 - y2)[..., None] * sh_coeffs[..., 6, :]
    result = result + C2[3] * xz[..., None] * sh_coeffs[..., 7, :]
    result = result + C2[4] * (x2 - y2)[..., None] * sh_coeffs[..., 8, :]
    # 次数 3 項は省略
    return result
```

学習済み `sh_coeffs` がそのガウシアンの「全方向での色」を格納。描画時に現視線方向で評価して RGB を得る。

---

# Use It — 実運用

```bash
pip install nerfstudio gsplat
ns-download-data example
ns-train splatfacto --data path/to/data
```

`splatfacto` は nerfstudio の 3DGS トレーナー。典型シーンで RTX 4090 で **10〜30 分**。

## 2026 年のエクスポート形式

| 形式 | 用途 |
|---|---|
| **`.ply`** | 生ガウシアン雲、移植性、最大ファイル |
| **`.splat`** | PlayCanvas / SuperSplat 量子化形式 |
| **glTF `KHR_gaussian_splatting`** | Khronos 標準、ビューア間移植可（2026 年 2 月 RC） |
| **OpenUSD `UsdVolParticleField3DGaussianSplat`** | USD ネイティブ、Omniverse / Vision Pro |

**4D / 動的シーン**には `4DGS`・`Deformable-3DGS` が同じ機構を時変平均・不透明度で拡張。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 3DGS | 不動産（Zillow）・eコマース・AR/VR コンテンツ |
| NeRF との同等性 | 体積レンダリング式の理解の核 |
| 球面調和関数 | 視線依存色、グラフィクス全般 |
| 微分可能ラスタライズ | 3D 再構成・微分可能シミュレーション |
| Densification / Pruning | 適応的モデル容量、Neural Architecture Search の精神的祖先 |
| 4D Gaussian Splatting | 体積映像、Apple Vision Pro 没入コンテンツ |
| glTF/USD 拡張 | ML が 3D ファイル形式の標準を変えた事例 |

---

# 演習

1. **(易)** 2D splat トレーナーを別の合成画像で実行。`num_splats ∈ [16, 64, 256]` で MSE vs ステップをプロット、**収穫逓減点を特定**。
2. **(中)** スカラー「視角」を介した次数 2 高調波で**ガウシアン別 RGB を視線依存に**。2 ターゲット画像のペアで訓練、両方を再構成できるか検証。
3. **(難)** `nerfstudio` を clone、手持ちシーン（机・植物・顔・部屋）の 20 枚キャプチャで `splatfacto` を訓練。**glTF `KHR_gaussian_splatting`** にエクスポートしビューア（Three.js GaussianSplats3D・SuperSplat・Babylon.js V9）で開く。訓練時間・ガウシアン数・レンダリング fps を報告。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 3DGS | 「ガウシアンスプラット」 | 数百万 3D ガウシアンによる明示的シーン表現、各ガウシアンに位置・回転・スケール・不透明度・SH 色 |
| 共分散 | 「ガウシアンの形」 | $\Sigma = R S S^T R^T$、向きと異方性スケール |
| アルファ合成 | 「前→後ブレンド」 | NeRF 体積レンダリングと同じ式、明示的疎集合上 |
| Densification | 「Clone と Split」 | 再構成が不足する領域で新ガウシアンを適応的追加 |
| Pruning | 「低不透明度削除」 | 訓練中ほぼ 0 になったガウシアンを削除 |
| 球面調和関数 | 「視線依存色」 | 球の Fourier 基底、色を視線方向の関数として格納 |
| Splatfacto | 「nerfstudio の 3DGS」 | 2026 年で 3DGS 訓練の最も容易な経路 |
| `KHR_gaussian_splatting` | 「glTF 標準」 | Khronos 2026 拡張、3DGS をビューア・エンジン間で移植可能に |

---

# さらに学ぶ

- Kerbl et al. (SIGGRAPH 2023): [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) — 原論文
- [gsplat（Meta/nerfstudio）](https://github.com/nerfstudio-project/gsplat) — 本番品質 CUDA ラスタライザ
- [nerfstudio Splatfacto](https://docs.nerf.studio/nerfology/methods/splat.html) — リファレンス訓練レシピ
- [Khronos KHR_gaussian_splatting 拡張](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md) — 2026 年の移植可能形式
- [OpenUSD 26.03 リリースノート](https://openusd.org/release/) — `UsdVolParticleField3DGaussianSplat` スキーマ
