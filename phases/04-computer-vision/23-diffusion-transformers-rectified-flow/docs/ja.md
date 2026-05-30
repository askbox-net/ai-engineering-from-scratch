---
title: "Diffusion Transformer と Rectified Flow"
subtitle: "U-Net は拡散の秘密ではない。Transformer に置き換え、ノイズスケジュールを直線フローに変えれば、SD3・FLUX・全 2026 text-to-image モデルが現れる"
author: "AI Engineering from Scratch — Phase 4 / Lesson 23"
lang: ja
---

# はじめに — U-Net 時代の終わり

Lesson 10 で **U-Net デノイザの DDPM** を作りました。2020〜2023 年はこのレシピが支配的：U-Net + beta スケジュール + ノイズ予測損失。Stable Diffusion 1.5 / 2.1・DALL-E 2 を生んだ。

**2026 年の SOTA text-to-image モデルは全てこれを脱却**しました。SD3・FLUX・SD4・Z-Image・Qwen-Image・Hunyuan-Image——**どれも U-Net を使わない**。**Diffusion Transformer (DiT)** を使う。SD3 と FLUX は DDPM ノイズスケジュールも **rectified flow** に置き換え、ノイズからデータへの経路を直線化、**1〜4 ステップ推論**を consistency / 蒸留版で可能にした。

この移行が**生成画像が制御可能・プロンプト正確（SD3/SD4 がテキスト描画を解決）・本番速度**になった理由。**DiT + rectified flow** を理解することが、2026 年生成画像スタックを理解すること。

ゴールは次の4つです。

- U-Net DDPM（Lesson 10）→ DiT → MMDiT（SD3）→ Double/Single-Stream DiT（FLUX）の進化
- **Rectified flow**：なぜノイズ-データ間の直線軌道で 1000 ステップが 20 ステップに減るか
- 100 行未満で**Tiny DiT ブロック**と**rectified flow 訓練ループ**を実装
- モデル変種（SD3・FLUX.1-dev・FLUX.1-schnell・Z-Image・Qwen-Image）をアーキ・パラメータ数・ライセンスで区別

---

# 1. なぜ Rectified Flow が速いか

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % ===== DDPM: 曲がった軌道 =====
  \node[font=\bfseries, red!70!black] at (-3.5, 4.5) {DDPM（曲線軌道）};
  \node[font=\tiny, gray] at (-3.5, 4.0) {1000 ステップが必要};

  % 軸
  \draw[->, gray!60] (-6, 0) -- (-1, 0) node[right]{$t$};
  \node[font=\tiny] at (-6, -0.4) {$t=0$ データ};
  \node[font=\tiny] at (-1, -0.4) {$t=1$ ノイズ};

  % データ点（左、緑）
  \fill[green!60!black] (-6, 1.5) circle (4pt);
  \node[font=\tiny, anchor=east] at (-6.1, 1.5) {$x_0$};

  % ノイズ点（右、赤）
  \fill[red!70] (-1, 2.5) circle (4pt);
  \node[font=\tiny, anchor=west] at (-0.9, 2.5) {$\varepsilon$};

  % 曲がった軌道
  \draw[red!70, very thick] (-6, 1.5)
    .. controls (-5, 0.5) and (-4, 2.8) ..
    (-3.5, 1.3)
    .. controls (-3, 0.7) and (-2.3, 3.0) ..
    (-1, 2.5);

  % 多数のサンプル点（小さい赤丸）
  \foreach \p in {(-5.5, 0.9), (-5, 0.6), (-4.5, 1.3), (-4, 2.5), (-3.7, 1.6),
                  (-3, 1.0), (-2.5, 1.8), (-2, 2.7), (-1.5, 2.6)} {
    \fill[red!50] \p circle (2pt);
  }
  \node[font=\tiny, red!70!black, align=center] at (-3.5, -1.0)
    {SDE の確率的軌道\\1000 ステップで積分};

  % ===== Rectified Flow: 直線軌道 =====
  \node[font=\bfseries, blue!70!black] at (3.5, 4.5) {Rectified Flow（直線軌道）};
  \node[font=\tiny, gray] at (3.5, 4.0) {20 ステップで十分};

  % 軸
  \draw[->, gray!60] (1, 0) -- (6, 0) node[right]{$t$};
  \node[font=\tiny] at (1, -0.4) {$t=0$ データ};
  \node[font=\tiny] at (6, -0.4) {$t=1$ ノイズ};

  % データ点
  \fill[green!60!black] (1, 1.5) circle (4pt);
  \node[font=\tiny, anchor=east] at (0.9, 1.5) {$x_0$};

  % ノイズ点
  \fill[red!70] (6, 2.5) circle (4pt);
  \node[font=\tiny, anchor=west] at (6.1, 2.5) {$\varepsilon$};

  % 直線軌道
  \draw[blue!70, very thick] (1, 1.5) -- (6, 2.5);

  % 少数のサンプル点（青、直線上）
  \foreach \p in {(2, 1.7), (3, 1.9), (4, 2.1), (5, 2.3)} {
    \fill[blue!70] \p circle (2.5pt);
  }
  \node[font=\tiny, blue!70!black, align=center] at (3.5, -1.0)
    {ODE の決定的軌道\\$x_t = (1-t) x_0 + t \varepsilon$};

  % 中央比較
  \node[font=\small, align=center, fill=yellow!20, draw=gray!50, rounded corners=2pt, inner sep=4pt]
    at (0, -3)
    {訓練目標: ネットは\textbf{速度 $v_\theta(x_t, t) = \varepsilon - x_0$} を予測 \\
     推論: 逆向きに $\dot{x} = -v_\theta$ を Euler 法で積分};

  % 矢印（DDPM → RF）
  \draw[->, gray!50, very thick, dashed] (-1.5, 2.0) to[bend left=10]
    node[above, font=\tiny, midway]{直線化} (1.5, 2.0);
\end{tikzpicture}
\end{center}
```

**読み方**：

- **左（赤、DDPM）**：データ $x_0$ からノイズ $\varepsilon$ への**曲がった確率軌道**。確率微分方程式（SDE）で、**1000 ステップの積分が必要**
- **右（青、Rectified Flow）**：データからノイズへの**直線補間**：$x_t = (1-t) x_0 + t \varepsilon$。常微分方程式（ODE）で、**20 ステップで十分**

**鍵**：Rectified flow は経路をまっすぐにする。直線なら少数のステップで正確に進める——だから推論が **30〜50 倍速くなる**。

---

# 2. U-Net から Transformer への進化

| 世代 | モデル | アーキテクチャ |
|---|---|---|
| 2020 | DDPM U-Net | Conv encoder → bottleneck → Conv decoder |
| 2023 | **DiT** (Peebles & Xie) | Patch embed → Transformer ブロック → unpatchify、AdaLN 条件付け |
| 2024 | **MMDiT** (SD3) | テキストと画像の **2 ストリーム + 共有 attention** |
| 2024 | **FLUX** | 前半 N ブロック double-stream、後半 single-stream（concat + 共有重み） |
| 2025 | **Z-Image** | 6B の単一ストリーム DiT、「スケールが全て」へのアンチテーゼ |

---

# 3. Rectified Flow の数学

**直線補間**：

$$
x_t = (1 - t) \cdot x_0 + t \cdot \varepsilon, \quad t \in [0, 1]
$$

ネットは**速度**を予測：

$$
v_\theta(x_t, t) = \varepsilon - x_0 = \dot{x}_t
$$

——これは**直線経路に沿った forward 方向**（データからノイズへ）。サンプリングではこの速度を**逆向きに積分**してノイズからデータへ進む。

**SD3 はこれを "Rectified Flow Matching" と呼ぶ**。FLUX・Z-Image・ほとんどの 2026 モデルが同じ目的関数を使う。

| 体制 | ステップ数 |
|---|---|
| DDPM | 1000 |
| DDIM | 50+ |
| Rectified Flow + Euler | 20〜30（決定的） |
| 蒸留版（schnell / turbo / LCM） | **1〜4** |

---

# 4. AdaLN 条件付け

DiT は時刻とクラス/テキストを **adaptive layer norm** で条件付け：

```
cond → MLP → (scale, shift, gate)
y = norm(x) * (1 + scale) + shift, 残差加算は * gate
```

U-Net の FiLM 風変調よりずっとクリーン。**全現代 DiT のデフォルト**。

---

# 5. SD3 と FLUX のテキストエンコーダ

| モデル | テキストエンコーダ |
|---|---|
| **SD3** | 3 つ：CLIP × 2 + **T5-XXL**。埋め込みを concat して画像ストリームへ |
| **FLUX** | CLIP-L + T5-XXL |
| **Qwen-Image / Z-Image** | ベース LLM と整合した独自エンコーダ |

**T5-XXL 単独で 47 億パラメータ**——SD3/FLUX がプロンプトを SD1.5 より遥かによく理解する大きな理由。

---

# 6. Classifier-Free Guidance は健在

Rectified flow はサンプラーを変えるが条件付けは変えない。**CFG**（訓練時に 10% でテキストを drop、推論時に条件付き・非条件付きを混合）は rectified flow でも**完全に同じ**に動く。

2026 年モデルは **guidance scale 3.5〜5** が標準——SD1.5 の 7.5 より低い。Rectified flow がデフォルトでプロンプトに密着するから。

---

# 7. Consistency / Turbo / Schnell / LCM

**同じアイデアの 4 つの名前**：遅い多段モデルを高速少段モデルへ**蒸留**：

| 名前 | 内容 |
|---|---|
| **LCM**（Latent Consistency Model） | 任意の中間 $x_t$ から最終 $x_0$ を 1 ステップで予測する学生を訓練 |
| **SDXL Turbo / FLUX schnell** | 敵対的拡散蒸留で 1〜4 ステップモデル |
| **SD Turbo** | OpenAI 型 Consistency Models を latent 拡散に適応 |

新モデルの本番配信は**「完全品質」と「turbo/schnell」の両方**を提供。**Schnell**（独語で「速い」、Black Forest Labs の規約）は 1〜4 ステップで実時間パイプラインに収まる。

---

# 8. 2026 年のモデル一覧

| モデル | サイズ | アーキ | ライセンス |
|---|---|---|---|
| Stable Diffusion 3 Medium | 2B | MMDiT | SAI Community |
| Stable Diffusion 3.5 Large | 8B | MMDiT | SAI Community |
| **FLUX.1-dev** | 12B | Double + Single Stream DiT | non-commercial |
| **FLUX.1-schnell** | 12B | 同上の蒸留版 | Apache 2.0 |
| FLUX.2 | — | FLUX.1 反復改良 | 混合 |
| **Z-Image** | 6B | S3-DiT（Scalable Single-Stream） | 寛容 |
| Qwen-Image | ~20B | DiT + Qwen テキストタワー | Apache 2.0 |
| Hunyuan-Image-3.0 | ~80B | DiT | 研究用 |
| SD4 Turbo | 3B | DiT + 蒸留 | SAI Commercial |

**FLUX.1-schnell が 2026 年オープンソースデフォルト**。**Z-Image** が効率リーダー。**FLUX.2 と SD4** が品質先端。

---

# Build It — Tiny DiT を 100 行で

## AdaLN ブロック（Zero-Init）

```python
import torch, torch.nn as nn

class AdaLNZero(nn.Module):
    """LayerNorm + 学習可能 (scale, shift, gate)、ゼロ初期化で恒等写像から開始"""
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Linear(cond_dim, dim * 3)
        nn.init.zeros_(self.mlp.weight)                                  # ← ゼロ初期化
        nn.init.zeros_(self.mlp.bias)

    def forward(self, x, cond):
        scale, shift, gate = self.mlp(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return h, gate.unsqueeze(1)

class DiTBlock(nn.Module):
    def __init__(self, dim=192, heads=3, mlp_ratio=4, cond_dim=192):
        super().__init__()
        self.adaln1 = AdaLNZero(dim, cond_dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.adaln2 = AdaLNZero(dim, cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x, cond):
        h, gate1 = self.adaln1(x, cond)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate1 * a                                                # gated residual
        h, gate2 = self.adaln2(x, cond)
        x = x + gate2 * self.mlp(h)
        return x
```

**`AdaLNZero` がゼロ初期化で開始**——MLP 重みが 0 なので最初は恒等写像。訓練が層を恒等から離していく。**深い DiT を劇的に安定化**。

## Tiny DiT

```python
import math

def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)

class TinyDiT(nn.Module):
    def __init__(self, image_size=16, patch_size=2, in_channels=3, dim=96, depth=4, heads=3):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.pos = nn.Parameter(torch.zeros(1, self.num_patches, dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(dim, dim*2), nn.SiLU(), nn.Linear(dim*2, dim),
        )
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, cond_dim=dim) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.head = nn.Linear(dim, patch_size * patch_size * in_channels)

    def forward(self, x, t):
        n = x.size(0)
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        t_emb = self.time_mlp(timestep_embedding(t, self.pos.size(-1)))
        for blk in self.blocks: x = blk(x, t_emb)
        x = self.head(self.norm_out(x))
        return self._unpatchify(x, n)

    def _unpatchify(self, x, n):
        p = self.patch_size
        h = w = int(self.num_patches ** 0.5)
        return x.view(n, h, w, p, p, -1).permute(0, 5, 1, 3, 2, 4).reshape(n, -1, h*p, w*p)
```

## Rectified Flow 訓練

```python
import torch.nn.functional as F

def rectified_flow_train_step(model, x0, optimizer, device):
    model.train()
    x0 = x0.to(device)
    n = x0.size(0)
    t = torch.rand(n, device=device)                                     # uniform [0, 1]
    epsilon = torch.randn_like(x0)
    x_t = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * epsilon

    target_velocity = epsilon - x0                                       # ← rectified flow target
    pred_velocity = model(x_t, t)

    loss = F.mse_loss(pred_velocity, target_velocity)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

**DDPM のノイズ予測損失と構造同じ、ターゲットだけ違う**：ノイズ $\varepsilon$ ではなく**速度 $\varepsilon - x_0$**。

## Euler サンプラ — 20 ステップ

```python
@torch.no_grad()
def rectified_flow_sample(model, shape, steps=20, device="cpu"):
    model.eval()
    x = torch.randn(shape, device=device)
    dt = 1.0 / steps
    t = torch.ones(shape[0], device=device)
    for _ in range(steps):
        v = model(x, t)
        x = x - dt * v                                                   # ← 逆向き積分
        t = t - dt
    return x
```

**20 ステップで 1000 ステップ DDPM 相当**。

---

# Use It — diffusers で FLUX

```python
from diffusers import FluxPipeline
import torch

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16,
).to("cuda")

out = pipe(
    prompt="a golden retriever surfing a tsunami, hyperrealistic, studio lighting",
    guidance_scale=0.0,                                                  # schnell は CFG なしで訓練
    num_inference_steps=4,                                               # ← 4 ステップ
    max_sequence_length=256,
).images[0]
out.save("surf.png")
```

**3 行・4 ステップ**で FLUX.1-schnell。`black-forest-labs/FLUX.1-dev` に切替で 20〜30 ステップの高品質。

## SD3 も同じ流れ

```python
from diffusers import StableDiffusion3Pipeline

pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.bfloat16,
).to("cuda")
out = pipe(prompt, guidance_scale=3.5, num_inference_steps=28).images[0]
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| DiT | SD3・FLUX・Sora（動画）・Genie（ゲーム生成）|
| AdaLN-Zero | 全現代 DiT、訓練安定性の鍵 |
| Rectified Flow | SD3・FLUX・Z-Image・全 2026 SOTA |
| Schnell/Turbo/LCM | 実時間生成、モバイル AI、Apple Vision Pro |
| MMDiT デュアルストリーム | テキスト + 画像のマルチモーダル基盤 |
| T5-XXL テキスト Encoder | 細密なプロンプト追従、文書描画 |
| Euler サンプラ | ODE 解法、Flow Matching の標準 |

---

# 演習

1. **(易)** 合成 blob データセットで TinyDiT を 500 ステップ訓練。**Euler 10/20/50 ステップ**で生成サンプルを比較。
2. **(中)** クラス埋め込みを時刻埋め込みに concat して**テキスト条件付け**を追加（色別の 10 blob クラス）。クラス 0/5/9 でサンプリングして色が一致するか検証。
3. **(難)** 同サイズネットで rectified-flow 版と DDPM 版を同データ・同ステップ数で訓練、**Fréchet 距離（FID プロキシ）**を生成サンプル間で計算。どちらが速く収束するか報告。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| DiT | 「Diffusion Transformer」 | U-Net を置換した Transformer デノイザ、パッチ化された潜在に作用 |
| AdaLN | 「Adaptive LayerNorm」 | 時刻 / テキスト条件付けを LayerNorm 後の学習可能 scale・shift・gate で実現 |
| MMDiT | 「マルチモーダル DiT (SD3)」 | テキストと画像トークンの別重みストリーム + 共有 self-attention |
| Single/Double-stream | 「FLUX のトリック」 | 前半 N ブロック double（モダリティ別重み）、後半 single（concat + 共有重み） |
| Rectified flow | 「ノイズ-データ直線」 | データとノイズの直線補間、ネットは速度予測、推論 ODE ステップ激減 |
| 速度ターゲット | 「$\varepsilon - x_0$」 | Rectified flow の回帰目標、クリーンデータからノイズへの方向 |
| CFG | 「classifier-free guidance」 | 条件付き・非条件付き予測の混合、rectified flow でも引き続き使用 |
| Schnell / Turbo / LCM | 「1〜4 ステップ蒸留」 | 完全品質モデルから蒸留した少段モデル、本番実時間 |

---

# さらに学ぶ

- Peebles & Xie (2023): [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748) — DiT 論文
- Esser et al. (2024): [SD3 / Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206) — MMDiT と rectified flow を大規模に
- [FLUX.1 モデルカード](https://huggingface.co/black-forest-labs/FLUX.1-dev) — Double + Single-stream の詳細
- [Z-Image: Efficient Image Generation Foundation Model](https://arxiv.org/html/2511.22699v1) — 6B 単一ストリーム DiT
- Karras et al. (2022): [Elucidating the Design Space of Diffusion](https://arxiv.org/abs/2206.00364) — 設計トレードオフの参考
- Luo et al. (2023): [Latent Consistency Models](https://arxiv.org/abs/2310.04378) — LCM-LoRA で 4 ステップ推論
