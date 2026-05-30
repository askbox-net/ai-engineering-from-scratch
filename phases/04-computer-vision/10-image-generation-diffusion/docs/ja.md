---
title: "画像生成 — 拡散モデル"
subtitle: "拡散モデルはノイズ除去を学ぶ。少しだけノイズを除く訓練を行い、それを 1000 回逆向きに繰り返せば画像生成器になる"
author: "AI Engineering from Scratch — Phase 4 / Lesson 10"
lang: ja
---

# はじめに — 「描く」のではなく「ノイズを引く」

GAN はワンショット生成：ノイズを入れて画像が出る、forward 1 回。速いが訓練が困難。
**拡散モデルは反復生成**：純ノイズから始め、小さなステップでデノイズして画像が浮かび上がる。**遅いが訓練が容易**。

過去 5 年でこの「訓練容易性」が決定的でした——**小規模チームでも拡散モデルなら妥当なサンプルが出る**。GAN 訓練は何年もの失敗実験で身につける職人芸。

訓練安定性以外にも、拡散の反復構造は**現代の画像生成があらゆることを可能にする源**：

- テキスト条件付け
- inpainting
- 画像編集
- 超解像
- 制御可能なスタイル

**サンプリングループの各ステップは新しい制約を注入する場所**。これが Stable Diffusion・Imagen・DALL-E 3・Midjourney など、あなたが使うあらゆる制御可能画像モデルが拡散ベースである理由。

本レッスンは最小 **DDPM** を作る：前向きノイズ付加・逆向きデノイズ・訓練ループ。次レッスン（Stable Diffusion）で VAE・テキストエンコーダ・classifier-free guidance を含む本番システムへ。

ゴールは次の4つです。

- 前向きノイズ過程 $x_0 \to x_1 \to \cdots \to x_T$ を導出、$q(x_t | x_0)$ の閉形式
- 各ステップで加えたノイズを回帰する **DDPM 訓練目的関数**と、純ノイズから画像へ歩くサンプラを実装
- **時刻条件付き U-Net**（CPU で訓練可能なサイズ）を構築
- **DDPM と DDIM** サンプリングの違い

---

# 1. 前向きと逆向き — 1 枚で見る

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize,
  img/.style={draw, rounded corners=2pt, minimum height=12mm, minimum width=14mm, font=\scriptsize, align=center}
]
  % ===== 上段：前向きノイズ過程（左→右）=====
  \node[img, fill=green!20] (x0) at (0, 3) {$x_0$\\\tiny 真画像};
  \node[img, fill=green!15] (x1) at (2.5, 3) {$x_1$};
  \node[img, fill=yellow!20] (xt) at (5, 3) {$x_t$};
  \node[img, fill=orange!20] (xt1) at (7.5, 3) {$\cdots$};
  \node[img, fill=red!20]  (xT) at (10, 3) {$x_T$\\\tiny 純ノイズ};

  \draw[->, blue!70, thick] (x0) -- node[above, font=\tiny]{$+\varepsilon_1$} (x1);
  \draw[->, blue!70, thick] (x1) -- node[above, font=\tiny]{$+\varepsilon_2$} (xt);
  \draw[->, blue!70, thick] (xt) -- (xt1);
  \draw[->, blue!70, thick] (xt1) -- node[above, font=\tiny]{$+\varepsilon_T$} (xT);

  \node[font=\bfseries, blue!70!black, anchor=west] at (-3.5, 3) {Forward};
  \node[font=\tiny, gray, anchor=west] at (-3.5, 2.5) {ノイズ追加（固定）};

  % ===== 下段：逆向きデノイズ過程（右→左）=====
  \node[img, fill=red!20]   (rT) at (10, 0) {$x_T$\\\tiny 純ノイズ};
  \node[img, fill=orange!20](rt1) at (7.5, 0) {$\cdots$};
  \node[img, fill=yellow!20](rt) at (5, 0) {$x_t$};
  \node[img, fill=green!15] (r1) at (2.5, 0) {$x_1$};
  \node[img, fill=green!20] (r0) at (0, 0) {$x_0$\\\tiny サンプル};

  \draw[->, red!70, thick] (rT) -- (rt1);
  \draw[->, red!70, thick] (rt1) -- node[above, font=\tiny]{$-\hat{\varepsilon}_\theta$} (rt);
  \draw[->, red!70, thick] (rt) -- node[above, font=\tiny]{$-\hat{\varepsilon}_\theta$} (r1);
  \draw[->, red!70, thick] (r1) -- node[above, font=\tiny]{$-\hat{\varepsilon}_\theta$} (r0);

  \node[font=\bfseries, red!70!black, anchor=west] at (-3.5, 0) {Reverse};
  \node[font=\tiny, gray, anchor=west] at (-3.5, -0.5) {デノイズ（学習）};

  % ===== 中央：訓練の説明 =====
  \draw[gray!50, dashed] (-3.5, 1.5) -- (11, 1.5);

  \node[font=\bfseries, fill=yellow!30, draw=gray!50, rounded corners=2pt, inner sep=3pt]
    at (5, -1.7) {訓練の目的: $\hat{\varepsilon}_\theta(x_t, t) \approx \varepsilon$};

  % 凡例
  \node[font=\tiny, gray, align=center] at (5, -2.5)
    {青矢印：前向き $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon$（閉形式、1 ステップで $x_t$ にジャンプ）\\
     赤矢印：逆向き $\hat{\varepsilon}_\theta(x_t, t)$ を予測 → 1 ステップ戻す（U-Net で学習）};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **上段（前向き、青）**：真画像 $x_0$ から始めて少しずつガウスノイズを加え、$T$ ステップ後に純ノイズ $x_T$ に。**固定過程・学習不要**
- **下段（逆向き、赤）**：純ノイズから始めて学習済みネット $\hat{\varepsilon}_\theta$ が「このステップで加わったノイズ」を予測 → 引き算で 1 ステップ戻す。$T$ 回繰り返してサンプル $x_0$ を得る

---

# 2. 前向き過程の閉形式

各ステップは Markov 連鎖：

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\ \sqrt{1 - \beta_t}\, x_{t-1},\ \beta_t I\right)
$$

$\beta_t$ は小さな分散スケジュール、典型的に **$T = 1000$ で 0.0001 から 0.02 に線形**。

**鍵：閉形式ジャンプ**。$\alpha_t = 1 - \beta_t$、$\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$ とすると：

$$
q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\ \sqrt{\bar{\alpha}_t}\, x_0,\ (1 - \bar{\alpha}_t) I\right)
$$

等価に：

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)
$$

**この 1 式が拡散を実用化した**。訓練中は乱数 $t$ を 1 つ選び、$x_0$ から直接 $x_t$ をサンプル、1 ステップで訓練——Markov 連鎖をシミュレートする必要なし。

---

# 3. 訓練の目的関数

拡散モデルは **「$x_{t-1}$ を直接予測する」のではなく「step $t$ で加わったノイズ $\varepsilon$ を予測」**します。$x_{t-1}$ はそこから数学的に導出。

訓練ステップ：

1. 真画像 $x_0$ をサンプル
2. 時刻 $t$ を $[1, T]$ から一様サンプル
3. ノイズ $\varepsilon \sim \mathcal{N}(0, I)$ をサンプル
4. $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon$ を計算
5. ネット $\hat{\varepsilon}_\theta(x_t, t)$ で $\varepsilon$ を予測
6. **MSE 損失**：$\|\varepsilon - \hat{\varepsilon}_\theta(x_t, t)\|^2$ を最小化

それだけ。**敵対的ゲームなし、崩壊なし、振動なし**。

---

# 4. DDPM サンプラ

$x_T \sim \mathcal{N}(0, I)$ から始めて、1 ステップずつ逆向きに：

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\, \hat{\varepsilon}_\theta(x_t, t)\right) + \sqrt{\beta_t}\, z
$$

ここで $z \sim \mathcal{N}(0, I)$（$t > 1$ なら）、または $z = 0$（$t = 1$ なら）。
醜く見える係数は**ベイズの定理が与えるそのまま**——この特定のガウス前向き過程に対しては逆向き条件分布が解析的に求まる。

## なぜ 1000 ステップか

前向きスケジュールは「各ステップが微小なノイズを足し、逆ステップがほぼガウスになる」よう選ばれます。**少なすぎる → 逆ステップが非ガウスでネットが表現できない**。**多すぎる → サンプリング高コストで収穫減少**。$T = 1000$ + 線形スケジュールが DDPM デフォルト。

## DDIM — 20 倍速いサンプリング

**訓練は同じ**。サンプリングだけ変える。DDIM (Song ら 2020) は**決定的な逆過程**を定義し、再訓練なしで時刻ステップをスキップできる。**50 ステップ DDIM が 1000 ステップ DDPM とほぼ同品質**。本番系すべて DDIM か更に速い変種（DPM-Solver・Euler ancestral）。

---

# 5. 時刻条件付け

ネット $\hat{\varepsilon}_\theta(x_t, t)$ は**どの時刻のノイズを除いているか**を知る必要があります。現代の拡散モデルは Transformer の位置符号化と同じ**正弦波時刻埋め込み**で $t$ を注入：

$$
\text{t\_emb} = \text{sinusoidal}(t), \quad \text{feature\_map} \mathrel{+}= \text{MLP}(\text{t\_emb})
$$

各 U-Net レベルの特徴マップに加算。時刻条件付けなしでもネットは画像自体からノイズレベルを推測しようとしますが、**遥かにサンプル効率が悪い**。

---

# Build It — 実装

## ノイズスケジュール

```python
import torch

def linear_beta_schedule(T=1000, beta_start=1e-4, beta_end=2e-2):
    return torch.linspace(beta_start, beta_end, T)

def precompute_schedule(betas):
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "sqrt_alphas_cumprod":          torch.sqrt(alphas_cumprod),
        "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
        "sqrt_recip_alphas":             torch.sqrt(1.0 / alphas),
    }

schedule = precompute_schedule(linear_beta_schedule(T=1000))
```

事前計算、訓練・サンプリングではインデックスで取得。

## 前向き q_sample — 1 行

```python
def q_sample(x0, t, noise, schedule):
    sqrt_a       = schedule["sqrt_alphas_cumprod"][t].view(-1, 1, 1, 1)
    sqrt_one_m_a = schedule["sqrt_one_minus_alphas_cumprod"][t].view(-1, 1, 1, 1)
    return sqrt_a * x0 + sqrt_one_m_a * noise
```

閉形式ジャンプ。`t` はバッチごとに 1 つの時刻。

## 時刻条件付き Tiny U-Net

```python
import torch.nn as nn, torch.nn.functional as F, math

def timestep_embedding(t, dim=64):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)

class TinyUNet(nn.Module):
    def __init__(self, img_channels=3, base=32, t_dim=64):
        super().__init__()
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, base * 4), nn.SiLU(), nn.Linear(base * 4, base * 4),
        )
        self.t_dim = t_dim
        self.enc1 = nn.Conv2d(img_channels, base, 3, padding=1)
        self.enc2 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)
        self.mid  = nn.Conv2d(base * 2, base * 2, 3, padding=1)
        self.dec1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)
        self.dec2 = nn.Conv2d(base * 2, img_channels, 3, padding=1)
        self.time_proj = nn.Linear(base * 4, base * 2)

    def forward(self, x, t):
        t_emb = timestep_embedding(t, self.t_dim)
        t_emb = self.t_mlp(t_emb)
        t_proj = self.time_proj(t_emb)[:, :, None, None]

        h1 = F.silu(self.enc1(x))
        h2 = F.silu(self.enc2(h1)) + t_proj                             # ← 時刻注入
        h3 = F.silu(self.mid(h2))
        d1 = F.silu(self.dec1(h3))
        d2 = torch.cat([d1, h1], dim=1)                                  # ← skip 接続
        return self.dec2(d2)
```

2 階層の U-Net、ボトルネックに時刻条件を注入。実画像にはこれを深く幅広くする。

## 訓練ループ

```python
def train_step(model, x0, schedule, optimizer, device, T=1000):
    model.train()
    x0 = x0.to(device)
    t  = torch.randint(0, T, (x0.size(0),), device=device)
    noise = torch.randn_like(x0)
    x_t = q_sample(x0, t, noise, schedule)
    pred = model(x_t, t)
    loss = F.mse_loss(pred, noise)                                       # ← それだけ
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

**敵対ゲームなし、特殊損失なし、MSE 1 呼び出し**。

## DDPM サンプラ — 1000 forward パス

```python
@torch.no_grad()
def sample(model, schedule, shape, T=1000, device="cpu"):
    model.eval()
    x = torch.randn(shape, device=device)
    betas              = schedule["betas"].to(device)
    sqrt_one_minus_a   = schedule["sqrt_one_minus_alphas_cumprod"].to(device)
    sqrt_recip_alphas  = schedule["sqrt_recip_alphas"].to(device)

    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t, dtype=torch.long, device=device)
        eps = model(x, t_batch)
        coef = betas[t] / sqrt_one_minus_a[t]
        mean = sqrt_recip_alphas[t] * (x - coef * eps)
        if t > 0:
            x = mean + torch.sqrt(betas[t]) * torch.randn_like(x)
        else:
            x = mean
    return x
```

実コードではこれを **DDIM 50 ステップ**サンプラで置き換えるのが普通。

## DDIM サンプラ — 決定的、~20 倍速い

```python
@torch.no_grad()
def sample_ddim(model, schedule, shape, steps=50, T=1000, device="cpu", eta=0.0):
    model.eval()
    x = torch.randn(shape, device=device)
    alphas_cumprod = schedule["alphas_cumprod"].to(device)

    ts = torch.linspace(T - 1, 0, steps + 1).long()
    for i in range(steps):
        t, t_prev = ts[i], ts[i + 1]
        t_batch = torch.full((shape[0],), t, dtype=torch.long, device=device)
        eps = model(x, t_batch)
        a_t    = alphas_cumprod[t]
        a_prev = alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
        x0_pred = (x - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        sigma = eta * torch.sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev))
        dir_xt = torch.sqrt(1 - a_prev - sigma ** 2) * eps
        noise = sigma * torch.randn_like(x) if eta > 0 else 0
        x = torch.sqrt(a_prev) * x0_pred + dir_xt + noise
    return x
```

`eta=0` で**完全決定的**（同じノイズ入力 → 同じ出力）、`eta=1` で DDPM 復元。

---

# Use It — diffusers

本番では **`diffusers`** が標準：

```python
from diffusers import DDPMScheduler, UNet2DModel

unet = UNet2DModel(sample_size=32, in_channels=3, out_channels=3, layers_per_block=2)
scheduler = DDPMScheduler(num_train_timesteps=1000)
```

すべてのサンプラ（DDPM・DDIM・DPM-Solver・Euler・Heun）、設定可能 U-Net、text-to-image/image-to-image パイプライン、LoRA fine-tune ヘルパー込み。

研究には **`k-diffusion`**（Katherine Crowson）が最も忠実な参考実装で、最良のサンプリングバリアントを揃えている。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| DDPM 訓練 | Stable Diffusion・DALL-E 3・Imagen 全部 |
| DDIM サンプリング | 全本番拡散モデルの基礎 |
| 時刻条件付け U-Net | 画像・動画・音声の拡散モデル全般 |
| 閉形式前向きジャンプ | 拡散を実用化した数学 |
| Flow Matching | 拡散の現代的後継、Stable Diffusion 3 が採用 |
| Score-based モデル | 拡散と等価な定式化、SDE 視点 |
| ControlNet・LoRA | 拡散モデルの制御・微調整、サンプルループにフック |

---

# 演習

1. **(易)** 前向き過程を可視化：1 枚の画像に対し $t \in [0, 100, 250, 500, 750, 1000]$ で $x_t$ をプロット。$x_{1000}$ が純ガウスノイズに見えることを確認。
2. **(中)** TinyUNet を合成円データセットで 20 エポック訓練、16 個の円をサンプル。**DDPM (1000 ステップ) vs DDIM (50 ステップ)** を同じノイズシードで比較。
3. **(難)** **Cosine ノイズスケジュール**（Nichol & Dhariwal 2021）：$\bar{\alpha}_t = \cos^2((t/T + s)/(1+s) \cdot \pi/2)$ を実装。同モデルで linear と cosine スケジュールを訓練、**低ステップ数で cosine が優れる**ことを示せ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 前向き過程 | 「時間とともにノイズ追加」 | $T$ ステップで画像をガウスノイズに腐敗させる固定 Markov 連鎖 |
| 逆向き過程 | 「ステップごとにデノイズ」 | ノイズから画像へ戻る学習分布 |
| Epsilon 予測 | 「ノイズを予測」 | 訓練ターゲット：$\hat{\varepsilon}_\theta(x_t, t)$ が step $t$ で加えたノイズを予測 |
| ベータスケジュール | 「ノイズ量」 | step ごとに加わる小さな分散の列 |
| $\bar{\alpha}_t$ | 「累積保持係数」 | $\prod_s (1-\beta_s)$、大きな $t$ ほど信号残りが少ない |
| DDPM サンプラ | 「祖先サンプリング、確率的」 | 各 $x_{t-1}$ を条件付きガウスからサンプル、1000 ステップ |
| DDIM サンプラ | 「決定的、高速」 | サンプリングを決定論的 ODE として書き直し、20〜100 ステップで同等品質 |
| 時刻条件付け | 「どの $t$ かを伝える」 | 正弦波 $t$ 埋め込みを U-Net に注入、ノイズレベルを認識させる |

---

# さらに学ぶ

- Ho et al. (2020): [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — 拡散を実用化し FID で GAN を破った論文
- Nichol & Dhariwal (2021): [Improved DDPM](https://arxiv.org/abs/2102.09672) — Cosine スケジュールと v-parameterization
- Song, Meng, Ermon (2020): [DDIM](https://arxiv.org/abs/2010.02502) — 実時間推論を可能にした決定的サンプラ
- Karras et al. (2022): [Elucidating the Design Space of Diffusion](https://arxiv.org/abs/2206.00364) — 全拡散設計選択の統一的見方、現代の最良参考
