---
title: "画像生成 — GAN"
subtitle: "GAN は固定ゲームの中で対戦する 2 つのニューラルネット。1 つが描き、1 つが批判する。一緒に上達して、絵が批評家を欺くまで"
author: "AI Engineering from Scratch — Phase 4 / Lesson 09"
lang: ja
---

# はじめに — 「描く」と「見抜く」の 2 ネット対戦

分類は「画像 → ラベル」の写像を学びます。**生成はその逆問題**：同じ分布から来たように見える新しい画像をサンプル。「正しい出力」と diff を取ることはできず、**模倣すべき分布があるだけ**です。

標準的損失（MSE・cross-entropy）は「このサンプルは真の分布から来たか」を測れません。ピクセル単位誤差を最小化すれば、**ぼやけた平均画像**が出るだけで、リアルなサンプルにならない。
**ブレイクスルーは「損失を学習する」こと**——2 つ目のネットを真/偽判定器として訓練し、その判断で生成器を押し出す。

GAN（Goodfellow ら 2014）はその枠組みを定義しました。2018 年には **StyleGAN が写真と区別できない 1024×1024 の顔**を生成。その後品質と制御性で拡散モデルが王座を奪いましたが、**拡散を実用化したトリック**（正規化選択、潜在空間、特徴損失）は**最初に GAN で理解された**ものばかりです。

ゴールは次の4つです。

- Generator と Discriminator のミニマックスゲームと、均衡が $p_{\text{model}} = p_{\text{data}}$ に対応する理由
- **DCGAN** を PyTorch で 60 行以下で実装し、32×32 合成画像を生成
- 3 つの安定化トリック：**Non-saturating loss・Spectral Norm・TTUR**
- 訓練曲線を読み、**健全な収束 / Mode Collapse / 振動 / D 完勝**を区別する

---

# 1. ゲームの構造

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize,
  net/.style={draw, rounded corners=2pt, minimum height=10mm, minimum width=24mm, font=\scriptsize\bfseries, align=center},
  data/.style={draw, rounded corners=1pt, minimum height=8mm, minimum width=20mm, font=\scriptsize, align=center},
  ar/.style={->, thick}
]
  % ノイズ z
  \node[data, fill=gray!15] (z) at (-5, 2) {$z \sim \mathcal{N}(0, I)$\\\tiny ノイズ};

  % Generator
  \node[net, fill=blue!20] (G) at (-1, 2) {Generator $G$\\\tiny 転置 Conv};

  % 偽画像
  \node[data, fill=blue!10] (fake) at (3.0, 2) {偽画像\\$G(z)$};

  % 真画像
  \node[data, fill=green!15] (real) at (3.0, -1) {真画像\\$x$};

  % Discriminator
  \node[net, fill=orange!20] (D) at (7.5, 0.5) {Discriminator $D$\\\tiny Conv 分類器};

  % 出力
  \node[data, fill=yellow!30] (out) at (12, 0.5) {$P(\text{real})$};

  % 矢印（forward）
  \draw[ar] (z) -- (G);
  \draw[ar] (G) -- (fake);
  \draw[ar, blue!70] (fake) -- (D);
  \draw[ar, green!50!black] (real) -- (D);
  \draw[ar] (D) -- (out);

  % G の損失（赤、D の判定が G に戻る）
  \draw[ar, red!70, dashed] (out.south) to[bend right=30]
    node[below, font=\tiny, sloped, near end]{$\mathcal{L}_G = -\log D(G(z))$} (G.south);

  % D の損失（青、D 自身を訓練）
  \draw[ar, blue!70, dashed] (out.north) to[bend left=20]
    node[above, font=\tiny, sloped]{$\mathcal{L}_D = -\log D(x) - \log(1 - D(G(z)))$} (D.north);

  % 凡例とゲームの説明
  \node[font=\tiny, gray, align=center] at (3, -3.0)
    {\textbf{G の目標}：$D(G(z)) \to 1$（D を騙す）\quad
     \textbf{D の目標}：$D(x) \to 1$、$D(G(z)) \to 0$（見抜く）\\
     均衡：$p_G = p_{\text{data}}$、$D \equiv 0.5$、JS ダイバージェンス $= 0$};

  % minimax
  \node[font=\scriptsize, align=center, fill=white, draw=gray!50, rounded corners=2pt, inner sep=3pt]
    at (3, 4.5)
    {$\displaystyle \min_G \max_D \; \mathbb{E}_x[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]$};
\end{tikzpicture}
\end{center}
```

**読み方**：

- 左：ノイズ $z$ から **Generator $G$**（青、転置 Conv）が偽画像を生成
- 右上：**Discriminator $D$**（橙、Conv 分類器）が偽画像と真画像（緑）の両方を見て、real 確率 $P(\text{real})$ を出力
- **赤い破線**：D の出力が G に戻り「$D(G(z))$ を上げよ」と G を訓練
- **青い破線**：D 自身は「$D(x) \to 1$、$D(G(z)) \to 0$」で訓練

数式形式：

$$
\min_G \max_D \; \mathbb{E}_x[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]
$$

Goodfellow は**均衡点で $p_G = p_{\text{data}}$**、D はどこでも 0.5、生成分布と真分布の Jensen-Shannon ダイバージェンスがゼロになることを証明しました。**そこへ到達するのが難しい**だけ。

---

# 2. Non-Saturating Loss — 数値安定版

上の式は数値的に不安定。訓練初期 `D(G(z))` はほぼ 0 で、`log(1 - D(G(z)))` の G に関する勾配が消える。

**修正**：G の損失を反転：

$$
\mathcal{L}_D = -\mathbb{E}_x[\log D(x)] - \mathbb{E}_z[\log(1 - D(G(z)))]
$$
$$
\mathcal{L}_G = -\mathbb{E}_z[\log D(G(z))] \quad \text{(non-saturating)}
$$

`D(G(z))` がほぼ 0 のとき、G の損失は大きく勾配は有用。**現代の GAN はすべてこの版で訓練**します。

---

# 3. DCGAN — 5 つのアーキテクチャ規則

Radford・Metz・Chintala (2015) が、何年もの失敗を蒸留した安定化規則：

1. **Pooling を strided Conv に置き換え**（両ネット）
2. **BatchNorm を両ネットに**（ただし G の出力と D の入力は除く）
3. **深いアーキテクチャでは全結合層を除去**
4. **G の活性化は ReLU、出力のみ tanh**（$[-1, 1]$ 範囲）
5. **D の活性化は LeakyReLU**（負の傾き 0.2）

StyleGAN・BigGAN・GigaGAN——**現代の Conv 系 GAN はすべてこの規則から始まり**、1 つずつ部品を置き換えます。

---

# 4. 失敗モードとその兆候

| 失敗 | 兆候 | 修正 |
|---|---|---|
| **Mode Collapse** | G が狭い種類しか出さない、サンプル多様性激減、D 損失が低く G 損失が振動 | minibatch discrimination、**Spectral Norm**、ラベル条件付け |
| **D 完勝（勾配消失）** | D の精度が ~100%、G 損失が巨大で動かない | D を小さく、D の lr を下げる、真ラベルにラベルスムージング |
| **振動** | 両損失が大きく揺れて下降せず、永遠に行ったり来たり | **TTUR**（D を G の 2〜4 倍速で学習）、Wasserstein 損失に切替 |

---

# 5. 評価

GAN には ground truth がないので、どう評価するか：

- **サンプル目視**：毎エポック終わりに 64 サンプルを並べて見る——**必須**
- **FID（Fréchet Inception Distance）**：Inception-v3 特徴空間での真/生成の分布距離。**低いほど良い**。コミュニティ標準
- **Inception Score**：古い、脆い。FID を使う
- **Precision / Recall**：質（precision）と多様性（recall）を別々に。FID 単独より情報量多い

小規模合成データならサンプル目視で十分。

---

# Build It — DCGAN を 60 行で

## Generator — 4 つの転置 Conv

```python
import torch, torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim=64, img_channels=3, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, feat*4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feat*4), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat*4, feat*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feat*2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat*2, feat,   4, 2, 1, bias=False),
            nn.BatchNorm2d(feat),   nn.ReLU(inplace=True),
            nn.ConvTranspose2d(feat, img_channels, 4, 2, 1, bias=False),
            nn.Tanh(),                                                  # 出力 [-1, 1]
        )
    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))
```

各転置 Conv が `(kernel=4, stride=2, padding=1)` で空間サイズを綺麗に倍に。

## Discriminator — 4 つの strided Conv

```python
class Discriminator(nn.Module):
    def __init__(self, img_channels=3, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, feat, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat, feat*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feat*2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat*2, feat*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feat*4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feat*4, 1, 4, 1, 0),                              # 1×1 出力
        )
    def forward(self, x):
        return self.net(x).view(-1)                                     # スカラー logit
```

最後の Conv が 4×4 特徴マップを 1×1 に。**sigmoid は損失計算時に適用**（`BCEWithLogitsLoss`）。

## 訓練ステップ — D を 1 回 → G を 1 回

```python
import torch.nn.functional as F

def train_step(G, D, real, z, opt_g, opt_d, device):
    real = real.to(device)

    # ===== D を更新 =====
    opt_d.zero_grad()
    d_real = D(real)
    d_fake = D(G(z).detach())                                           # ← G に勾配を流さない（重要）
    loss_d = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
            + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
    loss_d.backward()
    opt_d.step()

    # ===== G を更新 =====
    opt_g.zero_grad()
    d_fake = D(G(z))
    loss_g = F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
    loss_g.backward()
    opt_g.step()

    return loss_d.item(), loss_g.item()
```

**`G(z).detach()` を D ステップで忘れる**のが初心者の典型バグ——D を更新するときに G にも勾配が流れて G が壊れる。

## 訓練ループと Adam 設定

```python
opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
```

**`Adam(lr=2e-4, betas=(0.5, 0.999))` が DCGAN の定番**——`beta1=0.5` でモメンタムを弱め、対戦ゲームを安定化しすぎないように。

## サンプリング

```python
@torch.no_grad()
def sample(G, n=16, z_dim=64, device="cpu"):
    G.eval()                                                            # ← BN running stats を使う
    z = torch.randn(n, z_dim, device=device)
    imgs = G(z)
    return ((imgs + 1) / 2).clamp(0, 1)                                 # [-1, 1] → [0, 1]
```

サンプル前に必ず `eval()`。BN が batch stats でなく running stats を使うため。

## Spectral Norm — 最も簡単な安定化アップグレード

```python
from torch.nn.utils import spectral_norm

def build_sn_discriminator(img_channels=3, feat=64):
    return nn.Sequential(
        spectral_norm(nn.Conv2d(img_channels, feat, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat, feat*2, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat*2, feat*4, 4, 2, 1)),
        nn.LeakyReLU(0.2, inplace=True),
        spectral_norm(nn.Conv2d(feat*4, 1, 4, 1, 0)),
    )
```

各 Conv 層の重みを **スペクトルノルム = 1** に正規化、D が 1-Lipschitz に。**「D 完勝」失敗のほぼ全てを修正**。BN 不要、TTUR 不要。

---

# Use It — 本番ライブラリ

- **`torch_fidelity`**：FID / IS を独自評価コードなしで計算
- **`StudioGAN`**：DCGAN・WGAN-GP・SN-GAN・StyleGAN・BigGAN のテスト済み実装

**2026 年の選び方**：

- **GAN が依然優位**：実時間生成（< 10 ms 遅延）、スタイル転送、画像変換（Pix2Pix・CycleGAN）の精密制御
- **拡散が優位**：写実性、テキスト条件付け、編集性

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Generator + Discriminator | StyleGAN・BigGAN・GigaGAN——あらゆる GAN 系列 |
| Non-Saturating Loss | 全現代 GAN |
| BatchNorm（G）+ LeakyReLU（D）| DCGAN の遺伝子、ほぼ全ての Conv GAN |
| Spectral Norm | SN-GAN、StyleGAN-XL、安定化の汎用トリック |
| TTUR | 大型 GAN（BigGAN・GigaGAN）の標準設定 |
| Pix2Pix / CycleGAN | 画像変換、実時間スタイル転送 |
| FID | あらゆる生成モデル評価（拡散モデルでも）|

---

# 演習

1. **(易)** 上の DCGAN を合成円データセットで訓練し、毎エポック終わりに 16 サンプルのグリッドを保存。**何エポックで円らしくなる**か？
2. **(中)** D の BatchNorm を **Spectral Norm** に置き換え、両版を並べて訓練。どちらが速く収束するか？ 3 シードでの分散はどちらが小さいか？
3. **(難)** **条件付き DCGAN** を実装：クラスラベルを G と D 両方に注入（G ではノイズに one-hot を concat、D ではクラス埋め込みチャンネルを concat）。Lesson 7 の「円 vs 四角」合成データセットで訓練し、特定ラベルでサンプリングして条件付けが効くことを示せ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| Generator (G) | 「絵を描くネット」 | ノイズを画像に写像、Discriminator を欺くよう訓練される |
| Discriminator (D) | 「批評家」 | 真/生成の二値分類器 |
| ミニマックス | 「ゲーム」 | G で min、D で max。均衡が $p_G = p_{\text{data}}$ |
| Non-Saturating Loss | 「数値安定版」 | G の損失を $-\log D(G(z))$ に。初期の勾配消失を避ける |
| Mode Collapse | 「G が 1 つしか出さない」 | データ分布の小部分集合だけ生成。SN・minibatch discrim・大バッチで修正 |
| TTUR | 「2 つの学習率」 | D を G の 2〜4 倍速で学習、訓練を安定化 |
| Spectral Norm | 「1-Lipschitz 層」 | 各層の Lipschitz 定数を 1 に制限、D の傾きを暴走させない |
| FID | 「Fréchet Inception Distance」 | Inception-v3 特徴の真/生成分布の距離、評価標準 |

---

# さらに学ぶ

- Goodfellow et al. (2014): [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) — 全ての始まり
- Radford, Metz, Chintala (2015): [DCGAN](https://arxiv.org/abs/1511.06434) — GAN を訓練可能にしたアーキテクチャ規則
- Miyato et al. (2018): [Spectral Normalization for GANs](https://arxiv.org/abs/1802.05957) — 単独で最も有用な安定化トリック
- Karras et al. (2021): [StyleGAN3](https://arxiv.org/abs/2106.12423) — 現代 SOTA GAN、過去 10 年のトリック全部入り
