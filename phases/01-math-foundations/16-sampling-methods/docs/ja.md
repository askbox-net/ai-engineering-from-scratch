---
title: "サンプリング手法"
subtitle: "サンプリングは、AI が可能性の空間を探索する方法である"
author: "AI Engineering from Scratch — Phase 1 / Lesson 16"
lang: ja
---

# はじめに — 5万個のロジットから1つ選ぶ

言語モデルがプロンプトを処理し終え、5万個のロジット（語彙の各トークンに1つ）を出力します。
ここから1つ選ばねばなりません。どうやって？

常に最高確率のトークンを選べば、応答は毎回同じで退屈。一様ランダムなら出力は意味不明。
答えはその間にあり、その「間」を制御するのが**サンプリング**です。

サンプリングはテキスト生成だけではありません。強化学習は軌跡をサンプリングして方策勾配を推定し、
VAE は学習した分布からサンプリングしてランダム性を逆伝播し、拡散モデルはノイズをサンプリングして反復的に除去します。
**すべての生成 AI はサンプリングシステム**です。

ゴールは次の4つです。

- 一様乱数だけから逆CDF・棄却・重点サンプリングをゼロから実装する
- 言語モデルのトークン生成のため温度・top-k・top-p（nucleus）サンプリングを作る
- 再パラメータ化トリックと、それが VAE で逆伝播を可能にする理由を説明する
- Metropolis-Hastings MCMC で正規化されていない目標分布からサンプリングする

---

# 1. なぜサンプリングが重要か

サンプリングは AI で4つの役割を果たします。

- **生成**：言語・拡散・GAN は出力をサンプリングで作る。温度・top-k・nucleus は技術者が毎日回すつまみ。
- **学習**：SGD はミニバッチを、ドロップアウトはニューロンを、データ拡張は変換をサンプリング。重点サンプリングは RL（PPO）で勾配分散を減らす。
- **推定**：閉じた式のない量（期待損失・分配関数・エビデンス）をモンテカルロで近似。
- **探索**：MCMC は事後分布を、Thompson サンプリングはバンディットの探索/活用を扱う。

核心の課題：**直接サンプリングできるのは単純な分布（一様・正規）だけ。** それ以外には変換が要ります。

---

# 2. 逆CDF 法（逆変換サンプリング）

累積分布関数（CDF）$F(x) = P(X \le x)$ は値を確率に写します（非減少、$F(-\infty)=0$、$F(\infty)=1$）。
**逆CDF** は確率を値に戻します。$U \sim \text{Uniform}(0,1)$ なら $X = F^{-1}(U)$ が目標分布に従います。

$$
P(X \le x) = P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x)
$$

縦軸で一様乱数 $u$ を取り、CDF 曲線を通して横軸の $x$ に写す——それだけです。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0]
  \draw[->, gray!60] (-3.2,0) -- (3.4,0) node[right, font=\scriptsize]{$x$};
  \draw[->, gray!60] (0,0) -- (0,2.4) node[above, font=\scriptsize]{$F(x)$};
  \draw[gray!40, dashed] (-3.2,2.0) -- (3.2,2.0) node[right, font=\scriptsize]{$1$};
  % CDF（ロジスティック）曲線 0..2 にスケール
  \draw[thick, blue, domain=-3.2:3.2, samples=80] plot (\x, {2/(1+exp(-1.8*\x))});
  % u から x への写像
  \draw[->, red, thick] (-3.2,1.4) -- (0.3,1.4) node[pos=0.15, above, font=\scriptsize]{$u$};
  \draw[->, red, thick] (0.3,1.4) -- (0.3,0) node[below, font=\scriptsize]{$x=F^{-1}(u)$};
  \node[blue, font=\scriptsize] at (2.2,1.5) {CDF $F(x)$};
\end{tikzpicture}
\end{center}
```

**指数分布の例**：$F(x) = 1 - e^{-\lambda x}$ を $x$ について解くと $x = -\ln(u)/\lambda$。
正規分布には閉じた形の逆CDFがないので、Box-Muller などを使います。
離散版は CDF を累積和で作り、$u$ を超える最初のインデックスを返します（Lesson 06 の `sample_categorical`）。

---

# 3. 棄却・重点サンプリングとモンテカルロ

## 棄却サンプリング

CDF を反転できないが目標 PDF を（定数倍まで）評価できるとき使います。
提案分布 $q(x)$ と上界 $M$（$p(x) \le M q(x)$）で：

```
1. x ~ q(x) をサンプル
2. u ~ Uniform(0,1)
3. u < p(x) / (M q(x)) なら受理、さもなくば棄却して1へ
受理率 = 1/M
```

$M$ が小さい（包絡がきつい）ほど受理率が高い。高次元では受理率が指数的に落ちます（次元の呪い）。

## 重点サンプリング

目標 $p(x)$ からのサンプルは要らず、$p$ の下での期待値を $q$ のサンプルで推定したいとき：

$$
\mathbb{E}_p[f(x)] = \mathbb{E}_q\!\left[f(x)\frac{p(x)}{q(x)}\right]
\approx \frac{1}{N}\sum_i f(x_i)\,w(x_i), \quad w = \frac{p}{q}
$$

PPO では旧方策 $\pi_{\text{old}}$ で軌跡を集めて新方策 $\pi_{\text{new}}$ を最適化し、重み $\pi_{\text{new}}/\pi_{\text{old}}$ を使います（発散を防ぐためクリップ）。

## モンテカルロ推定

積分を乱数平均で近似。誤差は**次元によらず** $O(1/\sqrt N)$——だから高次元で支配的です。
$[-1,1]^2$ から $(x,y)$ をサンプルし $x^2+y^2\le1$ の割合 ×4 で $\pi$ を推定できます。

---

# 4. MCMC：Metropolis-Hastings と Gibbs

**MCMC** は、定常分布が目標分布 $p(x)$ になるマルコフ連鎖を作ります。十分なステップ後、連鎖のサンプルが $p(x)$ のサンプルになります。

```
Metropolis-Hastings:
1. x_0 から開始
2. 提案 x' ~ q(x'|x_t)
3. 受理比 α = [p(x') q(x_t|x')] / [p(x_t) q(x'|x_t)]
4. min(1, α) で受理（u < α なら x_{t+1}=x', さもなくば x_t）
5. 最初の B サンプルを破棄（バーンイン）
```

対称提案なら比は $p(x')/p(x)$ に簡約（元の Metropolis）。
受理則が**詳細釣り合い**を保証し、$p(x)$ が定常分布になります。
実務：バーンイン、間引き（自己相関低減）、提案スケール（小さすぎ＝遅い、大きすぎ＝棄却多）。高次元の最適受理率は約 0.234。

**Gibbs サンプリング**は多変量の特殊例。1変数ずつ条件付き分布 $p(x_i \mid x_{-i})$ から更新します。
受理率は常に1（条件付きが詳細釣り合いを自動的に満たす）。変数が強く相関すると混合が遅い。

---

# 5. 温度・top-k・top-p サンプリング（LLM）

言語モデルはロジット $z_i$ を出力。**温度** $T$ はソフトマックス前にロジットを再スケールします。

$$
p_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
$$

- $T=1$：標準、$T\to0$：argmax（決定的）、$T\to\infty$：一様
- $T<1$：分布を鋭くする（自信あり・多様性低）、$T>1$：平らにする（多様性高）

目安：$T{=}0$ 事実Q&A、$0.3{-}0.7$ コード、$0.7{-}1.0$ 一般会話、$1.0{-}1.5$ 創作。

**top-k**：上位 $k$ トークンだけ残して再正規化。固定サイズなので、自信があるとき不要な候補を残し、不確かなとき妥当な候補を切ります。

**top-p（nucleus）**：累積確率が $p$ を超える最小のトークン集合を残す。**適応的**——
自信があれば2-3個、不確かなら200個。だいたい top-k より良いテキストを生みます。
よくある組合せ：温度 0.7 + top-p 0.9。

---

# 6. 再パラメータ化トリックと Gumbel-Softmax

VAE は入力を潜在分布に符号化し、サンプリングし、復号します。
問題：**サンプリング操作を逆伝播できない**。

**再パラメータ化トリック**はランダム性をパラメータから切り離します。

$$
z \sim \mathcal{N}(\mu, \sigma^2) \quad\Longrightarrow\quad
\epsilon \sim \mathcal{N}(0,1),\ \ z = \mu + \sigma\epsilon
$$

$\mathcal{N}(\mu,\sigma^2)$ と $\mu + \sigma\mathcal{N}(0,1)$ は同じ分布。
いまや $z$ は $\mu, \sigma$ の微分可能な決定的関数で、$\partial z/\partial\mu = 1$、$\partial z/\partial\sigma = \epsilon$。
**勾配が流れます。** この1つの洞察が VAE を実用化しました。

**Gumbel-Softmax** は離散カテゴリ分布の微分可能な近似。Gumbel ノイズ $g = -\log(-\log u)$ を使い、
hard argmax を soft softmax に置き換えます。温度 $\tau\to0$ でワンホットに近づきます。
離散潜在変数・ニューラルアーキテクチャ探索・離散行動 RL で使われます。

---

# 7. 層化サンプリングと拡散モデル

**層化サンプリング**は空間を層に分け各層からサンプリングし、偶然の偏りを防ぎます。
標準モンテカルロ以下の分散を常に持ちます。学習データ分割（クラス均衡）、NeRF のレイ上サンプリングで使われます。

**拡散モデル**は画像をサンプリングで生成します。前向き過程はノイズを加え、逆過程は除去を学びます。
各除去ステップが**サンプリングステップ**で、再パラメータ化トリックを使います。
ノイズスケジュールは温度アニーリングの一種、学習は ELBO のモンテカルロ推定です。
画像生成全体が反復サンプリング——ノイズから始め、各ステップで少しノイズの少ない版をサンプルします。

---

# Build It — 自分の手で作る

## 逆CDF・棄却・モンテカルロ

```python
import math, random

def sample_exponential(lam):                   # 逆CDF: x = -ln(u)/λ
    return -math.log(random.random()) / lam

def rejection_sample(target_pdf, proposal_sample, proposal_pdf, M):
    while True:
        x = proposal_sample()
        if random.random() < target_pdf(x) / (M * proposal_pdf(x)):
            return x

def monte_carlo_pi(n):                          # 単位円に入る割合 ×4
    inside = sum(1 for _ in range(n)
                 if (random.uniform(-1, 1)**2 + random.uniform(-1, 1)**2) <= 1)
    return 4 * inside / n

print(monte_carlo_pi(100000))                   # ≈ 3.14
```

## Metropolis-Hastings

```python
def metropolis_hastings(target_log_pdf, x0, proposal_std, n, burn_in):
    samples, x = [], x0
    for i in range(n + burn_in):
        x_new = x + random.gauss(0, proposal_std)            # 対称提案
        log_alpha = target_log_pdf(x_new) - target_log_pdf(x)
        if math.log(random.random()) < log_alpha:            # min(1,α) で受理
            x = x_new
        if i >= burn_in:
            samples.append(x)
    return samples

# 標準正規からサンプル（log p = -x^2/2）
s = metropolis_hastings(lambda x: -x*x/2, 0.0, 1.0, 10000, 1000)
print(sum(s)/len(s))                            # ≈ 0
```

## 温度・top-k・top-p と再パラメータ化

```python
def softmax(logits):
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    return [e / sum(exps) for e in exps]

def sample_from(probs):
    u, c = random.random(), 0.0
    for i, p in enumerate(probs):
        c += p
        if u <= c:
            return i
    return len(probs) - 1

def temperature_sample(logits, T):
    return sample_from(softmax([z / T for z in logits]))

def top_p_sample(logits, p):
    probs = sorted(enumerate(softmax(logits)), key=lambda x: -x[1])
    cum, keep = 0.0, []
    for idx, pr in probs:
        cum += pr; keep.append((idx, pr))
        if cum >= p:
            break                               # 累積が p を超えたら打ち切り
    total = sum(pr for _, pr in keep)
    j = sample_from([pr / total for _, pr in keep])
    return keep[j][0]

def reparam_sample(mu, sigma):                  # VAE: z = μ + σε
    return mu + sigma * random.gauss(0, 1)      # ∂z/∂μ=1, ∂z/∂σ=ε で微分可能
```

---

# Use It — NumPy / SciPy

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(42)
print(rng.exponential(scale=2.0, size=10000).mean())   # ≈ 2.0
print(stats.norm().ppf(0.975))                          # 逆CDF ≈ 1.96

logits = np.array([2.0, 1.0, 0.5, 0.1, -1.0])
scaled = logits / 0.7                                    # 温度 0.7
probs = np.exp(scaled - scaled.max()); probs /= probs.sum()
print(rng.choice(len(logits), p=probs))                  # サンプルしたトークン
```

大規模 MCMC は PyMC（NUTS）・emcee・NumPyro（GPU）を使います。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 逆CDF / 棄却 | 任意分布からのサンプリングの基礎 |
| 重点サンプリング | PPO（方策勾配の分散低減） |
| モンテカルロ | 期待値・積分の推定、ELBO |
| MCMC / Gibbs | ベイズ推論の事後分布探索 |
| 温度 / top-k / top-p | LLM のトークン生成制御 |
| 再パラメータ化 / Gumbel-Softmax | VAE、微分可能な離散サンプリング |
| 拡散サンプリング | 画像生成（反復的ノイズ除去） |

---

# 演習

1. Cauchy 分布（$F(x)=0.5+\arctan(x)/\pi$）の逆CDFサンプリングを実装し、重い裾を観察せよ。
2. $\text{Beta}(2,5)$ を一様提案で棄却サンプリングせよ。理論的な受理率は？
3. $\int_0^\pi \sin x\,dx$ をモンテカルロで推定し、誤差が $O(1/\sqrt N)$ になることを確かめよ。
4. 温度 0.7・top-k=3・top-p=0.9・greedy で20トークン生成し、5回の出力の多様性を比較せよ。
5. 再パラメータ化サンプルでは勾配が流れ、直接サンプリングでは流れないことを示せ。

---

# 用語集

| 用語 | 意味 |
|---|---|
| サンプリング | 確率分布に従って値を生成。生成 AI の根幹 |
| 逆CDF | $F^{-1}(U)$ で一様サンプルを任意分布に変換 |
| 棄却サンプリング | 提案から生成し、目標/提案の比で受理 |
| 重点サンプリング | $q$ のサンプルを $p/q$ で重み付けして $p$ の期待値を推定。PPO の核 |
| モンテカルロ | 乱数平均で積分を近似。誤差 $O(1/\sqrt N)$ |
| MCMC | 定常分布が目標になるマルコフ連鎖 |
| Metropolis-Hastings | 密度比で受理。詳細釣り合いで収束 |
| Gibbs サンプリング | 1変数ずつ条件付きから更新。受理率1 |
| 温度 | ソフトマックス前にロジットを $T$ で割る。鋭さ/多様性を制御 |
| top-k / top-p | 上位 $k$ 個 / 累積 $p$ までを残す（後者は適応的） |
| 再パラメータ化トリック | $z=\mu+\sigma\epsilon$。サンプリングを微分可能にする。VAE に必須 |
| Gumbel-Softmax | Gumbel ノイズ＋softmax による微分可能な離散サンプリング |
| バーンイン | 定常に達する前の初期 MCMC サンプルを破棄 |
| 詳細釣り合い | $p(x)T(x\to y)=p(y)T(y\to x)$。定常分布の十分条件 |

---

# さらに学ぶ

- [Holtzman et al. (2020): The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) — nucleus（top-p）サンプリング
- [Jang, Gu, Poole (2017): Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144) — Gumbel-Softmax 原論文
- [Kingma & Welling (2014): Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) — VAE と再パラメータ化トリック
- [Ho, Jain, Abbeel (2020): Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — 拡散とサンプリングの接続
