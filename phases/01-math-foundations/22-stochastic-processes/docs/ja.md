---
title: "確率過程"
subtitle: "構造を持ったランダム性。ランダムウォーク・マルコフ連鎖・拡散モデルの背後にある数学"
author: "AI Engineering from Scratch — Phase 1 / Lesson 22"
lang: ja
---

# はじめに — 時間とともに進化するランダム性

多くの AI システムは、時間とともに進化するランダム性を含みます。静的なランダム性ではなく、
**各ステップが直前に依存する、構造化された逐次的ランダム性**です。

言語モデルはトークンを1つずつ生成し、各トークンは直前の文脈に依存します——確率過程です。
拡散モデルは画像にノイズを段階的に加えて純粋な砂嵐にし、逆に段階的に除去して新しい画像を生みます——
前向きはマルコフ連鎖、逆向きは学習されたマルコフ連鎖の逆走です。
強化学習エージェントの状態遷移はマルコフ決定過程、ベイズ推論の MCMC は事後分布を定常分布とするマルコフ連鎖です。

これらはすべて4つの基礎の上に立ちます：ランダムウォーク・マルコフ連鎖・ランジュバン動力学・Metropolis-Hastings。

ゴールは次の4つです。

- 1D/2D ランダムウォークをシミュレートし、変位の $\sqrt{n}$ スケーリングを確かめる
- マルコフ連鎖シミュレータを作り、固有値分解で定常分布を計算する
- Metropolis-Hastings MCMC とランジュバン動力学で目標分布からサンプリングする
- 前向き拡散過程をブラウン運動に結びつけ、逆過程がどうデータを生成するか説明する

---

# 1. ランダムウォークと $\sqrt{n}$ スケーリング

位置0から出発。各ステップでコインを投げ、表なら +1、裏なら −1。
$n$ ステップ後の位置は $n$ 個の $\pm1$ の和です。期待位置は0（偏りなし）ですが、
**原点からの期待距離は $\sqrt{n}$ で増える**——これが直感に反する点です。

なぜ $\sqrt{n}$ か。各ステップの分散は1、独立なので $\mathrm{Var}(S_n) = n$、標準偏差 $\sqrt{n}$。
中心極限定理により $S_n/\sqrt{n}$ は標準正規に収束します。

$$
S_n = X_1 + \cdots + X_n, \quad X_i \in \{+1, -1\}
\;\Longrightarrow\;
\text{標準偏差} = \sqrt{n}
$$

この $\sqrt{n}$ は ML のいたる所に現れます：SGD ノイズは $1/\sqrt{\text{バッチ}}$、埋め込み次元は $\sqrt{d}$。
**独立なランダム加算の署名**です。

**ブラウン運動との接続**：ステップ幅 $1/\sqrt{n}$、単位時間あたり $n$ ステップのウォークは、$n\to\infty$ で
**ブラウン運動** $B(t)$（平均0・分散 $t$ の正規分布）に収束します。
ブラウン運動は拡散の数学的基礎で、拡散モデルのノイズ過程そのものです。

---

# 2. マルコフ連鎖

マルコフ連鎖は、固定確率に従って状態間を遷移します。鍵となる性質：
**次の状態は現在の状態だけに依存し、履歴に依存しない**（マルコフ性）。

$$
P(X_{t+1} = j \mid X_t = i, X_{t-1}, \dots) = P(X_{t+1} = j \mid X_t = i)
$$

全動態を**遷移行列** $P$（$P_{ij}$ = 状態 $i$ から $j$ への確率、各行の和は1）で記述できます。
天気の例（Sunny / Rainy / Cloudy）を状態遷移図で見ましょう。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0,
   every node/.style={circle, draw, fill=blue!10, font=\scriptsize, minimum size=9mm}]
  \node (S) at (0,2) {Sunny};
  \node (R) at (-1.7,0) {Rainy};
  \node (C) at (1.7,0) {Cloudy};
  \begin{scope}[every node/.style={font=\scriptsize, fill=white, inner sep=1pt}]
    \draw[->] (S) to[bend left=12] node {0.1} (R);
    \draw[->] (R) to[bend left=12] node {0.3} (S);
    \draw[->] (S) to[bend left=12] node {0.2} (C);
    \draw[->] (C) to[bend left=12] node {0.4} (S);
    \draw[->] (R) to[bend left=12] node {0.3} (C);
    \draw[->] (C) to[bend left=12] node {0.2} (R);
    \draw[->] (S) to[loop above] node {0.7} (S);
    \draw[->] (R) to[loop left] node {0.4} (R);
    \draw[->] (C) to[loop right] node {0.4} (C);
  \end{scope}
\end{tikzpicture}
\end{center}
```

どの状態から始めても、多数の遷移後に分布は**定常分布** $\pi$（$\pi P = \pi$）に収束します。
これは固有値1に対応する $P$ の左固有ベクトルです。天気の例なら $\pi \approx [0.53, 0.18, 0.29]$——
長期的には開始状態に関わらず53%が晴れ。

**計算法**：(1) べき乗法（任意の初期分布に $P$ を繰り返し掛ける）、(2) 固有値法（$P^\top$ の固有値1の固有ベクトル）。
**収束条件**：既約（全状態が互いに到達可能）かつ非周期。
**混合時間**は定常に近づくまでのステップ数で、スペクトルギャップ（1 − 第2固有値）が支配します（ギャップ大＝速い）。

---

# 3. ブラウン運動とランジュバン動力学

**ブラウン運動**はランダムウォークの連続時間極限。$B(0)=0$、増分 $B(t)-B(s)$ は平均0・分散 $t-s$ の正規分布、
非重複区間の増分は独立。連続だがどこでも微分不可能——あらゆるスケールで揺れます。離散シミュレーションでは

$$
B(t+dt) = B(t) + \sqrt{dt}\, z, \quad z \sim \mathcal{N}(0,1)
$$

**ランジュバン動力学**は、勾配降下がエネルギー $U$ の最小を見つけるのに対し、
$\exp(-U(x)/T)$ に比例する確率分布からサンプリングします。

$$
x_{t+1} = x_t - dt\,\nabla U(x_t) + \sqrt{2T\,dt}\, z_t
$$

2つの力：**勾配力**（低エネルギーへ）と**ランダム力**（探索）。
$T=0$ なら純粋な勾配降下、高温ならほぼランダムウォーク、適温なら低エネルギー領域に長く留まります。

**拡散モデルとの接続**：前向き過程 $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{1-\alpha_t}\,\text{noise}$ は
データとノイズを徐々に混ぜるマルコフ連鎖で、十分なステップ後 $x_T$ は純粋なガウスノイズに。
逆過程（ノイズからデータへ）もマルコフ連鎖ですが、遷移確率はニューラルネットが学習します——
各ステップで加えられたノイズを予測して引きます。

---

# 4. MCMC：Metropolis-Hastings

直接サンプリングできないが（定数倍まで）評価できる分布 $p(x)$ からサンプリングしたいとき
（ベイズ事後分布が典型——尤度×事前は分かるが正規化定数が扱えない）。

**Metropolis-Hastings** は、定常分布が $p(x)$ になるマルコフ連鎖を作ります。

```
1. ある位置 x から開始
2. 提案分布 Q(x'|x) から新位置 x' を提案
3. 受理比 a = p(x') Q(x|x') / (p(x) Q(x'|x))
4. min(1, a) で x' を受理、さもなくば x に留まる
5. 繰り返す
```

対称提案なら $a = p(x')/p(x)$ に簡約——**確率の比だけでよく、正規化定数が消えます**。
受理則が**詳細釣り合い**を保証し、$p(x)$ が定常分布になります。

実務：**バーンイン**（初期サンプルを破棄）、**間引き**（自己相関低減）、**複数チェーン**（収束確認）、
ガウス提案の最適受理率は約 23%（高すぎると動かず、低すぎると全棄却）。

---

# 5. AI における確率過程

| 過程 | AI での応用 |
|---|---|
| ランダムウォーク | RL の探索、Node2Vec 埋め込み |
| マルコフ連鎖 | テキスト生成、MCMC サンプリング |
| ブラウン運動 | 拡散モデルの前向き過程 |
| ランジュバン動力学 | スコアベース生成モデル、SGLD |
| マルコフ決定過程 | 強化学習 |
| Metropolis-Hastings | ベイズ推論、事後分布サンプリング |

**拡散モデル**（DDPM, Ho et al. 2020）の前向きは $q(x_t \mid x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}\,x_{t-1}, \beta_t I)$、
逆向きはニューラルネットがノイズを予測。**生成の各ステップが学習されたマルコフ連鎖の1ステップ**です。
LLM の温度を調整するのはマルコフ連鎖の調整、拡散モデルの学習はブラウン運動的過程の逆走の学習なのです。

---

# Build It — 自分の手で作る

## ランダムウォークとマルコフ連鎖

```python
import numpy as np

def random_walk_1d(n_steps, seed=None):
    rng = np.random.RandomState(seed)
    steps = rng.choice([-1, 1], size=n_steps)
    return np.concatenate([[0], np.cumsum(steps)])

walk = random_walk_1d(10000, seed=42)
print(abs(walk[-1]), "vs 期待距離", round(np.sqrt(10000)))   # ≈ 100

class MarkovChain:
    def __init__(self, P):
        self.P = np.array(P, dtype=float)

    def stationary_distribution(self):
        vals, vecs = np.linalg.eig(self.P.T)         # P^T の固有ベクトル
        idx = np.argmin(np.abs(vals - 1.0))          # 固有値1
        pi = np.real(vecs[:, idx])
        return np.abs(pi) / np.abs(pi).sum()

P = [[0.7, 0.1, 0.2], [0.3, 0.4, 0.3], [0.4, 0.2, 0.4]]
print(np.round(MarkovChain(P).stationary_distribution(), 3))   # ≈ [0.53, 0.18, 0.29]
```

## ランジュバン動力学と Metropolis-Hastings

```python
def langevin(grad_U, x0, dt, T, n_steps, seed=None):
    rng = np.random.RandomState(seed)
    x = np.array(x0, dtype=float)
    traj = [x.copy()]
    for _ in range(n_steps):
        x = x - dt * grad_U(x) + np.sqrt(2 * T * dt) * rng.randn(*x.shape)
        traj.append(x.copy())
    return np.array(traj)

def metropolis_hastings(log_p, proposal_std, x0, n, seed=None):
    rng = np.random.RandomState(seed)
    x, samples, accepted = np.array(x0, float), [], 0
    for _ in range(n):
        x_new = x + rng.randn(*x.shape) * proposal_std       # 対称提案
        if np.log(rng.rand()) < log_p(x_new) - log_p(x):     # 比 = p(x')/p(x)
            x, accepted = x_new, accepted + 1
        samples.append(x.copy())
    return np.array(samples), accepted / n

# 標準正規からサンプル（log p = -x^2/2）
s, rate = metropolis_hastings(lambda x: -0.5 * x @ x, 1.0, [0.0], 10000)
print("受理率", round(rate, 2))                              # ≈ 0.5
```

## べき乗法で定常分布

```python
P = np.array([[0.7, 0.1, 0.2], [0.3, 0.4, 0.3], [0.4, 0.2, 0.4]])
dist = np.array([1.0, 0.0, 0.0])
for _ in range(100):
    dist = dist @ P                                          # 繰り返し掛ける
print(np.round(dist, 3))                                     # 開始状態に依らず収束
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| ランダムウォーク | Node2Vec、RL の探索 |
| マルコフ連鎖 | LLM のトークン生成、MCMC |
| ブラウン運動 | DDPM の前向き拡散、SDE モデル |
| ランジュバン動力学 | スコアベース生成、SGLD |
| 定常分布 | MCMC の収束先、PageRank |
| 温度 | LLM サンプリング、シミュレーテッドアニーリング |
| 詳細釣り合い | MCMC サンプラーの正しさの保証 |

---

# 演習

1. 1万ステップのランダムウォークを1000回シミュレートし、最終位置の分布が平均0・標準偏差 $\sqrt{10000}=100$ の正規になることを確かめよ。
2. マルコフ連鎖でテキスト生成器を作れ（単語遷移をカウントして遷移行列を構築）。
3. Metropolis-Hastings でシミュレーテッドアニーリングを実装し、多峰関数の最小を探せ。
4. 二重井戸 $U(x)=(x^2-1)^2$ でランジュバン動力学を異なる温度で比較し、井戸間を混合する臨界温度を探せ。
5. 前向き拡散過程を実装せよ（正弦波に100ステップでノイズを加え、純粋ノイズへ劣化させ、単純な除去器で逆走）。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| ランダムウォーク | 「コイン投げの動き」 | 各ステップでランダム増分により位置が変わる過程 |
| マルコフ性 | 「記憶なし」 | 未来は現在の状態だけに依存、履歴に依存しない |
| 遷移行列 | 「確率の表」 | $P_{ij}$ = 状態 $i$ から $j$ への確率 |
| 定常分布 | 「長期平均」 | $\pi P = \pi$ となる分布。連鎖の平衡 |
| ブラウン運動 | 「ランダムな揺れ」 | ランダムウォークの連続時間極限 $B(t)\sim\mathcal{N}(0,t)$ |
| ランジュバン動力学 | 「ノイズ付き勾配降下」 | 決定的勾配＋ランダム摂動の更新則 |
| MCMC | 「目標へ歩く」 | 定常分布が目標になるマルコフ連鎖の構築 |
| Metropolis-Hastings | 「提案して受理/棄却」 | 受理比で収束を保証する MCMC |
| 温度 | 「ランダムさのつまみ」 | 探索と活用のトレードオフを制御 |
| 拡散過程 | 「ノイズ入れて出す」 | 前向きでノイズ追加、逆向きで除去。データを生成 |

---

# さらに学ぶ

- [Ho, Jain, Abbeel (2020): Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — 前向き/逆向きマルコフ連鎖の明快な導出
- [Song & Ermon (2019): Generative Modeling by Estimating Gradients](https://arxiv.org/abs/1907.05600) — ランジュバン動力学を使うスコアベース手法
- [Welling & Teh (2011): Bayesian Learning via SGLD](https://www.stats.ox.ac.uk/~teh/research/compstats/WelTeh2011a.pdf) — SGD とランジュバン動力学の融合
- [Norris (1997): Markov Chains](https://www.statslab.cam.ac.uk/~james/Markov/) — 定番教科書
